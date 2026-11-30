"""Capture one parked display frame from the vehicle's own HTML and mounted assets."""

import base64
import io
import json
import mimetypes
import os
import shutil
import subprocess
import tempfile
import time
import zipfile
from contextlib import ExitStack, closing, suppress
from pathlib import Path, PurePosixPath
from threading import BoundedSemaphore
from urllib.parse import quote, unquote, urlsplit
from urllib.request import ProxyHandler, build_opener

import numpy as np
from PIL import Image

ORIGIN = 'https://beamxp.invalid'
RESOURCE_TYPES = {'.html', '.htm', '.js', '.mjs', '.css', '.svg', '.png', '.jpg', '.jpeg', '.gif', '.webp',
                  '.woff', '.woff2', '.ttf', '.otf', '.json'}
MAX_RESOURCE_BYTES = 32 * 1024**2
DISPLAY_VERSION = 1
_BROWSERS = BoundedSemaphore(2)


def browser_path():
    for root in ('PROGRAMFILES(X86)', 'PROGRAMFILES', 'LOCALAPPDATA'):
        for path in ('Microsoft/Edge/Application/msedge.exe', 'Google/Chrome/Application/chrome.exe'):
            if (base := os.environ.get(root)) and (candidate := Path(base) / path).is_file():
                return candidate
    return next((Path(path) for cmd in ('chromium', 'google-chrome', 'microsoft-edge')
                 if (path := shutil.which(cmd))), None)


class DisplayAssets:
    def __init__(self, archive, stack):
        self.archive, self.stack = archive, stack
        self.open_zips = {}
        self.ui = next((p.parents[2] / 'ui' for p in archive.archive_paths
                        if p.parent.name.lower() == 'vehicles' and p.parent.parent.name.lower() == 'content'
                        and (p.parents[2] / 'ui').is_dir()), None)
        self.used = {}

    def locate(self, name):
        path = PurePosixPath(name)
        if (path.is_absolute() or '..' in path.parts or ':' in name or '\\' in name
                or path.suffix.lower() not in RESOURCE_TYPES):
            return None
        member = self.archive.member_by_lower.get(name.lower())
        if member and name.startswith(('vehicles/', 'ui/')):
            return self.archive.member_source_zips[member], member
        if name.startswith('ui/') and self.ui:
            file = (self.ui.parent / name).resolve()
            if file.is_relative_to(self.ui.resolve()) and file.is_file():
                return file, None
        return None

    def stamp(self, name):
        loc = self.locate(name)
        if loc:
            file, member = loc
            stat = file.stat()
            return [str(file), stat.st_size, stat.st_mtime_ns, member]

    def read(self, name):
        stamp = self.used[name] = self.stamp(name)
        if not stamp:
            return None
        file, size, _, member = stamp
        file = Path(file)
        if member is None:
            return file.read_bytes() if size <= MAX_RESOURCE_BYTES else None
        if file not in self.open_zips:
            self.open_zips[file] = self.stack.enter_context(zipfile.ZipFile(file))
        archive = self.open_zips[file]
        return archive.read(member) if archive.getinfo(member).file_size <= MAX_RESOURCE_BYTES else None


class DisplayPage:
    def __init__(self, socket, assets, check):
        self.socket, self.assets, self.check = socket, assets, check
        self.loaded = False
        self.serial = 0
        self.deadline = time.monotonic() + 15

    def send(self, method, **params):
        self.serial += 1
        self.socket.send(json.dumps({'id': self.serial, 'method': method, 'params': params}))
        return self.serial

    def receive(self):
        from websocket import WebSocketTimeoutException

        self.check()
        if time.monotonic() >= self.deadline:
            raise TimeoutError('Display page timed out')
        try:
            msg = json.loads(self.socket.recv())
        except WebSocketTimeoutException:
            return {}
        if msg.get('method') == 'Fetch.requestPaused':
            p = msg['params']
            url = urlsplit(p['request']['url'])
            name = unquote(url.path).lstrip('/')
            content = self.assets.read(name) if (url.scheme + '://' + url.netloc == ORIGIN
                                                  and p['request']['method'] == 'GET') else None
            if content is None:
                self.send('Fetch.failRequest', requestId=p['requestId'], errorReason='BlockedByClient')
            else:
                if PurePosixPath(name).suffix.lower() in {'.html', '.htm', '.js', '.css', '.svg'}:
                    content = content.replace(b'local://local/', (ORIGIN + '/').encode())
                mime = {'.js': 'text/javascript', '.mjs': 'text/javascript', '.svg': 'image/svg+xml'}.get(
                    PurePosixPath(name).suffix.lower()) or mimetypes.guess_type(name)[0] or 'application/octet-stream'
                # 2026-11-30: The private browser has no game bridge. Restrict even nested
                # pages/workers to passive, mounted resources and same-origin scripts.
                csp = ("default-src 'self' data:; script-src 'self' 'unsafe-inline' 'unsafe-eval'; "
                       "style-src 'self' 'unsafe-inline'; connect-src 'self'; worker-src 'none'; "
                       "frame-src 'none'; object-src 'self'; form-action 'none'; sandbox allow-scripts allow-same-origin")
                self.send('Fetch.fulfillRequest', requestId=p['requestId'], responseCode=200,
                          responseHeaders=[{'name': 'Content-Type', 'value': mime},
                                           {'name': 'Content-Security-Policy', 'value': csp}],
                          body=base64.b64encode(content).decode('ascii'))
        elif msg.get('method') == 'Page.loadEventFired':
            self.loaded = True
        return msg

    def call(self, method, **params):
        request = self.send(method, **params)
        while True:
            try:
                msg = self.receive()
            except TimeoutError as exc:
                raise TimeoutError(f'Display timed out during {method}') from exc
            if msg.get('id') == request:
                if 'error' in msg:
                    raise ValueError(msg['error']['message'])
                return msg['result']

    def capture(self, spec):
        from beamxp.preview_display_state import parked_frame

        width, height = spec['size']
        self.call('Page.enable')
        self.call('Page.bringToFront')
        self.call('Fetch.enable')
        self.call('Emulation.setDeviceMetricsOverride', width=width, height=height, mobile=False,
                  deviceScaleFactor=min(1., 2048 / max(width, height)))
        self.call('Emulation.setDefaultBackgroundColorOverride', color={'r': 0, 'g': 0, 'b': 0, 'a': 0})
        self.call('Page.addScriptToEvaluateOnNewDocument',
                  source='window.beamng = {sendActiveObjectLua(){}, sendEngineLua(){}, subscribeToEvents(){}}')
        self.call('Page.navigate', url=ORIGIN + '/' + quote(spec['page']))
        while not self.loaded:
            self.receive()
        result = self.call('Runtime.evaluate', expression=parked_frame(spec), awaitPromise=True, returnByValue=True)
        if 'exceptionDetails' in result:
            raise ValueError(result['exceptionDetails'].get('exception', {}).get('description', 'Display setup failed'))
        result = self.call('Page.captureScreenshot', format='png')
        with Image.open(io.BytesIO(base64.b64decode(result['data']))) as im:
            pixels = np.array(im.convert('RGBA'))
        if np.max(np.where(pixels[:, :, 3:] > 0, pixels[:, :, :3], 0)) < 2 or not np.any(
                pixels != pixels[0, 0]):
            raise ValueError('Display page produced an empty frame')
        return pixels


def _capture(browser, assets, spec, check, stack):
    from websocket import WebSocketException, create_connection

    profile = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='beamxp-display-')))
    proc = subprocess.Popen([str(browser), '--headless=new', '--disable-gpu', '--disable-extensions',
                             '--disable-background-networking', '--disable-component-update', '--disable-sync',
                             '--disable-renderer-backgrounding', '--disable-background-timer-throttling',
                             '--disable-backgrounding-occluded-windows',
                             '--no-first-run', '--no-default-browser-check', '--remote-debugging-port=0',
                             '--proxy-server=http://127.0.0.1:0', '--proxy-bypass-list=<-loopback>',
                             f'--user-data-dir={profile}', 'about:blank'],
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    browser_handle = None
    try:
        port_file = profile / 'DevToolsActivePort'
        deadline = time.monotonic() + 8
        while not port_file.is_file() or len(lines := port_file.read_text().splitlines()) < 2:
            # 2026-11-30: Edge's launcher may exit successfully while its
            # browser child is still initialising the private profile.
            if proc.poll() not in (0, None) or time.monotonic() > deadline:
                raise TimeoutError('Display browser did not start')
            time.sleep(.05)
        port = int(lines[0])
        local = {'timeout': 2, 'suppress_origin': True, 'http_no_proxy': ['localhost', '127.0.0.1']}
        with closing(create_connection(f'ws://127.0.0.1:{port}{lines[1]}', **local)) as browser_socket:
            try:
                if os.name == 'nt':
                    import _winapi

                    # 2026-11-30: Edge hands headless work to a second process.
                    # The launcher can exit before that process releases the profile.
                    browser_socket.send(json.dumps({'id': 2, 'method': 'SystemInfo.getProcessInfo'}))
                    info = json.loads(browser_socket.recv())['result']['processInfo']
                    pid = next(p['id'] for p in info if p['type'] == 'browser')
                    process_terminate = 0x0001
                    browser_handle = _winapi.OpenProcess(_winapi.SYNCHRONIZE | process_terminate, False, pid)
                check()
                with build_opener(ProxyHandler({})).open(f'http://127.0.0.1:{port}/json/list', timeout=2) as response:
                    tab = next(t for t in json.load(response) if t['type'] == 'page' and t['url'] == 'about:blank')
                with closing(create_connection(tab['webSocketDebuggerUrl'], **local)) as ws:
                    ws.settimeout(.25)
                    return DisplayPage(ws, assets, check).capture(spec)
            finally:
                with suppress(OSError, WebSocketException):
                    browser_socket.send(json.dumps({'id': 1, 'method': 'Browser.close'}))
    finally:
        if browser_handle is not None:
            try:
                if _winapi.WaitForSingleObject(browser_handle, 3500) == _winapi.WAIT_TIMEOUT:
                    _winapi.TerminateProcess(browser_handle, 1)
                    _winapi.WaitForSingleObject(browser_handle, 2000)
            finally:
                _winapi.CloseHandle(browser_handle)
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        for _ in range(40):
            try:
                shutil.rmtree(profile)
                break
            except FileNotFoundError:
                break
            except OSError:
                time.sleep(.05)


def display_pixels(spec, archive, cache, check):
    from beamxp.preview_reuse import metadata_cache, metadata_key

    browser = browser_path()
    if not browser:
        raise FileNotFoundError('Install Microsoft Edge or Chromium to preview HTML vehicle displays')
    with ExitStack() as stack:
        assets = DisplayAssets(archive, stack)
        if not assets.locate(spec['page']):
            raise FileNotFoundError(spec['page'])
        key = metadata_key('parked_display', (DISPLAY_VERSION, spec, str(browser), browser.stat().st_mtime_ns))
        store = metadata_cache(cache.directory.parent)
        old = store.load(key)
        if old and all(assets.stamp(path) == stamp for path, stamp in old['assets'].items()):
            pixels = cache.cached_pixels(old['pixels'])
            if pixels is not None:
                return pixels
        while not _BROWSERS.acquire(timeout=.1):
            check()
        try:
            check()
            pixels = _capture(browser, assets, spec, check, stack)
        finally:
            _BROWSERS.release()
        store.store(key, {'assets': assets.used, 'pixels': cache.store_pixels(pixels)})
        return pixels
