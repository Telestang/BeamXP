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
from contextlib import ExitStack, closing, contextmanager, suppress
from pathlib import Path, PurePosixPath
from threading import BoundedSemaphore
from urllib.parse import quote, unquote, urlsplit
from urllib.request import ProxyHandler, build_opener
from uuid import UUID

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


@contextmanager
def _display_profile():
    profile = tempfile.TemporaryDirectory(prefix='beamxp-display-')
    try:
        yield Path(profile.name)
    finally:
        # 2026-12-01: Edge utility processes can release their profile databases
        # after Browser.close and the browser process itself have completed.
        deadline = time.monotonic() + 15
        delay = .05
        while True:
            try:
                profile.cleanup()
                break
            except OSError as exc:
                if getattr(exc, 'winerror', None) not in (5, 32, 33, 145) or time.monotonic() >= deadline:
                    raise
                time.sleep(delay)
                delay = min(2 * delay, .5)


@contextmanager
def _display_process(args):
    if os.name != 'nt':
        with subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as proc:
            try:
                yield proc.poll
            finally:
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
        return

    import _winapi
    import ctypes

    class BasicLimits(ctypes.Structure):
        _fields_ = [('time_limits', ctypes.c_int64 * 2), ('flags', ctypes.c_uint32),
                    ('working_set_limits', ctypes.c_size_t * 2), ('active_process_limit', ctypes.c_uint32),
                    ('affinity', ctypes.c_size_t), ('priority_class', ctypes.c_uint32),
                    ('scheduling_class', ctypes.c_uint32)]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [('basic', BasicLimits), ('io_counters', ctypes.c_uint64 * 6),
                    ('memory_limits_and_peaks', ctypes.c_size_t * 4)]

    # 2026-12-01: Edge may hand the profile to a child and exit before it
    # publishes DevToolsActivePort. Assign the suspended launcher to a private
    # job. Windows closes the job handle even if BeamXP terminates the worker.
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateJobObjectW.restype = ctypes.c_void_p
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    pointer = ctypes.c_void_p
    with ExitStack() as handles:
        handles.callback(_winapi.CloseHandle, job)
        limits = ExtendedLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel.SetInformationJobObject(pointer(job), 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            raise ctypes.WinError(ctypes.get_last_error())
        create_suspended = 0x00000004
        process, thread, _, _ = _winapi.CreateProcess(
            args[0], subprocess.list2cmdline(args), None, None, False,
            subprocess.CREATE_NO_WINDOW | create_suspended, None, None, subprocess.STARTUPINFO())
        handles.callback(_winapi.CloseHandle, process)
        handles.callback(_winapi.CloseHandle, thread)
        if not kernel.AssignProcessToJobObject(pointer(job), pointer(process)):
            error = ctypes.get_last_error()
            _winapi.TerminateProcess(process, 1)
            raise ctypes.WinError(error)
        if kernel.ResumeThread(pointer(thread)) == -1:
            raise ctypes.WinError(ctypes.get_last_error())

        def poll():
            if _winapi.WaitForSingleObject(process, 0) != _winapi.WAIT_TIMEOUT:
                return _winapi.GetExitCodeProcess(process)
            return None

        yield poll


def _display_endpoint(profile, poll, check):
    port_file = profile / 'DevToolsActivePort'
    deadline = time.monotonic() + 8
    while True:
        check()
        try:
            port_text, endpoint = port_file.read_text(encoding='ascii').splitlines()
            port = int(port_text)
            if 0 < port < 65536 and endpoint.startswith('/devtools/browser/'):
                identifier = endpoint.removeprefix('/devtools/browser/')
                if str(UUID(identifier)) == identifier.lower():
                    return port, endpoint
        except (FileNotFoundError, PermissionError, ValueError):
            # 2026-12-01: Chromium creates, writes and releases this file in
            # separate steps. A visible file may still be locked or incomplete.
            pass
        if poll() not in (0, None) or time.monotonic() >= deadline:
            raise TimeoutError('Display browser did not start')
        time.sleep(.05)


def _capture(browser, assets, spec, check, stack):
    from websocket import WebSocketException, create_connection

    profile = stack.enter_context(_display_profile())
    args = [str(browser), '--headless=new', '--disable-gpu', '--disable-extensions',
            '--disable-background-networking', '--disable-component-update', '--disable-sync',
            '--disable-renderer-backgrounding', '--disable-background-timer-throttling',
            '--disable-backgrounding-occluded-windows', '--no-first-run', '--no-default-browser-check',
            '--remote-debugging-port=0', '--proxy-server=http://127.0.0.1:0', '--proxy-bypass-list=<-loopback>',
            f'--user-data-dir={profile}', 'about:blank']
    poll = stack.enter_context(_display_process(args))
    port, endpoint = _display_endpoint(profile, poll, check)
    local = {'timeout': 2, 'suppress_origin': True, 'http_no_proxy': ['localhost', '127.0.0.1']}
    with closing(create_connection(f'ws://127.0.0.1:{port}{endpoint}', **local)) as browser_socket:
        try:
            check()
            with build_opener(ProxyHandler({})).open(f'http://127.0.0.1:{port}/json/list', timeout=2) as response:
                tab = next(t for t in json.load(response) if t['type'] == 'page' and t['url'] == 'about:blank')
            with closing(create_connection(tab['webSocketDebuggerUrl'], **local)) as ws:
                ws.settimeout(.25)
                return DisplayPage(ws, assets, check).capture(spec)
        finally:
            with suppress(OSError, WebSocketException):
                browser_socket.settimeout(1)
                browser_socket.send(json.dumps({'id': 1, 'method': 'Browser.close'}))
                browser_socket.recv()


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
            with ExitStack() as capture:
                pixels = _capture(browser, assets, spec, check, capture)
        finally:
            _BROWSERS.release()
        store.store(key, {'assets': assets.used, 'pixels': cache.store_pixels(pixels)})
        return pixels
