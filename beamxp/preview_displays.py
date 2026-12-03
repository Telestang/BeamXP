"""Resolve HTML displays from the controllers installed in the preview slot tree."""

import re
import zipfile
from functools import lru_cache

from beamxp.preview_plates import part_data


@lru_cache(maxsize=12)
def _custom_pages(source, vehicle, size, modified):
    result = {}
    prefix = vehicle.strip('/') + '/lua/controller/'
    with zipfile.ZipFile(source) as archive:
        sources = {f[len(prefix):-4]: archive.read(f).decode('utf-8-sig', 'replace')
                   for f in archive.namelist() if f.startswith(prefix) and f.endswith('.lua')}
    for name, code in sources.items():
        # 2026-11-30: htmlTexture.lua/create creates the tag passed by the controller.
        # Resolve only literal arguments, local constants and literal table fields.
        code = re.sub(r'--\[\[.*?\]\]|--[^\n]*', '', code, flags=re.DOTALL)
        calls = re.findall(r'htmlTexture\.(?:create|new)\s*\(([^()]*)\)', code)
        if len(calls) != 1:
            continue
        args = [word.strip() for word in calls[0].split(',')]
        if len(args) >= 4:
            tag, page, width, height = (_lua_literal(code, arg) for arg in args[:4])
            if tag and page and width and height:
                result[name] = (tag, page, width, height)
    return result


def _lua_literal(code, expr):
    token = r'(?:"[^"\n]*"|\x27[^\x27\n]*\x27|\d+)'
    if re.fullmatch(token, expr):
        return expr.strip('"\x27')
    if not re.fullmatch(r'\w+(?:\.\w+)?', expr):
        return None
    table, dot, field = expr.rpartition('.')
    if dot:
        body = re.search(r'\blocal\s+' + re.escape(table) + r'\s*=\s*\{([^{}]*)\}', code)
        if body is None:
            return None
        code = body[1]
    values = set(re.findall(r'\b' + re.escape(field) + r'\s*=\s*(' + token + ')', code))
    return values.pop().strip('"\x27') if len(values) == 1 else None


def selected_displays(context, selection, *, exclude_controllers=()):
    from beamxp import hand_drive_core as core
    from beamxp.jbeam_structures import _table_rows

    controllers, sections = {}, {}
    # 2026-11-30: vehicle/controller.lua init merges the controller row with
    # v.data[controllerName]. Other installed parts can contribute configuration_*.
    for part in core.selected_parts_in_merge_order(selection):
        found = core.part_body_for_context(context, part)
        if not found or not any(token in found[0] for token in ('"controller"', '"configuration', '"htmlPath"')):
            continue
        data = part_data(part, found[0])
        for key, value in data.items():
            if isinstance(value, dict) and any(k.startswith('configuration') or k == 'htmlPath' for k in value):
                core._deep_merge_into(sections.setdefault(key, {}), value)
        for _, _, _, row in _table_rows(data.get('controller')):
            controller = row.get('fileName')
            name = row.get('name', controller)
            if isinstance(controller, str) and isinstance(name, str):
                controllers[name] = controller, row
    if not controllers:
        return {}
    try:
        stat = context.source_zip.stat()
        custom = _custom_pages(context.source_zip, context.vehicle_path, stat.st_size, stat.st_mtime_ns)
    except (AttributeError, OSError, zipfile.BadZipFile):
        custom = {}
    displays = {}
    for name, (controller, row) in controllers.items():
        if name in exclude_controllers:
            continue
        options = {**row, **sections.get(name, {})}
        config = dict(options['configuration']) if isinstance(options.get('configuration'), dict) else {}
        for k, value in options.items():
            if k.startswith('configuration_') and isinstance(value, dict):
                core._deep_merge_into(config, value)
        if controller == 'beamNavigator':
            tag = options.get('screenMaterialName', '@screen_gps')
            page = options.get('htmlFilePath', 'local://local/vehicles/common/navi_screen.html')
            width, height = options.get('textureWidth', 256), options.get('textureHeight', 128)
            config = {k: options[k] for k in ('bootscreenImage',) if k in options}
        elif config.get('htmlPath'):
            tag, page = config.get('materialName'), config['htmlPath']
            width, height = config.get('displayWidth'), config.get('displayHeight')
        elif options.get('htmlPath') and options.get('materialName'):
            tag, page = options['materialName'], options['htmlPath']
            width, height = options.get('textureWidth', 512), options.get('textureHeight', 256)
            config = {k: options[k] for k in ('unitType',) if k in options}
        elif controller in custom:
            tag, page, width, height = custom[controller]
        else:
            continue
        if not isinstance(tag, str) or not isinstance(page, str):
            continue
        page = page.removeprefix('local://local/').lstrip('/')
        if not page.lower().startswith('vehicles/') or not page.lower().endswith(('.html', '.htm')):
            continue
        try:
            size = [int(width), int(height)]
        except (TypeError, ValueError, OverflowError):
            continue
        if 0 < min(size) and max(size) <= 8192:
            displays[tag.lower()] = {'page': page, 'size': size, 'controller': controller, 'config': config}
    return displays
