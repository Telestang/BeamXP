"""2026-11-21: Package a finished Percheron build for release review.

Removes private build data, updates presentation, and resolves authored DAE image
paths against installed stock archives. Gameplay data is otherwise preserved.
The source ZIP is immutable. Publication and font permission are separate steps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath
from xml.sax.saxutils import escape, unescape

ROOT = 'vehicles/percheron/'
MANIFEST = 'handedness_conversion/market_finish.json'
PRIVATE_FILES = {
    MANIFEST,
    'handedness_conversion/conversion.json',
    'handedness_conversion/README_MARKET_FINISH.txt',
    ROOT + 'exhaust_reroute.report.json',
    ROOT + 'jbeam/conversion_family.report.json',
    ROOT + 'jbeam/structure_fixes.report.json',
}
TITLE = 'Percheron RHD UKDM'
TEXT_SUFFIXES = {'.json', '.jbeam', '.dae', '.lua', '.html', '.pc', '.txt'}
LOCAL_PATH = re.compile(rb'(?<![A-Za-z0-9_])[A-Za-z]:(?:\\|/(?!/))|/(?:Users|home)/')
IMAGE_SOURCE = re.compile(r'(<(?:\w+:)?init_from(?:\s[^>]*)?>)([^<]*)(</(?:\w+:)?init_from>)')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def description(author, font_credit, count, pictures=()):
    images = ''.join(f'[img]/{name}[/img]\n' for name in pictures)
    return images + f'''[b]{TITLE}[/b]

A right-hand-drive conversion of the vanilla Cherrier Percheron, with {count} RHD configurations and UK-market finishing details.

[b]Features[/b]
[list]
[*]RHD cab layouts with corrected meshes, textures, controls, mirrors and supporting JBeam.
[*]Converted steering linkages and suspension components, plus rerouted exhaust geometry and JBeam.
[*]One coherent RHD part tree, preserving the original hierarchy and compatible optional equipment.
[*]Imperial (mph) gauges by default, with a selectable Metric (km/h) option.
[*]An optional imperial gauge cluster for the vanilla LHD vehicle; its original gauges remain the default.
[*]Corrected exterior door UV mapping.
[*]UK Modern plates with white fronts, yellow rears and matching plates on coupled trailers.
[/list]

[b]Installation and use[/b]
Install percheron_RHD_UKDM.zip through the game's mod manager or place it in the active user folder's mods directory. Remove earlier copies of this conversion, including percheron_XP_conversion.zip.

Choose a configuration marked RHD in the Percheron's RHD selection groups. The supplied configurations select the coherent conversion through the Frame branch.

Gauge choice: Frame > Cab > Interior > Dashboard > Gauges. RHD offers Gauges - Imperial (mph) and Gauges - Metric (km/h). Vanilla LHD offers its original Gauges and the added imperial option.

[b]Requirements[/b]
Requires the vanilla Percheron and common assets supplied with BeamNG.drive. BeamXP is not required to use the mod. No stock files or stock part IDs are replaced.

[b]Credits[/b]
[list]
[*]{author}: conversion setup and UKDM finishing.
[*]BeamNG: original Percheron and common vehicle assets.
[*]BeamXP: conversion tooling and plate generation/runtime.
[*]{font_credit}
[/list]

Other Percheron conversions have not been compatibility-tested together with this release.
'''


def portable_dae_images(data, stock_files):
    changes = []
    text = data.decode('utf-8-sig')

    def replace(match):
        original = unescape(match[2]).strip()
        path = original.replace('\\', '/')
        if not re.match(r'^(?:file:/+|/)?[A-Za-z]:/', path):
            return match[0]
        # 2026-11-21: Source DAEs can retain the author's workstation path.
        # Resolve its explicit vehicle asset suffix against actual stock files.
        require('/vehicles/' in path, f'Unresolvable DAE image path: {original}')
        target = 'vehicles/' + path.split('/vehicles/', 1)[1]
        if target not in stock_files and PurePosixPath(target).suffix.lower() in {'.png', '.jpg', '.jpeg'}:
            target = str(PurePosixPath(target).with_suffix('.dds'))
        require(target in stock_files, f'Stock DAE image does not exist: {target}')
        changes.append({'from': original, 'to': target})
        return match[1] + escape('/' + target) + match[3]

    changed = IMAGE_SOURCE.sub(replace, text)
    return (changed.encode('utf-8') if changes else data), changes


def prepare_release(payload, *, author, version, filename, font_credit, stock_files, pictures=(), timestamp=None,
                    font_permission_confirmed=False):
    require(author.strip() and font_credit.strip(), 'Author and font credit are required')
    require(re.fullmatch(r'[0-9]+(?:\.[0-9]+)*(?:-[A-Za-z0-9.-]+)?', version), 'Invalid release version')
    require(filename == 'percheron_RHD_UKDM.zip', 'Keep the established release ZIP filename')
    require(MANIFEST in payload, 'Run the current finishing script on a fresh build first')
    manifest = json.loads(payload[MANIFEST])
    require(manifest.get('version', 0) >= 3, 'This finished build still predates the stock-override fix')
    require(ROOT + 'jbeams/body/percheron_interior.jbeam' not in payload, 'Stock interior override present')
    names = sorted(n for n in payload if n.startswith(ROOT) and n.endswith('_rhd.pc'))
    require({PurePosixPath(n).stem for n in names} == set(manifest['instruments']['configs']),
            'Finishing manifest and configurations differ')
    metadata = [n for n in payload if n.startswith('mod_info/') and n.endswith('/info.json')]
    require(len(metadata) == 1, 'Expected one mod-info manifest')
    info_path = metadata[0]
    info = json.loads(payload[info_path])
    before = {name: {'sha256': digest(data), 'bytes': len(data)} for name, data in payload.items()}
    removed = sorted(PRIVATE_FILES.intersection(payload))
    for name in removed:
        del payload[name]
    require(not any(n.startswith('handedness_conversion/') or n.endswith('.report.json') for n in payload),
            'Unexpected private build files remain; review them before packaging')
    dae_changes = {}
    for name in list(payload):
        if name.lower().endswith('.dae'):
            payload[name], changes = portable_dae_images(payload[name], stock_files)
            if changes:
                dae_changes[name] = changes
    picture_paths = []
    for number, picture in enumerate(pictures):
        name = str(PurePosixPath(info_path).parent / ('exterior.png' if number == 0 else 'interior.png'))
        require(name not in payload, f'Release picture already exists: {name}')
        require(picture.startswith(b'\x89PNG\r\n\x1a\n'), 'Release pictures must be PNG screenshots')
        payload[name] = picture
        picture_paths.append(name)
    require(len(pictures) in {0, 2}, 'Supply both exterior and interior screenshots')
    if picture_paths:
        previous_icon = info.get('icon')
        if previous_icon:
            old = str(PurePosixPath(info_path).parent / previous_icon)
            if old in payload:
                del payload[old]
                removed.append(old)
        info['icon'] = 'exterior.png'
        info['attachments'] = [{'filename': PurePosixPath(n).name, 'thumb_filename': PurePosixPath(n).name,
                                'title': TITLE + (' - Exterior' if i == 0 else ' - RHD Interior')}
                               for i, n in enumerate(picture_paths)]
    elif info.get('attachments'):
        for attachment in info['attachments']:
            attachment['title'] = TITLE
    overview = description(author, font_credit, len(names), picture_paths)
    # 2026-11-21: repository/info.html binds these names and uses thread 1 to
    # hide the discussion link for local mods. Preserve that sentinel and ID.
    info.update(username=author, authors=author, title=TITLE, name=TITLE, prefix_title='',
                version_string=version, current_version_id=version, version=version,
                filename=filename, last_update=int(time.time() if timestamp is None else timestamp),
                tag_line='Right-hand-drive Percheron with selectable mph/km/h gauges and UK plates.',
                message=overview, text=overview, description=overview)
    payload[info_path] = json_bytes(info)
    stock_lower = {name.lower() for name in stock_files}
    require(not stock_lower.intersection(name.lower() for name in payload), 'Release contains stock-file overrides')
    for name, data in payload.items():
        if PurePosixPath(name).suffix.lower() in TEXT_SUFFIXES:
            require(not LOCAL_PATH.search(data), f'Local filesystem path remains in {name}')
    changed = sorted(n for n in before if n in payload and digest(payload[n]) != before[n]['sha256'])
    require(set(changed) <= {info_path, *dae_changes}, 'Unexpected gameplay-data changes')
    return {'author': author, 'version': version, 'title': TITLE, 'configs': len(names),
            'removed': {n: before[n] for n in sorted(removed)}, 'changed': changed,
            'added': sorted(set(payload) - before.keys()), 'daeImagePaths': dae_changes,
            'unchangedFiles': len(before) - len(removed) - len(changed),
            'fontCredit': font_credit, 'fontPermissionPending': not font_permission_confirmed}, description(author, font_credit, len(names))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('input', 'output', 'stock', 'common'):
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ('author', 'version', 'font-credit'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--exterior', type=Path)
    parser.add_argument('--interior', type=Path)
    parser.add_argument('--font-permission-confirmed', action='store_true',
                        help='Record confirmed permission for the supplied font assets.')
    args = parser.parse_args()
    require(bool(args.exterior) == bool(args.interior), 'Supply both screenshots')
    require(not args.output.exists(), f'Output already exists: {args.output}')
    audit_path = args.output.with_suffix('.audit.json')
    overview_path = args.output.with_name(args.output.stem + '_overview.txt')
    notes_path = args.output.with_name(args.output.stem + '_release_notes.txt')
    require(not any(p.exists() for p in (audit_path, overview_path, notes_path)), 'Release sidecars already exist')
    source_hash = digest(args.input.read_bytes())
    with zipfile.ZipFile(args.input) as archive:
        names = archive.namelist()
        require(len(names) == len({n.lower() for n in names}), 'Duplicate archive members')
        for name in names:
            require(not PurePosixPath(name).is_absolute() and '..' not in PurePosixPath(name).parts
                    and '\\' not in name and ':' not in name, f'Unsafe archive member: {name}')
        payload = {n: archive.read(n) for n in names if not n.endswith('/')}
    stock_files = set()
    for path in (args.stock, args.common):
        with zipfile.ZipFile(path) as stock:
            stock_files.update(n for n in stock.namelist() if not n.endswith('/'))
    pictures = tuple(p.read_bytes() for p in (args.exterior, args.interior) if p)
    report, overview = prepare_release(payload, author=args.author, version=args.version,
        filename=args.output.name, font_credit=args.font_credit, stock_files=stock_files, pictures=pictures,
        font_permission_confirmed=args.font_permission_confirmed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='percheron-release-', suffix='.tmp', dir=args.output.parent)
    os.close(fd)
    try:
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for name, data in sorted(payload.items()):
                archive.writestr(name, data)
        with zipfile.ZipFile(temporary) as archive:
            require(archive.testzip() is None, 'Release CRC check failed')
        require(digest(args.input.read_bytes()) == source_hash, 'Source archive changed during packaging')
        require(not args.output.exists(), 'Output appeared during packaging')
        os.rename(temporary, args.output)
    finally:
        Path(temporary).unlink(missing_ok=True)
    report.update(inputSha256=source_hash, outputSha256=digest(args.output.read_bytes()),
                  outputBytes=args.output.stat().st_size)
    audit_path.write_bytes(json_bytes(report))
    overview_path.write_text(overview, encoding='utf-8')
    permission_note = (
        'Font permission is confirmed for the bundled bitmap assets; the original TTF is not included.\n'
        if args.font_permission_confirmed else
        'Font permission is pending. Do not upload until permission covers the bundled font assets.\n'
    )
    notes_path.write_text(
        f'{TITLE} {args.version} - PRIVATE RELEASE CANDIDATE\n\n'
        f'Bundled plate font credit: {args.font_credit}.\n'
        + permission_note +
        'This candidate preserves the font assets from the supplied build. Retain the permission record locally.\n'
        'Apply any requested credit wording before submission.\n\n'
        'The ZIP contains runtime assets and mod-manager metadata only. Private build reports, the\n'
        'conversion recipe, finishing manifest and build README are excluded. These sidecar files\n'
        'are for release preparation; keep them outside the uploaded ZIP.\n\n'
        'Use the overview text on the repository page and upload at least two actual mod screenshots.\n'
        'Keep percheron_RHD_UKDM.zip as the filename for subsequent updates.\n', encoding='utf-8')
    print(f'Packaged {report["configs"]} configurations; {len(report["removed"])} private/obsolete files removed: {args.output}')


if __name__ == '__main__':
    main()
