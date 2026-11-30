"""2026-11-01: Portable, opt-in experimental exhaust selection."""


def normalized(value):
    value = value if isinstance(value, dict) else {}
    if isinstance(value.get('pipes'), list):
        pipes, seen = [], set()
        for item in value['pipes']:
            if not isinstance(item, dict):
                continue
            mesh = str(item.get('mesh') or '')
            if not mesh or mesh in seen:
                continue
            seen.add(mesh)
            entry = {key: str(item.get(key) or '') for key in ('mesh', 'dae', 'source', 'node')}
            if item.get('legacyExhaust') is True:
                entry['legacyExhaust'] = True
            pipes.append(entry)
        return {'enabled': value.get('enabled') is True, 'pipes': pipes}
    return {'enabled': value.get('enabled') is True,
            'mesh': str(value.get('mesh') or ''),
            'dae': str(value.get('dae') or ''),
            'source': str(value.get('source') or ''),
            'node': str(value.get('node') or '')}


def entries(value):
    """2026-11-15: Preserve the legacy exhaust algorithm when expanding an old selection."""
    setting = normalized(value)
    if 'pipes' in setting:
        return setting['pipes']
    if not setting['mesh']:
        return []
    return [{key: setting[key] for key in ('mesh', 'dae', 'source', 'node')} | {'legacyExhaust': True}]


def selected_meshes(value):
    setting = normalized(value)
    return {entry['mesh'] for entry in entries(setting)} if setting['enabled'] else set()


def reference(context, mesh):
    obj = context.objects[mesh]
    return {'mesh': mesh, 'dae': obj.dae_path or '', 'source': (obj.dae_source_zip or context.source_zip).name,
            'node': obj.id}
