"""2026-11-01: Portable, opt-in experimental exhaust selection."""


def normalized(value):
    value = value if isinstance(value, dict) else {}
    return {'enabled': value.get('enabled') is True,
            'mesh': str(value.get('mesh') or ''),
            'dae': str(value.get('dae') or ''),
            'source': str(value.get('source') or ''),
            'node': str(value.get('node') or '')}


def reference(context, mesh):
    obj = context.objects[mesh]
    return {'mesh': mesh, 'dae': obj.dae_path or '', 'source': (obj.dae_source_zip or context.source_zip).name,
            'node': obj.id}
