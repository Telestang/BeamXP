"""Native Skia layouts for BeamXP's generated bitmap-font plate designs."""

import math


def native_design(legacy, font_layout, emboss):
    """2026-10-31: Match licensePlateDesign.lua::buildPlateRoot/translateLegacyFormat.

    Only BeamXP-generated layouts are accepted here, not arbitrary legacy mods.
    Explicit maps and emboss bypass the game's fixed legacy lettering depth of 3.
    """
    common = font_layout['common']
    line_height, base = float(common['lineHeight']), float(common['base'])
    result = {'name': legacy['name'], 'version': 3, 'type': 'licenseplate', 'format': {}}
    for key, fmt in legacy['data']['format'].items():
        text = fmt['text']
        size = [fmt['size']['x'], fmt['size']['y']]
        font_size = math.floor(line_height * text.get('scale', 1) + 0.5)

        def node(name, variable, x, y, scale=None, extra=None, *,
                 font_size=font_size, fmt=fmt, text=text, size=size):
            height = font_size if scale is None else math.floor(line_height * scale + 0.5)
            out = {
                'name': name, 'type': 'text', 'text': variable,
                'font': fmt['characterLayout'], 'fontAtlas': fmt['diffuse']['spriteImg'],
                'color': text['color'], 'fontSize': height, 'fit': 'shrink', 'letterSpacing': 0,
                'anchorX': x, 'anchorBias': 0.5,
                'style': {'position': 'absolute', 'left': 0, 'right': 0,
                          'top': math.floor(y * size[1] - 1.5 * line_height + base + 0.5), 'height': height},
            }
            out.update(extra or {})
            return out

        block = {
            'size': size, 'background': fmt['diffuse']['backgroundImg'], 'emboss': emboss,
            'maps': ['diffuse', 'normal', 'specular', 'metallic'],
            'finish': {'roughness': 1.0, 'metallic': 0.0, 'fgRoughness': 0.7, 'fgMetallic': 0.0},
        }
        if fmt.get('bump', {}).get('backgroundImg'):
            block['normal'] = fmt['bump']['backgroundImg']
        if text.get('lines'):
            children = []
            block['segments'] = []
            for index, line in enumerate(text['lines'], 1):
                x, y, scale = line['pos']
                children.append(node(f'seg{index}', '{seg' + str(index) + '}', x, y, scale,
                                     {'letterSpacing': line.get('xAdv', 0) + 2,
                                      'atlasYOffset': line.get('yMain', 0)}))
                block['segments'].append(line['limit'])
        else:
            children = [node('plate', '{plate}', text.get('x', 0.5), text['y'])]
            for limit in ('limit', 'limit2'):
                if limit in text:
                    block[limit] = text[limit]
        block['root'] = {'name': 'root', 'style': {'justifyContent': 'center', 'alignItems': 'center'},
                         'children': children}
        result['format'][key] = block
    return result
