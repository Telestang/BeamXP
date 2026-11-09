"""2026-11-07: Resolve source plate choices away from Tk table painting."""

from beamxp.plates import generator as plates


def signature(context, conversion):
    variants = conversion.get("variants", {})
    variants = variants if isinstance(variants, dict) else {}
    return tuple((name, side, plates.normalized_plate_part_choice(
        (variants.get(name) if isinstance(variants.get(name), dict) else {}).get(
            "frontPlate" if side == "front" else "rearPlate")))
        for name in sorted(context.variants) for side in ("front", "rear"))


def prepare_plate_choices(context, conversion, check=lambda: None, *, publish=True):
    choices = dict(getattr(context, "_ui_plate_choices", {}))
    labels = dict(getattr(context, "_ui_plate_labels", {}))
    for config, side, value in signature(context, conversion):
        check()
        if (config, side) not in choices:
            choices[config, side] = tuple(plates.plate_part_choices_for_config(context, config, side))
        for option in choices[config, side]:
            labels[config, side, option.value] = option.label
        if (config, side, value) not in labels:
            labels[config, side, value] = plates.plate_part_label_for_config(context, config, side, value)
    check()
    if publish:
        context._ui_plate_choices, context._ui_plate_labels = choices, labels
    return choices, labels
