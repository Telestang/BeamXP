"""2026-11-24: Publish a textureable layout before resolving physical changes."""


def prepare_scene(core, context, conversion, config, build, publish, check, *, inactive=False):
    from beamxp.build_preparation import IncompleteBuildInputs
    from beamxp.exhaust.settings import normalized
    from beamxp.prepared_build import prepare_inputs
    from beamxp.structural_fallback import preview_may_fallback

    pipes = normalized(conversion.get('exhaustReroute'))['enabled']
    if not pipes and not preview_may_fallback(core, conversion):
        return build()

    visual = visual_inputs = None

    def show_layout(inputs):
        nonlocal visual, visual_inputs
        check()
        fallbacks = getattr(inputs, 'structural_fallbacks', ()) if config in inputs.generated_variant_targets else ()
        visual = build(provisional={'structural_fallbacks': fallbacks}, visual_inputs=inputs)
        visual_inputs = inputs
        publish(visual)
        check()

    try:
        inputs, _ = prepare_inputs(core, context, conversion, check, before_fallback=show_layout)
    except IncompleteBuildInputs:
        # 2026-11-24: The usual preview can still display an unfinished edit.
        return build()
    if pipes and visual is None:
        # 2026-11-24: A warm build scope can still have a cold pipe plan.
        show_layout(inputs)
    if visual is not None and visual_inputs is inputs:
        if not pipes:
            return visual
        if not inactive:
            from beamxp.exhaust.service import apply_preview
            from beamxp.preview_edit import recipe

            # 2026-11-24: Only routed instances can change now. Preserve the
            # complete atlas jobs, trigger boxes and placements already resolved.
            payload = dict(visual.texture_payload)
            payload.pop('physical_preparation_pending', None)
            payload['instances'] = [dict(row) for row in payload['instances']]
            payload['dae_files'] = list(payload['dae_files'])
            effective, _ = recipe(conversion, payload)
            apply_preview(core, context, effective, payload, check)
            if (payload['instances'] == visual.texture_payload['instances']
                    and payload['dae_files'] == visual.texture_payload['dae_files']):
                visual.texture_payload = payload
                return visual
            return build(resolved_payload=payload)
    check()
    return build()
