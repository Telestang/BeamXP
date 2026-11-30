# Load-time plate support

2026-10-31: `beamxpPlateLoader.lua` opts in through the selected design part's
`beamxpLoadTimePlates: 1` field. `common/jbeam/loader.lua` calls phase 2 before
bundle caching and mesh creation. The hook changes only rear material overrides
and the owning part's format; `sections/meshs.lua::process` and
`sections/licenseplatesSkins.lua::process` perform the normal engine work.
It never sets registration text or writes vehicle configurations.

Existing `bhdc-rear-wide` / `bhdc-rear-2-1` parts bypass the hook. Production
conversion exports retain their established cloned-part path, including support
for vehicle-specific meshes. The new hook adds front/rear colours to supported
unconverted vehicles; it does not migrate existing vehicle assets.

`mesh_catalog.json` records actual material bindings from the installed game's
`vehicles/common/licenseplate.dae` and
`vehicles/common/licenseplates/driver_training/licenseplate-52-11.dae` on
2026-10-31. Formats come from those materials' base-colour texture tags. It is
shipped with the application so library export does not require a game install.
`source_materials.json` holds the corresponding native definitions from the
default and driver_training `main.materials.json` files, preserving their exact
shading through the existing rear-material exporter.
2026-10-31: Generated rear materials now bind the custom normal map on UV1 after
successful native-Skia in-game checks. Templates explicitly request normals and
map the strength slider to relief 0–8; metallic retains the established fallback.
`scripts/check_plate_load.py` checks it against a supplied game installation.
2026-11-25: Separated ends use their resolved positions along the vehicle's
forward axis. A single fitted plate, or a cluster within one metre, uses the
direction its printed face points after the flexbody and node transforms. The
shared meshes in the catalog carry their print on local −Y. A rear-facing plate
gets rear artwork even when the front mount is empty. A front-facing plate
keeps the native format. A cluster must face the same end, within 45 degrees
of the longitudinal axis. Ambiguous placements and conflicting overrides
leave the original parts in place and log a reason. Unknown meshes are skipped.

## Coupled trailer plates

2026-11-16: `beamxpTrailerPlates.lua` reads the live connections maintained by
`core/vehicles.lua::onCouplerAttached/onCouplerDetached` after event dispatch.
`core/trailerRespawn.lua::getConfigType` identifies trailers from config/model
metadata. A trailer or trailer chain with one towing vehicle repeats that
vehicle's selected BeamXP rear artwork and current registration. Multiple towing
vehicles are ambiguous and leave the trailer on its own design.

The hook maps the emitted `bhdc-rear-*` artwork onto the trailer's existing
`52-11`, `30-15` or BeamXP rear texture formats using
`core/skiaTemplate.lua::renderToVehicle`. It preserves template layout, backgrounds,
normal maps and emboss without replacing parts, meshes or materials. Other format
IDs remain unchanged. Changes to the towing vehicle's plate and vehicle reloads
refresh the attached trailer; detachment, deletion of the towing vehicle, or
selection of a native design restores the trailer's own plate. Saved configs and
the trailer's own registration/design fields stay intact throughout.

Library and vehicle exports include the hook. The library export fingerprint
includes a runtime revision so updated Lua can reuse the cached artwork.
Existing installed archives need re-exporting. Tests in
`tests/test_trailer_plates.py` cover the Lua lifecycle with optional `lupa`.
Its separate `scripts/beamxpTrailerPlates/modScript.lua` startup path also loads
alongside older conversions that supply the original plate-loader startup file.

Library and standalone vehicle exports carry identical runtime assets, material
definitions and the existing default-design rear-format fallback. New library
parts keep their stable IDs so saved selections continue to resolve. Frozen
application builds include this directory through `packaging/BeamXP.spec`.

Validation uses optional `lupa` for Lua callbacks; ordinary Python tests do not
require it. Run `tests/test_plate_runtime.py` with it installed, then run
`scripts/check_plate_load.py --game <BeamNG installation> --ev3 <kia_ev3.zip>
--old-conversion <Ardente conversion.zip> --old-conversion <EV3 conversion.zip>`.
The latter checks only the agreed Ardente and EV3, without installing or spawning
vehicles. Neither harness substitutes for in-game rendering checks.
