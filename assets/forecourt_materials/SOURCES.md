# Forecourt materials

## Permission record · 6 December 2026

**The Perryngton dealership location is used with the map author's permission in BeamXP's textured vehicle preview.** The map credits Xertyk in `levels/perryngton/info.json`. In reply #66 to Telestang, the author posted as uFiFAN and identified the workshop as their own SketchUp model. The texture inventory records individual source images separately. [Author's reply, post #66 on page 4](https://www.beamng.com/threads/0-40-perryngton-uk-v1-4.107929/page-4)

The BeamXP Automotive sign add-on has a separate history. Ashley previously reported permission to use the add-on location in the app preview. The surviving artwork generator builds the fascia from the BeamXP logo, rasterised system lettering and procedural weathering. It also draws the reception sign. The archive and both finished DDS files are fingerprinted. A written grant and its wider scope are unverified.

Poly Haven publishes the replacement surface scans under CC0. Each of the two donor joinery models also has an individual CC0 declaration from Innerscene. These records identify the specific contributions to mixed-source artwork. [Poly Haven asset licence](https://polyhaven.com/license) · [CC0 dedication](https://creativecommons.org/publicdomain/zero/1.0/)

## Evidence and coverage

| Record | Contents |
| --- | --- |
| [Dealership preview permission](provenance/2026-12-06-perryngton-permission.json) | The author's permission for this use and the public forum reference. This updates the map permission status in the original source record below. |
| [Dated source evidence](provenance/2026-12-06.json) | Artist credits, licence statements and links, direct downloads, publisher MD5 checksums, local SHA-256 fingerprints, archive identities and the inputs to edited artwork. The date is the verification date. |
| [Hedge replacement evidence](provenance/2026-12-06-hedge.json) | Yughues' download, original mesh, foliage atlas and licence file, with archive and member fingerprints and the changes made for the roadside. |
| [Pavement, kerb and grass evidence](provenance/2026-12-06-pavement-grass.json) | Three CC0 scans, their seven source maps, download fingerprints, physical dimensions and preparation for the preview. |
| [Crowned road evidence](provenance/2026-12-06-crowned-road.json) | Publisher fingerprints for the 30 m aerial scan, its full-length road mapping, shared close-up aggregate and former centre-line image. |
| [Road and bay paint](provenance/2026-12-06-road-markings.json) | BeamXP's original paint recipe, the source of the layout, and fingerprints for the bake that replaced both marking images. |
| [Streetlight evidence](provenance/2026-12-06-streetlights.json) | Colkaih's CC0 listing, the downloaded Blender file fingerprint, selected column and lantern, and BeamXP's daylight material. |
| [Sketchfab tree evidence](provenance/2026-12-07-sketchfab-trees.json) | Credits, embedded licence and source URL for each of the five downloaded trees, hashes of the GLBs, and fingerprints of the prepared meshes and textures. |
| [Litter bin evidence](provenance/2026-12-07-litter-bin.json) | Ikarus's embedded credit and licence, original download hash, source colour map hash and prepared mesh and texture hashes. |
| [Frosted reception glass](provenance/2026-12-07-reception-glass.json) | Katsukagi’s CC0 glass normal map, its source and fingerprint, and BeamXP’s recipe for the opaque glazing and joinery swatches. |
| [Earlier Broadleaf Kit evidence](provenance/2026-12-07-dealership-trees.json) | The preceding planting used the Broadleaf Kit under CC0. This record preserves its source and fingerprints. |
| [Exterior and ground weathering recipe](../../scripts/forecourt_weathering.py) | Original BeamXP procedural artwork, 7 December 2026. The current inventory fingerprints the recipe (UTF-8, LF) and its baked atlas and lists the surfaces it covers. |
| [Static daylight bake](../../scripts/forecourt_lighting.py) | BeamXP generated the lightmap and vertex lighting from the finished scene geometry and foliage coverage on 7 December 2026. The inventory fingerprints the recipe and lightmap. |
| [Overcast and moonlight bake](provenance/2026-12-08-forecourt-lighting.json) | On 8 December 2026 BeamXP separated diffuse sky visibility from direct illumination in the same lightmap and vertex samples. The receipt identifies the geometry, draw order, opacity maps, recipe and output. The cloud ceiling and moon are rendered procedurally. |
| [Night streetlight bake](provenance/2026-12-08-streetlight-bake.json) | The two roadside lanterns each have a lightmap channel. The bake samples the underside of each glass diffuser against the forecourt geometry and foliage opacity, including the lantern's own column. The vehicle receives light at its preview position and casts into each lamp's contribution. |
| [Ignition daylight panorama](provenance/2026-12-08-daylight-sky.json) | Greg Zaal photographed the partly cloudy Kloofendal sky and Jarod Guest prepared the sky-only version for Poly Haven. BeamXP aligns its sun with the yard shadows and bundles the tone-mapped upper hemisphere as a separate runtime texture. |
| [Current bake inventory](../perryngton_forecourt.textures.json) | Every encoded preview texture, including the grass and road mask, its SHA-256, direct image inputs and the surfaces using it. Archive references give the exact member path, including separate opacity maps. Flat RGB materials list their geometry and have no image inputs. |
| [Original authoring records](provenance/authoring-2026-12-06.zip) | The two shopfront edit prompts, the reception joinery and atlas generator, the sign add-on artwork generator, and a frozen copy of that day's inventory. The dated evidence includes the hash of each file. |

The current forecourt bake contains 45 textures. Its 52 distinct direct image inputs include one Perryngton archive member (the MOT plaque) and two sign add-on members. The original authoring records retain the earlier inventory. The initial Poly Haven record covers 14 surface scans and one HDR panorama. The original downloads were checked against the publisher's file catalogue, including the 4K diffuse JPEG and normal EXR inside the supplied Red Brick archive. Those two inputs were converted locally; the record fingerprints both the originals and the resulting 1K JPEGs.

## Moving the artwork to another site

| Current use | What to carry over or replace |
| --- | --- |
| Brick, mortar, coping, asphalt aggregate, cladding, roof sheets, shutters and felt | Reapply the independent scans and the metre-based material recipes to the new meshes. The crowned road, kerb and coping profiles can be fitted to new centre lines and wall runs. |
| Road and car park | Reuse the paint generator for the new road and bay layout. Carry over the CC0 street asphalt, paving flags, kerb aggregate, yard aggregate, tyre marks and turf. Rebuild the parking mask and entrance from the new site's footprint, grades and bay locations. |
| Unit 404 | Reuse the metre-mapped panel finish and the project lettering and letting-board design in `assets/unit_404_signs.svg`. The retained doors, windows, fittings and board artwork use portions of the map-derived shopfront edit. Refit or replace those details for the new openings. |
| Reception office | Refit `reception_joinery.dae` to the new openings. The frosted glazing, door, window, hardware and their shared colour atlas can carry over together. |
| BeamXP fascia and reception board | The two add-on DDS images can be mounted on newly positioned boards. The artwork source uses the project's `Screenshots/beamxp_logo.png`, Arial Narrow Bold Italic and Arial Bold. The finished images contain raster lettering. |
| Roadside hedge | Carry over the CC0 hedge model and its RGBA foliage atlas. Fit the planting line and ground heights to the new verge. |
| Streetlights | Reuse `streetlight.dae` and `streetlight.png`. Set the column positions, footway heights and lantern headings for the new road. |
| Other site imagery | The original blue MOT Test Centre plaque is accepted for the Perryngton preview. Its generic design and existing texture quality suit the workshop. Revisit its use if the scene moves to another site. |
| Geometry and placement | The building shells, lights, terrain samples, road and wall nodes, UV cutouts and garage-relative positions depend on Perryngton. Start the replacement site with its own surveyed or authored layout, models and placement data. Keep the material assignments, physical tile scales and original editable artwork. |

## Maintaining the record

The offline scene bake writes a sibling `.textures.json` file for each output archive. When adding or changing art, record the creator, source, licence or permission status, date checked, source file fingerprint and edits. For composites, name every contributing layer. Save a new dated evidence record when the sources or permission terms change, retaining the earlier record. If permission arrives privately, record its date, exact scope and a reference to the retained correspondence.

## Roadside hedge

Yughues (Nobiax) released *Free Hedges* under CC0. BeamXP uses the upright `Long/HedgeLong.obj` section and its colour texture with embedded leaf opacity. The offline bake fits the sections to the ground, varies the crown and thins the projecting leaves. The eight materials from the former tree mesh are retired. [Artist's listing and download](https://opengameart.org/content/free-hedges) · [Original licence file](yughues_hedge/readme.txt)

## Trees and workshop props

All five tree downloads specify Creative Commons Attribution 4.0 International in their Sketchfab metadata, including *Hill Tree*. Carry the credits and modification notice with the trees if the site moves. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Distributed credits](../../THIRD_PARTY_NOTICES.txt)

| Planting | Model and creator |
| --- | --- |
| Rear corner | [Oak Tree](https://skfb.ly/orsVR) by BB ARTS |
| Rear corner | [Pine Tree](https://skfb.ly/orp9z) by BB ARTS |
| Roadside verge | [Pine Tree](https://skfb.ly/oxyG7) by BB ARTS |
| Roadside verge | [Aliso](https://skfb.ly/oArvP) by Hanan Joel Ramirez Caballero |
| Roadside verge | [Hill Tree](https://sketchfab.com/3d-models/hill-tree-ca6352151d41470cb1b7a837e3b067e2) by BB ARTS |

BeamXP preserved the main trunks, simplified the branch meshes, refitted individual Aliso leaves to folded textured cards and resized the model colour maps. The preview uses the original leaf opacity to show gaps between branches, including at a distance. Each prepared tree is rooted and scaled independently. [Preparation script](../../scripts/prepare_dealership_trees.py) · [Source and derivative fingerprints](provenance/2026-12-07-sketchfab-trees.json)

On 7 December 2026 BeamXP colour-graded the five leaf textures, the Yughues hedge and the ambientCG turf together for the dealership. The scene bake adjusts each material's midtones and saturation and preserves the photographed leaf cutouts. The turf shader adds a small warm-to-cool variation across the verge. The current inventory records the source images and the graded output hashes. [Scene bake](../../scripts/prepare_dealership_scene.py) · [Texture inventory](../perryngton_forecourt.textures.json)

BeamXP modelled the stacked tyres, takeaway cups and bags, flattened cartons, folded newsprint, receipts, crumpled paper, wrappers, foil and crushed cans. The litter is arranged in small groups along the kerb, beside the street bin, at the hedge and against sheltered walls, with the largest group outside Unit 404. All use the original BeamXP workshop-prop atlas. The scene inventory fingerprints the recipe and its output. [Mesh and texture recipe](../../scripts/forecourt_props.py)

The pavement beside the forecourt wall uses *Litter (trash) bin* by Ikarus under CC BY 4.0. BeamXP retained the model's dimensions and mesh, reduced the colour map to 1K and lifted the dark midtones for the daylight preview. [Artist's listing](https://skfb.ly/prSKO) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Source record](provenance/2026-12-07-litter-bin.json)

## Streetlights

The two roadside columns use colkaih's *Street Lights* under CC0 1.0. BeamXP pairs the maintenance-cover column with the compact `LampTop2A` lantern, extends the straight shaft to give a 6 m overall height, and uses an original daytime finish for galvanised steel, the housing, seals and prismatic diffuser. The source's embedded images are excluded. [Author's listing](https://blendswap.com/blend/25810) · [CC0 dedication](https://creativecommons.org/publicdomain/zero/1.0/) · [Blender preparation script](../../scripts/prepare_dealership_streetlight.py)

The moonlit preview uses the existing prismatic diffuser on each lantern as the light source. Its bounds place the warm pool on the road and pavement beneath that column.

## Pavement, kerbs and grass

The footway uses Charlotte Baglioni's concrete pavement scan. Its three flags by six courses cover 2.7 × 3.6 m in the scene, giving a nominal 900 × 600 mm flag. The running bond follows the kerb and the final course is cut at the back of the footway. [Concrete Pavement](https://polyhaven.com/a/concrete_pavement) · [British flag sizes and layouts](https://www.pavingexpert.com/pccflag1)

The kerb uses Michael Jenkins and Dario Barresi's granular concrete scan. The bake makes 914 mm precast units with a 4 mm joint, measured along the kerb. Each joint continues over the 150 mm top and down the 125 mm exposed face. The paving and kerb recipes use the diffuse and OpenGL normal maps. [Granular Concrete](https://polyhaven.com/a/granular_concrete) · [Marshalls kerb dimensions](https://media.marshalls.co.uk/image/upload/v1557476201/PS4_Kerb_for_Web_26.4.pdf#page=2) · [Poly Haven licence](https://polyhaven.com/license)

The verge uses ambientCG's photogrammetric Grass 004 at its published scale of 1.4 × 1.4 m. The bake combines colour, normal and ambient occlusion. The preview varies the orientation and colour in patches fixed to the ground. The forecourt entrance and the grass side of the crowned road share an exposed-earth tint that fades into the turf over 20 cm. [Grass 004](https://ambientcg.com/a/Grass004) · [ambientCG licence](https://docs.ambientcg.com/license/)

BeamXP added original ground weathering on 7 December 2026. A continuous mask follows the staggered flag joints, kerbstone joints and exposed kerb faces along the length of the pavement. A second mask places damp soil and silt on asphalt using the actual wall bases, grass boundaries and carriageway edges. Both are packed into the existing weathering atlas. [Ground weathering recipe](../../scripts/forecourt_weathering.py)

## Asphalt

| Scan | Artist | Source maps | Scanned width |
| --- | --- | --- | --- |
| [Aerial Asphalt 01](https://polyhaven.com/a/aerial_asphalt_01) | Rob Tuytel | 1K diffuse for the courtyard, 2K diffuse for the street | 30 m |
| [Asphalt Track](https://polyhaven.com/a/asphalt_track) | Dimitrios Savva | 1K diffuse and OpenGL normal | 2 m |

The dealership bake takes wear and repair marks from the aerial scan and lights the finer aggregate from the track scan. These files are the original JPEG downloads. BeamXP loads the baked materials from the bundled forecourt scene.

The crowned street samples a 7 m strip on a 2:1 diagonal through the aerial scan at its photographed scale. This gives 67 m of distinct surface along the centreline. The bake softens narrow scuffs. The renderer adds the shared 2 m Asphalt Track aggregate at close range.

BeamXP generates the white paint for each road dash and bay divider. The 100 mm centre line runs for 4 m with a 2 m gap. The 150 mm parking stripes span the marked row at its original intervals. Every stroke has its own fixed pattern of fading, chips and scuffs. The bake records these in the street texture and courtyard mask. [Marking provenance](provenance/2026-12-06-road-markings.json)

The yard uses the ETK I-Series 2400 A as its scale reference. On the 1K aerial scan the selected tyre marks are about 128 pixels apart. In the preview that distance represents 1.44 m. The bake places the marks at the entrance and along the parking aisle.

## Brickwork

| Surface | Scan |
| --- | --- |
| BeamXP reception | [Red Brick](https://polyhaven.com/a/red_brick) |
| Workshop with blue double doors | [Factory Brick](https://polyhaven.com/a/factory_brick) |
| Neighbouring warehouse | [Yellow Brick](https://polyhaven.com/a/yellow_brick) |
| Unit 404 side masonry and piers | [Brick Wall 11](https://polyhaven.com/a/brick_wall_11) |
| Car park boundary wall | [Dark Brick Wall](https://polyhaven.com/a/dark_brick_wall) |

Each scan supplies a 1K diffuse map and an OpenGL normal map. The reception pair was downsampled from the supplied Red Brick 4K Blender archive. The scene bake combines the two maps once per scan. It counts stretchers and courses independently to lay out each tile in metres, using a nominal 215 × 102.5 × 65 mm brick and 10 mm mortar joints. [Brick Development Association dimension guide](https://www.brick.org.uk/uploads/downloads/04.-Designing-to-brickwork-dimensions-Techical-Guide-2023.f1678701338.pdf#page=7)

## Wall coping

The wall coping uses Rob Tuytel's 1K diffuse scan for the exposed aggregate. The bake tones it to weathered grey concrete and adds an 8 mm mortar joint at 600 mm centres. [Concrete Floor 01](https://polyhaven.com/a/concrete_floor_01)

## Reception door and window

The editable `reception_joinery.dae` is fitted to the garage in metres. Its window uses the outer frame and sash of Innerscene's white uPVC casement, resized rail by rail. The half-glazed entrance door uses a reduced version of their exterior lever and cylinder. Both source meshes are CC0. [Casement window](https://www.innerscene.com/tools/library/3d-parts/obscure-glass-casement-window-600-x-1200-white-upvc-1b6c8988) · [Exterior lever](https://www.innerscene.com/tools/library/3d-parts/outside-access-lever-with-key-cylinder-040d887b)

The two casement panes and the upper door panel use Katsukagi’s Glass Frosted 001. BeamXP baked the normal map’s relief into an opaque grey-green finish with an approximately 12 cm repeat and subtle shading at the glazing seals. The atlas also holds the uPVC and hardware swatches. The door leaf, lower panel, glazing beads, sill and threshold were modelled for this opening. [Glass Frosted 001](https://3dtextures.me/2020/08/27/glass-frosted-001/) · [Publisher’s CC0 licence](https://3dtextures.me/about/) · [Atlas recipe](../../scripts/prepare_reception_atlas.py)

Viewed from the courtyard, the door has right-hand hinges and a left-hand white uPVC lever and backplate. The key cylinder retains its metal finish.

## Roofs, cladding and industrial doors

BeamXP bakes grime, damp staining and fading into a separate atlas in metres across the building elevations, roofs and boundary wall. The source geometry supplies the eaves, fascia edges and roof slopes. The weathering recipe generates the patterns from seeded noise without additional source images. The adjoining Unit 404 warehouses share the strongest treatment. The preview applies the masks to the surface colour before lighting.

| Surface | CC0 source |
| --- | --- |
| BeamXP workshop roof and cladding, profiled unit roofs, rooflights and folded trim | [Box Profile Metal Sheet](https://polyhaven.com/a/box_profile_metal_sheet) |
| Older warehouse and lean-to roofs | [Corrugated Iron](https://polyhaven.com/a/corrugated_iron) |
| Reception flat roof and adjoining flat roofs | [Bitumen](https://polyhaven.com/a/bitumen) |
| BeamXP service bay shutters | [Painted Metal Shutter](https://polyhaven.com/a/painted_metal_shutter) |
| Neighbouring units’ roller shutters | [Worn Shutter](https://polyhaven.com/a/worn_shutter) |
| Unit 404 frontage and adjoining unit | [Plastered Wall 02](https://polyhaven.com/a/plastered_wall_02) |

The bake uses diffuse and OpenGL normal maps for the painted finishes and the diffuse map for the felt. It colours the finishes per building and maps them in metres along the roof pitch or wall face.

The former JS Auto Repairs sign face behind the BeamXP fascia shares the adjacent workshop wall’s cladding material and texture coordinates.

On 7 December 2026 the Unit 404 frontage adopted the adjoining unit’s panel finish and 2.2 m repeat. The bake retains the doors, window, fittings and letting board from `assets/unit_404_front.webp`. It uses the underlying `assets/unit_404_cladding.jpg` to isolate the faded UNIT 404 paint and lay it over the new panels. Both source images and the sign SVG are fingerprinted in the dated source evidence. The horizontal trim uses the existing folded-metal finish.
