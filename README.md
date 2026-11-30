# BeamXP — Right-hand-drive conversions for BeamNG.drive

BeamXP builds OEM-quality right-hand-drive conversions for BeamNG.drive, from a single race car to an entire model range. It converts the cockpit, controls and supporting hardware together, so the finished car looks and drives like a factory right-hand-drive variant. It works with stock vehicles and compatible mods, and can also convert right-hand-drive vehicles to left-hand drive.

**Get BeamXP for Windows** · [Microsoft Store](https://apps.microsoft.com/detail/9msncq8zhp84) · [Download the Windows ZIP](https://github.com/Telestang/BeamXP/raw/main/release/BeamXP-0.3.5-alpha-windows.zip)

The Microsoft Store release is well behind current development, and an update is expected soon.

| Hirochi Sunburst · original left-hand drive | Hirochi Sunburst · BeamXP right-hand drive |
| --- | --- |
| ![Sunburst cockpit with the steering wheel and instruments on the left](Screenshots/sunburst2_lhd.jpg) | ![Converted Sunburst cockpit with the steering wheel and instruments on the right](Screenshots/sunburst2_rhd.jpg) |

## From the driver’s seat

- **Visibility and lighting.** The driver’s camera moves across, and the wing mirrors use the correct glass and aim for the new driving position. Headlights with left- and right-traffic beam patterns switch to the appropriate dipped beam.
- **Working controls.** Pedals, stalks and instruments move with the driving position. Clickable areas follow their switches and handles. A converted H-pattern shifter still moves into the correct gate for each gear.
- **Readable surfaces and live displays.** BeamXP corrects lettering, switch symbols and dial markings in place, including details picked out by gloss or embossing. It preserves the orientation of navigation and instrument screens and keeps live displays working when the original car and its conversion are spawned together. [See texture correction in motion](Screenshots/interior_reveal_720_orange_pingpong.gif)

## One conversion across the model range

BeamXP reads the equipment fitted to each trim and reuses the vehicle’s own opposite-side parts. A road car keeps both front seats while a single-seat race trim moves its bucket to the new driver’s side. When there’s no matching seat, BeamXP can generate one after verifying its chassis mounts. In the game’s parts selector, a replacement dashboard still offers the controls and accessories that fit it.

The published Cherrier Percheron UKDM covers all 22 configurations, including the Twin-Steer. Its optional navigation unit and hydraulic controls work from the converted cab. [Drive the Percheron UKDM](https://www.beamng.com/resources/percheron-rhd-ukdm.40454/) · [Watch an ETK 800-Series conversion](https://www.youtube.com/shorts/5jT2sWg6tlI)

## Build your own

1. **Open a vehicle.** Install BeamXP from the Store, or extract the Windows ZIP and run `BeamXP.exe` beside its `_internal` folder. Choose your game vehicle and mods folders, then select a model or open a vehicle ZIP. BeamXP detects the stock driving side and applies its recommendations to a new project.
2. **Review the trims.** Choose which configurations to build. Compare original and converted layouts in the textured 3D preview, switch on the lights or isolate a part. You can move, mirror or swap a mesh, pair equivalent parts, or set a clickable control to follow its switch. Even the two sets of pedals in a driving-school car can be positioned independently. [See the BeamXP editor](Screenshots/sunburst2_tool.png)
3. **Check the physical conversion.** Enable **JBeam structures** to move supported assemblies, such as steering linkages, with their mounts. Inspect attachments in the node overlay or use **Suggest fixes**. The build report names each trim and part where only the visual conversion could be verified.
4. **Install and drive.** **Build + Install** installs a mod ZIP. The converted trims appear alongside the originals in the vehicle selector. **Build+Install+Test** also opens the selected conversion on Gridmap V2 in a temporary BeamNG profile. Projects autosave, and you can import settings for a matching vehicle. [Example conversion settings](examples/conversion_configs/)

## Plates and finishing touches

Design EU, US or Japanese plates with independent front and rear artwork, your own fonts and an optional BeamXP dealer wordmark. Set a default registration for the vehicle or give a trim its own number. BeamXP can bundle the design with the conversion or export a reusable plate pack. An optional BeamXP rear-window sticker credits the tool on the finished vehicle.

## Running from source

With Python 3.11 or newer and Tkinter installed, run these commands from the repository folder. The built-in preview and vehicle export work independently of Blender. For an external Blender preview, use Blender 4.2–4.5.

```sh
python -m pip install -r requirements.txt
python -m beamxp.hand_drive_tool
```

## Licence and credits

BeamXP’s code is MIT-licensed. BeamNG and third-party vehicle authors retain the rights to their assets. Players need the original vehicle, and distributing a conversion requires the appropriate asset permissions. [MIT licence](LICENSE)

Gareth Attrill’s **UK Number Plate** font is distributed by permission in Windows builds that include it. The public source uses a system fallback or a font you supply. Exported plates use bitmap lettering. [Third-party notices](THIRD_PARTY_NOTICES.txt)
