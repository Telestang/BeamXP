# BeamXP — Right-hand-drive conversions for BeamNG.drive

BeamXP builds OEM-quality right-hand-drive conversions for BeamNG.drive, from a single race car to an entire model range. It converts the cockpit, controls and supporting hardware together, so the finished car looks and drives like a factory right-hand-drive variant. It works with stock vehicles and compatible mods, and can also convert right-hand-drive vehicles to left-hand drive.

**Get BeamXP for Windows** · [Microsoft Store](https://apps.microsoft.com/detail/9msncq8zhp84) · [Download the v0.4.0.10 Windows ZIP](https://github.com/Telestang/BeamXP/releases/download/v0.4.0.10/BeamXP-0.4.0.10-windows.zip)

**Linux x86-64** · [Download the Ubuntu installer or portable archive from the latest release](https://github.com/Telestang/BeamXP/releases/latest) · [Installation instructions](#running-on-linux)

For your first project, take the stock Cherrier Ardente from BeamXP’s recommended transforms to the author’s right-hand-drive setup. [Step-by-step Ardente walkthrough](https://telestang.github.io/BeamXP/ardente.html) · [Controls and advanced Percheron examples](https://telestang.github.io/BeamXP/)

The Microsoft Store release is well behind current development, and an update is expected soon.

| Hirochi Sunburst · original left-hand drive | Hirochi Sunburst · BeamXP right-hand drive |
| --- | --- |
| ![Sunburst cockpit with the steering wheel and instruments on the left](Screenshots/sunburst2_lhd.jpg) | ![Converted Sunburst cockpit with the steering wheel and instruments on the right](Screenshots/sunburst2_rhd.jpg) |

## From the driver’s seat

- **Visibility and lighting.** The driver’s camera moves across, and the wing mirrors use the correct glass and aim for the new driving position. Headlights with left- and right-traffic beam patterns switch to the appropriate dipped beam.
- **Working controls.** Pedals, stalks and instruments move with the driving position. Clickable areas follow their switches and handles. When reflecting a panel reverses a pair of window or mirror controls, BeamXP can reconnect them to the corresponding left and right actions. Door handles keep operating their own latches. A converted H-pattern shifter still moves into the correct gate for each gear.
- **Readable surfaces and live displays.** BeamXP corrects lettering, switch symbols and dial markings in place, including details picked out by gloss or embossing. When a clock or other live overlay sits on a reflected navigation screen, BeamXP keeps it in its original corner. Navigation and instrument displays stay readable, including when both the original car and its conversion are spawned together. [See texture correction in motion](Screenshots/interior_reveal_720_orange_pingpong.gif)

## One conversion across the model range

BeamXP converts the trim you select, including its dashboard, gauges and controls. If the vehicle includes both left- and right-hand-drive configurations, BeamXP lets you know that you may already be able to get the layout you want in BeamNG’s Vehicle Configuration menu. You can still convert your selected trim and use Equivalent Parts to pair individual components.

A road car keeps both front seats while a single-seat race trim moves its bucket to the new driver’s side. When there’s no matching seat, BeamXP can generate one after verifying its chassis mounts. In the game’s parts selector, a replacement dashboard still offers the controls and accessories that fit it.

The published Cherrier Percheron UKDM covers all 22 configurations, including the Twin-Steer. Its optional navigation unit and hydraulic controls work from the converted cab. [Drive the Percheron UKDM](https://www.beamng.com/resources/percheron-rhd-ukdm.40454/) · [Watch an ETK 800-Series conversion](https://www.youtube.com/shorts/5jT2sWg6tlI)

## Build your own

For a walkthrough with screenshots, follow the [BeamXP Quick Start Guide](https://telestang.github.io/BeamXP/).

1. **Open a vehicle.** Install BeamXP from the Store, or extract the Windows ZIP and run `BeamXP.exe` beside its `_internal` folder. Choose your game vehicle and mods folders, then select a model or open a vehicle ZIP. BeamXP detects the stock driving side and applies its recommendations to a new project.
2. **Review the trims.** Choose which configurations to build. Compare original and converted layouts in the textured 3D preview, switch on the lights or isolate a part. Sidelights run under heavy cloud. In the two moonlit presets, the street lamps come on and you can compare where the vehicle’s dipped and full beams fall on the forecourt. You can move, mirror or swap a mesh, pair equivalent parts, or set a clickable control to follow its switch. Even the two sets of pedals in a driving-school car can be positioned independently. [See the BeamXP editor](Screenshots/sunburst2_tool.png)
3. **Check the physical conversion.** Enable **JBeam structures** to move supported assemblies, such as steering linkages, with their mounts. Inspect attachments in the node overlay or use **Suggest fixes**. The build report names each trim and part where only the visual conversion could be verified.
4. **Install and drive.** **eXPort Vehicle** installs a mod ZIP. The converted trims appear alongside the originals in the vehicle selector. **eXPort Vehicle + Test** also opens the selected conversion on Gridmap V2 in a temporary BeamNG profile. Projects autosave, and you can import settings for a matching vehicle. [Example conversion settings](examples/conversion_configs/)

### How long does a conversion take?

Allow several minutes for a build. These runs give a sense of the range on the development PC. The time depends on the vehicle, your hardware and how much work BeamXP can reuse.

| Vehicle | Configurations built | Measured time |
| --- | ---: | --- |
| Volvo V60, Kia EV3 and Ibishu Hopper | 15, 12 and 26 respectively | About 6 minutes per vehicle from an already loaded project, through writing the unpacked mod. |
| Cherrier Percheron | 22 | About 9 minutes to build and verify the ZIP with an empty correction cache. A repeat build with preparation already complete took about 1 minute. |
| Dacia/Renault M0 Platform | 1 Sandero R.S. | 38 minutes 44 seconds to build and verify the ZIP with an empty correction cache. The main texture pass alone took 25 minutes 32 seconds. |

The Dacia/Renault pack is a worst-case example. It combines several cars under one BeamNG vehicle entry and supplies high-poly meshes as cached DTS files, which BeamXP converts to DAE and reuses. The tested Sandero showed about 921,000 triangles in the preview. Even with just that trim selected, the build processed 826 texture groups in the main mesh file to preserve options such as paint skins. The pack contains 1,383 configurations. For scale, BeamNG.drive 0.40.6 ships 997 car and truck configurations combined.

## Plates and finishing touches

Design EU, US or Japanese plates with independent front and rear artwork, your own fonts and an optional BeamXP dealer wordmark. Set a default registration for the vehicle or give a trim its own number. BeamXP can bundle the design with the conversion or export a reusable plate pack. An optional BeamXP rear-window sticker credits the tool on the finished vehicle.

## Running on Linux

The Linux packages include Python and Tk. On Ubuntu 24.04 x86-64, open the `.deb` with your software installer, then choose **BeamXP** from the applications menu. To install the GitHub download from a terminal, run `sudo apt install ./beamxp_0.4.0.10_amd64.deb` from the download directory.

For a portable copy, extract `BeamXP-0.4.0.10-linux-x86_64.tar.gz` and run `./BeamXP/BeamXP`. Keep the adjacent `_internal` directory with the executable. On first launch, select the game’s `content/vehicles` and mods folders. **eXPort Vehicle** writes the converted mod to that folder. The in-game test launcher currently looks for the Windows BeamNG executable.

To build both packages from a source checkout, run `python3 packaging/build_linux.py 0.4.0.10` on x86-64 Linux or WSL2. The build needs Python 3.11 or newer with Tkinter, venv and pip, plus GNU tar, binutils and dpkg. The packages are written to `release/`.

## Running from source

If antivirus prevents you from starting the packaged executable, you can run the same app with Python. [Download the current source ZIP](https://github.com/Telestang/BeamXP/archive/refs/heads/texture-correction-performance.zip), extract it, and open the folder containing `requirements.txt`.

**Windows.** Install 64-bit Python 3.11 with Tcl/Tk and pip (a newer compatible Python also works). Double-click **Run Hand Drive Conversion Tool.bat**. On the first run, it creates a local `.venv` and installs the dependencies. Allow internet access for setup. Use the same launcher on subsequent runs. It rechecks the requirements when you update your checkout. If you run it from a terminal with a virtual environment already active, it uses that environment. [Python for Windows](https://www.python.org/downloads/windows/)

**Linux or WSL2.** Use Python 3.11 or newer with Tk and venv. On Ubuntu 24.04, install them with `sudo apt install python3 python3-tk python3-venv`. Run the following commands from the extracted source folder.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m beamxp.hand_drive_tool
```

Use the last command to open BeamXP again. The built-in preview and vehicle export work independently of Blender. For an external Blender preview, use Blender 4.2–4.5.

## Licence and credits

BeamXP’s code is MIT-licensed. BeamNG and third-party vehicle authors retain the rights to their assets. Players need the original vehicle, and distributing a conversion requires the appropriate asset permissions. [MIT licence](LICENSE)

Gareth Attrill’s **UK Number Plate** font is distributed by permission in Windows builds that include it. The public source uses a system fallback or a font you supply. Exported plates use bitmap lettering. [Third-party notices](THIRD_PARTY_NOTICES.txt)
