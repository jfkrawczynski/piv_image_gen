# PIV Image Generator (piv_image_gen)

A lightweight and flexible **synthetic particle image generation** tool for **Particle Image Velocimetry (PIV)** research and benchmarking.  
This package allows users to generate realistic synthetic particle images based on analytical flow fields such as vortex, shear, and potential cylinder flows.

---

## Package Overview

```
piv_image_gen/
├── __init__.py
├── generate_images.py      # Main
├── image_gen/              # Core generator code
│   ├── jobfile.py          # Jobfile parsing utilities
│   ├── image_gen.py        # Image synthesis engine
│   └── flows.py            # Flow models (vortex, shear, cylinder)
examples/
├── demo_vortex_job.json
├── demo_shear_job.json
├── demo_cylinder_job.json
└── vortex_example.tiff
README.md
```

| **Main features:**
|   - Synthetic particle image generation for flow benchmarking.
|   - Three analytical flow types:
|       - **Vortex flow (Lamb-Oseen)**: rotating vortex pair.
|       - **Shear flow**: linear velocity gradient.
|       - **Potential cylinder flow**: inviscid flow around a circular cylinder.
|   - Configurable particle concentration (PPP), image size, noise level, and illumination profile.
|   - Output as `.tif` or `.png` images.
|   - Supports reproducible configuration via `.json` jobfiles.

---

## Installation

From the root directory:
```bash
pip install .
```

or simply use it directly in place without installation.

---

## Usage

Generate images using a pre-defined job file:

```bash
python generate_images.py --jobfile examples/demo_vortex_job.json --verbose
```

Output images are saved in the directory specified inside the jobfile.

---

## Example Job Files

Three demonstration jobfiles are included in `examples/`:

- `demo_vortex_job.json`  
- `demo_shear_job.json`  
- `demo_cylinder_job.json`

Each file defines a different flow configuration. Modify parameters inside these files to create your own synthetic image datasets.

---


## Flow Models

| Flow Type | Description | Key Parameters |
|------------|--------------|----------------|
| **vortex** | Lamb–Oseen vortex pair | `CoreRadius`, `VortexRadius`, `PeakVelocity`, `PropagationVelocity` |
| **shear** | Linear velocity gradient between top and bottom of the domain | `VelocityTop`, `VelocityBot` |
| **potentialcylinder** | Inviscid potential flow around a cylinder | `CylinderRadius`, `AsymptoticVelocity`, `CirculationValue` |

---

## Adjustable Parameters

All configurable parameters are set in the JSON job file.

| Category | Example Parameters | Description |
|-----------|--------------------|--------------|
| **Image** | `Height`, `Width`, `Extension`, `Class` | Output resolution, image format, and type |
| **Particles** | `Concentration`, `sigmaPSF`, `sigmaPSFstd` | Controls particle density and size distribution |
| **Noise** | `MeanNoise`, `StdNoise`, `BackgroundNoise` | Simulates Gaussian noise and illumination inhomogeneity |
| **Laser Beam** | `SimulateBeam`, `laser.std` | Adds Gaussian intensity profile to simulate illumination beam |
| **Flow** | `FlowType` | Specifies the flow type: `"vortex"`, `"shear"`, or `"potentialcylinder"` |

---

## Example Output  

![Example of a synthetic vortex particle image](examples/vortex_example.png)

## Reading HDF5 outputs

Each generated dataset includes an additional compressed file:
```
<image_prefix>_parameters.h5
```
This file stores both the particle data and the velocity field grids.

**Structure:**
```
particles/
    x (nt, n_particles)
    y (nt, n_particles)
    ok (nt, n_particles)
    intensities (nt, n_particles)
    sigmas (nt, n_particles)
velocity/
    u (nt, height, width)
    v (nt, height, width)
```

**Python example:**
```python
import h5py

with h5py.File("examples/raw/demo_vortex_parameters.h5", "r") as f:
    x = f["particles/x"][:]
    y = f["particles/y"][:]
    mask = f["particles/ok"][:]
    intensities = f["particles/intensities"][:]
    sigmas = f["particles/sigmas"][:]
    U = f["velocity/u"][:]
    V = f["velocity/v"][:]
```

## License

This package is provided for academic and research use.  
