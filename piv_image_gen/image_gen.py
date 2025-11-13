from pathlib import Path
import os, json, numpy as np, imageio, h5py
from .utils import generate_particle_image
from .flows import integrate_vortex_particles, shear_flow, potential_flow_around_cylinder, flow_factory_validate, FlowValidationError, lamb_oseen_vortex_ring_velocity_function

def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)

def _save_h5_parameters(save_dir, prefix, X, Y, OK, particle_intensities, particle_sigmas, U_fields, V_fields):
    """Save particle positions and velocity fields to an HDF5 file."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"{prefix}_parameters.h5"
    with h5py.File(save_path, "w") as f:
        grp = f.create_group("particles")
        grp.create_dataset("x", data=X, compression="gzip", compression_opts=4)
        grp.create_dataset("y", data=Y, compression="gzip", compression_opts=4)
        grp.create_dataset("ok", data=OK.astype("uint8"), compression="gzip", compression_opts=4)
        grp.create_dataset("intensities", data=particle_intensities, compression="gzip", compression_opts=4)
        grp.create_dataset("sigmas", data=particle_sigmas, compression="gzip", compression_opts=4)
        grp2 = f.create_group("velocity")
        grp2.create_dataset("u", data=U_fields.astype("float32"), compression="gzip", compression_opts=4)
        grp2.create_dataset("v", data=V_fields.astype("float32"), compression="gzip", compression_opts=4)
    return str(save_path)

def ImageGen(JOB, verbose=False):
    caseName = JOB.get('CaseName','piv_benchmark'); 
    setType = JOB.get('SetType','vortex')
    ParentDir = os.path.join(JOB.get('ProjectRepository','.'), caseName, setType)
    ensure_dir(ParentDir)
    imClass = JOB['Parameters']['Image']['Class']
    NbOfDigits = JOB['Options']['NumberOfDigits']
    imPerSet = JOB['Sets']['ImagesPerSet']
    extension = JOB['Parameters']['Image'].get('Extension', '.tiff')
    imHeight = JOB['Parameters']['Image']['Height']; imWidth = JOB['Parameters']['Image']['Width']
    imBaseName = JOB['Parameters']['Flow'].get('ImageBaseName', JOB['Parameters']['Flow'].get('Type','image'))
    maxVal = float(np.iinfo(np.dtype(imClass)).max)
    PPP = JOB['Parameters']['Particle']['Concentration']
    sigmaPSF = JOB['Parameters']['Particle']['sigmaPSF']
    sigmaPSFstd = JOB['Parameters']['Particle']['sigmaPSFstd']

    simNoise = JOB['Options'].get('SimulateNoise', True)
    simBeam = JOB['Options'].get('SimulateBeam', True)
    if simNoise:
        noiseMean = JOB['Parameters']['Image']['MeanNoise']; noiseStd = JOB['Parameters']['Image']['StdNoise']
    noiseBackground = JOB['Parameters']['Image']['BackgroundNoise']
    gaussian_light_sheet_std = JOB['Parameters']['laser']['std']

    StartTime = JOB['Parameters']['StartTime']; EndTime = JOB['Parameters']['EndTime']
    TimeVector = np.linspace(StartTime, EndTime, imPerSet)

    FlowSection = JOB['Parameters'].get('Flow', {})
    try:
        flow_type, flow_params = flow_factory_validate(FlowSection, image_params=JOB['Parameters']['Image'])
    except FlowValidationError as e:
        raise ValueError(f'Invalid Flow specification: {e}')

    caseDirectory = os.path.join(ParentDir, f'h{imHeight}w{imWidth}', f'ppp{PPP:0.2f}', f'Noise{int(simNoise)}')
    parametersDir = os.path.join(caseDirectory, 'parameters'); ensure_dir(parametersDir)
    imSaveDir = os.path.join(caseDirectory, 'raw'); ensure_dir(imSaveDir)

    leftLim = -0.5 * imWidth; rightLim = 1.5 * imWidth; topLim = -0.5 * imHeight; bottomLim = 1.5 * imHeight
    nbparticles = int(round(PPP * (bottomLim - topLim) * (rightLim - leftLim)))
    X0 = leftLim + (rightLim - leftLim) * np.random.rand(nbparticles)
    Y0 = topLim + (bottomLim - topLim) * np.random.rand(nbparticles)

    if verbose: print('Integrating particle positions...')
    if flow_type == 'shear':
        X, Y, T = shear_flow(X0, Y0, TimeVector, flow_params, imHeight)
        NEGATIVE = np.zeros_like(X, dtype=bool)
    elif flow_type == 'vortex':
        X, Y, T = integrate_vortex_particles(X0, Y0, TimeVector, flow_params)
        NEGATIVE = np.zeros_like(X, dtype=bool)
    elif flow_type == 'potentialcylinder':
        X, Y, NEGATIVE, T = potential_flow_around_cylinder(X0, Y0, TimeVector, flow_params)
    else:
        raise ValueError('Unknown flow_type after validation')

    particleCenters = np.random.rand(nbparticles) / 5.0 - 0.1
    particleMaxIntensities = maxVal * np.exp(-particleCenters**2 / (2 * gaussian_light_sheet_std**2))

    if simBeam:
        beamStd = imWidth / (2 * np.sqrt(2 * np.log(2)))
        imageGridX = np.arange(1, imWidth + 1)
        beamCenter = imWidth / 2.0
        beamProfile = np.exp(-(imageGridX - beamCenter)**2 / (2 * beamStd**2))
        beamImage = np.tile(beamProfile, (imHeight, 1))
    else:
        beamImage = np.ones((imHeight, imWidth))

    noiseBackgroundImage = noiseBackground * maxVal * np.ones((imHeight, imWidth)) * beamImage
    SIGMA = np.abs(sigmaPSFstd * np.random.randn(nbparticles) + sigmaPSF)
    OK = np.zeros_like(X, dtype=bool)

    # --- Precompute velocity fields on the pixel grid for all frames ---
    grid_x = np.arange(1, imWidth + 1)
    grid_y = np.arange(1, imHeight + 1)
    gx, gy = np.meshgrid(grid_x, grid_y)  # shape (H, W)
    nGrid = imHeight * imWidth
    U_fields = np.zeros((imPerSet, imHeight, imWidth), dtype=np.float32)
    V_fields = np.zeros((imPerSet, imHeight, imWidth), dtype=np.float32)
    for ti_idx, tval in enumerate(TimeVector):
        Xgrid = np.concatenate([gx.ravel(), gy.ravel()])
        Uflat = None
        # Try vortex velocity (we already have lamb_oseen function in flows)
        try:
            if flow_type == 'vortex':
                Uflat, _ = lamb_oseen_vortex_ring_velocity_function(tval, Xgrid, flow_params)
        except Exception:
            Uflat = None
        if Uflat is not None:
            npoints = nGrid
            ugrid = Uflat[:npoints].reshape(imHeight, imWidth)
            vgrid = Uflat[npoints:].reshape(imHeight, imWidth)
            U_fields[ti_idx] = ugrid.astype(np.float32)
            V_fields[ti_idx] = vgrid.astype(np.float32)
        else:
            # fallback: analytical shear or potential cylinder (vectorized)
            if flow_type == 'shear':
                top = flow_params.get('VelocityTop', 2.0)
                bot = flow_params.get('VelocityBot', 0.0)
                ugrid = (gy * (top - bot) / imHeight) + bot
                vgrid = np.zeros_like(ugrid)
                U_fields[ti_idx] = ugrid.astype(np.float32)
                V_fields[ti_idx] = vgrid.astype(np.float32)
            elif flow_type == 'potentialcylinder':
                x = gx - imWidth/2.0
                y = gy - imHeight/2.0
                rho = np.hypot(x, y)
                theta = np.arctan2(y, x)
                R = flow_params.get('CylinderRadius', 40.0)
                Uinf = flow_params.get('AsymptoticVelocity', 1.0)
                # avoid division by zero for points where rho == 0 by using a safe denominator
                rho2 = rho**2
                rho2_safe = np.where(rho2 == 0, np.inf, rho2)
                ur = Uinf * np.cos(theta) * (1 - (R**2) / rho2_safe)
                ut = -Uinf * np.sin(theta) * (1 + (R**2) / rho2_safe)
                ur = np.nan_to_num(ur); ut = np.nan_to_num(ut)
                ugrid = ur * np.cos(theta) - ut * np.sin(theta)
                vgrid = ur * np.sin(theta) + ut * np.cos(theta)
                ugrid[rho < R] = 0; vgrid[rho < R] = 0
                U_fields[ti_idx] = ugrid.astype(np.float32)
                V_fields[ti_idx] = vgrid.astype(np.float32)
            else:
                U_fields[ti_idx] = 0.0
                V_fields[ti_idx] = 0.0
    for k in range(imPerSet):
        if verbose: print(f'Generating particle image {k+1} of {imPerSet}')
        ImageOut, ok = generate_particle_image(X[k, :], Y[k, :], (imHeight, imWidth), sigmaPSF,
                                               intensities=particleMaxIntensities, negative=NEGATIVE[k, :])
        OK[k, :] = ok
        ImageNorm = ImageOut / ImageOut.max() if ImageOut.max() > 0 else ImageOut
        if simNoise:
            noisy = (ImageNorm * maxVal * beamImage) + (noiseMean * maxVal + noiseStd / 2.8 * maxVal * np.random.randn(imHeight, imWidth)) + noiseBackgroundImage
            out_img = noisy.clip(0, maxVal).astype(np.dtype(imClass))
        else:
            out_img = (ImageNorm * maxVal).clip(0, maxVal).astype(np.dtype(imClass))
        fname = os.path.join(imSaveDir, f"{imBaseName}{k+1:0{NbOfDigits}d}.extension".replace('extension', extension.lstrip('.')))
        imageio.imwrite(fname, out_img)
    Xsave = X * OK; Ysave = Y * OK
    # Prepare arrays as (nt, n_particles) — here X, Y, OK already have these shapes in the implementation we used
    particle_intensities_per_frame = np.tile(particleMaxIntensities[np.newaxis, :], (imPerSet, 1))
    particle_sigmas_per_frame = np.tile(SIGMA[np.newaxis, :], (imPerSet, 1))

    h5path = _save_h5_parameters(parametersDir, imBaseName, Xsave, Ysave, OK, particle_intensities_per_frame, particle_sigmas_per_frame, U_fields, V_fields)
    if verbose:
        print("Saved HDF5 parameters to", h5path)


def run_from_jobfile(path, verbose=False):
    with open(path, 'r') as f:
        job = json.load(f)
    ImageGen(job, verbose=verbose)
