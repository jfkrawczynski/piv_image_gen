import numpy as np
from scipy.ndimage import gaussian_filter

def generate_particle_image(particles_x, particles_y, image_shape, sigma_psf,
                            intensities=None, negative=None):
    height, width = image_shape
    particles_x = np.asarray(particles_x).ravel()
    particles_y = np.asarray(particles_y).ravel()
    n = particles_x.size
    if intensities is None:
        intensities = np.ones(n, dtype=float)
    else:
        intensities = np.asarray(intensities).ravel()
        if intensities.size == 1:
            intensities = np.full(n, float(intensities), dtype=float)
    if negative is None:
        negative = np.zeros(n, dtype=bool)
    else:
        negative = np.asarray(negative).ravel().astype(bool)
    ix = np.rint(particles_x).astype(int)
    iy = np.rint(particles_y).astype(int)
    ok = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height) & (~negative)
    img = np.zeros((height, width), dtype=np.float32)
    if not ok.any():
        return img, ok
    ix_ok = ix[ok]; iy_ok = iy[ok]; intens_ok = intensities[ok].astype(float)
    np.add.at(img, (iy_ok, ix_ok), intens_ok)
    if sigma_psf > 0:
        img = gaussian_filter(img, sigma=sigma_psf, mode='constant')
    mx = img.max()
    if mx > 0:
        img = img / mx
    return img.astype(np.float32), ok
