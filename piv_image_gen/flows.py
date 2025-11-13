import numpy as np

class FlowValidationError(Exception):
    pass

class BaseFlow:
    @classmethod
    def default_params(cls):
        return {}
    @classmethod
    def validate_and_fill(cls, params):
        defaults = cls.default_params()
        validated = {}
        for k, v in defaults.items():
            validated[k] = params.get(k, v)
        for k in params.keys():
            if k not in defaults:
                raise FlowValidationError(f"Flow parameter '{k}' is not valid for type '{cls.__name__}'. Valid keys are: {list(defaults.keys())}")
        return validated

class VortexFlow(BaseFlow):
    @classmethod
    def default_params(cls):
        return {
            'CoreRadius': None,
            'VortexRadius': None,
            'PeakVelocity': 5.0,
            'PropagationVelocity': 0.0,
            'Angle': 0.0,
            'Position': {'X': 0.5, 'Y': 0.5}
        }

class PotentialCylinderFlow(BaseFlow):
    @classmethod
    def default_params(cls):
        return {
            'CylinderRadius': 40.0,
            'AsymptoticVelocity': 1.0,
            'CirculationValue': 0.0
        }

class ShearFlowParams(BaseFlow):
    @classmethod
    def default_params(cls):
        return {
            'VelocityTop': 2.0,
            'VelocityBot': 0.0
        }

def flow_factory_validate(flow_dict, image_params=None):
    if not isinstance(flow_dict, dict):
        raise FlowValidationError('Flow must be a dict with a "Type" field.')
    ftype = flow_dict.get('Type')
    if ftype is None:
        raise FlowValidationError('Flow.Type is required.')
    params = {k:v for k,v in flow_dict.items() if k != 'Type'}
    if ftype.lower() == 'vortex':
        validated = VortexFlow.validate_and_fill(params)
        if image_params is not None:
            h = image_params.get('Height'); w = image_params.get('Width')
            min_dim = min(h, w)
            if validated['CoreRadius'] is None:
                validated['CoreRadius'] = min_dim / 5.0
            if validated['VortexRadius'] is None:
                validated['VortexRadius'] = h / 5.0
        return 'vortex', validated
    elif ftype.lower() in ('potentialcylinder','cylinder','potential_cylinder'):
        validated = PotentialCylinderFlow.validate_and_fill(params)
        return 'potentialcylinder', validated
    elif ftype.lower() in ('shear',):
        validated = ShearFlowParams.validate_and_fill(params)
        return 'shear', validated
    else:
        raise FlowValidationError(f'Unknown Flow.Type: {ftype}')

def lamb_oseen_vortex_ring_velocity_function(T, X, VORTEXPARAMETERS=None):
    X = np.asarray(X)
    if X.ndim == 1:
        X = X.reshape(2, -1)
    nPoints = X.shape[1]
    x = X[0, :].astype(float); y = X[1, :].astype(float)
    x_min, x_max = x.min(), x.max(); y_min, y_max = y.min(), y.max()
    domain_height = y_max + (y_min < 0) * y_min; domain_width = x_max + (x_min < 0) * x_min
    if VORTEXPARAMETERS is None:
        min_dim = min(domain_height, domain_width)
        coreRadius = min_dim / 5.0; vortexRadius = domain_height / 5.0
        vortexAngle = 0.0; maxTangentialVelocity = 5.0; propagationVelocity = 0.0
        XC = domain_width / 2.0; YC = domain_height / 2.0
    else:
        vortexRadius = VORTEXPARAMETERS.get('VortexRadius'); coreRadius = VORTEXPARAMETERS.get('CoreRadius')
        pos = VORTEXPARAMETERS.get('Position', {})
        XC = pos.get('X', 0.5) * domain_width; YC = pos.get('Y', 0.5) * domain_height
        vortexAngle = VORTEXPARAMETERS.get('Angle', 0.0)
        propagationVelocity = VORTEXPARAMETERS.get('PropagationVelocity', 0.0)
        maxTangentialVelocity = VORTEXPARAMETERS.get('PeakVelocity', 5.0)
    ang_rad = np.deg2rad(vortexAngle)
    xc = XC + propagationVelocity * T * np.cos(ang_rad); yc = YC + propagationVelocity * T * np.sin(ang_rad)
    xc1 = xc - vortexRadius * np.sin(ang_rad); yc1 = yc + vortexRadius * np.cos(ang_rad)
    xc2 = xc + vortexRadius * np.sin(ang_rad); yc2 = yc - vortexRadius * np.cos(ang_rad)
    th1 = np.arctan2(y - yc1 + 1, x - xc1 + 1); r1 = np.hypot(x - xc1 + 1, y - yc1 + 1)
    th2 = np.arctan2(y - yc2 + 1, x - xc2 + 1); r2 = np.hypot(x - xc2 + 1, y - yc2 + 1)
    alpha = 1.25643; eps = np.finfo(float).eps
    r1_safe = np.where(r1 == 0, eps, r1); r2_safe = np.where(r2 == 0, eps, r2)
    uTheta1 =  maxTangentialVelocity * (1.0 + 0.5 / alpha) * (coreRadius / r1_safe) * (1.0 - np.exp(-alpha * r1**2 / coreRadius**2))
    uTheta2 = -maxTangentialVelocity * (1.0 + 0.5 / alpha) * (coreRadius / r2_safe) * (1.0 - np.exp(-alpha * r2**2 / coreRadius**2))
    uTheta1 = np.nan_to_num(uTheta1); uTheta2 = np.nan_to_num(uTheta2)
    vort1 =  maxTangentialVelocity * coreRadius * (1.0 + 0.5 / alpha) * (2.0 * alpha / coreRadius**2) * np.exp(-alpha * r1**2 / coreRadius**2)
    vort2 = -maxTangentialVelocity * coreRadius * (1.0 + 0.5 / alpha) * (2.0 * alpha / coreRadius**2) * np.exp(-alpha * r2**2 / coreRadius**2)
    VORTICITY = vort1 + vort2
    u1 = -uTheta1 * np.sin(th1); v1 =  uTheta1 * np.cos(th1)
    u2 = -uTheta2 * np.sin(th2); v2 =  uTheta2 * np.cos(th2)
    u = u1 + u2; v = v1 + v2
    U = np.concatenate([u, v])
    return U, VORTICITY

def integrate_vortex_particles(X0, Y0, times, vortex_params):
    # Simple explicit time-stepping integration (one frame per step).
    X0 = np.asarray(X0).ravel()
    Y0 = np.asarray(Y0).ravel()
    n = len(X0)
    nt = len(times)
    X = np.zeros((nt, n)); Y = np.zeros((nt, n))
    X[0, :] = X0; Y[0, :] = Y0
    for t_idx in range(1, nt):
        t = times[t_idx-1]
        # compute velocity field at positions at previous step
        pos = np.vstack([X[t_idx-1, :], Y[t_idx-1, :]])
        U_flat, _ = lamb_oseen_vortex_ring_velocity_function(t, pos, vortex_params)
        u = U_flat[:n]; v = U_flat[n:]
        X[t_idx, :] = X[t_idx-1, :] + u
        Y[t_idx, :] = Y[t_idx-1, :] + v
    return X, Y, times

def shear_flow(X0, Y0, times, flow_params, im_height):
    nt = len(times); n = len(X0)
    X = np.zeros((nt, n)); Y = np.zeros((nt, n))
    X[0, :] = X0; Y[0, :] = Y0
    top = flow_params.get('VelocityTop', 2.0); bot = flow_params.get('VelocityBot', 0.0)
    for t in range(1, nt):
        X[t, :] = X[t-1, :] + Y[t-1, :] * (top - bot) / im_height + bot
        Y[t, :] = Y[t-1, :]
    return X, Y, times

def potential_flow_around_cylinder(X0, Y0, times, flow_params):
    n = len(X0)
    CylinderRadius = flow_params.get('CylinderRadius', 40)
    AsymptoticVelocity = flow_params.get('AsymptoticVelocity', 1.0)
    CirculationValue = flow_params.get('CirculationValue', 0.0)
    x_min = X0.min(); x_max = X0.max(); y_min = Y0.min(); y_max = Y0.max()
    domain_height = y_max - y_min; domain_width = x_max - x_min
    x = X0 - domain_width/2 - x_min; y = Y0 - domain_height/2 - y_min
    nt = len(times); xnew = np.zeros((nt, n)); ynew = np.zeros((nt, n)); NEGATIVE = np.zeros((nt, n), dtype=bool)
    rho = np.hypot(x, y); mask = rho < CylinderRadius
    x[mask] = 0; y[mask] = 0; xnew[0, :] = x; ynew[0, :] = y; NEGATIVE[0, mask] = True
    for t in range(1, nt):
        x = xnew[t-1, :].copy(); y = ynew[t-1, :].copy()
        rho = np.hypot(x, y); theta = np.arctan2(y, x)
        ur = AsymptoticVelocity * np.cos(theta) * (1 - CylinderRadius**2 / (rho**2))
        ut = -AsymptoticVelocity * np.sin(theta) * (1 + CylinderRadius**2 / (rho**2)) + CirculationValue / (2 * np.pi * rho)
        u = ur * np.cos(theta) - ut * np.sin(theta); v = ur * np.sin(theta) + ut * np.cos(theta)
        u[rho < CylinderRadius] = 0; v[rho < CylinderRadius] = 0
        xnew[t, :] = xnew[t-1, :] + u; ynew[t, :] = ynew[t-1, :] + v
        xnew[t, rho < CylinderRadius] = 0; ynew[t, rho < CylinderRadius] = 0; NEGATIVE[t, rho < CylinderRadius] = True
    xnew += domain_width/2 + x_min; ynew += domain_height/2 + y_min
    return xnew, ynew, NEGATIVE, times
