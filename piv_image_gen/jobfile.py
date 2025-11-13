import json, os

def create_template_jobfile(flow_type='vortex'):
    JOB = {}
    JOB['Options'] = {'NumberOfDigits': 4, 'SimulateNoise': True, 'SimulateBeam': True}
    JOB['ProjectRepository'] = './examples/output'
    JOB['CaseName'] = 'piv_benchmark'
    JOB['SetType'] = flow_type
    JOB['Sets'] = {'Start':1, 'End':1, 'ImagesPerSet':1}
    params = {}
    params['StartTime'] = 0
    params['EndTime'] = params['StartTime'] + JOB['Sets']['ImagesPerSet'] - 1
    params['Image'] = {'Extension': '.tif', 'Class': 'uint16', 'Height':400, 'Width':600,
                       'MeanNoise':0.01, 'StdNoise':0.05, 'BackgroundNoise':0.02}
    params['Particle'] = {'Concentration':0.02, 'sigmaPSF':0.8, 'sigmaPSFstd':0.0}
    params['laser'] = {'std':0.25}
    if flow_type.lower() == 'vortex':
        params['Flow'] = {'Type':'vortex','CoreRadius':None,'VortexRadius':None,'PeakVelocity':5,'PropagationVelocity':0,'Angle':0,'Position':{'X':0.5,'Y':0.5}}
    elif flow_type.lower() == 'shear':
        params['Flow'] = {'Type':'shear','VelocityTop':2,'VelocityBot':0}
    elif flow_type.lower() in ('potentialcylinder','cylinder'):
        params['Flow'] = {'Type':'potentialcylinder','CylinderRadius':80,'AsymptoticVelocity':4,'CirculationValue':0}
    else:
        raise ValueError('Unknown flow type')
    JOB['Parameters'] = params
    return JOB

def save_jobfile(job, path):
    d = os.path.dirname(path)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(job, f, indent=2)

def load_jobfile(path):
    with open(path, 'r') as f:
        return json.load(f)
