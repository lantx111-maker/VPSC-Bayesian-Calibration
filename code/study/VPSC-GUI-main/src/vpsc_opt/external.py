"""Assemble fixed experimental observations and task-level native observation maps."""
import copy
import numpy as np
from .curves import load_curve


def prepare_curve_inputs(config):
    config=copy.deepcopy(config);case=config['case'];specs=config.get('curves',[])
    if not specs:raise ValueError('Select at least one CSV/TXT calibration curve')
    curves={};roles={}
    for spec in specs:
        path=spec.get('path','tension_x')
        if path in curves:raise ValueError(f'Use one selected curve per loading path: {path}')
        curves[path]=load_curve(spec);roles[path]=spec.get('role','calibration')
        if roles[path] not in ('calibration','prediction'):raise ValueError('Curve role must be calibration or prediction')
    if 'calibration' not in roles.values():raise ValueError('At least one curve must be assigned to calibration')
    existing=case['tasks'];tasks=[]
    # Imported curves determine the calibration set. Explicit original holdouts can remain prediction-only.
    paths=list(curves)
    paths.extend(t['path'] for t in existing if t['role']=='prediction' and t['path'] not in paths)
    for path in dict.fromkeys(paths):
        for k in range(len(case['texture_weights'])):
            template=next((t for t in existing if t['path']==path and t['texture_id']==k),
                          next(t for t in existing if t['texture_id']==k))
            task=copy.deepcopy(template);task.update(path=path,name=path if len(case['texture_weights'])==1 else f'{path}_xi{k}',
                                                     role=roles.get(path,'prediction'))
            if path in curves:
                curve=curves[path];meta=curve.metadata;spec=next(s for s in specs if s.get('path','tension_x')==path)
                task.update(observation_strain=curve.strain.tolist(),strain_min=float(curve.strain[0]),strain_end=float(curve.strain[-1]),
                            response_type=meta['response_type'],stress_measure=meta['stress_measure'],
                            nominal_area_strain=curve.area_strain.tolist(),curve_source_sha256=meta['source_sha256'])
                if meta.get('area_mm2'):task['area_mm2']=meta['area_mm2']
                if 'noise_MPa' in spec:
                    if not np.isfinite(spec['noise_MPa']) or spec['noise_MPa']<=0:raise ValueError('Curve noise_MPa must be finite and positive')
                    task['noise_MPa']=float(spec['noise_MPa'])
                if 'rate_per_s' in spec:
                    if not np.isfinite(spec['rate_per_s']) or spec['rate_per_s']<=0:raise ValueError('Imposed rate_per_s must be finite and positive')
                    task['rate_per_s']=float(spec['rate_per_s'])
            tasks.append(task)
    case.update(tasks=tasks,observation_set='stress',texture_strains=[],
                strain_min=min(float(c.strain[0]) for c in curves.values()),strain_end=max(float(c.strain[-1]) for c in curves.values()))
    return config,curves
