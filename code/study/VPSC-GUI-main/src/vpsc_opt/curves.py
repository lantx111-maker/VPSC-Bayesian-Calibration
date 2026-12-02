"""Local CSV/TXT curves with explicit units, plastic-strain windows and provenance."""
import csv
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import numpy as np


def _number(token):return float(token.strip().rstrip('%％').replace('D','E').replace('d','e'))


def inspect_curve_file(filename):
    path=Path(filename).expanduser().resolve();raw=path.read_bytes()
    for encoding in ('utf-8-sig','gb18030','latin1'):
        try:text=raw.decode(encoding);break
        except UnicodeDecodeError:pass
    lines=[s.strip() for s in text.splitlines() if s.strip()]
    if not lines:raise ValueError('Empty curve file')
    sample='\n'.join(lines[:50])
    delimiter=';' if ';' in sample else ('\t' if '\t' in sample else (',' if ',' in sample else None))
    def tokens(line):
        return [x.strip() for x in next(csv.reader([line],delimiter=delimiter))] if delimiter else re.split(r'\s+',line.strip())
    headers=[];rows=[];percent=[];comments=[];width=None
    for i,line in enumerate(lines):
        comment=line.startswith(('#','//'))
        if comment:line=line.lstrip('#/ ').strip();comments.append(line)
        if comment and rows:continue
        fields=tokens(line)
        values=[];numeric_count=0
        for token in fields:
            try:values.append(_number(token));numeric_count+=1
            except ValueError:values.append(float('nan'))
        data_like=numeric_count==len(fields) or (numeric_count>=2 and headers and len(headers[-1])==len(fields))
        if not data_like:
            if rows and not comment:raise ValueError(f'Non-numeric curve row after data at line {i+1}')
            headers.append(fields);continue
        if comment:continue
        if width is None:width=len(values)
        if len(values)!=width:raise ValueError('Inconsistent curve column count')
        rows.append(values);percent.append(['%' in s or '％' in s for s in fields])
    if not rows or width<2:raise ValueError('At least two numeric columns are required')
    data=np.array(rows)
    header=next((h for h in reversed(headers) if len(h)==width),[f'column_{j+1}' for j in range(width)])
    return {'file':str(path),'headers':header,'data':data,'percent_cells':np.any(percent,axis=0),
            'header_text':' '.join([' '.join(h) for h in headers]+comments),'encoding':encoding,
            'source_sha256':hashlib.sha256(raw).hexdigest(),'raw_bytes':raw}


def column_index(value,headers,default):
    if value is None:return default
    if isinstance(value,str) and value in headers:
        if headers.count(value)>1:raise ValueError(f'Duplicate column name {value!r}: select an explicit column index')
        return headers.index(value)
    j=int(value)
    if j<0 or j>=len(headers):raise ValueError('Selected column is outside the curve table')
    return j


def _strain_unit(values,hint,choice,cell_percent):
    if choice in ('fraction','percent'):return choice,'user'
    if choice!='auto':raise ValueError('strain_unit must be auto, fraction or percent')
    hint=hint.lower()
    if cell_percent or any(x in hint for x in ('%','％','percent','pct','百分')):return 'percent','header/cells'
    if any(x in hint for x in ('decimal','fraction','dimensionless','unitless','(-)','[1]','小数','无量纲')):return 'fraction','header'
    if 1<np.max(abs(values))<=100:return 'percent','range heuristic; inspect or override'
    raise ValueError('Ambiguous strain unit / 应变单位不明确：请选择 percent 或 fraction；0.2 不能仅凭数值判断')


def _response_unit(hint,choice,force):
    if choice!='auto':return choice,'user'
    hint=hint.lower()
    candidates=[('kn','kN'),('newton','N'),('(n)','N'),('_n','N')] if force else [('gpa','GPa'),('mpa','MPa'),('kpa','kPa'),('pa','Pa')]
    for key,unit in candidates:
        if key in hint:return unit,'header'
    return ('N' if force else 'MPa'),'default assumption; inspect or override'


@dataclass
class Curve:
    strain:np.ndarray
    values:np.ndarray
    metadata:dict
    raw_bytes:bytes
    area_strain:np.ndarray


def load_curve(spec):
    table=inspect_curve_file(spec['file']);headers=table['headers']
    ix=column_index(spec.get('x_column'),headers,0);iy=column_index(spec.get('y_column'),headers,1)
    if ix==iy:raise ValueError('Select different strain and response columns')
    x=table['data'][:,ix].copy();y=table['data'][:,iy].copy()
    if not np.all(np.isfinite([x,y])):raise ValueError('Selected curve columns contain nonnumeric, NaN or infinite values')
    hint=headers[ix] if not headers[ix].startswith('column_') else table['header_text']
    unit,unit_reason=_strain_unit(x,hint,spec.get('strain_unit','auto'),table['percent_cells'][ix])
    if unit=='percent':x/=100.
    kind=spec.get('response_type','equivalent');force=kind=='axial_force'
    if kind not in ('equivalent','axial_stress','axial_force'):raise ValueError('Unsupported curve response type')
    yhint=headers[iy] if not headers[iy].startswith('column_') else table['header_text']
    if not force and any(word in yhint.lower() for word in ('force','load','轴力','力(')):
        raise ValueError('Force column detected: choose axial_force and supply the cross-section area')
    response_unit,response_reason=_response_unit(yhint,spec.get('response_unit','auto'),force)
    stress_factors={'Pa':1e-6,'kPa':1e-3,'MPa':1.,'GPa':1e3};force_factors={'N':1.,'kN':1000.}
    if force:
        area=float(spec.get('area_mm2',0))
        if not np.isfinite(area) or area<=0:raise ValueError('Positive initial cross-section area_mm2 / 截面积 is required for axial force')
        if response_unit not in force_factors:raise ValueError('Axial force unit must be N or kN')
        y=y*force_factors[response_unit]/area;stress_measure='nominal'
    else:
        if response_unit not in stress_factors:raise ValueError('Stress unit must be Pa, kPa, MPa or GPa')
        y*=stress_factors[response_unit];stress_measure=spec.get('stress_measure','cauchy')
    path=spec.get('path','tension_x');sign=-1. if path.startswith('compression') else 1.
    if kind!='equivalent' and path not in ('tension_x','tension_y','tension_z','compression_x','compression_y','compression_z'):
        raise ValueError('Axial curves require a uniaxial loading path and direction')
    if stress_measure not in ('cauchy','nominal') or (kind=='equivalent' and stress_measure=='nominal'):
        raise ValueError('Choose a consistent Cauchy or nominal axial stress convention')
    if kind!='equivalent':x=sign*abs(x);y=sign*abs(y)
    measure=spec.get('strain_measure','true')
    if measure=='engineering':
        if kind=='equivalent':raise ValueError('Equivalent plastic strain is not engineering axial strain; choose an axial response')
        if np.any(x<=-1):raise ValueError('Engineering strain must exceed -1')
        x=np.log1p(x)
    elif measure!='true':raise ValueError('strain_measure must be true or engineering')
    total=x.copy();elastic='none; supplied plastic strain'
    if spec.get('strain_input','plastic')=='total_axial':
        E=float(spec.get('young_modulus_MPa',0))
        if kind=='equivalent' or E<=0 or not np.isfinite(E):raise ValueError('Total axial strain requires an axial response and positive young_modulus_MPa')
        true_stress=y*np.exp(total) if stress_measure=='nominal' else y
        x-=true_stress/E;elastic='axial sigma_true / E'
    elif spec.get('strain_input','plastic')!='plastic':raise ValueError('Unknown strain_input')
    x=abs(x) if kind!='equivalent' else x
    start=float(spec.get('start',np.min(x)));end=float(spec.get('end',np.max(x)))
    if not np.min(x)-1e-12<=start<end<=np.max(x)+1e-12:raise ValueError(f'Calibration range / 区间 must be within [{np.min(x):.8g}, {np.max(x):.8g}]')
    selected=set(np.flatnonzero((x>=start)&(x<=end)).tolist())
    below=np.flatnonzero(x<start);above=np.flatnonzero(x>end)
    if len(below):selected.add(int(below[np.argmax(x[below])]))
    if len(above):selected.add(int(above[np.argmin(x[above])]))
    indices=np.array(sorted(selected),int);excluded=len(x)-len(indices)
    x=x[indices];y=y[indices];total=total[indices]
    if kind=='equivalent' and np.any(y<0):raise ValueError('Equivalent stress cannot be negative in the selected fit window')
    if np.any(np.diff(x)<-1e-10):raise ValueError('Curve is not a monotonic loading branch; select one branch before calibration')
    unique,inverse=np.unique(x,return_inverse=True);counts=np.bincount(inverse)
    values=np.bincount(inverse,weights=y)/counts;total=np.bincount(inverse,weights=total)/counts;x=unique;y=values
    if len(x)<2:raise ValueError('At least two distinct strain samples are required')
    number=int(spec.get('sample_count',31))
    if number!=spec.get('sample_count',31):raise ValueError('sample_count must be an integer')
    if number==0:
        grid=np.unique(np.r_[start,x[(x>=start)&(x<=end)],end])
        if len(grid)>501:raise ValueError('Choose sample_count <=501 for this dense curve')
    elif 2<=number<=501:grid=np.linspace(start,end,number)
    else:raise ValueError('sample_count must be 0 (retain points) or 2--501')
    response=np.interp(grid,x,y);area_strain=np.interp(grid,x,total)
    metadata={k:table[k] for k in ('file','headers','encoding','source_sha256')}
    metadata.update(x_column=ix,y_column=iy,strain_unit_detected=unit,strain_unit_detection=unit_reason,
        response_unit_detected=response_unit,response_unit_detection=response_reason,response_type=kind,
        strain_measure=measure,strain_input=spec.get('strain_input','plastic'),stress_measure=stress_measure,
        area_mm2=spec.get('area_mm2'),elastic_correction=elastic,strain_origin_shifted=False,
        raw_points=len(table['data']),excluded_rows=excluded,duplicate_strains_averaged=int(np.sum(counts-1)),fit_points=len(grid),
        calibration_start=start,calibration_end=end,path=path,nominal_area_strain=area_strain.tolist())
    return Curve(grid,response,metadata,table['raw_bytes'],area_strain)
