#!/usr/bin/env python3
"""Check Gaussian conditioning, a two-mode posterior, centred risk and detailed balance."""
import argparse
from pathlib import Path
import csv
import json
import numpy as np

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "latex"

def gaussian_update(H, y, R, prior_mean, prior_cov):
    precision = np.linalg.inv(prior_cov) + H.T @ np.linalg.solve(R, H)
    cov = np.linalg.inv(precision)
    mean = cov @ (np.linalg.solve(prior_cov, prior_mean) + H.T @ np.linalg.solve(R, y))
    return mean, cov

def group_information(H, R, group=0):
    S = np.linalg.solve(np.linalg.cholesky(R), H)
    other = S[:, [j for j in range(S.shape[1]) if j != group]]
    Q = np.eye(S.shape[0]) - other @ np.linalg.pinv(other)
    value = float(S[:, group].T @ Q @ S[:, group])
    return max(0.0, value)

def discrete_risk(pi, K):
    return 0.5 * (np.dot(pi, np.diag(K)) - pi @ K @ pi)

def main(output):
    output.mkdir(parents=True, exist_ok=True)
    m0 = np.ones(2)
    C0 = 0.25*np.eye(2)
    rows=[]
    cases=[('Sum only',np.array([[1.,1.]]),np.array([2.]),np.diag([0.05**2])),
           ('Sum and contrast',np.array([[1.,1.],[1.,-1.]]),np.array([2.,-.4]),np.diag([0.05**2,0.1**2]))]
    for name,H,y,R in cases:
        m,C=gaussian_update(H,y,R,m0,C0)
        sd=np.sqrt(np.diag(C))
        rows.append({'case':name,'mean_u':m[0],'mean_v':m[1], 'sd_u':sd[0],
                     'sd_v':sd[1],'correlation':C[0,1]/(sd[0]*sd[1]),
                     'conditional_information_u':group_information(H,R),
                     'predictive_contrast_sd':np.sqrt(np.array([1.,-1.])@C@np.array([1.,-1.]))})
    assert np.isclose(rows[0]['conditional_information_u'],0.,atol=1e-9)
    assert np.isclose(rows[1]['conditional_information_u'],320.,rtol=1e-10)
    assert rows[1]['sd_u'] < rows[0]['sd_u']
    # Symmetric nonlinear two-mode example: quadrature, not Monte Carlo.
    n=701
    grid=np.linspace(0.,2.,n)
    u,v=np.meshgrid(grid,grid,indexing='ij')
    log_prior=-0.5*((u-1.)**2+(v-1.)**2)/.25
    log_lik=-.5*((u+v-2.)/.05)**2-.5*(((u-v)**2-.16)/.02)**2
    p=np.exp(log_prior+log_lik-np.max(log_prior+log_lik)); p/=p.sum()
    contrast=-.5*((u-v+.4)/.1)**2
    p3=np.exp(log_prior+log_lik+contrast-np.max(log_prior+log_lik+contrast));p3/=p3.sum()
    diagonal_mass=float(p[u==v].sum())
    lower_mass=float(p[u<v].sum())
    third_lower_mass=float(p3[u<v].sum())
    assert abs(lower_mass-.5)<1e-10
    assert third_lower_mass>.999
    # Positive-semidefinite covariance reduction and centered-risk formula.
    rng=np.random.default_rng(20261115)
    A=rng.normal(size=(9,5)); K=A@A.T+.1*np.eye(9)
    pi=np.arange(1,10,dtype=float);pi/=pi.sum()
    k=K[:,4]; variance=K[4,4]+.05
    Knew=K-np.outer(k,k)/variance
    predicted=.5*(np.dot(pi,k*k)-np.dot(pi,k)**2)/variance
    measured=discrete_risk(pi,K)-discrete_risk(pi,Knew)
    assert np.all(np.linalg.eigvalsh(Knew)>-1e-10)
    assert np.isclose(measured,predicted,atol=1e-12)
    assert abs(discrete_risk(pi,3.7*np.ones((9,9))))<1e-12
    # Delayed-acceptance detailed balance on a finite state space.
    target=np.array([.05,.15,.50,.30]); surrogate=np.array([.30,.10,.25,.35])
    q=np.full((4,4),1/3);np.fill_diagonal(q,0.)
    P=np.zeros((4,4))
    for i in range(4):
        for j in range(4):
            if i!=j:
                a1=min(1.,surrogate[j]*q[j,i]/(surrogate[i]*q[i,j]))
                a2=min(1.,target[j]*surrogate[i]/(target[i]*surrogate[j]))
                P[i,j]=q[i,j]*a1*a2
        P[i,i]=1.-P[i].sum()
    db=float(np.max(np.abs(target[:,None]*P-(target[:,None]*P).T)))
    assert db<1e-14
    results={'linear_cases':rows,'nonlinear_grid':n,'symmetric_lower_mode_mass':lower_mass,
             'diagonal_mass':diagonal_mass,'contrast_lower_mode_mass':third_lower_mass,
             'risk_reduction_predicted':float(predicted),'risk_reduction_measured':float(measured),
             'risk_identity_absolute_error':float(abs(predicted-measured)),
             'delayed_acceptance_balance_error':db,
             'scope':'Analytical verification only; no VPSC run and no optimizer speedup measurement.'}
    (output/'analytic_results.json').write_text(json.dumps(results,indent=2))
    with (output/'analytic_results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    lines=[]
    for r in rows:
        vals=[r['mean_u'],r['mean_v'],r['sd_u'],r['correlation'],r['conditional_information_u'],r['predictive_contrast_sd']]
        lines.append(r['case']+' & '+' & '.join(f'{x:.5f}' for x in vals)+r' \\')
    (output/'analytic_table_rows.tex').write_text('\\newcommand{\\analyticTableRows}{%\n'+'\n'.join(lines)+'%\n}\n')
    (output/'analytic_macros.tex').write_text(
        '\\newcommand{\\RiskError}{'+f'{abs(predicted-measured):.2e}'+ '}\n'+
        '\\newcommand{\\BalanceError}{'+f'{db:.2e}'+'}\n'+
        '\\newcommand{\\ModeMass}{'+f'{third_lower_mass:.8f}'+'}\n')
    print(json.dumps(results,indent=2))
    print('PASS: all analytical verification assertions.')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    main(parser.parse_args().output)
