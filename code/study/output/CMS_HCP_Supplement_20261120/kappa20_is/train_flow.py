"""Fit an invertible proposal to a cheap surrogate of discarded native log likelihoods."""
from pathlib import Path
import argparse
import time

from run_reference import HERE, HCP, HISTORICAL, digest, old_reference, save_arrays, save_json, weighted_summary

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import expit, logit, logsumexp

NAMES = ("basal", "prismatic", "pyramidal", "twinning")
FLOW_LAYERS = 10
FLOW_WIDTH = 64
D = 12
SURROGATE_SEEDS = (20015, 20016, 20017)
EPS = 5e-7


def mlp_init(rng, widths, final_scale=1.0):
    params = []
    for i, (n_input, n_output) in enumerate(zip(widths[:-1], widths[1:])):
        scale = np.sqrt(2 / (n_input + n_output))
        if i == len(widths) - 2:
            scale *= final_scale
        params.append((jnp.asarray(rng.normal(0, scale, (n_input,n_output)), dtype=jnp.float32),
                       jnp.zeros(n_output, dtype=jnp.float32)))
    return tuple(params)


def mlp(params, x, lib=jnp):
    for weight, bias in params[:-1]:
        x = lib.tanh(x @ weight + bias)
    weight, bias = params[-1]
    return x @ weight + bias


def optimizer(loss):
    gradient = jax.value_and_grad(loss)
    zeros = lambda state: jax.tree.map(jnp.zeros_like, state)

    @jax.jit
    def step(params, momentum, speed, t, rate, *data):
        value, g = gradient(params, *data)
        momentum = jax.tree.map(lambda m, u: .9*m+.1*u, momentum, g)
        speed = jax.tree.map(lambda s, u: .999*s+.001*u*u, speed, g)
        scale = rate*jnp.sqrt(1-.999**t)/(1-.9**t)
        params = jax.tree.map(lambda p, m, s: p - scale*m/(jnp.sqrt(s)+1e-8), params, momentum, speed)
        return params, momentum, speed, value

    return step, zeros


def feature_system():
    import json
    case = json.loads((HISTORICAL / "case.json").read_text())
    lo = np.asarray(case["lower"])
    hi = np.asarray(case["upper"])
    theta1 = np.asarray([case["full_parameters"][n][3] for n in NAMES])
    return lo, hi, theta1


def features(z, lo, hi, theta1, lib=jnp):
    physical = (lo + z*(hi-lo)).reshape((-1,4,3))
    tau, sat, slope = physical[:,:,0], physical[:,:,1], physical[:,:,2]
    gamma = lib.asarray([.025, .075, .15])
    hardening = tau[:,:,None] + (sat[:,:,None] + theta1[None,:,None]*gamma) * (
        -lib.expm1(-slope[:,:,None]*gamma/sat[:,:,None]))
    return lib.concatenate([z, hardening.reshape((-1,12))], axis=1)


def fit_surrogate(z, lp, lq):
    lo, hi, theta1 = feature_system()
    xraw = features(z,lo,hi,theta1,lib=np)
    centre = xraw.mean(axis=0)
    scale = np.maximum(xraw.std(axis=0),1e-3)
    x = (xraw-centre)/scale
    # The square-root response balances large misfit and posterior-scale differences.
    exact = np.sqrt(np.maximum(115-lp, 1e-6))
    calibrated = (exact-5)/5
    weight = 1 + 5*expit((lp-76)/7) + 3*expit((lp-82)/5)*expit((12-lq)/3)
    order = np.random.default_rng(8301).permutation(len(z))
    validation, train = order[:2600], order[2600:]
    train_probability = weight[train] / weight[train].sum()
    xx = jnp.asarray(x, dtype=jnp.float32)
    yy = jnp.asarray(calibrated, dtype=jnp.float32)

    def loss(params, idx):
        error = mlp(params,xx[idx])[:,0] - yy[idx]
        return jnp.mean(jnp.sqrt(1 + (error/.08)**2)-1)

    step, zeros = optimizer(loss)
    results = []
    member_reports = []
    for seed in SURROGATE_SEEDS:
        rng = np.random.default_rng(seed)
        model = mlp_init(rng, (x.shape[1], 112, 112, 64, 1))
        m = v = zeros(model)
        for t in range(1, 5201):
            idx = rng.choice(train, 384, p=train_probability)
            rate = .0025 if t <= 2600 else .001 if t <= 4000 else .00045
            model, m, v, value = step(model,m,v,t,rate,idx)
        f = (np.asarray(mlp(model,xx[validation])[:,0])*5+5)**2
        error = (115-f)-lp[validation]
        good = lp[validation] > 88
        low_q = good & (lq[validation] < 10)
        report = {"seed":seed, "training_rows":len(train), "validation_rows":len(validation),
                  "validation_logL_above_88_MAE":np.mean(abs(error[good])),
                  "validation_logL_above_88_and_logq_below_10_MAE":np.mean(abs(error[low_q])),
                  "objective_final":float(value)}
        print(report, flush=True)
        results.append(model)
        member_reports.append(report)

    @jax.jit
    def surrogate(z):
        standardized = (features(z,lo,hi,theta1)-centre)/scale
        members = jnp.stack([115-(mlp(p,standardized)[:,0]*5+5)**2 for p in results])
        # Mild epistemic shrinkage discourages spurious modes away from observed data.
        return jnp.mean(members,axis=0)-0.5*jnp.std(members,axis=0)*.92

    return surrogate, member_reports


def draw_proxy(surrogate, z, lp, lq):
    rng = np.random.default_rng(73208)
    sz = logit(np.clip(z,EPS,1-EPS))
    score = lp - lq
    score = np.minimum(score, np.sort(score)[-125])
    weights = np.exp(score - logsumexp(score))
    stat = weighted_summary(sz, weights)
    count = 512
    initial_rng = jax.random.key(38958)
    start = np.asarray(sz[rng.choice(len(z),count,p=weights)], dtype=np.float32)

    @jax.jit
    def logp(x):
        # A wider surrogate fit accommodates native likelihood error.
        z = jax.nn.sigmoid(x)
        return surrogate(z)/1.16 + jnp.sum(jax.nn.log_sigmoid(x)+jax.nn.log_sigmoid(-x),axis=1)

    # Preconditioned MALA with fixed scale after the short tuning period.
    value_grad = jax.jit(jax.value_and_grad(lambda x: jnp.sum(logp(x))))
    factor = jnp.asarray(np.linalg.cholesky(stat["covariance"]+.08*np.eye(D)), dtype=jnp.float32)
    precision = jnp.asarray(np.linalg.inv(np.asarray(factor)), dtype=jnp.float32)
    metric = factor@factor.T

    @jax.jit
    def inner(x, key, step_scale):
        def body(carry, _):
            current, current_lp, current_grad, key = carry
            key, ka, kb = jax.random.split(key,3)
            drift = .5*step_scale**2*(current_grad @ metric)
            proposal = current + drift + step_scale*(jax.random.normal(ka,current.shape) @ factor.T)
            pp = logp(proposal)
            grad = value_grad(proposal)[1]
            inverse_drift = .5*step_scale**2*(grad @ metric)
            qratio = .5*(jnp.sum(((proposal-current-drift)@precision.T)**2, axis=1)
                         -jnp.sum(((current-proposal-inverse_drift)@precision.T)**2,axis=1))/(step_scale**2)
            accepted = jnp.log(jax.random.uniform(kb,pp.shape)) < pp-current_lp+qratio
            current = jnp.where(accepted[:,None], proposal,current)
            current_lp = jnp.where(accepted,pp,current_lp)
            current_grad = jnp.where(accepted[:,None],grad,current_grad)
            return (current, current_lp, current_grad,key), jnp.mean(accepted)
        actual, accept = jax.lax.scan(body, (x, logp(x), value_grad(x)[1], key), None, length=18)
        return actual[0], actual[3], jnp.mean(accept)

    step_scale = .26
    x = jnp.asarray(start)
    key = initial_rng
    samples = []
    for block in range(130):
        x,key, accepted = inner(x,key,step_scale)
        if block < 25:
            step_scale *= np.exp(.20*(float(accepted)-.60))
        if block >= 50:
            samples.append(np.asarray(x))
        if block % 25 == 0 or block == 129:
            print(f"Proxy block {block} acceptance {float(accepted):.3f} step {step_scale:.3f}", flush=True)
    result = np.concatenate(samples)
    assert np.isfinite(result).all()
    return result


def flow_masks():
    rng = np.random.default_rng(4089)
    pairs = [np.isin(np.arange(D), rng.permutation(D)[:D//2]).astype(np.float32) for _ in range(FLOW_LAYERS//2)]
    return [mask for pair in pairs for mask in (pair,1-pair)]


def coupling(params, mask, x, lib):
    raw_shift, raw_logscale = lib.split(mlp(params,x*mask,lib),2,axis=-1)
    shift = (1-mask)*1.7*lib.tanh(raw_shift/1.7)
    logscale = (1-mask)*.8*lib.tanh(raw_logscale/.8)
    return shift, logscale


def inverse(params, masks, sample, lib):
    jacobian = lib.zeros(len(sample))
    for layer, mask in zip(params[::-1],masks[::-1]):
        shift, logscale = coupling(layer,mask,sample,lib)
        sample = (sample-shift)*lib.exp(-logscale)
        jacobian -= lib.sum(logscale,axis=1)
    return sample, jacobian


def forward(params, masks, sample, lib):
    for layer, mask in zip(params,masks):
        shift, logscale = coupling(layer,mask,sample,lib)
        sample = sample*lib.exp(logscale)+shift
    return sample


def flow_loss(params, masks, x):
    base, log_jac = inverse(params, masks, x, jnp)
    # Product logistic base has smoother support near the unit-box edges.
    log_prior = jnp.sum(jax.nn.log_sigmoid(base)+jax.nn.log_sigmoid(-base),axis=1)
    return -jnp.mean(log_prior+log_jac)


def train_flow(samples):
    rng = np.random.default_rng(601209)
    # The constant whitening is part of the density change of variables.
    centre = np.mean(samples,axis=0,dtype=np.float64)
    factor = np.linalg.cholesky(np.cov(samples.T)+.03*np.eye(D))
    samples = ((samples-centre) @ np.linalg.inv(factor).T).astype(np.float32)
    permutation = rng.permutation(len(samples))
    train = jnp.asarray(samples[permutation[3200:]])
    heldout = jnp.asarray(samples[permutation[:3200]])
    masks = tuple(jnp.asarray(x) for x in flow_masks())
    params = tuple(mlp_init(rng,(D,FLOW_WIDTH,FLOW_WIDTH,2*D),final_scale=.012) for _ in masks)
    rate_step, zeros = optimizer(lambda pars,ids: flow_loss(pars,masks,train[ids]))
    vm = vv = zeros(params)
    validation = jax.jit(lambda pars: flow_loss(pars,masks,heldout))
    best_val = float(validation(params))
    best = params
    for t in range(1,6501):
        ids = rng.integers(0,len(train),size=384)
        rate = .0014 if t <= 3000 else .0006 if t <= 5000 else .00022
        params, vm, vv, value = rate_step(params,vm,vv,t,rate,ids)
        if t % 250 == 0:
            val = float(validation(params))
            if val < best_val:
                best_val = val
                best = params
            if t % 1000 == 0:
                print(f"Flow step {t}, validation NLL {val:.4f}, best {best_val:.4f}", flush=True)
    trained = {"centre":centre,"factor":factor,"masks":np.asarray(masks,dtype=np.float64)}
    for layer, net in enumerate(best):
        for j, (weights,bias) in enumerate(net):
            trained[f"weights_{layer}_{j}"] = np.asarray(weights,dtype=np.float64)
            trained[f"bias_{layer}_{j}"] = np.asarray(bias,dtype=np.float64)
    return trained, best_val


class FlowProposal:
    def __init__(self, data):
        self.centre = data["centre"]
        self.factor = data["factor"]
        self.inv_factor = np.linalg.inv(self.factor)
        self.logdet = np.log(np.diag(self.factor)).sum()
        self.masks = data["masks"]
        self.params = tuple(tuple((data[f"weights_{i}_{j}"],data[f"bias_{i}_{j}"]) for j in range(3))
                            for i in range(len(self.masks)))

    def sample(self, n, rng):
        u = rng.logistic(size=(n,D))
        raw = forward(self.params,self.masks,u,np) @ self.factor.T + self.centre
        z = expit(raw)
        z[np.any((z <= 0)|(z >= 1),axis=1)] = -1
        return z

    def logpdf(self, z):
        valid = np.all((z > 0)&(z < 1),axis=1)
        out = np.full(len(z), -np.inf)
        active = z[valid]
        whitened = (logit(active)-self.centre) @ self.inv_factor.T
        transformed, log_jac = inverse(self.params,self.masks,whitened,np)
        logistic = (-np.logaddexp(0,transformed)-np.logaddexp(0,-transformed)).sum(axis=1)
        out[valid] = logistic + log_jac - self.logdet - np.sum(np.log(active*(1-active)),axis=1)
        return out

    @classmethod
    def from_file(cls,path):
        with np.load(path) as data:
            return cls(data)


def proposal_selfcheck(proposal):
    rng = np.random.default_rng(45220)
    original = rng.normal(size=(192,D))
    mapped = forward(proposal.params, proposal.masks, original, np)
    recovered, ld = inverse(proposal.params, proposal.masks, mapped, np)
    np.testing.assert_allclose(recovered,original,atol=2e-9,rtol=0)
    j = 17
    basis = np.eye(D)*1e-5
    moved = forward(proposal.params,proposal.masks,original[j]+basis,np)
    back = forward(proposal.params,proposal.masks,original[j]-basis,np)
    np.testing.assert_allclose(np.linalg.slogdet((moved-back)/(2e-5))[1],-ld[j],atol=3e-6,rtol=0)
    sampled = proposal.sample(4096,rng)
    lp = proposal.logpdf(sampled)
    assert np.isfinite(lp).all()
    return {"density_jacobian_matches_finite_difference":True,
            "sample_inverse_round_trip":True,"native_draws":0, "logq_median":np.median(lp)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE/"flow_proposal.npz")
    args=parser.parse_args()
    started=time.monotonic()
    archive = HISTORICAL/"reference/frozen/reference_population.npz"
    data = old_reference()
    z,lp,lq = (data[k] for k in ("z","logp","logq"))
    sparse = (lp > -250) & np.all((z > EPS)&(z < 1-EPS), axis=1)
    z,lp,lq = z[sparse],lp[sparse],lq[sparse]
    print(f"Training proposal surrogate from {len(z)} discarded frozen native rows",flush=True)
    model, training = fit_surrogate(z,lp,lq)
    samples = draw_proxy(model,z,lp,lq)
    proposal, loss = train_flow(samples)
    verification = proposal_selfcheck(FlowProposal(proposal))
    save_arrays(args.out,**proposal)
    save_json(args.out.with_suffix(".training.json"), {"role":"reference proposal only",
        "archive":str(archive), "archive_sha256":digest(archive), "fitting_code_sha256":digest(__file__),
        "archived_usable_rows":len(z),"native_log_likelihood_validation":training,
        "surrogate_draws_only_for_proposal":len(samples),
        "flow_holdout_nll":loss,"flow":verification, "proposal_sha256":digest(args.out),
        "unit_uniform_defense":.03, "wall_seconds":time.monotonic()-started})
    print(f"Flow frozen at {args.out}",flush=True)


if __name__ == "__main__":
    main()
