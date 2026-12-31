"""OR projection and decision losses for SAIP-OPCD.
PyTorch only for core functions; SciPy is optional for the independent solver test.
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F


@torch.no_grad()
def project_or(z_y, z_rules, w_y=0.25, w_rules=0.75, iters=64):
    """Exact OR marginal I-projection at T=1; inputs are *raw* logit gaps.

    z_y: [B]; z_rules: [B,M]. w_rules: positive scalar (per rule) or [M].
    Returns (projected decision logits [B], projected rule logits [B,M],
    branch [B]: 0=feasible, 1=upward, 2=union-upper-bound downward).
    Float64, frozen targets, vectorized monotone bisection.
    """
    y = torch.as_tensor(z_y, dtype=torch.float64)
    r = torch.as_tensor(z_rules, dtype=torch.float64, device=y.device)
    if y.ndim != 1 or r.ndim != 2 or r.shape[0] != y.numel() or r.shape[1] == 0:
        raise ValueError("expected z_y[B], z_rules[B,M], M>=1")
    if not (torch.isfinite(y).all() and torch.isfinite(r).all()):
        raise ValueError("raw logits must be finite; audit invalid cache rows")
    wy = float(w_y)
    w = torch.as_tensor(w_rules, dtype=y.dtype, device=y.device)
    if w.ndim == 0:
        w = w.expand(r.shape[1])
    if (w.shape != (r.shape[1],) or not math.isfinite(wy) or wy <= 0
            or not torch.isfinite(w).all() or not (w > 0).all()):
        raise ValueError("all weights must be finite and positive")
    if iters < 1:
        raise ValueError("iters must be positive")

    zmax, imax = r.max(dim=1)
    up = y < zmax
    # log(q_Y) > log(sum_i q_i), avoiding rounding a sigmoid to 1.
    down = (~up) & (F.logsigmoid(y) > torch.logsumexp(F.logsigmoid(r), dim=1))
    out_y, out_r = y.clone(), r.clone()
    case = torch.zeros_like(y, dtype=torch.long)

    if up.any():
        a, b = y[up], r[up]
        lo, hi = a.clone(), b.max(dim=1).values
        for _ in range(iters):
            mid = (lo + hi) / 2
            f = wy * (mid - a) + (w * (mid[:, None] - b).clamp(max=0)).sum(dim=1)
            lo = torch.where(f < 0, mid, lo)
            hi = torch.where(f < 0, hi, mid)
        s = (lo + hi) / 2
        out_y[up] = s
        out_r[up] = torch.minimum(b, s[:, None])
        case[up] = 1

    if down.any():
        a, b = y[down], r[down]
        j = imax[down]
        lo = torch.zeros_like(a)
        # At hi, the decision equals at least one rule, so f(hi)<=0.
        hi = (a - zmax[down]) / (1 / wy + 1 / w[j])
        for _ in range(iters):
            mid = (lo + hi) / 2
            f = (F.logsigmoid(a - mid / wy)
                 - torch.logsumexp(F.logsigmoid(b + mid[:, None] / w), dim=1))
            lo = torch.where(f > 0, mid, lo)
            hi = torch.where(f > 0, hi, mid)
        lam = (lo + hi) / 2
        out_y[down] = a - lam / wy
        out_r[down] = b + lam[:, None] / w
        case[down] = 2

    return out_y, out_r, case


@torch.no_grad()
def project_bwip_decision(z_y, z_rules, alpha=0.75):
    """Reference equal-per-rule-weight BWIP *decision* logit, for regression tests."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0,1)")
    y = torch.as_tensor(z_y, dtype=torch.float64)
    r = torch.as_tensor(z_rules, dtype=torch.float64, device=y.device)
    up_y, _, case = project_or(y, r, 1 - alpha, alpha)
    # Upward branch equals OR-IP; downward BWIP ties the max rule to Y.
    zmax = r.max(dim=1).values
    return torch.where(y > zmax, (1 - alpha) * y + alpha * zmax,
                       torch.where(case == 1, up_y, y))


def bernoulli_kl_logits(a, b):
    """Elementwise KL(Bern(sigmoid(a)) || Bern(sigmoid(b))).
    Use float32 or float64 logits; preserves autograd in both arguments.
    """
    la1, la0 = F.logsigmoid(a), F.logsigmoid(-a)
    lb1, lb0 = F.logsigmoid(b), F.logsigmoid(-b)
    return la1.exp() * (la1 - lb1) + la0.exp() * (la0 - lb0)


def point_loss(student_scaled, teacher_scaled, valid, beta=0.0, reduction="valid_mean"):
    """Student [B,K], frozen per-image teacher [B], validity mask [B,K].
    beta=0 reproduces binary RKL given the same original reduction/scaling.
    """
    if not 0 <= beta <= 1:
        raise ValueError("beta must be in [0,1]")
    valid = valid.bool()
    s = student_scaled[valid]
    t = teacher_scaled.detach()[:, None].expand_as(student_scaled)[valid]
    if s.numel() == 0:
        return s.sum()  # differentiable zero, no invalid values evaluated
    terms = (1 - beta) * bernoulli_kl_logits(s, t) + beta * bernoulli_kl_logits(t, s)
    if reduction == "valid_mean":
        return terms.mean()
    if reduction == "all_mean":
        return terms.sum() / valid.numel()
    raise ValueError("match the original decision reduction")


def hard_pair_weights(labels, hard_negative, extra_weight=1.0):
    """Optional ONLY if training labels are available. Precompute hard_negative
    using training-set teacher score quantiles among negatives, never Dev/Test.
    Weight cross-class pairs involving a hard negative; targets stay soft.
    """
    if extra_weight < 0:
        raise ValueError("extra_weight must be nonnegative")
    y = labels.reshape(-1)
    h = hard_negative.reshape(-1).bool() & (y == 0)
    cross = y[:, None] != y[None, :]
    hard = cross & (h[:, None] | h[None, :])
    return 1.0 + extra_weight * hard.float()


def rank_loss(student_scaled, teacher_scaled, valid, tau=1.0, pair_weights=None):
    """Soft pairwise FKL; one score per distinct image, mean valid rollout logits.
    Rows of [B,K] must be distinct image IDs. Teacher [B], valid [B,K].
    Optional pair_weights [B,B] are frozen nonnegative weights.
    Returns (loss, usable unordered pair count).
    """
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be finite and positive")
    valid = valid.bool()
    counts = valid.sum(dim=1)
    keep = counts > 0
    # Mask before reduction: invalid (even NaN) logits never enter a pair.
    v = torch.where(valid, student_scaled, torch.zeros_like(student_scaled)).sum(dim=1)
    v = (v / counts.clamp_min(1))[keep]
    u = teacher_scaled.detach()[keep]
    if v.numel() < 2:
        return v.sum() * 0, 0
    i, j = torch.triu_indices(v.numel(), v.numel(), offset=1, device=v.device)
    sd = (v[i] - v[j]) / tau
    td = (u[i] - u[j]) / tau
    terms = bernoulli_kl_logits(td, sd)
    if pair_weights is None:
        return terms.mean(), terms.numel()
    weights = pair_weights.detach().to(device=v.device, dtype=v.dtype)[keep][:, keep][i, j]
    if not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("pair weights must be finite and nonnegative")
    use = weights > 0
    if not use.any():
        return v.sum() * 0, 0
    return (terms[use] * weights[use]).sum() / weights[use].sum(), int(use.sum().item())


def decision_loss(student_raw, target_raw, valid, *, student_temperature,
                  teacher_temperature, decision_scale, reduction, beta=0.0,
                  rank_weight=0.0, tau=1.0, pair_weights=None):
    """Training integration for *binary* decision branch only.
    Temperature, decision scale, and reduction are required; MUST match E07 code.
    target_raw is projected logit at T=1, not already-softened probability.
    decision_scale is 1, T**2, or the exact existing baseline convention.
    """
    if (not all(math.isfinite(x) and x > 0 for x in
                (student_temperature, teacher_temperature, decision_scale))
            or not 0 <= rank_weight <= 1):
        raise ValueError("invalid temperature, scaling or rank weight")
    if (student_raw.ndim != 2 or valid.shape != student_raw.shape
            or target_raw.shape != (student_raw.shape[0],)):
        raise ValueError("expected student[B,K], teacher[B], valid[B,K]")
    # Keep FP32 even in mixed-precision training; preserve FP64 for tests.
    dtype = torch.float64 if student_raw.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=student_raw.device.type, enabled=False):
        s = student_raw.to(dtype) / student_temperature
        t = target_raw.detach().to(device=s.device, dtype=dtype) / teacher_temperature
        mask = valid.to(device=s.device, dtype=torch.bool)
        if not (torch.isfinite(s[mask]).all() and torch.isfinite(t).all()):
            raise ValueError("nonfinite valid decision logits or teacher targets")
        p = point_loss(s, t, mask, beta, reduction)
        r, npairs = rank_loss(s, t, mask, tau, pair_weights) if rank_weight else (p.detach() * 0, 0)
        # No pair: retain the entire point objective rather than silently weaken it.
        effective_rank = rank_weight if npairs else 0.0
        loss = decision_scale * ((1 - effective_rank) * p + effective_rank * r)
    return loss, {"point_unscaled": p.detach(), "rank_unscaled": r.detach(),
                  "pairs": npairs, "effective_rank_weight": effective_rank,
                  "valid_rollouts": int(mask.sum().item())}


def _self_test():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    d = torch.float64
    # Three OR branches and BWIP equivalence on upward branch.
    probs_y = torch.tensor([.55, .2, .9, .4], dtype=d)
    probs_r = torch.tensor([[.4,.3,.1],[.9,.8,.1],[.1,.1,.1],[.4,.4,.2]], dtype=d)
    y, r = torch.logit(probs_y), torch.logit(probs_r)
    zy, zr, c = project_or(y, r)
    py, pr = zy.sigmoid(), zr.sigmoid()
    assert c.tolist() == [0, 1, 2, 0]
    assert torch.equal(zy[c == 0], y[c == 0])
    assert torch.equal(zr[c == 0], r[c == 0])
    assert (pr <= py[:, None] + 1e-12).all()
    assert (py <= pr.sum(dim=1) + 1e-12).all()
    assert torch.allclose(py[c == 2], pr[c == 2].sum(dim=1), atol=1e-12)
    assert torch.allclose(zy[c == 1], project_bwip_decision(y,r)[c == 1], atol=1e-12)
    # M=1: exact OR is equality, both directions give weighted logit mean.
    a = torch.randn(30, dtype=d); b = torch.randn(30, 1, dtype=d)
    z1, r1, _ = project_or(a, b)
    assert torch.allclose(z1, .25*a+.75*b[:,0], atol=1e-12)
    assert torch.allclose(z1, r1[:,0], atol=1e-12)
    # Projection is not temperature-equivariant: the upper-bound branch changes.
    a = torch.logit(torch.tensor([.9], dtype=d))
    b = torch.logit(torch.tensor([[.1,.1]], dtype=d))
    z1, _, c1 = project_or(a,b)
    z4, _, c4 = project_or(a/4,b/4)
    assert c1.item()==2 and c4.item()==0 and not torch.allclose(z1/4,z4)
    # Analytic mixed gradient with shared or teacher-only temperature scaling.
    for ts, tt, scale in [(1.,4.,1.),(4.,4.,16.)]:
        for beta in [0.,.05,.1,1.]:
            s = torch.tensor([[-15., -1., 1., 15.]], dtype=d, requires_grad=True)
            t = torch.tensor([math.log(.2/.8)], dtype=d, requires_grad=True)
            loss, _ = decision_loss(s,t,torch.ones_like(s,dtype=torch.bool),beta=beta,
                                    student_temperature=ts, teacher_temperature=tt, decision_scale=scale, reduction="valid_mean")
            loss.backward()
            p, q = (s.detach()/ts).sigmoid(), (t.detach()/tt).sigmoid()[:,None]
            expected = (scale/ts/s.numel())*((1-beta)*p*(1-p)*(s.detach()/ts-t.detach()[:,None]/tt)+beta*(p-q))
            assert torch.allclose(s.grad,expected,atol=1e-12,rtol=1e-9)
            assert t.grad is None
    s = torch.tensor([[30.]], dtype=d, requires_grad=True)
    t = torch.logit(torch.tensor([.2],dtype=d))
    loss,_ = decision_loss(s,t,torch.ones_like(s,dtype=torch.bool),beta=.1,student_temperature=1,teacher_temperature=1,decision_scale=1,reduction="valid_mean")
    loss.backward()
    assert abs(s.grad.item()-.08)<1e-9
    # Ranking: additive invariance, reverse order positive loss, analytical derivative.
    u = torch.tensor([-1.,1.,2.],dtype=d)
    v = (u[:,None]+3).requires_grad_(); valid = torch.ones_like(v,dtype=torch.bool)
    rk,n = rank_loss(v,u,valid)
    assert n==3 and abs(rk.item())<1e-12
    v2 = -u[:,None].clone().requires_grad_()
    rk,n = rank_loss(v2,u,valid); assert n==3 and rk.item()>0
    pair = torch.tensor([[.3],[-.5]],dtype=d,requires_grad=True)
    teacher = torch.tensor([1.,-1.],dtype=d)
    rk,n = rank_loss(pair,teacher,torch.ones_like(pair,dtype=torch.bool),tau=.8)
    rk.backward()
    g=(torch.sigmoid(torch.tensor(.8/.8,dtype=d))-torch.sigmoid(torch.tensor(2/.8,dtype=d)))/.8
    assert torch.allclose(pair.grad[:,0],torch.stack([g,-g]),atol=1e-12)
    # Invalid rollouts are ignored; empty pairs fallback to unchanged point loss.
    x=torch.tensor([[.1,float('nan')],[float('nan'),float('nan')]],dtype=d,requires_grad=True)
    m=torch.tensor([[True,False],[False,False]])
    cfg=dict(student_temperature=1.,teacher_temperature=4.,decision_scale=1.,reduction="valid_mean")
    base,_=decision_loss(x,teacher,m,rank_weight=0,**cfg)
    mixed,log=decision_loss(x,teacher,m,rank_weight=.2,**cfg)
    assert log['pairs']==0 and torch.allclose(base,mixed)
    mixed.backward(); assert torch.isfinite(x.grad).all()
    print('PASS: OR branches, equality, temperature counterexample, mixed gradients, ranking, masks')

    # Optional independent SLSQP comparison in probability space.
    try:
        import numpy as np
        from scipy.optimize import minimize, LinearConstraint
        from scipy.special import expit, logit, xlogy
    except ImportError:
        print('SKIP: independent SciPy solver check (SciPy unavailable)'); return
    rng=np.random.default_rng(42)
    worst=0.; seen=set()
    for k in range(60):
        M=int(rng.integers(1,9)); z=rng.uniform(-3.,3.,size=M+1)
        if k%3==0: z[0]=3.; z[1:]=rng.uniform(-6.,-4.,size=M)
        if k%3==1: z[0]=-3.; z[1]=2.5
        weights=rng.uniform(.1,1.5,size=M+1)
        s,b,c=project_or(torch.tensor(z[:1]),torch.tensor(z[1:][None,:]),weights[0],weights[1:])
        pred=torch.cat([s,b[0]]).sigmoid().numpy(); seen.add(int(c.item()))
        q=expit(z)
        def fun(r):
            return float(np.sum(weights*(xlogy(r,r/q)+xlogy(1-r,(1-r)/(1-q)))))
        def jac(r): return weights*(logit(r)-z)
        A=np.zeros((M+1,M+1)); A[:M,0]=1.; A[:M,1:]=-np.eye(M); A[M,0]=-1.; A[M,1:]=1.
        opt=minimize(fun,np.full(M+1,.4),jac=jac,bounds=[(1e-12,1-1e-12)]*(M+1),
                     constraints=LinearConstraint(A,0,np.inf),method='SLSQP',options={'ftol':1e-12,'maxiter':500})
        assert opt.success, opt.message
        err=abs(fun(pred)-opt.fun); worst=max(worst,err)
        assert np.min(A@pred)>=-1e-10 and err<1e-8, (k,err,pred,opt.x)
    print(f'PASS: 60 independent SciPy SLSQP comparisons; branches={sorted(seen)}, max objective difference={worst:.3e}')


if __name__=='__main__':
    _self_test()
