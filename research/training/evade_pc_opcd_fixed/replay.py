"""Shared Dev metrics, projection checks and R²-Guard star-graph fitting."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, xlogy
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             log_loss, roc_auc_score, roc_curve)
import torch

from pc_objectives import pgm_margin, strict_or, token_rkl


def metrics(labels, probabilities):
    y, p = np.asarray(labels), np.asarray(probabilities, dtype=float)
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid probabilities")
    fpr, tpr, _ = roc_curve(y, p, drop_intermediate=False)
    idx = np.minimum((p*15).astype(int), 14)
    ece = np.abs(np.bincount(idx, weights=p-y, minlength=15)).sum()/len(y)
    return dict(n=len(y), auroc=float(roc_auc_score(y,p)), ap=float(average_precision_score(y,p)),
                macro_f1=float(f1_score(y,p>.5,average="macro")), recall_at_5pct_fpr=float(np.interp(.05,fpr,tpr)),
                recall_at_10pct_fpr=float(np.interp(.10,fpr,tpr)), brier=float(brier_score_loss(y,p)),
                ece=float(ece), nll=float(log_loss(y,p)))


def numerical_tests():
    generator=np.random.default_rng(42)
    checked=0
    for m in (1, 3, 24):
        for index in range(14):
            logits=generator.normal(0, 2, m+1)
            if index%3==0:
                logits[0]=3
                logits[1:]=-5
            q=expit(logits)
            fitted, direction=strict_or(logits)
            assert fitted[0]+1e-12>=max(fitted[1:]) and fitted[0]<=sum(fitted[1:])+1e-12
            if direction=="none":
                np.testing.assert_allclose(fitted,q,atol=1e-13)
            weights=np.r_[1,np.full(m,2.)]
            def objective(x):
                return float(np.sum(weights*(xlogy(x,x/q)+xlogy(1-x,(1-x)/(1-q)))))
            result=minimize(objective, np.full(m+1,.5), jac=lambda x:weights*(logit(x)-logits),
                            bounds=[(1e-9,1-1e-9)]*(m+1),
                            constraints=[dict(type="ineq",fun=lambda x:np.r_[x[0]-x[1:],x[1:].sum()-x[0]])],
                            method="SLSQP",options=dict(ftol=1e-11,maxiter=400))
            assert result.success or max(abs(result.x-fitted))<2e-5, result.message
            assert abs(objective(fitted)-objective(result.x))<2e-7
            checked+=1
    s=torch.tensor([[-.4,.2,1.]],requires_grad=True)
    t=torch.tensor([[.4,-.7,.2]],requires_grad=True)
    val=token_rkl(s,t).sum()
    val.backward()
    for i in range(s.numel()):
        step=torch.zeros_like(s)
        step.flatten()[i]=1e-3
        difference=(token_rkl(s.detach()+step,t)-token_rkl(s.detach()-step,t))/(2e-3)
        torch.testing.assert_close(s.grad.flatten()[i],difference.squeeze(),atol=2e-4,rtol=3e-3)
    assert t.grad is None
    return dict(solver_cases=checked, independent_solver="SciPy SLSQP", rkl_finite_difference=True, teacher_stop_gradient=True)


def fit_pgm(logits,y):
    # Positive clause weight prior avoids degenerate amplification on rare rules.
    def objective(weights):
        z=pgm_margin(logits,weights)
        return float(np.logaddexp(0,np.where(y, -z,z)).mean()+.01*np.square(weights-np.log(2)).mean())
    result=minimize(objective,np.full(logits.shape[1]-1,np.log(2)),bounds=[(0,4)]*(logits.shape[1]-1),method="L-BFGS-B")
    if not result.success:
        raise ValueError(f"PGM Dev fit failed: {result.message}")
    return result.x
