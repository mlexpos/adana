"""CPU unit tests for --slq_delta_const (ADana's rate held at a constant Delta).  Run from the repo root:
python tests/test_delta_const.py"""
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from optim.adana_slq import ADanaSLQ                          # noqa: E402
from optim.hybrid_slq import HybridSLQ                         # noqa: E402
from optim.hybrid_v3 import HybridV3                           # noqa: E402
from tests.test_muon_dana_slq import _model, _train             # noqa: E402

torch.set_default_dtype(torch.float64)

V3 = dict(rho_fixed=1.0, kernel="slq", mom="all", split="global", plain="adamw", teff=4.0, batch_seqs=8, m_max=12,
          probes=1, slq_batch=8, first_refresh=2)


def test_zero_is_log_time():
    """delta_const = 0 (the default) is the log-time rate delta / (delta + t), step for step."""
    m1, n1, p1 = _model(seed=3); m2, n2, p2 = _model(seed=3)
    a = HybridV3([{"params": p1, "param_names": n1}], lr=0.01, msign_lr=0.01, va=1.0, s=0.5, **V3)
    b = HybridV3([{"params": p2, "param_names": n2}], lr=0.01, msign_lr=0.01, va=1.0, s=0.5, delta_const=0.0, **V3)
    l1 = _train(a, m1, p1, 12, refresh=True); l2 = _train(b, m2, p2, 12, refresh=True)
    assert l1 == l2
    assert a._D(5) == 8.0 / 13.0 and b.Delta == a.Delta == 8.0 / (8.0 + a.t)


def test_first_step_fixed():
    """Delta = 0.01 from the first step: m = 0.01 g, v = 0.01 g^2, so the rms plain step of a non-hidden tensor is
    va lr g / (0.1 |g| + eps)."""
    V = 10001
    model, names, params = _model(V=V)
    o = HybridSLQ([{"params": params, "param_names": names}], lr=0.01, msign_lr=0.003, va=0.5, delta_const=0.01)
    x = torch.randint(0, V, (4, 6)); y = (x + 1) % V
    o.zero_grad(); model(x, targets=y)["loss"].backward()
    before = [p.detach().clone() for p in params]
    grads = [p.grad.clone() for p in params]
    o.step()
    for n, p, b, g, um in zip(names, params, before, grads, o.use_muon):
        st = o.state[p]
        assert torch.allclose(st["m"], 0.01 * g) and torch.allclose(st["v"], 0.01 * g * g), n
        if not um:
            want = b - 0.01 * 0.5 * g / (torch.sqrt(0.01 * g * g) + 1e-8)
            assert torch.allclose(p.detach(), want, rtol=1e-6, atol=1e-12), n


def test_graft_rule_fixed():
    """The graft (hybrid-v3, rho fixed at 1, SLQ kernel, every tensor) at Delta = 0.01: the kernel is evaluated at 0.01,
    r = min{1, s B_eff / K(0.01)}, the gain is r / 0.01 at every step, and the refresh checks convergence at 0.01."""
    V = 10001                                             # wte / lm_head too large for the msign path, as in Enoki
    model, names, params = _model(V=V, seed=5)
    o = HybridV3([{"params": params, "param_names": names}], lr=0.01, msign_lr=0.01, va=1.0, s=0.05, delta_const=0.01, **V3)
    assert not (o.hid & o.term).any()
    seen = []
    torch.manual_seed(1)
    for _ in range(25):
        x = torch.randint(0, V, (8, 6)); y = (x + 1) % V
        o.zero_grad(); out = model(x, targets=y); out["loss"].backward()
        if o.needs_refresh():
            o.refresh(model, x, y)
        o.step()
        seen.append(o.Delta)
        if o.q is not None:
            th = np.maximum(o.q["nodes"], 0.0)
            wb = o.q["wT"].sum(axis=1)                    # every tensor carries the momentum: all block weights
            K = float(np.sum(wb * 0.01 * th / (0.01 * th + 0.01)))
            r = min(1.0, 0.05 * 8 * 4.0 / K)
            assert abs(o.N / K - 1) < 1e-9 and abs(o.r_hid - r) < 1e-12, (o.N, K, o.r_hid, r)
            assert np.allclose(o.A, r / 0.01)
    assert all(d == 0.01 for d in seen) and o.n_refresh > 0
    assert 0 < o.r_hid < 1, o.r_hid                       # the budget binds at this s: the test exercises the ratio


def test_adana_slq_fixed_trains():
    """adana-slq at Delta = 0.01: finite, decreasing loss, nonzero momentum, compiled update at rate 0.01."""
    model, names, params = _model(seed=7)
    o = ADanaSLQ([{"params": params, "param_names": names}], lr=0.01, s=0.5, m_max=12, probes=1, slq_batch=8,
                 first_refresh=2, teff=1.0, batch_seqs=8, delta_const=0.01)
    o._get_compiled_fn = lambda ndim: o._update_slq      # no torch.compile on CPU tests
    losses = _train(o, model, params, 30, refresh=True)
    assert all(np.isfinite(losses)) and np.mean(losses[-5:]) < np.mean(losses[:5]), losses
    assert o.Delta == 0.01 and float(np.max(o.A)) > 0


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print(k, "ok")
