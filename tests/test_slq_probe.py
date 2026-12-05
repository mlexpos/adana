"""CPU unit tests for the SLQ probe (--slq_probe).  Run from the repo root:  python tests/test_slq_probe.py"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from optim.adana_slq import ADanaSLQ                          # noqa: E402
from optim.muon import DistributedMuon                        # noqa: E402
from optim.slq_probe import SLQProbe                          # noqa: E402
from tests.test_muon_dana_slq import _model                   # noqa: E402

torch.set_default_dtype(torch.float64)
if not torch.cuda.is_available():               # DistributedMuon.step asks for the CUDA device even in non-distributed mode
    torch.cuda.current_device = lambda: "cpu"
V = 11
KW = dict(m_max=12, probes=1, slq_batch=8, first_refresh=2, refresh_ratio=2.0, max_gap=100, teff=2048.0, batch_seqs=8)


def _groups(names, params):
    return [{"params": params, "param_names": names}]


def _baseline(kind, names, params):
    if kind == "adamw":
        return torch.optim.AdamW(_groups(names, params), lr=3e-3, betas=(0.9, 0.999), weight_decay=0.1)
    return DistributedMuon(_groups(names, params), lr=3e-3, momentum=0.95, nesterov=True, ns_steps=5,
                           adamw_betas=(0.8, 0.999), adamw_eps=1e-8, weight_decay=0.1)


def _run(o, model, params, steps, probe=None, clip=0.5, seed=1):
    """The trainer's order: backward -> probe refresh -> clip -> probe.observe -> opt.step."""
    torch.manual_seed(seed)
    losses = []
    for _ in range(steps):
        x = torch.randint(0, V, (8, 6)); y = (x + 1) % V
        o.zero_grad(set_to_none=True)
        out = model(x, targets=y); out["loss"].backward()
        if probe is not None and probe.needs_refresh():
            probe.refresh(model, x, y)
        torch.nn.utils.clip_grad_norm_(params, clip)
        if probe is not None:
            probe.observe()
        o.step()
        losses.append(float(out["loss"].detach()))
    return losses


def test_trajectory_unchanged():
    """d-muon and AdamW with the probe follow the same trajectory bit for bit as without it, and the probe refreshed."""
    for kind in ("d-muon", "adamw"):
        m1, n1, p1 = _model(seed=3); m2, n2, p2 = _model(seed=3)
        o1, o2 = _baseline(kind, n1, p1), _baseline(kind, n2, p2)
        probe = SLQProbe(_groups(n2, p2), gamma0=1e-3, **KW)
        l1 = _run(o1, m1, p1, 20); l2 = _run(o2, m2, p2, 20, probe=probe)
        assert l1 == l2, (kind, l1, l2)
        for a, b in zip(p1, p2):
            assert torch.equal(a, b), kind
        assert probe.n_refresh >= 3 and probe.q is not None and probe.N > 0, kind
        assert o2.param_groups[0]["lr"] == 3e-3 and probe.param_groups[0]["lr"] == 1e-3   # groups not shared


def test_v_and_kernel_match_adana_slq():
    """Fed the same gradients, the probe's v equals ADanaSLQ's and its refresh gives the same quadrature and N (same gamma0, t)."""
    m, n, p = _model(seed=4)
    probe = SLQProbe(_groups(n, p), gamma0=2e-3, **KW)
    ref = ADanaSLQ(_groups(n, p), lr=2e-3, s=1.0, cap=1.0, alloc="global", kprime=0.0, **KW)
    torch.manual_seed(2)
    for _ in range(9):
        x = torch.randint(0, V, (8, 6)); y = (x + 1) % V
        for q in p:
            q.grad = None
        m(x, targets=y)["loss"].backward()
        if probe.needs_refresh():
            assert ref.needs_refresh()
            probe.refresh(m, x, y); ref.refresh(m, x, y)
            assert np.array_equal(probe.q["nodes"], ref.q["nodes"]) and np.array_equal(probe.q["w"], ref.q["w"])
            assert probe.N == ref.N and probe.S == ref.S
        probe.observe()
        # ADanaSLQ's step would move the parameters; replay only its moment update from its own step code on a copy
        for q in p:
            st = ref.state[q]
            if len(st) == 0:
                st["step"] = 0; st["v"] = torch.zeros_like(q)
            st["step"] += 1
            D = ref.delta / (ref.delta + st["step"])
            st["v"].mul_(1 - D).addcmul_(q.grad, q.grad, value=D)
        ref.t += 1
        for q in p:
            assert torch.equal(probe.state[q]["v"], ref.state[q]["v"])
    assert probe.n_refresh >= 3


def test_v_matches_adana_slq_step():
    """The probe's moment is the one adana-slq's (compiled) step keeps: run ADanaSLQ.step on a twin and compare v."""
    m1, n1, p1 = _model(seed=6); m2, n2, p2 = _model(seed=6)
    a = ADanaSLQ(_groups(n1, p1), lr=1e-3, s=0.0, cap=0.0, alloc="global", kprime=0.0, **KW)   # A = 0: plain ADana step
    probe = SLQProbe(_groups(n2, p2), gamma0=1e-3, **KW)
    torch.manual_seed(5)
    x = torch.randint(0, V, (8, 6)); y = (x + 1) % V
    for o, mm, pp in ((a, m1, p1), (None, m2, p2)):
        for q in pp:
            q.grad = None
        mm(x, targets=y)["loss"].backward()
        if o is not None:
            o.step()
        else:
            probe.observe()
    for q1, q2 in zip(p1, p2):
        assert torch.allclose(a.state[q1]["v"], probe.state[q2]["v"], rtol=1e-6, atol=0)
    assert a.t == probe.t == 1


def test_state_dict_and_diag():
    """Checkpoint round trip continues the estimator exactly; slq_diag.npz carries the hybrid's keys."""
    m, n, p = _model(seed=7)
    o = _baseline("d-muon", n, p)
    with tempfile.TemporaryDirectory() as d:
        probe = SLQProbe(_groups(n, p), gamma0=1e-3, log_dir=d, **KW)
        _run(o, m, p, 6, probe=probe)
        sd = probe.state_dict()
        probe2 = SLQProbe(_groups(n, p), gamma0=1e-3, **KW)
        probe2.load_state_dict(sd)
        assert probe2.t == probe.t and probe2.next_refresh == probe.next_refresh and probe2.N == probe.N
        for q in p:
            assert torch.equal(probe2.state[q]["v"], probe.state[q]["v"])
        z = np.load(Path(d) / "slq_diag.npz", allow_pickle=True)
        for k in ("t", "nodes", "w", "lam_max", "N", "S", "teff", "v3_K", "v3_S", "v3_r", "m_used", "accepted", "seconds"):
            assert k in z.files, k
        assert np.all(z["teff"] == 2048.0) and np.allclose(z["v3_K"], z["N"])


def test_step_guard():
    m, n, p = _model(seed=8)
    probe = SLQProbe(_groups(n, p), gamma0=1e-3, **KW)
    try:
        probe.step()
    except RuntimeError:
        return
    raise AssertionError("SLQProbe.step() must raise")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print(f"{name}: ok")
