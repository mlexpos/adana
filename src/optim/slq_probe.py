"""SLQ probe: the stability-kernel measurement of adana-slq / the hybrid (version 0 / version -1), run beside an optimizer that
does not use it (d-muon, AdamW, ...) without touching that optimizer's update.

The hybrid's rule reads one operator, H_z = r GN r with r = (sqrt(v) + eps)^{-1/2}, where v is ADana's log-time second moment
    v <- (1 - Delta_s) v + Delta_s g^2,   Delta_s = delta / (delta + s)    (s = the tensor's step count),
updated from the clipped gradient of every step.  The kernel at the peak rate gamma0 is N(Delta) = tr f(H_z),
f(x) = gamma0 x / (gamma0 x + Delta), from a stochastic Lanczos quadrature refreshed on a geometric schedule.

A baseline optimizer keeps no such v.  SLQProbe keeps its own copy, fed with the gradients the baseline actually applies, and
refreshes the quadrature at the same points of the step as adana-slq does:
    refresh (before clipping, on v from steps < t)  ->  clip  ->  observe() (v from the clipped gradient)  ->  opt.step().
The probe never writes to a parameter, a gradient, the global RNG or the data stream (the refresh uses its own generator and the
step's last micro-batch), so the baseline's trajectory is unchanged.

Everything else is ADanaSLQ's: refresh schedule, Lanczos / Aitken / rejection, TF32 -> fp32 floor, slq_diag.npz (same keys as
an adana-slq / hybrid run: t, nodes, w, lam_max, N, S, teff, ...), checkpoint state.  The ratio is a diagnostic only: run with
s = 1, cap = 1 and recompute r = min{1, s_b B T_eff / N(Delta)} offline for any s_b or gamma0 from the saved nodes / weights.
"""
import torch

from .adana_slq import ADanaSLQ
from .dtensor_utils import local


class SLQProbe(ADanaSLQ):
    def __init__(self, params, gamma0, **slq_kwargs):
        # fresh group dicts: torch optimizers write their defaults into the dicts they are given, and the training optimizer's
        # groups (lr schedule, weight decay) must not be shared
        groups = [{"params": list(g["params"]), "param_names": list(g.get("param_names", [None] * len(g["params"])))}
                  for g in params]
        # the ratio is a diagnostic (s = 1, cap 1, one global ratio); no split statistics (mu = 1)
        slq_kwargs.update(s=1.0, cap=1.0, alloc="global", kprime=0.0)
        super().__init__(groups, lr=gamma0, weight_decay=0.0, **slq_kwargs)
        # Under FSDP2 the parameters are sharded DTensors: v is created sharded like them, observe() updates the local shards, and the
        # refresh runs on the trainer's shadow model (main.py sets probe.shadow_model), exactly as adana-slq's does.
        self.split_stats = False
        # Lanczos stops only on a bracket closed in absolute value: on AdamW trajectories at 36 heads the Gauss / Radau bracket
        # inverts early in training (negative gaps -1 to -2), which the signed test accepts after 8-16 steps.  adana-slq and the
        # hybrids keep the signed test.
        self.abs_gap = True                       # the trainer skips the split-half gradient copy

    @torch.no_grad()
    def observe(self):
        """One training step's worth of the estimator: ADana's log-time second moment from the current (clipped) gradient, and the
        step count.  Same arithmetic as ADanaSLQ / HybridSLQ.step (per-tensor step count, Delta_s = delta / (delta + s))."""
        self.t += 1
        for p in self.plist:
            if p.grad is None:
                continue
            st = self.state[p]
            if len(st) == 0:
                st["step"] = 0
                st["v"] = torch.zeros_like(p)
            st["step"] += 1
            Dm = self.delta / (self.delta + st["step"])
            g = local(p.grad)                          # this rank's shard under FSDP2 (the whole tensor otherwise)
            local(st["v"]).mul_(1 - Dm).addcmul_(g, g, value=Dm)
        self._compute_ratio(self.delta / (self.delta + self.t))

    def step(self, closure=None):
        raise RuntimeError("SLQProbe is a measurement; call observe(), not step()")

    @torch.no_grad()
    def prime_state(self):
        """Create the per-parameter state (step 0, v = 0, placed like the parameters) that a sharded checkpoint loads into; replaces
        optim/utils._prime_optimizer_state, which would call step()."""
        for p in self.plist:
            if len(self.state[p]) == 0:
                self.state[p]["step"] = 0
                self.state[p]["v"] = torch.zeros_like(p)

    def zero_grad(self, set_to_none=True):
        pass                                           # the training optimizer owns the gradients

    def _save_diag(self):
        # the hybrid's (version 0 / -1) names for the kernel, the budget and the ratio, so its loaders read probe runs unchanged.
        # v3_S is the budget at s = 1 (B_eff); the hybrid's v3_S carries its s_b
        self.last_refresh.update(v3_K=float(self.N), v3_S=float(self.S), v3_r=float(min(self.S / max(self.N, 1e-12), self.cap)))
        super()._save_diag()

    def refresh_message(self):
        lr_ = self.last_refresh
        return (f"[slq-probe] refresh t={lr_['t']}: m={lr_['m_used']:.0f} gap={lr_['gap']:.3f} lam_max={lr_['lam_max']:.3g} "
                f"T_eff={self.teff:.1f} N={self.N:.4g} S={self.S:.4g} ratio={min(self.S / max(self.N, 1e-12), self.cap):.3g} "
                f"({lr_['seconds']:.1f}s)")
