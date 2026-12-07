"""ADana-SLQ: ADana whose long-momentum coefficient is set by a measured stability budget instead of a hand schedule.

ADana (EMA form, log-time Delta_t = delta/(delta+t) for both moments):
    m <- (1-Delta_t) m + Delta_t g,   v <- (1-Delta_t) v + Delta_t g^2,
    theta <- theta - gamma(t) [ g + alpha(t) m ] / (sqrt(v) + eps)            (+ log-time weight decay)
with the hand-set alpha(t) = gamma_3_factor (1 + (1+t)^{1-kappa}).  In the sum-form of DANA (y = m / Delta_t),
alpha(t) = gamma_3 / (gamma_2 Delta_t) is the momentum AMPLIFICATION.  ADana-SLQ sets it per parameter tensor T:

    alpha_T(t) = min{ a_T S / N(Delta_t), cap } / Delta_t ,     S = s * B_eff * mu

  * N_T(Delta) = tr P_T f(H_z),  f(x) = g x/(g x + Delta): effective number of preconditioned curvature directions
    that the buffer integrates (H_z = r GN r, r = (sqrt(v)+eps)^{-1/2}, g = peak LR), from a stochastic Lanczos
    quadrature refreshed on a geometric schedule (slq_torch.py).  N = sum_T N_T.
  * s * B_eff: stochastic stability budget; B_eff = B_seq * T_eff (T_eff = effective independent tokens per sequence,
    measured by a sequence- vs token-split of the gradient noise).  The rule is (gamma_3/gamma_2) N <= s B_eff, a fixed
    fraction of the linear stability limit 2 B_eff.
  * mu = min{1, k'/B_noise}: signal-fraction multiplier.  The momentum-amplified noise floor is ~F (E + P*); keeping it
    below ~E/2 requires shrinking the budget with the signal fraction E/(E+P*), proxied by the gradient noise scale
    B_noise = tr C / |grad L|^2 = B |g1-g2|^2 / (4 <g1,g2>) from the two halves of each batch (sequence units).
    k' (sequences) is the open constant; k' <= 0 disables the multiplier.
  * a_T: allocation.  'global': a_T = 1 (same ratio for every tensor).  'waterfill': a_T = min{1, nu G_T / N_T} with
    sum_T a_T N_T = S, where G_T = |m_T|_z^2 - Delta^2 (N_T / B_eff) Temp / (2 g) is the buffer signal (buffer energy
    minus its noise part, Temp = tr C_z / tr H_z).  'independent': each tensor is its own stability problem with the
    FULL budget, ratio_T = min{S / N_T, cap} (no sharing; the total spent sum_T ratio_T N_T may exceed S and is logged
    against the linear limit 2 B_eff as slq/spent_over_limit).  s = inf gives every tensor the cap (Nesterov).
    'waterfill_v2': 'waterfill' with (i) N and N_T read off the Gauss rule (an upper bound on N at every Lanczos step;
    no Aitken extrapolation below it), (ii) every refresh adopted (no rejection), and (iii) budget left over once every
    tensor with positive signal is at the cap spread uniformly over the tensors without signal.
    'typed_v2': deterministic split, no buffer signal.  Group g (attn, mlp, lm_head, wte) gets the fixed fraction pi_g
    of the budget, spread over its tensors with a linear depth weight h(l) (1 at the first block, depth_ratio at the
    last): r_T = min{1, nu c_T}, c_T = pi_g h(l_T) / sum_{T' in g} h(l_T') N_T', sum_T r_T N_T = S.  Uncapped, group g
    spends exactly pi_g S; budget freed by capped tensors flows to the others in proportion to c_T.  Norms and other
    tiny tensors are held at the cap (as water-filling does).  Estimator as in waterfill_v2 (Gauss bound, no rejection).
Everything else (moments, weight decay, optional per-element SNR clip `clipsnr`) is ADana's.  The LR schedule multiplies
the whole update, so the ratio is computed at the peak LR.
"""
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .adana import ADana
from .slq_torch import GaussNewtonOperator, ShardedOperator, effective_tokens, slq
from .dtensor_utils import full, is_dtensor, local, materialize, release, sum_local_scalars


def _alloc_group(name):
    """Tensor type for 'typed' allocation: attn (qkv + attention output), mlp (in + out), vocab (embedding +
    unembedding), tiny (layer norms, QK-norms, biases, scalars)."""
    n = re.sub(r"^(module\.|_orig_mod\.)+", "", name)
    if "wte" in n or "lm_head" in n:
        return "vocab"
    parts = n.split(".")
    module = parts[-2] if len(parts) >= 2 else n
    if re.search(r"(^ln_|norm)", module) or n.endswith(".bias"):
        return "tiny"
    if ".attn." in n:
        return "attn"
    if ".mlp." in n:
        return "mlp"
    return "tiny"


def _alloc_group2(name):
    """Groups for 'typed_v2': as _alloc_group, with the vocabulary matrices split into wte and lm_head."""
    g = _alloc_group(name)
    if g == "vocab":
        return "wte" if "wte" in re.sub(r"^(module\.|_orig_mod\.)+", "", name) else "lm_head"
    return g


TYPE_FRAC_V1 = "attn=0.45,mlp=0.45,vocab=0.1,tiny=0"
TYPE_FRAC_V2 = "attn=0.21,mlp=0.50,lm_head=0.25,wte=0.04"     # water-filling's budget shares at 20-24 heads


def _tensor_type(name):
    """'transformer.h.3.attn.c_attn.weight' -> ('attn.c_attn.weight', 3); non-block tensors -> (name, -1)."""
    mt = re.search(r"\.h\.(\d+)\.", name)
    if mt is None:
        return name.replace("_orig_mod.", "").replace("module.", ""), -1
    return name[mt.end():], int(mt.group(1))


class ADanaSLQ(ADana):
    def __init__(self, params, lr=1.0, delta=8.0, epsilon=1e-8, weight_decay=0.0, clipsnr=None, wd_decaying=False,
                 wd_ts=1.0, s=0.25, kprime=0.0, cap=1.0, alloc="global", m_max=128, probes=1, slq_batch=8,
                 slq_eps=0.03, refresh_ratio=2.0, max_gap=100, teff="auto", batch_seqs=1, log_dir=None, seed=0,
                 gn_mode="jvp", first_refresh=4, aitken=None, gn_chunk=2, gn_cache=True,
                 type_frac=None, reject_gap=None, depth_ratio=0.6, slq_tf32=False, fp32_floor=0.0, refresh_sched=None,
                 aitken_strict=False, rsched_tstar=None, rsched_kappa=1.0, rsched_measure=False, delta_const=0.0):
        super().__init__(params, lr=lr, delta=delta, kappa=1.0, epsilon=epsilon, weight_decay=weight_decay,
                         clipsnr=clipsnr, wd_decaying=wd_decaying, wd_ts=wd_ts, gamma_3_factor=1.0, use_foreach=False)
        self.s, self.kprime, self.cap, self.alloc = float(s), float(kprime), float(cap), alloc
        # delta_const > 0: ADana's rate held at Delta = delta_const for both moments, the gain 1/Delta and the kernel K(Delta)
        # (an EMA of fixed window 1/delta_const, e.g. 0.01 = 'beta 0.99'); 0 = log time, Delta_t = delta / (delta + t)
        self.delta_const = float(delta_const)
        self.m_max, self.probes, self.slq_batch, self.slq_eps = int(m_max), int(probes), int(slq_batch), float(slq_eps)
        self.refresh_ratio, self.max_gap = float(refresh_ratio), int(max_gap)
        self.teff_mode = teff
        self.gn_mode = gn_mode
        self.gn_chunk, self.gn_cache = int(gn_chunk), bool(gn_cache)
        self.slq_tf32 = bool(slq_tf32)
        # with slq_tf32, a refresh runs in fp32 once theta*/(u lam_max) < fp32_floor (u = 2^-11, lam_max of the previous refresh,
        # theta* = Delta at the next refresh / g): below ~2 TF32 rounding of a product reaches the threshold (24h Enoki: 0/29
        # refreshes broke at >= 2, 22/26 at < 0.5).  0 = never.
        self.fp32_floor = float(fp32_floor)
        self.tf32_now, self.floor_ratio = self.slq_tf32, float("nan")
        # refresh_sched "r1@t1,r2@t2,...,rK": ratio r1 between refreshes until t1, r2 until t2, ..., rK after (default refresh_ratio)
        self.sched = []
        if refresh_sched:
            for part in refresh_sched.split(","):
                r_, _, t_ = part.partition("@")
                self.sched.append((float(r_), float(t_) if t_ else math.inf))
        self.aitken_strict = bool(aitken_strict)
        v2 = alloc in ("waterfill_v2", "typed_v2")
        self.aitken = (not v2) if aitken is None else bool(aitken)
        self.reject_gap = (-1.0 if v2 else 0.5) if reject_gap is None else float(reject_gap)
        self.leftover = alloc == "waterfill_v2"
        self.n_reject = 0
        self.teff = 1.0 if teff == "auto" else float(teff)
        self.batch_seqs = int(batch_seqs)
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self.gen = None
        self.seed = seed
        # flat parameter bookkeeping (optimizer order)
        self.plist, self.pnames = [], []
        for g in self.param_groups:
            names = g.get("param_names", [None] * len(g["params"]))
            for p, n in zip(g["params"], names):
                self.plist.append(p); self.pnames.append(n if n is not None else f"param{len(self.pnames)}")
        self.pidx = {id(p): i for i, p in enumerate(self.plist)}
        # typed allocation: fixed budget fractions per tensor type (normalized over the listed types)
        if type_frac is None:
            type_frac = TYPE_FRAC_V2 if alloc == "typed_v2" else TYPE_FRAC_V1
        fr = {k.strip(): float(v) for k, v in (kv.split("=") for kv in type_frac.split(",") if kv.strip())}
        if alloc == "typed_v2" and not set(fr) <= {"attn", "mlp", "lm_head", "wte"}:
            raise ValueError(f"typed_v2 fractions take keys attn, mlp, lm_head, wte (tiny is at the cap): {type_frac}")
        tot = sum(fr.values())
        self.type_frac = {k: v / tot for k, v in fr.items()} if tot > 0 else {}
        self.depth_ratio = float(depth_ratio)
        self._setup_blocks(self.pnames)
        self.t = 0                                  # completed optimizer steps
        self.next_refresh = max(1, int(first_refresh))
        self.q = None                               # quadrature: nodes (K,), w (K,), wT (K, L), trF, lam_max
        self.N = 0.0; self.S = 0.0; self.mu = 1.0; self.bnr = float("nan"); self.Delta = 1.0
        self.n_split = 0; self.spent = 0.0
        self.n_refresh = 0; self.refresh_seconds = 0.0; self.last_refresh = {}
        self.history = []
        # hand schedule for the ratio (replaces the SLQ rule): r(t) = min(cap, (t*/t)^kappa). With rsched_measure the SLQ
        # measurement still runs on its usual refresh schedule and N, NT, S (and the ratio the rule would apply) are computed and
        # logged as diagnostics only; the applied ratio is always the schedule's.
        self.rsched_tstar = None if rsched_tstar is None else float(rsched_tstar)
        self.rsched_kappa = float(rsched_kappa)
        self.rsched_measure = bool(rsched_measure)

    def _D(self, t):
        """ADana's rate at step t: delta / (delta + t) (log time), or the constant delta_const when it is set."""
        return self.delta_const if self.delta_const > 0 else self.delta / (self.delta + t)

    def _setup_blocks(self, bnames):
        """Per-block bookkeeping for the budget.  A block is one parameter tensor here; subclasses may split a tensor
        into several blocks (bnames then names the blocks, in the order of slq's block weights)."""
        L = len(bnames)
        self.bnames = list(bnames)
        types = [_tensor_type(n) for n in self.bnames]
        self.ttype = [t for t, _ in types]
        self.tlayer = [l for _, l in types]
        self.agroup = np.array([_alloc_group(n) for n in self.bnames])
        self.agroup2 = np.array([_alloc_group2(n) for n in self.bnames])
        nl = max(self.tlayer) + 1
        self.hdepth = np.array([1.0 - (1.0 - self.depth_ratio) * l / max(nl - 1, 1) if l >= 0 else 1.0
                                for l in self.tlayer])
        self.eX = np.zeros(L); self.eD = np.zeros(L); self.eDz = np.zeros(L)
        self.mz2 = np.zeros(L)                      # |m_T|^2 in z coordinates (last step)
        self.ratio = np.zeros(L); self.A = np.zeros(L); self.afrac = np.ones(L)
        self.NT = np.zeros(L); self.G = np.zeros(L)

    # ---------------------------------------------------------------- compiled update (ADana with alpha -> A_T)
    @staticmethod
    def _update_slq(p, grad, m, v, alpha, g2, A, schedule_factor, wd, step, epsilon: float, clipsnr: float,
                    wd_decaying: bool, wd_ts: float):
        m.lerp_(grad, alpha)
        v.mul_(1 - alpha).addcmul_(grad, grad, value=alpha)
        norm = 1.0 / torch.sqrt(v).add_(epsilon)
        if clipsnr is not None:
            mom = torch.sign(m) * torch.clamp(A * torch.abs(m) * norm, max=clipsnr)
        else:
            mom = A * m * norm
        p.add_((-g2) * (grad * norm + mom))
        if wd_decaying:
            wd_factor = -wd / (1 + step / wd_ts) * schedule_factor
        else:
            wd_factor = -wd * schedule_factor
        p.mul_(1 + wd_factor)
        mz2 = (m * m * norm).sum()
        return m, v, mz2

    def _get_compiled_fn(self, ndim):
        if ndim not in self._compiled_functions:
            self._compiled_functions[ndim] = torch.compile(self._update_slq, dynamic=False, fullgraph=False)
        return self._compiled_functions[ndim]

    # ---------------------------------------------------------------- the rule
    def scheduled_ratio(self, t):
        """r(t) = min(cap, (t*/t)^kappa): the cap up to t*, then a power-law decay with exponent kappa."""
        return min(self.cap, (self.rsched_tstar / max(float(t), 1.0)) ** self.rsched_kappa)

    def _compute_ratio(self, D):
        L = len(self.bnames)
        self.Delta = D
        if self.rsched_tstar is not None:
            if self.rsched_measure and self.q is not None:
                self._rule_ratio(D)                 # diagnostics: N, NT, S and the rule's ratio (overwritten below)
            self.ratio = np.full(L, self.scheduled_ratio(self.t))
            self.afrac = np.ones(L)
            self.A = self.ratio / D
            return
        self._rule_ratio(D)

    def _rule_ratio(self, D):
        """The SLQ rule: N(D), NT(D), the budget S and the ratio (self.ratio, self.afrac, self.spent, self.A)."""
        L = len(self.bnames)
        if self.q is None:
            self.ratio[:] = 0.0; self.A[:] = 0.0; self.afrac[:] = 1.0
            return
        g = self.lr
        th = np.maximum(self.q["nodes"], 0.0)
        f = g * th / (g * th + D)
        self.N = max(float(f @ self.q["w"]), 1e-12)
        self.NT = f @ self.q["wT"]
        NTc = np.maximum(self.NT, 1e-2)
        B_eff = self.batch_seqs * max(self.teff, 1.0)
        if self.kprime > 0 and self.n_split > 0 and self.eD.sum() > 0:
            self.bnr = 4.0 * max(self.eX.sum(), 0.0) / self.eD.sum()          # B / B_noise (sequences)
            self.mu = float(min(1.0, self.kprime * self.bnr / self.batch_seqs))
        else:
            self.bnr = 4.0 * max(self.eX.sum(), 0.0) / self.eD.sum() if self.eD.sum() > 0 else float("nan")
            self.mu = 1.0
        self.S = self.s * B_eff * self.mu
        if self.n_split > 0:
            # buffer signal: buffer energy minus its predicted noise part (buffer identity, global temperature)
            temp = (B_eff * self.eDz.sum() / 4.0) / max(self.q["trF"], 1e-30)
            noise = (NTc / B_eff) * temp / (2.0 * g)
            self.G = self.mz2 - D * D * noise
        if self.alloc == "typed":
            # typed water-filling: each type g (attn / mlp / vocab / tiny) gets a FIXED fraction pi_g of the budget; within
            # a type the budget is water-filled on the buffer signal G_T (tensors compared only with tensors of the same
            # type). Conservative: a tensor with G_T <= 0 (noise on the order of the signal, or no split statistics yet)
            # gets NO long momentum; only tensors with positive signal share their type's budget.
            ratio = np.zeros(L)
            for gname, pi in self.type_frac.items():
                m = self.agroup == gname
                if not m.any() or pi <= 0 or self.n_split == 0:
                    continue
                c = np.maximum(self.G[m], 0.0) / NTc[m]
                ratio[m] = self._waterfill(c, NTc[m], pi * self.S, zero_without_signal=True)
            self.ratio = np.minimum(ratio, self.cap)
            self.afrac = self.ratio * NTc / max(self.S, 1e-30)        # budget share actually spent per tensor
        elif self.alloc == "typed_v2":
            tiny = self.agroup2 == "tiny"
            c = np.zeros(L)
            for gname, pi in self.type_frac.items():
                m = self.agroup2 == gname
                if m.any() and pi > 0:
                    c[m] = pi * self.hdepth[m] / float(np.sum(self.hdepth[m] * NTc[m]))
            ratio = np.zeros(L)
            ratio[tiny] = 1.0
            budget = self.S - float(NTc[tiny].sum())
            if budget > 0 and (~tiny).any():
                ratio[~tiny] = self._waterfill(c[~tiny], NTc[~tiny], budget)
            self.ratio = np.minimum(ratio, self.cap)
            self.afrac = self.ratio * NTc / max(self.S, 1e-30)
        elif self.alloc in ("waterfill", "waterfill_v2") and self.n_split > 0:
            c = np.maximum(self.G, 0.0) / NTc
            a = self._waterfill(c, NTc, self.S, leftover=self.leftover)
            self.afrac = a
            self.ratio = np.minimum(a, self.cap)
        elif self.alloc == "independent":
            self.ratio = np.minimum(self.S / NTc, self.cap)
            self.afrac = self.ratio * NTc / max(self.S, 1e-30)
        elif self.alloc != "typed":
            self.afrac = np.ones(L)
            self.ratio = np.full(L, min(self.S / self.N, self.cap))
        self.spent = float(self.ratio @ np.maximum(self.NT, 0.0)) / (2.0 * B_eff)   # fraction of the linear limit used
        self.A = self.ratio / D

    @staticmethod
    def _waterfill(c, NTc, budget, zero_without_signal=False, leftover=False):
        """a_T = min{1, nu c_T} with sum_T a_T NTc_T = budget (bisection on nu).
        zero_without_signal=False (original 'waterfill'): all-ones if the budget covers every tensor, one uniform ratio if
        no tensor has positive signal.  zero_without_signal=True ('typed'): tensors with c_T = 0 always get 0; the tensors
        with positive signal get 1 if the budget covers them all.
        leftover=True: when every tensor with positive signal is at the cap and budget remains, spread the remainder
        uniformly over the tensors without signal (so the budget is always spent, as in the global rule)."""
        if zero_without_signal:
            pos = c > 0
            a = np.zeros(len(NTc))
            if not pos.any():
                return a
            if NTc[pos].sum() <= budget:
                a[pos] = 1.0
                return a
        elif NTc.sum() <= budget:
            return np.ones(len(NTc))
        elif c.sum() <= 0:
            return np.full(len(NTc), min(budget / NTc.sum(), 1.0))
        lo, hi = 0.0, 1e30
        for _ in range(200):
            mid = math.sqrt(max(lo, 1e-300) * hi)
            if np.sum(np.minimum(1.0, mid * c) * NTc) <= budget:
                lo = mid
            else:
                hi = mid
        a = np.minimum(1.0, lo * c)
        if leftover:
            rem = budget - float(a @ NTc)
            z = c <= 0
            if rem > 1e-9 * budget and z.any():
                a[z] = min(1.0, rem / NTc[z].sum())
        return a

    # ---------------------------------------------------------------- estimator inputs from the training loop
    @property
    def split_needed(self):
        """The rule reads the split-half statistics: the buffer signal G_T (waterfill, waterfill_v2, typed) or mu (k' > 0).
        Otherwise (global, independent or typed_v2 with k' = 0) they only feed the B / B_noise diagnostic."""
        return self.alloc in ("waterfill", "waterfill_v2", "typed") or self.kprime > 0

    @property
    def fsdp_split_ok(self):
        """Split-half statistics under FSDP2 (the trainer reduce-scatters the gradient at the middle micro-step as well): only
        through this class's set_split_stats, which works on local shards; subclasses with their own are not ported."""
        return type(self).set_split_stats is ADanaSLQ.set_split_stats

    @torch.no_grad()
    def set_split_stats(self, half, full):
        """half / full: per-parameter gradients accumulated over the first half / all micro-steps (averaged over ranks).
        g1 = 2 half and g2 = 2 (full - half) are the mean gradients of the two halves of the (global) batch.
        Under FSDP2 the gradients are sharded: the three sums per tensor are taken on the local shards and summed across ranks in
        one all-reduce (one device sync in all cases)."""
        L = len(self.plist)
        xg, dg, dz = np.zeros(L), np.zeros(L), np.zeros(L)
        idx, vals = [], []
        for i, (p, h, f) in enumerate(zip(self.plist, half, full)):
            if h is None or f is None:
                continue
            hl, fl = local(h).float(), local(f).float()
            g1 = 2.0 * hl; g2 = 2.0 * (fl - hl)
            d = g1 - g2
            dd = d * d
            st = self.state.get(p, {})
            dzi = (dd / (torch.sqrt(local(st["v"]).float()) + self.epsilon)).sum() if "v" in st else dd.sum()
            idx.append(i); vals += [(g1 * g2).sum(), dd.sum(), dzi]
        sums = sum_local_scalars(vals, any(is_dtensor(p) for p in self.plist))
        for k, i in enumerate(idx):
            xg[i], dg[i], dz[i] = sums[3 * k], sums[3 * k + 1], sums[3 * k + 2]
        self._accumulate_split(xg, dg, dz)

    def _accumulate_split(self, xg, dg, dz):
        """Running means of the per-block split-half statistics <g1, g2>, |g1 - g2|^2 and |g1 - g2|_{P^{-1}}^2."""
        rho = min(1.0, 3.0 / (self.t + 1.0))                  # window ~ t/3
        if self.n_split == 0:
            self.eX, self.eD, self.eDz = xg, dg, dz
        else:
            self.eX = (1 - rho) * self.eX + rho * xg
            self.eD = (1 - rho) * self.eD + rho * dg
            self.eDz = (1 - rho) * self.eDz + rho * dz
        self.n_split += 1

    def needs_refresh(self):
        if self.rsched_tstar is not None and not self.rsched_measure:
            return False                            # scheduled ratio without measurement
        return self.t >= self.next_refresh

    @torch.no_grad()
    def refresh(self, model, x, y):
        """Refresh the quadrature (and T_eff) on the first `slq_batch` sequences of (x, y), using the raw module.
        Matmuls run in full fp32 (TF32 off) unless slq_tf32: TF32 rounding in a non-diagonal R (rotations around a
        wide-range diagonal) perturbs R GN R by ~1e-3 lam_max, far above the threshold Delta/gamma, and breaks the
        quadrature (Enoki SOAP-DANA: N 2.8x too high, Gauss/Radau bracket open)."""
        self.floor_ratio = float("nan")
        lam_prev = self.last_refresh.get("lam_max", float("nan"))
        if self.slq_tf32 and self.fp32_floor > 0 and math.isfinite(lam_prev) and lam_prev > 0:
            theta = self._D(self._next_after(self.t) + 1) / (self.lr * getattr(self, "g0_mult", 1.0))
            self.floor_ratio = theta / (2.0 ** -11 * lam_prev)
        self.tf32_now = self.slq_tf32 and not self.floor_ratio < self.fp32_floor
        prev = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = self.tf32_now
        cuda = x.is_cuda
        if cuda:                                    # the refresh's own peak memory (training steps after it record theirs again)
            torch.cuda.reset_peak_memory_stats(x.device)
        try:
            self._refresh(model, x, y)
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev
        if cuda:
            self.last_refresh["peak_gib"] = torch.cuda.max_memory_allocated(x.device) / 2 ** 30

    def _refresh(self, model, x, y):
        t0 = time.time()
        if self.gen is None:
            # same probes on every rank (the Lanczos is replicated; products are averaged across ranks)
            self.gen = torch.Generator(device=x.device); self.gen.manual_seed(1234)
            if getattr(self, "_gen_state", None) is not None:   # resumed run: continue the probe stream
                self.gen.set_state(self._gen_state); self._gen_state = None
        names_by_id = {id(p): n for n, p in model.named_parameters()}
        names = [names_by_id[id(p)] for p in self.plist]
        xb, yb = x[: self.slq_batch], y[: self.slq_batch]
        was_training = model.training
        model.eval()
        # Under FSDP2 the parameters are sharded DTensors, which functional_call / torch.func.jvp cannot use.  The trainer gives the
        # optimizer an unwrapped copy of the architecture built on the meta device (shadow_model); for the length of the refresh it
        # holds the full fp32 weights (gathered once: the weights do not change during a refresh), and the Gauss-Newton products,
        # the Lanczos recurrence and T_eff run on it exactly as under DDP (full-size vectors, products averaged across ranks).
        shadow = None
        if any(is_dtensor(p) for p in self.plist):
            shadow = getattr(self, "shadow_model", None)
            if shadow is None:
                raise RuntimeError("adana-slq under FSDP needs opt.shadow_model (an unwrapped copy of the model on the meta device)")
            sp = materialize(shadow, model)
            shadow.eval()
            op_model, pl = shadow, [sp[n] for n in names]
        else:
            op_model, pl = model, self.plist
        if shadow is not None and os.environ.get("ADANA_SLQ_REPLICATED") != "1":
            # sharded recurrence: the Lanczos vectors and r are DTensors sharded like the parameters (1 / world of the memory);
            # each product gathers r u, runs on the full weights and this rank's sequences, and is reduce-scattered back
            op = ShardedOperator(GaussNewtonOperator(op_model, names, pl, xb, yb, r=None, mode=self.gn_mode, chunk=self.gn_chunk,
                                                     cache=self.gn_cache, reduce=False), self.plist, self._slq_r(sharded=True))
            vecs = self.plist
        else:
            op = GaussNewtonOperator(op_model, names, pl, xb, yb, r=self._slq_r(), mode=self.gn_mode,
                                     chunk=self.gn_chunk, cache=self.gn_cache)
            vecs = pl
        D_now = self._D(self.t + 1)
        D_next = self._D(self._next_after(self.t) + 1)
        if shadow is not None and os.environ.get("ADANA_SLQ_COMPARE") == "1":
            # diagnostic: the replicated recurrence on the same weights, curvature batch and probe, before the sharded one
            g_state = self.gen.get_state()
            op_r = GaussNewtonOperator(op_model, names, pl, xb, yb, r=self._slq_r(), mode=self.gn_mode, chunk=self.gn_chunk,
                                       cache=self.gn_cache)
            res_r = slq(op_r, pl, m_max=self.m_max, probes=self.probes, eps=self.slq_eps, g=self.lr, D_check=[D_now, D_next],
                        generator=self.gen, splits=self._slq_splits(), aitken_strict=self.aitken_strict)
            del op_r
            self.gen.set_state(g_state)
        res = slq(op, vecs, m_max=self.m_max, probes=self.probes, eps=self.slq_eps, g=self.lr,
                  D_check=[D_now, D_next], generator=self.gen, splits=self._slq_splits(), aitken_strict=self.aitken_strict,
                  abs_gap=getattr(self, "abs_gap", False))
        if shadow is not None and os.environ.get("ADANA_SLQ_COMPARE") == "1" and (not dist.is_initialized() or dist.get_rank() == 0):
            gq = self.lr * getattr(self, "g0_mult", 1.0)
            Nq = lambda rr: float(np.sum(rr["weights"].reshape(-1) * gq * np.maximum(rr["nodes"].reshape(-1), 0)
                                         / (gq * np.maximum(rr["nodes"].reshape(-1), 0) + D_now)))
            top3 = lambda rr: [float(f"{x:.4g}") for x in np.sort(rr["nodes"].reshape(-1))[::-1][:3]]
            print(f"[slq-compare] t={self.t}: N(Delta_t) replicated {Nq(res_r):.6g} sharded {Nq(res):.6g} "
                  f"(ratio {Nq(res) / max(Nq(res_r), 1e-30):.6f}); m {int(res_r['m_used'].mean())}/{int(res['m_used'].mean())}; "
                  f"lam_max {res_r['lam_max']:.6g}/{res['lam_max']:.6g}; top nodes rep {top3(res_r)} "
                  f"shard {top3(res)}", flush=True)
            del res_r
        K = res["nodes"].size
        nodes = res["nodes"].reshape(K)
        w = res["weights"].reshape(K)
        wT = res["block"].reshape(K, -1)
        # without Aitken (waterfill_v2) N and every N_T are read off the Gauss rule, an upper bound on N at any m
        # (conservative); the Aitken correction extrapolates below it.
        corr = float(np.mean(res["aitken"])) if self.aitken else 1.0
        # reject_gap < 0 (waterfill_v2): always adopt the fresh quadrature.  Rejecting a non-converged refresh replaces a
        # certified bound on the current operator by the previous quadrature, which bounds nothing at the new point.
        gaps = np.abs(res["gap"]) if getattr(self, "abs_gap", False) else res["gap"]
        accepted = (self.reject_gap < 0 or bool(np.all(res["converged"]))
                    or float(np.nanmax(gaps)) <= self.reject_gap)
        if accepted:
            self.q = dict(nodes=nodes, w=w * corr, wT=wT * corr, trF=float(np.sum(w * np.maximum(nodes, 0.0))),
                          lam_max=res["lam_max"])
        else:
            self.n_reject += 1
        te_new = float("nan")
        if self.teff_mode == "auto":
            with torch.enable_grad():
                te_new, _, _ = effective_tokens(op_model, pl, xb, yb, generator=self.gen)
            if dist.is_available() and dist.is_initialized():
                tt = torch.tensor([te_new], device=x.device, dtype=torch.float64); dist.all_reduce(tt)
                te_new = float(tt) / dist.get_world_size()
            te_new = float(np.clip(te_new, 1.0, yb.shape[1]))
            self.teff = te_new if self.n_refresh == 0 else math.sqrt(self.teff * te_new)
        del op, vecs
        if shadow is not None:
            del pl, sp
            release(shadow)
        if was_training:
            model.train()
        dt = time.time() - t0
        self.n_refresh += 1; self.refresh_seconds += dt
        self.last_refresh = dict(t=self.t, m_used=float(res["m_used"].mean()), gap=float(np.nanmax(res["gap"])),
                                 aitken=corr, accepted=float(accepted), rejects=float(self.n_reject),
                                 N_hi=float(np.mean(res["N_hi"][:, 0])) if res["N_hi"].size else float("nan"),
                                 N_lo=float(np.mean(res["N_lo"][:, 0])) if res["N_lo"].size else float("nan"),
                                 lam_max=res["lam_max"], trF=float(np.sum(w * np.maximum(nodes, 0.0))),
                                 teff_raw=te_new, seconds=dt, tf32=float(self.tf32_now), floor_ratio=self.floor_ratio,
                                 peak_gib=float("nan"))            # set by refresh() once the refresh has finished
        self.next_refresh = self._next_after(self.t)
        self._compute_ratio(self._D(self.t + 1))
        if self.q is not None:
            self._save_diag()

    def _slq_r(self, sharded=False):
        """r = P^{-1/2} per tensor (the z coordinates of the quadrature): Adam's diagonal (sqrt(v) + eps)^{-1/2}.
        sharded: placed like the parameters (DTensors under FSDP2, for the sharded recurrence); otherwise full tensors (v gathered
        under FSDP2) for full-size vectors."""
        r = []
        for p in self.plist:
            st = self.state.get(p, {})
            if sharded:
                r.append((torch.sqrt(st["v"]) + self.epsilon).rsqrt() if "v" in st else torch.ones_like(p))
            else:
                r.append((torch.sqrt(full(st["v"])) + self.epsilon).rsqrt() if "v" in st
                         else torch.ones(p.shape, device=p.device, dtype=p.dtype))
        return r

    def _slq_splits(self):
        return None                                 # one block per tensor

    def _next_after(self, t):
        ratio = next((r_ for r_, until in self.sched if t < until), self.refresh_ratio)
        return max(t + 1, min(int(math.ceil(t * ratio)), t + self.max_gap))

    # ---------------------------------------------------------------- checkpointing
    # The estimator lives in plain attributes (step count t, next refresh, quadrature q, T_eff, split statistics, ratio, history of
    # slq_diag.npz, and the subclasses' rule state: rho-hat, tau, g0_mult, wave state, ...), which torch's Optimizer.state_dict()
    # does not see: a resumed run would restart the estimator at t = 0 (r = 0 until the first refresh, refreshes on the early
    # schedule).  state_dict() adds every such attribute under "slq_extra" (tensors moved to the CPU) plus the probe generator's
    # state; load_state_dict() restores them.  Excluded: torch's own fields, parameter references, compiled functions, log_dir.
    # Under FSDP the checkpoint goes through torch.distributed.checkpoint, whose get/set_optimizer_state_dict keep only "state" and
    # "param_groups": the estimator state is then written separately (extra_state_dict(), rank 0, in meta.pt) and restored with
    # load_extra_state_dict() after the sharded state (optim/utils.py).  It is the same on every rank (all its inputs are
    # all-reduced), so rank 0's copy is the state of every rank.
    _EXTRA_SKIP = {"state", "param_groups", "defaults", "plist", "pidx", "gen", "log_dir", "_compiled_functions", "_gen_state",
                   "shadow_model", "_extra_elsewhere"}

    @staticmethod
    def _map_tensors(x, fn):
        if torch.is_tensor(x):
            return fn(x)
        if isinstance(x, dict):
            return {k: ADanaSLQ._map_tensors(v, fn) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return type(x)(ADanaSLQ._map_tensors(v, fn) for v in x)
        return x

    def extra_state_dict(self):
        """The estimator state that Optimizer.state_dict() does not see (see above), on the CPU."""
        def cpu(t):
            if is_dtensor(t):   # a sharded tensor saved from one rank would silently keep one shard
                raise TypeError("adana-slq: a DTensor in the estimator state cannot be checkpointed from one rank")
            return t.detach().cpu().clone()
        extra = {}
        for k, v in self.__dict__.items():
            if k in self._EXTRA_SKIP or k.startswith(("_optimizer", "_warned", "_zero_grad", "_patched")) or callable(v):
                continue
            try:
                extra[k] = self._map_tensors(v, cpu)
            except TypeError as e:
                raise TypeError(f"{e} (attribute {k!r})") from None
        return {"slq_extra": extra, "slq_gen_state": self.gen.get_state() if self.gen is not None else getattr(self, "_gen_state", None)}

    def load_extra_state_dict(self, sd):
        self.__dict__.pop("_extra_elsewhere", None)
        extra, gen_state = sd.get("slq_extra"), sd.get("slq_gen_state")
        if extra is None:
            print("[adana-slq] checkpoint has no estimator state (saved before 2026-11-11): the estimator restarts at t = 0")
            return
        dev = self.plist[0].device if self.plist else torch.device("cpu")
        for k, v in extra.items():
            setattr(self, k, self._map_tensors(v, lambda t: t.to(dev)))
        self._gen_state = gen_state                     # applied when _refresh creates the generator on the batch's device
        self.gen = None

    def state_dict(self):
        sd = super().state_dict()
        if getattr(self, "_extra_elsewhere", False):    # FSDP: written separately by optim/utils.save_checkpoint
            return sd
        sd.update(self.extra_state_dict())
        return sd

    def load_state_dict(self, state_dict):
        state_dict = dict(state_dict)
        extra = {k: state_dict.pop(k, None) for k in ("slq_extra", "slq_gen_state")}
        super().load_state_dict(state_dict)
        if getattr(self, "_extra_elsewhere", False):    # FSDP: restored by optim/utils.load_checkpoint after this call
            return
        self.load_extra_state_dict(extra)

    # ---------------------------------------------------------------- step
    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.t += 1
        D = self._D(self.t)
        self._compute_ratio(D)
        A_by_param = {id(p): self.A[i] for i, p in enumerate(self.plist)}
        for group in self.param_groups:
            g2 = group["lr"]
            schedule_factor = group["lr"] / self.lr
            wd = group["weight_decay"]
            eps = group["epsilon"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                state["step"] += 1
                step = state["step"]
                dev = p.device
                # the update is elementwise, so under FSDP2 it runs on this rank's shards (plain tensors, in place: the compiled
                # function never sees a DTensor) and mz2 is this rank's part of |m_T|_z^2, summed across ranks below
                pl_, gl, ml, vl = local(p), local(p.grad), local(state["m"]), local(state["v"])
                fn = self._get_compiled_fn(pl_.shape)
                _, _, mz2 = fn(pl_, gl, ml, vl,
                               torch.tensor(self._D(step), device=dev, dtype=torch.float32),
                               torch.tensor(g2, device=dev, dtype=torch.float32),
                               torch.tensor(A_by_param[id(p)], device=dev, dtype=torch.float32),
                               torch.tensor(schedule_factor, device=dev, dtype=torch.float32),
                               torch.tensor(wd, device=dev, dtype=torch.float32),
                               torch.tensor(step, device=dev, dtype=torch.float32),
                               eps, self.clipsnr, self.wd_decaying, self.wd_ts)
                state["mz2"] = mz2
        idx = [i for i, p in enumerate(self.plist) if "mz2" in self.state.get(p, {})]
        sharded = any(is_dtensor(p) for p in self.plist)
        for i, v in zip(idx, sum_local_scalars([self.state[self.plist[i]]["mz2"] for i in idx], sharded)):
            self.mz2[i] = v
        return loss

    # ---------------------------------------------------------------- logging
    def diagnostics(self):
        logs = {
            "slq/Delta": self.Delta, "slq/N": self.N, "slq/S_budget": self.S, "slq/mu": self.mu,
            "slq/B_over_Bnoise": self.bnr, "slq/T_eff": self.teff, "slq/B_eff": self.batch_seqs * max(self.teff, 1.0),
            "slq/ratio_global": min(self.S / max(self.N, 1e-12), self.cap) if self.q is not None else 0.0,
            "slq/A_mean": float(np.mean(self.A)), "slq/A_max": float(np.max(self.A)),
            "slq/ratio_mean": float(np.mean(self.ratio)), "slq/ratio_max": float(np.max(self.ratio)),
            "slq/spent_over_limit": self.spent,
            "slq/refreshes": self.n_refresh, "slq/refresh_seconds": self.refresh_seconds,
        }
        for k, v in self.last_refresh.items():
            logs[f"slq/last_{k}"] = v
        wN = np.maximum(self.NT, 0.0)
        for ty in sorted(set(self.ttype)):
            idx = [i for i, t in enumerate(self.ttype) if t == ty]
            key = ty.replace(".weight", "").replace("transformer.", "")
            logs[f"slq_type/ratio/{key}"] = float(np.mean(self.ratio[idx]))
            logs[f"slq_type/A/{key}"] = float(np.mean(self.A[idx]))
            logs[f"slq_type/afrac/{key}"] = float(np.mean(self.afrac[idx]))
            logs[f"slq_type/N_T/{key}"] = float(np.sum(wN[idx]))
            logs[f"slq_type/G_T/{key}"] = float(np.sum(self.G[idx]))
        logs["slq/refresh_rejects"] = self.n_reject
        for gname in ("attn", "mlp", "vocab", "tiny"):
            m = self.agroup == gname
            if m.any():
                logs[f"slq_group/ratio/{gname}"] = float(np.mean(self.ratio[m]))
                logs[f"slq_group/A/{gname}"] = float(np.mean(self.A[m]))
                logs[f"slq_group/N/{gname}"] = float(np.sum(wN[m]))
                logs[f"slq_group/budget_share/{gname}"] = float(np.sum(self.ratio[m] * wN[m]) / max(self.S, 1e-30))
        for gname in ("lm_head", "wte"):
            m = self.agroup2 == gname
            if m.any():
                logs[f"slq_group/budget_share/{gname}"] = float(np.sum(self.ratio[m] * wN[m]) / max(self.S, 1e-30))
        for layer in sorted(set(l for l in self.tlayer if l >= 0)):
            idx = [i for i, l in enumerate(self.tlayer) if l == layer]
            logs[f"slq_layer/ratio/{layer}"] = float(np.mean(self.ratio[idx]))
            logs[f"slq_layer/N_T/{layer}"] = float(np.sum(wN[idx]))
            logs[f"slq_layer/budget_share/{layer}"] = float(np.sum(self.ratio[idx] * wN[idx]) / max(self.S, 1e-30))
        return logs

    def _save_diag(self):
        if self.log_dir is None or (dist.is_available() and dist.is_initialized() and dist.get_rank() != 0):
            return
        self.history.append(dict(t=self.t, NT=self.NT.copy(), ratio=self.ratio.copy(), A=self.A.copy(),
                                 afrac=self.afrac.copy(), G=self.G.copy(), N=self.N, S=self.S, spent=self.spent, mu=self.mu, bnr=self.bnr,
                                 teff=self.teff, nodes=self.q["nodes"].copy(), w=self.q["w"].copy(),
                                 lam_max=self.q["lam_max"], **{k: v for k, v in self.last_refresh.items() if k not in ("t", "lam_max")}))
        out = {"names": np.array(self.bnames)}
        for k in self.history[0]:
            vals = [h.get(k, float("nan")) for h in self.history]      # keys added in later versions: NaN in older rows
            try:
                out[k] = np.array(vals)
            except ValueError:
                out[k] = np.array(vals, dtype=object)
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self.log_dir / "slq_diag.npz", **out)
        except Exception as e:  # never kill training over diagnostics
            print(f"[adana-slq] could not save diagnostics: {e}")
