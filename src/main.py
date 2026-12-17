import argparse
import copy
import inspect
import json
import os
import random
import sys
from pathlib import Path
import numpy as np
import torch
import wandb
import torch.distributed as dist
import config
import distributed
from data.utils import DataReader, MultiFileDataReader, get_dataset
from models.utils import get_model
from optim.adafactor import Adafactor
from optim.ademamix import AdEMAMix
from optim.adopt import ADOPT
from optim.base import train
from optim.slq_probe import SLQProbe
from optim.lamb import Lamb
from optim.lion import Lion
from optim.mars import MARS
from optim.muon import CombinedScheduler, DistributedMuon, Muon
from optim.manau import Manau
from optim.prodigy import Prodigy
from optim.schedule import cos_inf_schedule, wsd_schedule, powerlaw_schedule_with_warmup
from optim.schedulefree import AdamWScheduleFree, SGDScheduleFree
from optim.sign import Signum
from optim.soap import SOAP
from optim.sophia import SophiaG
from optim.adana import ADana
from optim.adana_slq import ADanaSLQ
from optim.soap_dana_slq import SOAPDanaSLQ
from optim.muon_dana_slq import MuonDanaSLQ
from optim.muon_dana_f2g import MuonDanaF2G
from optim.hybrid_slq import HybridSLQ
from optim.hybrid_v3 import HybridV3
from optim.dana_star_mk4 import DANA_STAR_MK4
from optim.adamw_decaying_wd import AdamWDecayingWD
from optim.ademamix_decaying_wd import AdEMAMix_DecayingWD


def get_args():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument(
        "--config_format", default="base", choices=config.registered_formats()
    )

    args, rem_args = parser.parse_known_args()

    final_args = config.parse_args_with_format(
        format=args.config_format, base_parser=parser, args=rem_args, namespace=args
    )

    # Apply scaling rule (auto-computes dimensions, LR, iterations from --heads)
    from config.scaling import apply_scaling_rule
    apply_scaling_rule(args)

    # Validate tensor parallelism settings
    if args.tp_size > 1:
        if args.distributed_backend != "fsdp":
            raise ValueError(
                f"--tp_size > 1 requires --distributed_backend fsdp, "
                f"got '{args.distributed_backend}'"
            )
        if args.moe:
            raise ValueError(
                "--tp_size > 1 is not supported with --moe (MoE + TP not yet implemented)"
            )

    # Use provided beta3 if given, otherwise compute it
    if args.adema_beta3 is None:
        args.adema_beta3 = 1 - args.delta / args.iterations
    args.adema_alpha = args.iterations ** (1 - args.kappa)

    return final_args, parser


def slq_kwargs(args):
    """Budget / estimator options shared by the SLQ optimizers (adana-slq, soap-dana-slq, the hybrids) and the SLQ probe."""
    return dict(
        s=args.slq_s, kprime=args.slq_kprime, cap=args.slq_cap, alloc=args.slq_alloc,
        m_max=args.slq_m, probes=args.slq_probes, slq_batch=args.slq_batch, slq_eps=args.slq_eps,
        refresh_ratio=args.slq_refresh_ratio,
        max_gap=(args.slq_max_gap if args.slq_max_gap > 0 else max(50, args.iterations // 8)),
        first_refresh=args.slq_first_refresh, aitken=args.slq_aitken,
        gn_chunk=args.slq_chunk, gn_cache=not args.slq_no_cache, type_frac=args.slq_type_frac,
        reject_gap=args.slq_reject_gap, depth_ratio=args.slq_depth_ratio,
        teff=args.slq_teff, gn_mode=args.slq_gn, batch_seqs=args.batch_size * args.acc_steps * getattr(args, "world_size", 1),
        slq_tf32=args.slq_tf32, fp32_floor=args.slq_fp32_floor, refresh_sched=args.slq_refresh_sched,
        aitken_strict=args.slq_aitken_strict, delta_const=args.slq_delta_const,
    )


def build_optimizer(args, model, group_specs):
    """Build optimizer from args using a registry pattern."""
    def slq_kw():
        return slq_kwargs(args)
    if args.slq_delta_const > 0 and args.opt in ("muon-dana-slq", "muon-dana-f2g", "soap-dana-slq"):
        raise ValueError(f"--slq_delta_const: {args.opt} computes its own log-time rate (supported: adana-slq, hybrid-slq, hybrid-v3)")

    def _adamw():
        device_type = "cuda" if "cuda" in args.device else "cpu"
        # Fused Adam can't handle mixed-mesh DTensors from TP+FSDP composition.
        use_fused = (device_type == "cuda") and (
            "fused" in inspect.signature(torch.optim.AdamW).parameters
        ) and getattr(args, "tp_size", 1) <= 1
        print(f"using fused AdamW: {use_fused}")
        extra_args = dict(fused=True) if use_fused else dict()
        return torch.optim.AdamW(
            group_specs, lr=args.lr, betas=(args.beta1, args.beta2),
            weight_decay=args.weight_decay, **extra_args,
        )

    def _sgd():
        return torch.optim.SGD(
            group_specs, lr=args.lr, momentum=args.momentum,
            weight_decay=args.weight_decay, nesterov=args.nesterov,
        )

    def _muon():
        param_list = (
            list(model.parameters())
            if args.distributed_backend is None
            else list(model.module.parameters())
        )
        return Muon(
            muon_params=param_list, lr=args.muon_lr_factor,
            momentum=args.momentum, nesterov=args.nesterov,
            ns_steps=args.muon_ns_steps, adamw_params=None,
            adamw_lr=args.lr, adamw_betas=(args.beta1, args.beta2),
            adamw_eps=1e-8, adamw_wd=args.weight_decay,
        )

    OPTIMIZER_REGISTRY = {
        "adamw": _adamw,
        "sgd": _sgd,
        "muon": _muon,
        "d-muon": lambda: DistributedMuon(
            group_specs, lr=args.lr, momentum=args.momentum,
            nesterov=args.nesterov, ns_steps=args.muon_ns_steps,
            adamw_betas=(args.beta1, args.beta2), adamw_eps=1e-8,
            weight_decay=args.weight_decay,
        ),
        "manau": lambda: Manau(
            group_specs, lr=args.lr, weight_decay=args.weight_decay,
            matched_adamw_rms=getattr(args, 'matched_adamw_rms', 0.2),
            momentum=args.momentum, nesterov=args.nesterov,
            ns_steps=args.muon_ns_steps,
            dana_momentum=getattr(args, 'dana_momentum', False),
            delta=args.delta, kappa=args.kappa, mk4A=args.mk4A,
            mk4B=args.mk4B, clipsnr=args.clipsnr, epsilon=1e-8,
            weight_time=args.weight_time, wd_decaying=args.wd_decaying,
            wd_ts=args.wd_ts,
        ),
        "soap": lambda: SOAP(
            group_specs, lr=args.lr, betas=(args.beta1, args.beta2),
            shampoo_beta=args.shampoo_beta, weight_decay=args.weight_decay,
            precondition_frequency=args.precondition_frequency,
            max_precond_dim=args.max_precond_dim, merge_dims=args.merge_dims,
            precondition_1d=args.precondition_1d,
            normalize_grads=args.normalize_grads,
            data_format=args.soap_data_format, correct_bias=args.correct_bias,
        ),
        "ademamix": lambda: AdEMAMix(
            group_specs, lr=args.lr,
            betas=(args.beta1, args.beta2, args.adema_beta3),
            alpha=args.adema_alpha, beta3_warmup=args.adema_beta3_warmup,
            alpha_warmup=args.adema_alpha_warmup,
            weight_decay=args.weight_decay,
            gamma_3_factor=args.gamma_3_factor,
        ),
        "ademamix-decaying-wd": lambda: AdEMAMix_DecayingWD(
            group_specs, lr=args.lr,
            betas=(args.beta1, args.beta2, args.adema_beta3),
            alpha=args.adema_alpha, beta3_warmup=args.adema_beta3_warmup,
            alpha_warmup=args.adema_alpha_warmup,
            weight_decay=args.weight_decay,
            gamma_3_factor=args.gamma_3_factor,
            wd_decaying=args.wd_decaying, wd_ts=args.wd_ts,
        ),
        "lion": lambda: Lion(
            group_specs, lr=args.lr, betas=(args.beta1, args.beta2),
            weight_decay=args.weight_decay,
        ),
        "sf-adamw": lambda: AdamWScheduleFree(
            group_specs, lr=args.lr, betas=(args.beta1, args.beta2),
            weight_decay=args.weight_decay, warmup_steps=args.warmup_steps,
            r=args.schedulefree_r, weight_lr_power=args.weight_lr_power,
        ),
        "sf-sgd": lambda: SGDScheduleFree(
            group_specs, lr=args.lr, momentum=args.momentum,
            weight_decay=args.weight_decay, warmup_steps=args.warmup_steps,
            r=args.schedulefree_r, weight_lr_power=args.weight_lr_power,
        ),
        "signsgd": lambda: Signum(
            group_specs, lr=args.lr, momentum=0.0,
            dampening=args.dampening, weight_decay=args.weight_decay,
            nesterov=args.nesterov, sign_update=True,
        ),
        "signum": lambda: Signum(
            group_specs, lr=args.lr, momentum=args.momentum,
            weight_decay=args.weight_decay, dampening=args.dampening,
            nesterov=args.nesterov, sign_update=True,
        ),
        "prodigy": lambda: Prodigy(
            group_specs, lr=args.lr, betas=(args.beta1, args.beta2),
            beta3=args.prodigy_beta3, weight_decay=args.weight_decay,
            decouple=args.prodigy_decouple,
            use_bias_correction=args.prodigy_use_bias_correction,
            safeguard_warmup=args.prodigy_safeguard_warmup,
            fsdp_in_use=args.prodigy_fsdp_in_use,
        ),
        "sophiag": lambda: SophiaG(
            group_specs, lr=args.lr, betas=(args.beta1, args.beta2),
            weight_decay=args.weight_decay, rho=args.sophia_rho,
        ),
        "adopt": lambda: ADOPT(
            group_specs, lr=args.lr, betas=(args.beta1, args.beta2),
            eps=args.adopt_eps, weight_decay=args.weight_decay,
            decouple=args.adopt_decouple,
        ),
        "mars": lambda: MARS(
            group_specs, lr=args.mars_lr,
            betas=(args.mars_beta1, args.mars_beta2),
            weight_decay=args.weight_decay, amsgrad=False,
            gamma=args.mars_vr_gamma, is_approx=args.mars_is_approx,
            mars_type=args.mars_type, optimize_1d=False,
            lr_1d=args.lr, betas_1d=(args.beta1, args.beta2),
            weight_decay_1d=0.1,
        ),
        "adafactor": lambda: Adafactor(
            group_specs, lr=args.lr,
            decay_rate=args.adafactor_decay_rate, beta1=args.beta1,
            clip_threshold=1.0, weight_decay=args.weight_decay,
        ),
        "lamb": lambda: Lamb(
            group_specs, lr=args.lr, betas=(args.beta1, args.beta2),
            weight_decay=args.weight_decay, adam=False,
            bias_correction=args.lamb_use_bias_correction,
        ),
        # ADana family (no tau buffer)
        "adana": lambda: ADana(
            group_specs, lr=args.lr, delta=args.delta, kappa=args.kappa,
            weight_decay=args.weight_decay, clipsnr=None,
            wd_decaying=args.wd_decaying, wd_ts=args.wd_ts,
            gamma_3_factor=args.gamma_3_factor,
        ),
        "dana-mk4": lambda: ADana(
            group_specs, lr=args.lr, delta=args.delta, kappa=args.kappa,
            weight_decay=args.weight_decay, clipsnr=args.clipsnr,
            wd_decaying=args.wd_decaying, wd_ts=args.wd_ts,
            gamma_3_factor=args.gamma_3_factor,
        ),
        # ADana with the long-momentum amplification set by the SLQ stability budget (see src/optim/adana_slq.py)
        "adana-slq": lambda: ADanaSLQ(
            group_specs, lr=args.lr, delta=args.delta,
            weight_decay=args.weight_decay, clipsnr=(args.clipsnr if args.slq_clipsnr else None),
            wd_decaying=args.wd_decaying, wd_ts=args.wd_ts, **slq_kw(),
            rsched_tstar=(args.slq_rsched_tstar * args.iterations if args.slq_rsched_tstar is not None else None),
            rsched_kappa=args.slq_rsched_kappa,
            rsched_measure=args.slq_rsched_measure,
        ),
        # momentum-free Muon (d-muon's update) as the stochastic gradient, with SLQ-budgeted DANA momentum on top
        # (see src/optim/muon_dana_slq.py)
        "muon-dana-slq": lambda: MuonDanaSLQ(
            group_specs, lr=args.lr, delta=args.delta, weight_decay=args.weight_decay,
            wd_decaying=args.wd_decaying, wd_ts=args.wd_ts, beta2=args.beta2, ns_steps=args.muon_ns_steps,
            matched_rms=args.matched_adamw_rms, polar_floor=args.slq_polar_floor, **slq_kw(),
        ),
        # SLQ-ADana with d-muon's step as the plain term of the hidden matrices (src/optim/hybrid_slq.py)
        "hybrid-slq": lambda: HybridSLQ(
            group_specs, lr=args.lr, msign_lr=args.hyb_msign_lr, beta=args.hyb_beta, va=args.hyb_va, delta=args.delta,
            weight_decay=args.weight_decay, wd_decaying=args.wd_decaying, wd_ts=args.wd_ts, ns_steps=args.muon_ns_steps,
            matched_rms=args.matched_adamw_rms, plain=args.hyb_plain, adam_betas=(args.beta1, args.beta2),
            cyc=args.hyb_cyc, cyc_T=args.iterations, small_off=args.hyb_small_off, g0_rule=args.hyb_g0_rule,
            g0_tau=args.hyb_g0_tau, g0_tmax=args.hyb_g0_tmax, g0_max=args.hyb_g0_max, subset=args.hyb_subset, sketch=args.hyb_sketch, **slq_kw(),
            rsched_tstar=(args.slq_rsched_tstar * args.iterations if args.slq_rsched_tstar is not None else None),
            rsched_kappa=args.slq_rsched_kappa,
            rsched_measure=args.slq_rsched_measure,
        ),
        # the ladder study's version-3 hybrid: measured projected excess fraction, one global ratio (src/optim/hybrid_v3.py)
        "hybrid-v3": lambda: HybridV3(
            group_specs, lr=args.lr, msign_lr=args.hyb_msign_lr, beta=args.hyb_beta, va=args.hyb_va, delta=args.delta,
            weight_decay=args.weight_decay, wd_decaying=args.wd_decaying, wd_ts=args.wd_ts, ns_steps=args.muon_ns_steps,
            matched_rms=args.matched_adamw_rms, plain=args.hyb_plain, adam_betas=(args.beta1, args.beta2),
            kernel=args.v3_kernel, mdamp=args.v3_mdamp, cbatch=args.v3_cbatch, k_lz=args.v3_k_lz, lz_eps=args.v3_lz_eps, meas_from=args.v3_meas_from, mom=args.v3_mom, split=args.v3_split, rho_fixed=args.v3_rho_fixed, **slq_kw(),
            rsched_tstar=(args.slq_rsched_tstar * args.iterations if args.slq_rsched_tstar is not None else None),
            rsched_kappa=args.slq_rsched_kappa,
            rsched_measure=args.slq_rsched_measure,
        ),
        # d-muon with its hidden-matrix momentum replaced by DANA momentum set by the F2g rule (src/optim/muon_dana_f2g.py)
        "muon-dana-f2g": lambda: MuonDanaF2G(
            group_specs, lr=args.lr, delta=args.delta, weight_decay=args.weight_decay,
            adamw_betas=(args.beta1, args.beta2), adamw_eps=1e-8, ns_steps=args.muon_ns_steps,
            matched_rms=args.matched_adamw_rms, c=args.f2g_c, R=args.f2g_R, geo=args.f2g_geo, k=args.f2g_k,
            seqs=args.f2g_seqs, chunk=args.f2g_chunk, nse=args.f2g_nse, warm=args.f2g_warm, polar=args.f2g_polar,
            polar_floor=args.slq_polar_floor, store=args.f2g_store, hidden_lr_mult=args.f2g_hidden_lr_mult,
            fixed=(tuple(float(v) for v in args.f2g_fixed.split(",")) if args.f2g_fixed else None),
            wd_decaying=args.wd_decaying, wd_ts=args.wd_ts, rmax=args.f2g_rmax,
            filt_x0=args.f2g_filt_x0, filt_rate=args.f2g_filt_rate, filt_every=args.f2g_filt_every, filt_shape=args.f2g_filt_shape,
            white=args.f2g_white, white_vfl=args.f2g_white_vfl, white_rate=args.f2g_white_rate, white_every=args.f2g_white_every,
            rawbuf=args.f2g_rawbuf, ramp_k=args.f2g_ramp_k,
        ),
        # SOAP's preconditioner with the SLQ-budgeted DANA momentum in LaProp order (see src/optim/soap_dana_slq.py)
        "soap-dana-slq": lambda: SOAPDanaSLQ(
            group_specs, lr=args.lr, delta=args.delta, weight_decay=args.weight_decay,
            wd_decaying=args.wd_decaying, wd_ts=args.wd_ts,
            beta2=args.beta2, shampoo_beta=args.shampoo_beta, precondition_frequency=args.precondition_frequency,
            max_precond_dim=args.max_precond_dim, split_qkv=not args.soap_fused_qkv, **slq_kw(),
        ),
        # Dana-Star family (with tau buffer)
        "dana-star": lambda: DANA_STAR_MK4(
            group_specs, lr=args.lr, delta=args.delta, kappa=args.kappa,
            weight_decay=args.weight_decay, clipsnr=None,
            wd_decaying=args.wd_decaying, wd_ts=args.wd_ts,
            gamma_3_factor=args.gamma_3_factor,
        ),
        "dana-star-mk4": lambda: DANA_STAR_MK4(
            group_specs, lr=args.lr, delta=args.delta, kappa=args.kappa,
            weight_decay=args.weight_decay, clipsnr=args.clipsnr,
            wd_decaying=args.wd_decaying, wd_ts=args.wd_ts,
            gamma_3_factor=args.gamma_3_factor,
        ),
        # Ablation variants
        "adamw-decaying-wd": lambda: AdamWDecayingWD(
            group_specs, lr=args.lr, betas=(args.beta1, args.beta2),
            weight_decay=args.weight_decay,
            wd_decaying=args.wd_decaying, wd_ts=args.wd_ts,
        ),
    }

    if args.opt not in OPTIMIZER_REGISTRY:
        raise ValueError(f"Unknown optimizer: '{args.opt}'. Available: {list(OPTIMIZER_REGISTRY.keys())}")

    return OPTIMIZER_REGISTRY[args.opt]()


def _checkpoint_exists(ckpt_dir):
    """Check if a checkpoint exists (supports both DDP main.pt and FSDP meta.pt formats)."""
    ckpt_dir = Path(ckpt_dir)
    return (ckpt_dir / "main.pt").exists() or (ckpt_dir / "meta.pt").exists()


def main(args, parser):
    distributed_backend = distributed.make_backend_from_args(args)
    args = distributed_backend.get_adjusted_args_for_process(args)
    args.world_size = distributed_backend.get_world_size()

    if args.full_eval_at is None:
        args.full_eval_at = []
    

    # NOTE args.seed is offset per worker in get_adjusted_args_for_process
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    if "cuda" in args.device:
        torch.cuda.set_device(torch.device(args.device))
    # torch.use_deterministic_algorithms(True)  # CUBLAS_WORKSPACE_CONFIG=:4096:8

    exp_name = get_exp_name(args, parser, distributed_backend)
    exp_dir = Path(args.results_base_folder) / exp_name
    # If resuming from a checkpoint, reuse the original experiment directory
    if args.resume_from is not None:
        resume_ckpt_dir = Path(args.resume_from)
        # Allow both checkpoint directory and file path inputs
        if resume_ckpt_dir.suffix == ".pt":
            resume_ckpt_dir = resume_ckpt_dir.parent
        # Typical layout: <exp_dir>/ckpts/<step or latest>
        if resume_ckpt_dir.parent.name == "ckpts":
            exp_dir = resume_ckpt_dir.parent.parent
        else:
            # If a non-standard path is provided, fall back to its parent as exp_dir
            exp_dir = resume_ckpt_dir
        exp_name = exp_dir.name
    if distributed_backend.is_master_process() and args.wandb:
        # Compute renormalized weight decay: W = weight_decay * lr * iterations
        args.renorm_weight_decay = args.weight_decay * args.lr * args.iterations
        
        # Check if we're resuming from a checkpoint (either explicitly or via auto_resume)
        is_resuming = (
            args.resume_from is not None
            or (args.auto_resume and _checkpoint_exists(exp_dir / "ckpts" / "latest"))
        )
        
        # Load wandb run ID only if resuming from a checkpoint
        wandb_run_id = None
        wandb_id_file = exp_dir / "wandb_run_id.txt"
        if is_resuming and wandb_id_file.exists():
            # Load existing wandb run ID from file
            try:
                with open(wandb_id_file, "r") as f:
                    wandb_run_id = f.read().strip()
                if wandb_run_id:
                    print(f"Resuming wandb run with ID: {wandb_run_id}")
                else:
                    print(f"Warning: wandb_run_id.txt exists but is empty, creating new run")
            except Exception as e:
                print(f"Warning: Failed to read wandb_run_id.txt: {e}, creating new run")
                wandb_run_id = None
        
        # Set wandb dir to experiment directory to avoid multiple offline-run folders
        wandb_dir = exp_dir
        wandb.init(
            project=args.wandb_project,
            name=exp_name,
            config=vars(args),
            entity=args.wandb_entity,
            group=args.wandb_group,
            id=wandb_run_id,
            resume="allow" if wandb_run_id is not None else None,
            dir=str(wandb_dir),
        )
        
        wandb.define_metric("iter")
        wandb.define_metric("train/*", step_metric="iter")
        wandb.define_metric("val/*", step_metric="iter")
        wandb.define_metric("lr", step_metric="iter")

    print(f"Starting Experiment: {exp_name}")
    print(f"Experiment Directory: {exp_dir}")
    print(f"Config:\n{vars(args)}\n")

    print(f"Loading dataset: '{args.dataset}'")
    datareaders = get_data_readers(args)

    model = get_model(args).to(
        args.device
    )  # todo: take care of initializing the model if args.use_pretrained != 'none'
    print(f"\nModel:\n{model}")

    # FSDP2: an unwrapped copy of the architecture on the meta device (no memory).  Optimizers that measure the curvature
    # (adana-slq family) load the full weights into it for the length of a refresh, since forward-mode AD cannot run on the
    # sharded module.
    shadow_model = None
    if getattr(distributed_backend, "_is_fsdp", False):
        with torch.device("meta"):
            shadow_model = get_model(args)

    model = distributed_backend.transform_model(model)

    group_specs = distributed_backend.get_raw_model(model).get_parameter_group_specs()
    param_name_mapping = {p_name: p for p_name, p in model.named_parameters()}
    optimized_params_cnt = 0
    for g in group_specs:
        params = []
        param_names = []  # Store parameter names for optimizers that need them
        for p_name in g["params"]:
            translated_p_names = (
                distributed_backend.translate_model_parameter_name_for_node(p_name)
            )
            params += [param_name_mapping[p_name] for p_name in translated_p_names]
            param_names += list(translated_p_names)  # Keep track of names
        g["params"] = params
        g["param_names"] = param_names  # Add names to group spec for optimizer access
        optimized_params_cnt += sum([p.numel() for p in g["params"]])
    params_cnt = distributed_backend.get_raw_model(model).get_num_params()
    params_cnt_with_all_embeddings = distributed_backend.get_raw_model(model).get_num_params(non_embedding=False)
    params_cnt_non_embedding = distributed_backend.get_raw_model(model).get_num_params(exclude_embeddings=True)
    print("number of parameters: %.2fM" % (params_cnt / 1e6,))
    print("number of non-embedding parameters: %.2fM" % (params_cnt_non_embedding / 1e6,))
    print("number of parameters (with all embeddings): %.2fM" % (params_cnt_with_all_embeddings / 1e6,))
    print("number of optimized parameters: %.2fM" % (optimized_params_cnt / 1e6,))
    if args.wandb and distributed_backend.is_master_process():
        wandb.log(
            {"parameters": params_cnt, "optimized_parameters": optimized_params_cnt}
        )

    args.world_size = distributed_backend.get_world_size()

    opt = build_optimizer(args, model, group_specs)
    if shadow_model is not None and hasattr(opt, "refresh"):
        opt.shadow_model = shadow_model
    if args.slq_probe:
        # the SLQ stability kernel of adana-slq / the hybrid measured beside an optimizer that does not use it (src/optim/slq_probe.py)
        if hasattr(opt, "refresh"):
            raise ValueError(f"--slq_probe: {args.opt} measures its own SLQ kernel")
        if not args.slq_probe_g0 > 0:
            raise ValueError("--slq_probe needs --slq_probe_g0 > 0 (the kernel's peak rate gamma0)")
        opt.slq_probe = SLQProbe(group_specs, gamma0=args.slq_probe_g0, **slq_kwargs(args))
        if shadow_model is not None:            # FSDP2: the refresh materializes the full weights into it, as adana-slq's does
            opt.slq_probe.shadow_model = shadow_model
    if distributed_backend.is_master_process():
        print(f"\nOptimizer:\n{opt}")

    if args.scheduler != "none":
        assert (
            args.warmup_steps < args.iterations
        ), "Warmup steps must be < iterations."  # from schedules-and-scaling
        if args.scheduler in ["cos", "linear"]:
            # initial lr is args.lr / div_factor
            # final lr is initial_lr/final_div_factor = args.lr / div_factor / final_div_factor
            scheduler = (
                torch.optim.lr_scheduler.OneCycleLR(
                    optimizer=opt,
                    max_lr=[
                        group.get("lr", args.lr) for group in opt.param_groups
                    ],  # Fixed: use opt.param_groups instead of group_specs
                    total_steps=args.iterations,
                    pct_start=args.warmup_steps
                    / args.iterations,  # it was args.warmup_percent
                    anneal_strategy=args.scheduler,
                    cycle_momentum=False,
                    div_factor=1e2,
                    final_div_factor=args.final_div_factor,
                )
                if args.opt != "muon"
                else CombinedScheduler(opt, args)
            )
        elif args.scheduler == "cos_inf":
            lambda_schedule = cos_inf_schedule(
                n_iterations=args.iterations,
                n_warmup=args.warmup_steps,
                n_inf=args.cos_inf_steps,
                div_factor=args.div_factor,
                final_div_factor=args.final_div_factor,
            )
            scheduler = (
                torch.optim.lr_scheduler.LambdaLR(opt, lambda_schedule)
                if args.opt != "muon"
                else CombinedScheduler(opt, args)
            )
        elif args.scheduler == "wsd":
            lambda_schedule = wsd_schedule(
                n_iterations=args.iterations,
                n_warmup=args.warmup_steps,
                fract_decay=args.wsd_fract_decay,
                init_div_factor=1e2,
                final_lr_factor=args.wsd_final_lr_scale,  # should be 0 here
                decay_type=args.decay_type,
            )
            scheduler = (
                torch.optim.lr_scheduler.LambdaLR(opt, lambda_schedule)
                if args.opt != "muon"
                else CombinedScheduler(opt, args)
            )
        elif args.scheduler == "powerlaw":
            lambda_schedule = powerlaw_schedule_with_warmup(
                n_iterations=args.iterations,
                n_warmup=args.warmup_steps,
                init_value=args.powerlaw_init_value,
                saturation_value=args.powerlaw_saturation_value,
                power=args.powerlaw_power,
                time_scale=args.powerlaw_time_scale,
            )
            scheduler = (
                torch.optim.lr_scheduler.LambdaLR(opt, lambda_schedule)
                if args.opt != "muon"
                else CombinedScheduler(opt, args)
            )
        else:
            raise NotImplementedError(f"Unknown scheduler type: {args.scheduler}.")
    else:
        scheduler = None

    # Only enforce/prepare directory when not explicitly resuming
    if args.resume_from is None:
        if _checkpoint_exists(exp_dir / "ckpts" / "latest"):
            if not args.auto_resume:
                raise ValueError(
                    f"The experiment dir {exp_dir} already exists. "
                    + "To resume training, set auto_resume=True. "
                    + "Otherwise, specify a different experiment name. "
                )
            else:
                # Auto resume overwrites resume_from
                args.resume_from = str(exp_dir / "ckpts" / "latest")
        elif distributed_backend.is_master_process():
            exp_dir.mkdir(parents=True, exist_ok=True)

    # A chained job (scripts/tamia_job.sh: jobs of at most 24 h, each resuming the last) whose run has already reached its last
    # iteration: nothing to train.  Exit before compiling, and without rewriting summary.json.  (FSDP checkpoints only: their
    # meta.pt holds the iteration; a DDP main.pt is too large to open for this.)
    if args.resume_from is not None:
        rdir = Path(args.resume_from)
        rdir = rdir.parent if rdir.suffix == ".pt" else rdir
        if (rdir / "meta.pt").exists():
            itr = torch.load(rdir / "meta.pt", map_location="cpu", weights_only=False).get("itr", -1)
            if itr >= args.iterations:
                if distributed_backend.is_master_process():
                    print(f"[resume] {rdir} is at iteration {itr} >= {args.iterations}: the run is complete; nothing to do")
                distributed_backend.finalize()
                return

    stats = train(
        model=model,
        opt=opt,
        datareaders=datareaders,
        scheduler=scheduler,
        exp_dir=exp_dir,
        distributed_backend=distributed_backend,
        cfg=args,
    )

    stats["args"] = vars(args)
    if distributed_backend.is_master_process():
        with open(exp_dir / "summary.json", "w") as fs:
            json.dump(stats, fs)
    # Disable MultiFileDataReader coordination to avoid collectives during teardown
    try:
        train_reader = datareaders["train"]
        setattr(train_reader, "disable_coordination", True)
    except Exception:
        pass
    distributed_backend.finalize()


def get_data_readers(args, verbose=True):
    data_srcs = get_dataset(args)

    # Check if we have multiple train files (like from fineweb_100)
    # data_srcs might contain train_XX keys directly or have a single "train" key
    if "train" in data_srcs:
        # Standard format with single train file
        train_data = data_srcs["train"]
        train_reader = DataReader(
            data_src=train_data,
            local_batch_size=args.batch_size,
            sequence_length=args.sequence_length,
            seed=args.data_seed,
            with_replacement=False,
            auto_shard=True,
            keep_in_ram=args.data_in_ram,
        )
    elif any(k.startswith('train_') for k in data_srcs.keys()):
        # Multiple train files detected (train_00, train_01, etc.), use optimized MultiFileDataReader
        print("Using optimized MultiFileDataReader with dual buffering and async loading")
        train_reader = MultiFileDataReader(
            data_files=data_srcs,
            local_batch_size=args.batch_size,
            sequence_length=args.sequence_length,
            seed=args.data_seed,
            with_replacement=False,
            auto_shard=True,
            keep_in_ram=True,  # Always use RAM for optimal performance
        )
    else:
        raise ValueError("No train data found in dataset")

    val_reader = DataReader(
        data_src=data_srcs["val"],
        local_batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        seed=args.data_seed,
        with_replacement=False,
        auto_shard=False,  # NOTE Identical Per Rank
        keep_in_ram=True,  # Always keep validation data in RAM for fast access
    )

    if verbose:
        print(f"Num training tokens: {train_reader.num_tokens}")
        print(f"Num validation tokens: {val_reader.num_tokens}")

    return {
        "train": train_reader,
        "val": val_reader,
    }


def get_exp_name(
    args,
    parser,
    distributed_backend,
    key_args=["model", "dataset", "opt"],
    ignore_args=[
        "eval_interval",
        "full_eval_at",
        "distributed_backend",
        "latest_ckpt_interval",
        "permanent_ckpt_interval",
        "wandb",
        "wandb_project",
        "wandb_entity",
        "wandb_group",
        "results_base_folder",
        "run_prefix",
        "wandb_run_prefix",
        "plot_router_logits",
        "auto_resume",
        "resume_from",
        "device",
        "seed",
        "resume_from_swa",
        "datasets_dir",
        "iterations_to_run",
    ],
):
    # Get the default values
    defaults = vars(parser.parse_args([]))

    rank = distributed_backend.rank

    # Generate the prefix with key arguments
    prefix_parts = []
    for key in key_args:
        if hasattr(args, key):
            value = getattr(args, key)
            if key == "model" and hasattr(args, "moe") and args.moe:
                value = f"moe_{value}"
            prefix_parts.append(f"{key}-{value}")

    prefix = "_".join(prefix_parts)
    prefix = f"{args.batch_size}x{args.acc_steps}_" + prefix  # rank={rank}

    # Generate the rest of the string with non-default arguments
    non_default_parts = []
    for key, value in vars(args).items():
        if key in ignore_args:
            continue
        if key not in defaults:
            print(f"Warning: {key} not in defaults")
            continue
        if key not in key_args and value != defaults[key]:
            non_default_parts.append(f"{key}-{value}")

    non_default_string = "_".join(non_default_parts)

    if args.run_prefix is not None:
        prefix = args.run_prefix + "_" + prefix

    # Combine prefix and non-default string
    if non_default_string:
        exp_name = f"{prefix}__{non_default_string}"
    else:
        exp_name = prefix

    # Check if filename is too long for filesystem (limit ~200 chars for safety)
    if len(exp_name) > 200:
        import hashlib
        # Create hash of the full name for uniqueness
        name_hash = hashlib.md5(exp_name.encode()).hexdigest()[:8]
        # Use prefix + hash
        exp_name = f"{prefix}__hash_{name_hash}"
        print(f"Warning: Experiment name too long, using hash: {exp_name}")

    return exp_name


if __name__ == "__main__":
    args, parser = get_args()
    main(args, parser)
