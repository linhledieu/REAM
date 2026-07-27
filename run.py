#!/usr/bin/env python3
"""End-to-end production driver: solve per-head/group/layer merge
coefficients (\\S4.3 allocation), apply them to build a merged checkpoint
(04_merge.py), and evaluate it -- for any of the four domain/backbone
pairings via --domain. Assumes 01_head_reasoning_aware.py and 02_head_update_sensitivity.py
have already been run for this domain (their outputs are read from
configs.py's retrieval_criticality_dir/fisher_base paths).

Single script replacing four near-identical per-domain production configs
(run_music.py, run_book.py, run_yelp.py, run_yelp_7b.py) -- only --domain
changes; every hyperparameter, path, and architecture constant comes from
configs.py.

Usage:
  python run.py --domain book [--gpu 0]
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import torch

import configs

# 03_allocation.py starts with a digit, so it can't be `import`ed by name --
# load it by file path instead. (04_merge.py is always invoked as a
# subprocess below, so it never needs this treatment.)
_spec = importlib.util.spec_from_file_location(
    "allocation", os.path.join(os.path.dirname(os.path.abspath(__file__)), "03_allocation.py")
)
allocation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(allocation)
compute_kappa, track1_QO, track2_KV = allocation.compute_kappa, allocation.track1_QO, allocation.track2_KV

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = configs.BENCH_PATH


def solve_and_save(cfg, coef_dir, late_start=None, late_end=None, alpha_bar=None, late_ceil=None, frac=None):
    os.makedirs(coef_dir, exist_ok=True)

    H_Q, H_KV = cfg["h_q"], cfg["h_kv"]
    GQA_RATIO = H_Q // H_KV
    fisher_two_track = os.path.join(cfg["fisher_base"], "two_track")

    d_QO = np.load(f"{fisher_two_track}/d_h_QO.npy")
    d_KV = np.load(f"{fisher_two_track}/d_g_KV.npy")
    w_QO = np.load(f"{fisher_two_track}/w_h_QO.npy")
    w_KV = np.load(f"{fisher_two_track}/w_g_KV.npy")

    R_h_path = f"{cfg['retrieval_criticality_dir']}/R_h_analytical_matrix.npy"
    faith_path = f"{cfg['retrieval_criticality_dir']}/rate_attention_faithfulness.npz"
    kappa_h = compute_kappa(np.load(R_h_path))
    L = kappa_h.shape[0]
    kappa_g = np.array([[kappa_h[l, g * GQA_RATIO:(g + 1) * GQA_RATIO].max() for g in range(H_KV)] for l in range(L)])

    faith = np.load(faith_path, allow_pickle=True)["fine_faithfulness_match"]
    faith_g = faith.reshape(L, H_KV, GQA_RATIO).max(axis=2)

    # r_QO/r_KV here ARE the paper's s_b = exp(GAMMA*(kappa_b+faith_b)) * d_b
    # in full (single shared GAMMA scaling both kappa and faith -- see
    # configs.py), used only to size the risk budget eps below. track1_QO/
    # track2_KV (03_allocation.py) reconstruct this same s_b internally as
    # exp(GAMMA*kappa) * d_eff, where d_eff below pre-folds in the
    # exp(GAMMA*faith) factor -- algebraically identical to computing s_b
    # directly (multiplication is commutative/associative), just split
    # across two files. See 03_allocation.py's module docstring.
    GAMMA = configs.GAMMA
    FRAC = configs.FRAC if frac is None else frac
    ALPHA_BAR = configs.ALPHA_BAR if alpha_bar is None else alpha_bar
    LATE_CEIL = configs.LATE_CEIL if late_ceil is None else late_ceil
    r_QO = np.exp(GAMMA * (kappa_h + faith)) * d_QO
    r_KV = np.exp(GAMMA * (kappa_g + faith_g)) * d_KV
    eps_QO = FRAC * ALPHA_BAR ** 2 * r_QO.sum()
    eps_KV = FRAC * ALPHA_BAR ** 2 * r_KV.sum()

    d_QO_eff = d_QO * np.exp(GAMMA * faith)
    d_KV_eff = d_KV * np.exp(GAMMA * faith_g)
    a_QO, _ = track1_QO(kappa_h, d_QO_eff, w_QO, GAMMA, ALPHA_BAR, eps_QO)
    a_KV, _ = track2_KV(kappa_h, d_KV_eff, w_KV, GAMMA, ALPHA_BAR, eps_KV, gqa_ratio=GQA_RATIO, H_kv=H_KV)

    # FFN: mean of that layer's Q/O head-level coefficients (\\S4.3), with
    # the late-layer exclusion window clamped to LATE_CEIL. late_start/
    # late_end/alpha_bar/late_ceil/frac all default to configs.py's per-
    # domain/production choice but can be overridden (e.g. to test an
    # alternative window/coefficient from a sweep) without touching the
    # production default.
    a_F = a_QO.mean(axis=1).copy()
    if late_start is None:
        late_start = cfg["late_start"]
    if late_end is None:
        late_end = cfg["late_end"]
    a_F[late_start:late_end] = np.minimum(a_F[late_start:late_end], LATE_CEIL)
    print(f"FFN exclusion window: [{late_start},{late_end})"
          + (" (production default)" if (late_start, late_end) == (cfg["late_start"], cfg["late_end"]) else " (OVERRIDE)"),
          flush=True)
    print(f"ALPHA_BAR={ALPHA_BAR} FRAC={FRAC} LATE_CEIL={LATE_CEIL}"
          + (" (all production defaults)" if (ALPHA_BAR, FRAC, LATE_CEIL) == (configs.ALPHA_BAR, configs.FRAC, configs.LATE_CEIL) else ""),
          flush=True)

    print(f"alpha_QO: mean={a_QO.mean():.4f} min={a_QO.min():.4f} max={a_QO.max():.4f} "
          f"saturated={(a_QO>=ALPHA_BAR-1e-6).sum()}/{a_QO.size}", flush=True)
    print(f"alpha_KV: mean={a_KV.mean():.4f} min={a_KV.min():.4f} max={a_KV.max():.4f} "
          f"saturated={(a_KV>=ALPHA_BAR-1e-6).sum()}/{a_KV.size}", flush=True)

    torch.save(torch.from_numpy(a_QO).float(), f"{coef_dir}/alpha_q.pt")
    torch.save(torch.from_numpy(a_QO).float(), f"{coef_dir}/alpha_o.pt")
    torch.save(torch.from_numpy(a_KV).float(), f"{coef_dir}/alpha_k.pt")
    torch.save(torch.from_numpy(a_KV).float(), f"{coef_dir}/alpha_v.pt")
    torch.save(torch.from_numpy(a_F).float(), f"{coef_dir}/alpha_ffn.pt")


def run_merge(cfg, coef_dir, ckpt_dir):
    merge_cfg = {
        "model_r_path": cfg["model_r_path"],
        "task_vector_path": cfg["task_vector_path"],
        "coefficients_dir": coef_dir,
        "checkpoint_dir": ckpt_dir,
        "dtype_str": "bfloat16",
    }
    result = subprocess.run(
        [sys.executable, os.path.join(HERE, "04_merge.py"), "--override_json", json.dumps(merge_cfg)],
        cwd=HERE, capture_output=True, text=True,
    )
    print(result.stdout[-1200:], flush=True)
    if result.returncode != 0:
        print(result.stderr[-3000:], flush=True)
        raise RuntimeError("merge failed")
    return f"{ckpt_dir}/merged"


def run_eval(merged_path, tag, test_data, eval_out, gpu, batch_size=8, limit=0):
    os.makedirs(eval_out, exist_ok=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    cmd = [sys.executable, "-u", BENCH, "eval",
           "--model_path", merged_path, "--model_name", tag,
           "--data_path", test_data, "--regime", "native_reczero",
           "--output_dir", eval_out, "--device", "cuda", "--dtype", "bfloat16",
           "--batch_size", str(batch_size), "--max_input_tokens", "6000", "--max_new_tokens", "2000",
           "--seed", "1234", "--log_every", "25", "--strict_parse_mode", "rate_tag_only"]
    if limit > 0:
        cmd += ["--limit", str(limit)]
    result = subprocess.run(
        cmd,
        cwd=os.path.dirname(BENCH), env=env, capture_output=True, text=True,
    )
    print(result.stdout[-1200:], flush=True)
    if result.returncode != 0:
        print(result.stderr[-3000:], flush=True)
        raise RuntimeError("eval failed")
    m = json.load(open(f"{eval_out}/metrics.json"))
    print(f"[{tag}] DONE: rmse={m['rmse']:.4f} mae={m['mae']:.4f} "
          f"mean_gen_tok={m['mean_generated_tokens']:.2f} parse_rate={m['parse_rate']:.2f}", flush=True)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=sorted(configs.DOMAINS))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out_root", required=True,
                     help="Root dir for this run's coefficients/checkpoint/eval output.")
    ap.add_argument("--late_start", type=int, default=None,
                     help="Override configs.py's FFN exclusion window start (e.g. to test a "
                          "window from the sweep in NOTES.md). Must be paired with --late_end.")
    ap.add_argument("--late_end", type=int, default=None)
    ap.add_argument("--alpha_bar", type=float, default=None,
                     help="Override configs.py's ALPHA_BAR (merge coefficient ceiling).")
    ap.add_argument("--late_ceil", type=float, default=None,
                     help="Override configs.py's LATE_CEIL (FFN late-layer coefficient clamp).")
    ap.add_argument("--frac", type=float, default=None,
                     help="Override configs.py's FRAC (rho, risk budget fraction).")
    ap.add_argument("--eval_limit", type=int, default=0,
                     help="Evaluate on only the first N test examples instead of the full set "
                          "(passed through as unified_benchmark.py's --limit).")
    ap.add_argument("--tag_suffix", default="",
                     help="Appended to the output tag/dirs, e.g. '_late8_12', so an override "
                          "run doesn't clobber the production run's output.")
    args = ap.parse_args()
    if (args.late_start is None) != (args.late_end is None):
        ap.error("--late_start and --late_end must be given together")

    cfg = configs.get(args.domain)
    tag = f"{args.domain}_ream{args.tag_suffix}"

    coef_dir = f"{args.out_root}/{args.domain}{args.tag_suffix}/coefficients"
    ckpt_dir = f"{args.out_root}/{args.domain}{args.tag_suffix}/merged"
    eval_out = f"{args.out_root}/{args.domain}{args.tag_suffix}/eval"

    # yelp_7b (Qwen2.5-7B) needs a smaller eval batch size than the 3B
    # domains to fit the same GPU memory budget -- matches the original
    # production yelp_7b eval's batch_size=4 (vs. 8 for 3B domains).
    batch_size = 4 if cfg["backbone"] == "qwen2.5-7b" else 8

    solve_and_save(cfg, coef_dir, args.late_start, args.late_end, args.alpha_bar, args.late_ceil, args.frac)
    merged_path = run_merge(cfg, coef_dir, ckpt_dir)
    run_eval(merged_path, tag, cfg["test_data"], eval_out, args.gpu, batch_size, args.eval_limit)


if __name__ == "__main__":
    main()
