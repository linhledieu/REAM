#!/usr/bin/env python3
"""
Step 2 -- Head-Level Update Sensitivity (\\S4.2 of the paper): the diagonal
empirical Fisher of theta_S, weighted by the squared fast-thinking update
Delta_F, computed for the attention Q/K/V/O projections in a single
backward pass per calibration record, then reduced into the two paired
tracks 03_allocation.py consumes.

Fisher accumulation (per layer l):
  F_j is accumulated per attention parameter j via accumulate_head_risk,
  using raw gradients from one forward+backward pass per calibration
  record (never batch-summed), divided by N at the end -- the empirical-
  Fisher convention of Eq. (6). Only Q/K/V/O parameters have
  requires_grad=True; FFN parameters are frozen throughout and excluded
  from both the backward pass and the accumulation.

  d_h_q[l,h], d_h_o[l,h]: per-query-head Fisher-weighted risk, H_q-sized.
  d_h_k[l,g], d_h_v[l,g]: per-GQA-group Fisher-weighted risk, H_kv-sized
    (K/V weight matrices are physically group-sized, not query-head-sized;
    grad.view(H_kv, h_dim, -1) in accumulate_head_risk reflects this).

Two-track combine (paired per Eq. d_{l,h}^{QO}, d_{l,g}^{KV}):
  d_h_QO[l,h] = 0.5*(d_h_q[l,h] + d_h_o[l,h])   -- [num_layers, H_q]
  d_g_KV[l,g] = 0.5*(d_h_k[l,g] + d_h_v[l,g])   -- [num_layers, H_kv]

Update-magnitude terms (w_b in Eq. budgeted_allocation), computed from
RAW (unsquared) task-vector deltas -- independent of the Fisher accumulation
above, which uses delta_sq (squared deltas) instead:
  w_h_QO[l,h] = ||concat(dQ_proj[l][h], dO_proj[l][h])||         -- [num_layers, H_q]
  w_g_KV[l,g] = ||concat(avg_dK[l][g], avg_dV[l][g])||           -- [num_layers, H_kv]
  avg_dK/avg_dV are the raw per-group dK_proj/dV_proj deltas, produced by
  average_kv_group_deltas(h // gqa_ratio).

Usage:
  python 02_head_update_sensitivity.py --domain book --out_dir /path/to/output_dir [--gpu 0]
"""
import argparse
import os
import pickle
import time

import numpy as np
import torch
import torch.nn.functional as F

from utils.kv_utils import average_kv_group_deltas
from utils.fisher_utils import accumulate_head_risk
from utils.model_utils import load_reasoning_model, get_qkvo_param_names, get_head_config

import configs

LOG_EVERY = 20


def build_attn_delta_sq_cache(ptv, num_layers, H_q, H_kv):
    cache = {"q": {}, "k": {}, "v": {}, "o": {}}
    for layer in range(num_layers):
        dq = torch.stack([ptv["qk"][layer][h]["dQ_proj"] for h in range(H_q)], dim=0).transpose(1, 2)
        cache["q"][layer] = (dq ** 2).contiguous()

        # movedim, not transpose: O_proj's per-head axis is on the INPUT side
        # of the projection (opposite of Q/K/V, where it's on the output
        # side -- see build_task_vectors.py's dO slicing), so stacking heads
        # here lands the head axis at position 1, not 0 -- matches
        # attn_head_axis["o"]=1 below.
        do = torch.stack([ptv["vo"][layer][h]["dO_proj"] for h in range(H_q)], dim=0).movedim(0, 1)
        cache["o"][layer] = (do ** 2).contiguous()

        dk_stack = torch.stack([ptv["qk"][layer][h]["dK_proj"] for h in range(H_q)], dim=0)
        dk_avg = average_kv_group_deltas(dk_stack, H_q, H_kv, head_axis=0)
        cache["k"][layer] = (dk_avg.transpose(1, 2) ** 2).contiguous()

        dv_stack = torch.stack([ptv["vo"][layer][h]["dV_proj"] for h in range(H_q)], dim=0)
        dv_avg = average_kv_group_deltas(dv_stack, H_q, H_kv, head_axis=0)
        cache["v"][layer] = (dv_avg.transpose(1, 2) ** 2).contiguous()
    return cache


def compute_delta_norms(ptv, num_layers, H_Q, H_KV, gqa_ratio):
    """w_h_QO[l,h] = ||concat(dQ_proj[l][h], dO_proj[l][h])||, w_g_KV[l,g] =
    ||concat(avg_dK[l][g], avg_dV[l][g])|| -- the RAW (unsquared) delta
    norms paired with d_h_QO/d_g_KV for the allocator's water-filling
    objective (w_b in Eq. budgeted_allocation)."""
    w_h_QO = torch.zeros(num_layers, H_Q)
    w_g_KV = torch.zeros(num_layers, H_KV)

    for layer in range(num_layers):
        for h in range(H_Q):
            dQ = ptv["qk"][layer][h]["dQ_proj"]
            dO = ptv["vo"][layer][h]["dO_proj"]
            w_h_QO[layer, h] = torch.cat([dQ.flatten(), dO.flatten()]).norm()

        # Sanity: dK_proj/dV_proj must be identical across all heads in a KV
        # group -- they are reads of the same physical weight (GQA sharing),
        # not independent per-head values.
        for g in range(H_KV):
            members = list(range(g * gqa_ratio, (g + 1) * gqa_ratio))
            dK_group = [ptv["qk"][layer][h]["dK_proj"] for h in members]
            dV_group = [ptv["vo"][layer][h]["dV_proj"] for h in members]
            for dK in dK_group[1:]:
                assert torch.allclose(dK, dK_group[0], atol=1e-6), (
                    f"layer={layer} group={g}: dK_proj differs across heads "
                    f"sharing this KV group -- Stage 1 data problem, stop here."
                )
            for dV in dV_group[1:]:
                assert torch.allclose(dV, dV_group[0], atol=1e-6), (
                    f"layer={layer} group={g}: dV_proj differs across heads "
                    f"sharing this KV group -- Stage 1 data problem, stop here."
                )

        dK_stack = torch.stack([ptv["qk"][layer][h]["dK_proj"] for h in range(H_Q)], dim=0)
        dV_stack = torch.stack([ptv["vo"][layer][h]["dV_proj"] for h in range(H_Q)], dim=0)
        avg_dK = average_kv_group_deltas(dK_stack, H_Q, H_KV, head_axis=0)
        avg_dV = average_kv_group_deltas(dV_stack, H_Q, H_KV, head_axis=0)
        for g in range(H_KV):
            w_g_KV[layer, g] = torch.cat([avg_dK[g].flatten(), avg_dV[g].flatten()]).norm()

    assert not torch.isnan(w_h_QO).any() and not torch.isnan(w_g_KV).any()
    return w_h_QO, w_g_KV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=sorted(configs.DOMAINS))
    ap.add_argument("--out_dir", required=True,
                     help="Fisher output directory (== a domain's configs.py 'fisher_base'). "
                          "Not read from configs.py automatically since yelp's fisher_base "
                          "points at a reused external artifact rather than this script's output.")
    ap.add_argument("--dr_masks_path", default=None,
                     help="Overrides configs.py's dr_masks_path if given.")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    DEVICE = f"cuda:{args.gpu}"
    cfg = configs.get(args.domain)
    dr_masks_path = args.dr_masks_path or cfg.get("dr_masks_path")
    if dr_masks_path is None:
        raise ValueError(
            f"No dr_masks_path available for domain={args.domain!r} in configs.py "
            "and none passed via --dr_masks_path (see NOTES.md for why)."
        )

    two_track_dir = os.path.join(args.out_dir, "two_track")
    os.makedirs(two_track_dir, exist_ok=True)

    print(f"Loading dr_masks from {dr_masks_path}...", flush=True)
    with open(dr_masks_path, "rb") as f:
        d_slow = pickle.load(f)
    n_valid_before = sum(1 for r in d_slow if r["valid"])
    print(f"  {len(d_slow)} records, {n_valid_before} valid", flush=True)

    for record in d_slow:
        if record["valid"]:
            record["span_masks"]["full"] = list(range(record["response_start_idx"], len(record["input_ids"])))

    print(f"Loading reasoning model from {cfg['model_r_path']}...", flush=True)
    model_cfg = {
        "model_r_path": cfg["model_r_path"], "device": DEVICE, "dtype_str": "bfloat16",
        "attn_implementation": "sdpa",  # no output_attentions here -- only logits/gradients needed
    }
    model, _ = load_reasoning_model(model_cfg)
    attn_param_names = get_qkvo_param_names(model)
    head_config = get_head_config(model)
    print(f"  head_config: {head_config}", flush=True)

    H_q = head_config["num_attention_heads"]
    H_kv = head_config["num_key_value_heads"]
    head_dim = head_config["head_dim"]
    num_layers = head_config["num_layers"]
    gqa_ratio = H_q // H_kv
    print(f"  H_q={H_q} H_kv={H_kv} head_dim={head_dim} num_layers={num_layers}", flush=True)

    # .train() needed for gradient checkpointing; attention_dropout=0.0 in
    # ReZero configs, so no stochasticity introduced.
    model.train()
    model.requires_grad_(False)
    trainable_names = set()
    for proj_list in attn_param_names.values():
        trainable_names.update(proj_list)
    for name, param in model.named_parameters():
        if name in trainable_names:
            param.requires_grad_(True)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    print("Loading the fast-thinking task vector and building delta_sq caches...", flush=True)
    with open(cfg["task_vector_path"], "rb") as f:
        raw = pickle.load(f)
    ptv = raw["task_vectors"]

    attn_delta_sq = build_attn_delta_sq_cache(ptv, num_layers, H_q, H_kv)
    attn_head_axis = {"q": 0, "k": 0, "v": 0, "o": 1}
    proj_H = {"q": H_q, "k": H_kv, "v": H_kv, "o": H_q}
    for pt, H in proj_H.items():
        actual = attn_delta_sq[pt][0].shape[attn_head_axis[pt]]
        assert actual == H, f"attn delta_sq[{pt}] head axis size {actual} != expected {H}"
    attn_delta_sq = {pt: {l: t.to(DEVICE) for l, t in layer_dict.items()} for pt, layer_dict in attn_delta_sq.items()}

    print("  caches built and moved to device.", flush=True)

    attn_accumulators = {pt: torch.zeros(num_layers, proj_H[pt], dtype=torch.float32) for pt in ("q", "k", "v", "o")}
    count = 0

    valid_records = [r for r in d_slow if r["valid"] and len(r["span_masks"]["full"]) > 0]
    max_records = int(os.environ.get("MAX_RECORDS", "0"))
    if max_records > 0:
        valid_records = valid_records[:max_records]
    total = len(valid_records)
    print(f"Starting full-trace elementwise Fisher pass (Q/K/V/O): {total} usable records", flush=True)

    t0 = time.time()
    n_skipped = 0
    for rec_i, record in enumerate(valid_records):
        try:
            input_tensor = torch.tensor([record["input_ids"]], dtype=torch.long, device=DEVICE)

            outputs = model(input_ids=input_tensor, use_cache=False)
            logits = outputs.logits

            span_indices = record["span_masks"]["full"]
            contributions = []
            for t in span_indices:
                if t == 0:
                    continue
                target = record["input_ids"][t]
                lp = F.log_softmax(logits[0, t - 1, :].float(), dim=-1)[target]
                contributions.append(-lp)
            if not contributions:
                continue

            loss = torch.stack(contributions).mean()
            loss.backward()

            for pt in ("q", "k", "v", "o"):
                H = proj_H[pt]
                for l, pname in enumerate(attn_param_names[pt + "_proj"]):
                    param = model.get_parameter(pname)
                    if param.grad is None:
                        continue
                    grad = param.grad.float()
                    risk = accumulate_head_risk(grad, attn_delta_sq[pt][l], H, head_dim, pt)
                    attn_accumulators[pt][l] += risk.cpu()

            model.zero_grad()
            count += 1

            if (rec_i + 1) % LOG_EVERY == 0 or rec_i == 0:
                elapsed = time.time() - t0
                print(f"  progress {rec_i+1}/{total} seq_len={len(record['input_ids'])} "
                      f"span_tokens={len(span_indices)} loss={loss.item():.4f} elapsed={elapsed:.1f}s", flush=True)

        except Exception as exc:
            import traceback
            print(f"ERROR record {rec_i} (seq_len={len(record['input_ids'])}): {exc}")
            traceback.print_exc()
            model.zero_grad()
            torch.cuda.empty_cache()
            n_skipped += 1
            continue

    print(f"\nDone. count={count}, elapsed={time.time()-t0:.1f}s (skipped {n_skipped}/{total})", flush=True)

    d_h_raw = {pt: attn_accumulators[pt] / max(1, count) for pt in ("q", "k", "v", "o")}
    for pt, d in d_h_raw.items():
        print(f"  d_h_raw_{pt}: shape={tuple(d.shape)} min={d.min().item():.6g} "
              f"mean={d.mean().item():.6g} max={d.max().item():.6g} nan={torch.isnan(d).any().item()}", flush=True)

    # Two-track combine, done in-process (ptv is already resident, no need
    # to round-trip the raw per-projection tensors through disk).
    d_h_QO = 0.5 * (d_h_raw["q"] + d_h_raw["o"])  # [L, H_q] -- per head, no broadcast
    d_g_KV = 0.5 * (d_h_raw["k"] + d_h_raw["v"])  # [L, H_kv] -- per group, no broadcast
    assert not torch.isnan(d_h_QO).any() and not torch.isnan(d_g_KV).any()

    w_h_QO, w_g_KV = compute_delta_norms(ptv, num_layers, H_q, H_kv, gqa_ratio)
    print("Sanity check passed: dK_proj/dV_proj confirmed identical across "
          "all heads within each KV group, for all layers.", flush=True)

    np.save(os.path.join(two_track_dir, "d_h_QO.npy"), d_h_QO.numpy())
    np.save(os.path.join(two_track_dir, "d_g_KV.npy"), d_g_KV.numpy())
    np.save(os.path.join(two_track_dir, "w_h_QO.npy"), w_h_QO.numpy())
    np.save(os.path.join(two_track_dir, "w_g_KV.npy"), w_g_KV.numpy())

    print(f"d_h_QO: shape={tuple(d_h_QO.shape)} min={d_h_QO.min():.6g} mean={d_h_QO.mean():.6g} max={d_h_QO.max():.6g}")
    print(f"d_g_KV: shape={tuple(d_g_KV.shape)} min={d_g_KV.min():.6g} mean={d_g_KV.mean():.6g} max={d_g_KV.max():.6g}")
    print(f"w_h_QO: shape={tuple(w_h_QO.shape)} min={w_h_QO.min():.6g} mean={w_h_QO.mean():.6g} max={w_h_QO.max():.6g}")
    print(f"w_g_KV: shape={tuple(w_g_KV.shape)} min={w_g_KV.min():.6g} mean={w_g_KV.mean():.6g} max={w_g_KV.max():.6g}")
    print(f"\nSaved d_h_QO.npy, d_g_KV.npy, w_h_QO.npy, w_g_KV.npy to {two_track_dir}/")


if __name__ == "__main__":
    main()
