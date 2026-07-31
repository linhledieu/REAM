"""Step 4: Apply per-head coefficients and produce merged checkpoint.

Delta format (task vector pickle, built by utils/build_task_vectors.py):
  ptv['qk'][layer][head]['dQ_proj']  [d_model, head_dim]
  ptv['qk'][layer][head]['dK_proj']  [d_model, head_dim]
  ptv['vo'][layer][head]['dV_proj']  [d_model, head_dim]
  ptv['vo'][layer][head]['dO_proj']  [d_model, head_dim]
  ptv['ffn'][layer]['dGate_proj']    full matrix
  ptv['ffn'][layer]['dUp_proj']      full matrix
  ptv['ffn'][layer]['dDown_T_proj']  full matrix

Application convention (same as unified_model_merge.py):
  q_proj: weight[h*hd:(h+1)*hd, :]      += alpha_h_QO * dQ.T
  k_proj: weight[kvh*hd:(kvh+1)*hd, :]  += alpha_g_KV * avg(dK.T)  (kvh = h // gqa_ratio, averaged over group)
  v_proj: same as k
  o_proj: weight[:, h*hd:(h+1)*hd]      += alpha_h_QO * dO       (column slice, no transpose)
  ffn:    weight += alpha_ffn * delta   (alpha_ffn = per-layer mean of that
          layer's Q/O head coefficients when alpha_ffn.pt is present)

theta* = theta_S + sum_b alpha_b* Delta_{F,b} (the paper's merge equation, \\S4.3)
has no global scale term.
"""
import argparse
import json
import os
import pickle

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from configs import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--override_json", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.override_json)

    # Load the fast-thinking task vector
    print(f"Loading Δ_F from {cfg['task_vector_path']}...")
    with open(cfg["task_vector_path"], "rb") as f:
        raw = pickle.load(f)

    ptv = raw["task_vectors"]
    delta_cfg = raw["config"]
    kv_heads = delta_cfg["kv_heads"]
    head_dim = delta_cfg["head_dim"]
    selected_layers = delta_cfg["selected_layers"]
    selected_heads = delta_cfg["selected_heads"]

    print(f"Delta covers layers {selected_layers[0]}–{selected_layers[-1]}, "
          f"{len(selected_heads)} heads, kv_heads={kv_heads}, head_dim={head_dim}")

    # Load coefficient tensors
    alpha = {
        pt: torch.load(os.path.join(cfg["coefficients_dir"], f"alpha_{pt}.pt"), map_location="cpu").float()
        for pt in ("q", "k", "v", "o")
    }
    # The paper defines one coefficient per paired block -- alpha_h_QO for a
    # query head, alpha_g_KV for a GQA group.
    assert torch.allclose(alpha["q"], alpha["o"]), (
        "alpha_q.pt and alpha_o.pt differ -- the paper's single alpha_h_QO "
        "per query head assumption is violated; check whatever wrote these files."
    )
    assert torch.allclose(alpha["k"], alpha["v"]), (
        "alpha_k.pt and alpha_v.pt differ -- the paper's single alpha_g_KV "
        "per GQA group assumption is violated; check whatever wrote these files."
    )
    # Per-layer FFN coefficient: mean of that layer's Q/O head-level
    # coefficients.
    alpha_ffn_path = os.path.join(cfg["coefficients_dir"], "alpha_ffn.pt")
    if os.path.exists(alpha_ffn_path):
        alpha_ffn = torch.load(alpha_ffn_path, map_location="cpu").float()
    else:
        alpha_ffn = None
        print("WARNING: alpha_ffn.pt not found -- every FFN layer (including the "
              "paper's SS4.3 late-layer exclusion window) will merge at a flat "
              "coefficient of 1.0.")

    # Load θ_R
    dtype = getattr(torch, cfg["dtype_str"])
    print(f"Loading θ_R from {cfg['model_r_path']}...")
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_r_path"], torch_dtype=dtype, device_map="cpu"
    )
    model.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_r_path"])

    num_q_heads = model.config.num_attention_heads
    num_layers = model.config.num_hidden_layers
    gqa_ratio = num_q_heads // kv_heads  # e.g. 16 // 2 = 8

    for pt in ("q", "o"):
        assert alpha[pt].shape == (num_layers, num_q_heads), (
            f"alpha_{pt}.pt shape {tuple(alpha[pt].shape)} != expected "
            f"({num_layers}, {num_q_heads}) -- coefficients_dir doesn't match "
            "this task vector/model; a silent shape-compatible mismatch here "
            "would apply wrong coefficients."
        )
    for pt in ("k", "v"):
        assert alpha[pt].shape == (num_layers, kv_heads), (
            f"alpha_{pt}.pt shape {tuple(alpha[pt].shape)} != expected "
            f"({num_layers}, {kv_heads}) -- coefficients_dir doesn't match "
            "this task vector/model; a silent shape-compatible mismatch here "
            "would apply wrong coefficients."
        )

    attn_mod_count = 0
    ffn_mod_count = 0

    with torch.no_grad():
        # Apply Q/K — K deltas accumulated per KV slot then averaged
        for li, heads_data in ptv.get("qk", {}).items():
            layer = model.model.layers[li]
            kv_acc_k = {}
            kv_cnt_k = {}
            for h, hdata in heads_data.items():
                if "dQ_proj" in hdata:
                    a_q = alpha["q"][li, h].item()
                    d = hdata["dQ_proj"].float()
                    layer.self_attn.q_proj.weight.data[h*head_dim:(h+1)*head_dim, :] += \
                        (a_q * d.T).to(dtype)
                    attn_mod_count += 1
                kv_h = h // gqa_ratio
                if "dK_proj" in hdata:
                    d = hdata["dK_proj"].float().T
                    kv_acc_k.setdefault(kv_h, torch.zeros_like(d))
                    kv_acc_k[kv_h] += d
                    kv_cnt_k[kv_h] = kv_cnt_k.get(kv_h, 0) + 1
            for kv_h, acc in kv_acc_k.items():
                a_k = alpha["k"][li, kv_h].item()
                avg = acc / kv_cnt_k[kv_h]
                layer.self_attn.k_proj.weight.data[kv_h*head_dim:(kv_h+1)*head_dim, :] += \
                    (a_k * avg).to(dtype)
                attn_mod_count += 1

        # Apply V/O — V deltas accumulated per KV slot then averaged
        for li, heads_data in ptv.get("vo", {}).items():
            layer = model.model.layers[li]
            kv_acc_v = {}
            kv_cnt_v = {}
            for h, hdata in heads_data.items():
                kv_h = h // gqa_ratio
                if "dV_proj" in hdata:
                    d = hdata["dV_proj"].float().T
                    kv_acc_v.setdefault(kv_h, torch.zeros_like(d))
                    kv_acc_v[kv_h] += d
                    kv_cnt_v[kv_h] = kv_cnt_v.get(kv_h, 0) + 1
                if "dO_proj" in hdata:
                    a_o = alpha["o"][li, h].item()
                    d = hdata["dO_proj"].float()
                    layer.self_attn.o_proj.weight.data[:, h*head_dim:(h+1)*head_dim] += \
                        (a_o * d).to(dtype)
                    attn_mod_count += 1
            for kv_h, acc in kv_acc_v.items():
                a_v = alpha["v"][li, kv_h].item()
                avg = acc / kv_cnt_v[kv_h]
                layer.self_attn.v_proj.weight.data[kv_h*head_dim:(kv_h+1)*head_dim, :] += \
                    (a_v * avg).to(dtype)
                attn_mod_count += 1

        # Apply FFN. If alpha_ffn is available, use the per-layer coefficient
        # (mean of that layer's Q/O head-level alphas); otherwise fall back to
        # a flat coefficient of 1.0 (previous behavior).
        for li, ffn_data in ptv.get("ffn", {}).items():
            layer = model.model.layers[li]
            a_ffn = float(alpha_ffn[li].item()) if alpha_ffn is not None else 1.0
            if "dGate_proj" in ffn_data:
                d = ffn_data["dGate_proj"].float()
                layer.mlp.gate_proj.weight.data += (a_ffn * d).to(dtype)
                ffn_mod_count += 1
            if "dUp_proj" in ffn_data:
                d = ffn_data["dUp_proj"].float()
                layer.mlp.up_proj.weight.data += (a_ffn * d).to(dtype)
                ffn_mod_count += 1
            if "dDown_T_proj" in ffn_data:
                d = ffn_data["dDown_T_proj"].float()
                w = layer.mlp.down_proj.weight
                # down_proj is [hidden_size, intermediate_size]; these differ
                # for every supported backbone (e.g. 2048 vs 11008).
                if d.shape == w.shape:
                    w.data += (a_ffn * d).to(dtype)
                elif d.T.shape == w.shape:
                    w.data += (a_ffn * d.T).to(dtype)
                else:
                    raise ValueError(
                        f"layer {li}: dDown_T_proj shape {tuple(d.shape)} matches "
                        f"neither down_proj.weight {tuple(w.shape)} nor its transpose"
                    )
                ffn_mod_count += 1

    # Fixed name -- run.py's run_merge expects f"{ckpt_dir}/merged" back.
    out_dir = os.path.join(cfg["checkpoint_dir"], "merged")
    os.makedirs(out_dir, exist_ok=True)

    print(f"Saving merged model to {out_dir}...")
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    with open(os.path.join(out_dir, "config_snapshot.json"), "w") as f:
        json.dump(cfg, f, indent=2, default=str)

    print(f"\nApplied {attn_mod_count} attention head deltas, {ffn_mod_count} FFN deltas")


if __name__ == "__main__":
    main()
