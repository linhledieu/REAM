#!/usr/bin/env python3
"""Build the RAW fast-thinking task vector Delta_F =
theta_F - theta_B for any of the four domain/backbone pairings, where
theta_F is a TallRec-style direct-rating model and theta_B is the shared
Instruct base checkpoint.

Usage:
  python build_task_vectors.py --domain book
"""
import argparse
import pickle

import torch
from transformers import AutoModelForCausalLM

import configs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=sorted(configs.DOMAINS))
    args = ap.parse_args()

    cfg = configs.get(args.domain)
    H_Q, H_KV, HEAD_DIM, NUM_LAYERS = cfg["h_q"], cfg["h_kv"], cfg["head_dim"], cfg["num_layers"]
    GQA_RATIO = H_Q // H_KV

    print(f"[{args.domain}] Loading base model from {cfg['base_path']}...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(cfg["base_path"], torch_dtype=torch.float32, device_map="cpu")
    print(f"[{args.domain}] Loading TallRec model from {cfg['tallrec_path']}...", flush=True)
    donor = AutoModelForCausalLM.from_pretrained(cfg["tallrec_path"], torch_dtype=torch.float32, device_map="cpu")

    # config derived purely from the model's own architecture
    out_config = {
        "merge_types": "qkvof",
        "selected_layers": list(range(NUM_LAYERS)),
        "selected_heads": list(range(H_Q)),
        "d_model": donor.config.hidden_size,
        "n_heads": H_Q,
        "head_dim": HEAD_DIM,
        "kv_heads": H_KV,
    }

    ptv = {"qk": {}, "vo": {}, "ffn": {}}

    for l in range(NUM_LAYERS):
        b_layer = base.model.layers[l]
        d_layer = donor.model.layers[l]

        dq_full = (d_layer.self_attn.q_proj.weight.data - b_layer.self_attn.q_proj.weight.data)
        dk_full = (d_layer.self_attn.k_proj.weight.data - b_layer.self_attn.k_proj.weight.data)
        dv_full = (d_layer.self_attn.v_proj.weight.data - b_layer.self_attn.v_proj.weight.data)
        do_full = (d_layer.self_attn.o_proj.weight.data - b_layer.self_attn.o_proj.weight.data)

        ptv["qk"][l] = {}
        ptv["vo"][l] = {}
        for h in range(H_Q):
            kv_h = h // GQA_RATIO
            dQ = dq_full[h * HEAD_DIM:(h + 1) * HEAD_DIM, :].T.contiguous()
            dK = dk_full[kv_h * HEAD_DIM:(kv_h + 1) * HEAD_DIM, :].T.contiguous()
            dV = dv_full[kv_h * HEAD_DIM:(kv_h + 1) * HEAD_DIM, :].T.contiguous()
            dO = do_full[:, h * HEAD_DIM:(h + 1) * HEAD_DIM].contiguous()
            ptv["qk"][l][h] = {"dQ_proj": dQ.cpu(), "dK_proj": dK.cpu()}
            ptv["vo"][l][h] = {"dV_proj": dV.cpu(), "dO_proj": dO.cpu()}

        d_gate = (d_layer.mlp.gate_proj.weight.data - b_layer.mlp.gate_proj.weight.data).cpu()
        d_up = (d_layer.mlp.up_proj.weight.data - b_layer.mlp.up_proj.weight.data).cpu()
        d_down_t = (d_layer.mlp.down_proj.weight.data - b_layer.mlp.down_proj.weight.data).T.contiguous().cpu()
        ptv["ffn"][l] = {"dGate_proj": d_gate, "dUp_proj": d_up, "dDown_T_proj": d_down_t}

        if (l + 1) % 6 == 0 or l == 0:
            print(f"[{args.domain}] layer {l+1}/{NUM_LAYERS} done", flush=True)

    # Sanity: dK_proj/dV_proj must be identical across all heads sharing a KV
    # group -- they are direct reads of the same physical weight (GQA
    # sharing), not independent per-head values.
    l0 = ptv["qk"][0]
    for g in range(H_KV):
        members = list(range(g * GQA_RATIO, (g + 1) * GQA_RATIO))
        ref = l0[members[0]]["dK_proj"]
        for h in members[1:]:
            assert torch.allclose(l0[h]["dK_proj"], ref, atol=1e-6), f"group {g} K mismatch at head {h}"
    print(f"[{args.domain}] Sanity check passed: dK_proj identical across heads sharing a KV group.", flush=True)

    out = {"task_vectors": ptv, "config": out_config}
    with open(cfg["task_vector_path"], "wb") as f:
        pickle.dump(out, f)
    print(f"[{args.domain}] Saved {cfg['task_vector_path']}", flush=True)


if __name__ == "__main__":
    main()
