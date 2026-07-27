#!/usr/bin/env python3
"""
Step 1 -- Head-Level Reasoning Importance (\\S4.1 of the paper): retrieval
criticality R_h/kappa and decision faithfulness. TF-IDF variant: retrieval
events on stopword/punctuation tokens are dropped entirely, and surviving
content-token events are weighted by tf * idf.

Saves R_h_analytical_matrix.npy (retrieval criticality, the variant
03_allocation.py / run.py consume) and rate_attention_faithfulness.npz
(decision faithfulness) directly in one pass.

Usage:
  python 01_head_reasoning_aware.py --domain book --gpu 0
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import configs
from utils.calibration_set import load_filtered_samples
from utils.tfidf_utils import (
    is_stopword_or_punct_token,
    build_idf_table,
    build_sample_tf,
)
from utils.span_masks import (
    find_prompt_length,
    find_section_spans,
    build_prompt_field_masks,
    get_section,
    build_kt_mask,
    build_rate_attention_masks,
)

MAX_SEQ_LEN = 6144


# ─── Main pass ──────────────────────────────────────────────────────────────

def run(cfg, out_dir, gpu_id, samples=None):
    """samples: optional pre-selected list, bypassing load_filtered_samples
    (e.g. for subsample-stability checks that need a specific subset)."""
    device = f"cuda:{gpu_id}"
    print(f"GPU={gpu_id}  device={device}")

    if samples is not None:
        d_slow = samples
    else:
        jsonl_path = cfg["step1_val_predictions_path"]
        if jsonl_path is None:
            raise ValueError(
                "configs.py has step1_val_predictions_path=None for this domain"
            )
        d_slow = load_filtered_samples(jsonl_path)
    total = len(d_slow)
    print(f"Total filtered samples: {total}")
    if total < 50:
        print(f"WARNING: only {total} valid samples (val set is small)")

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_r_path"])

    print(f"Building TF-IDF table over {total} samples...")
    TFIDF_IDF, TFIDF_DEFAULT_IDF = build_idf_table(d_slow, tokenizer)
    print(f"TF-IDF vocabulary: {len(TFIDF_IDF)} content tokens")

    dtype_str = cfg.get("step1_dtype", "float16")
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_r_path"],
        torch_dtype=getattr(torch, dtype_str),
        device_map=device,
        attn_implementation="eager",
    )
    model.eval()

    NUM_LAYERS = model.config.num_hidden_layers
    NUM_HEADS = model.config.num_attention_heads
    print(f"Model: {NUM_LAYERS} layers x {NUM_HEADS} heads (dtype={dtype_str})")

    attn_modules = [layer.self_attn for layer in model.model.layers]


    g_h_gpu = torch.zeros((NUM_LAYERS, NUM_HEADS), dtype=torch.float32, device=device)
    total_k_size = 0.0
    n_skipped = 0
    t0 = time.time()

    rate_attn_mass_prompt_gpu = torch.zeros((NUM_LAYERS, NUM_HEADS), dtype=torch.float32, device=device)
    rate_attn_mass_analyze_gpu = torch.zeros((NUM_LAYERS, NUM_HEADS), dtype=torch.float32, device=device)
    rate_attn_mass_match_gpu = torch.zeros((NUM_LAYERS, NUM_HEADS), dtype=torch.float32, device=device)
    sample_rate_mass_prompt_gpu = torch.zeros((NUM_LAYERS, NUM_HEADS), dtype=torch.float32, device=device)
    sample_rate_mass_analyze_gpu = torch.zeros((NUM_LAYERS, NUM_HEADS), dtype=torch.float32, device=device)
    sample_rate_mass_match_gpu = torch.zeros((NUM_LAYERS, NUM_HEADS), dtype=torch.float32, device=device)
    n_samples_with_rate_token = 0

    chat_boundary = cfg["chat_boundary"]
    field_end_marker = cfg["field_end_marker"]

    for si, sample in enumerate(d_slow):
        sid = sample.get("id", si)
        hooks = []
        try:
            full_text = sample["prompt"] + sample["prediction_text"]
            enc = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=MAX_SEQ_LEN)
            input_ids = enc["input_ids"]
            total_len = input_ids.shape[1]

            if total_len >= MAX_SEQ_LEN:
                print(f"SKIP sample {sid}: truncated at {MAX_SEQ_LEN}")
                n_skipped += 1
                continue

            ids_list = input_ids[0].tolist()
            prompt_length = find_prompt_length(ids_list, tokenizer, chat_boundary)
            output_length = total_len - prompt_length
            if output_length <= 0:
                continue

            section_spans = find_section_spans(sample["prediction_text"], tokenizer)
            field_masks = build_prompt_field_masks(sample["prompt"], prompt_length, tokenizer, field_end_marker)
            sample_tf = build_sample_tf(sample["prompt"], tokenizer)
            ids_np = np.array(ids_list, dtype=np.int64)

            c1_entries = []
            rate_attn_entries = []  # abs_t positions of every rate-section token -- no C1 gating
            seen_sections_this_sample = set()  # denominator is counted once per (sample, section)
            for t in range(output_length):
                abs_t = prompt_length + t
                w_t = ids_list[abs_t]
                section = get_section(t, section_spans)
                if section == "other":
                    continue

                total_visible = abs_t

                # Attention-mass faithfulness measure runs independently of the
                # C1/C2 retrieval-success pipeline below -- every rate token is
                # included unconditionally.
                if section == "rate":
                    rate_attn_entries.append(abs_t)
                    continue

                # Stopwords/punctuation are excluded from the C1/C2 retrieval
                # pipeline entirely -- they trivially match almost anywhere in
                # the source region, inflating both numerator and denominator
                # of R_h with content-free events.
                if is_stopword_or_punct_token(w_t, tokenizer):
                    continue

                kt = build_kt_mask(t, section, field_masks, section_spans, prompt_length, total_visible)

                # Denominator: |K^(s)(x)| is added once per (sample, section) --
                # the region size is a property of the section/sample, not of
                # each individual decoding step, so it isn't re-added every
                # time a step in that section survives the filters above.
                if section not in seen_sections_this_sample:
                    ksize = int(kt.sum().item())
                    total_k_size += ksize
                    seen_sections_this_sample.add(section)

                k_pos = kt.nonzero(as_tuple=True)[0]
                if k_pos.numel() == 0:
                    continue
                if w_t not in ids_np[k_pos.numpy()]:
                    continue

                weight = sample_tf.get(w_t, 0.0) * TFIDF_IDF.get(w_t, TFIDF_DEFAULT_IDF)
                c1_entries.append((abs_t, w_t, kt, weight))

            if not c1_entries and not rate_attn_entries:
                continue

            sample_rate_mass_prompt_gpu.zero_()
            sample_rate_mass_analyze_gpu.zero_()
            sample_rate_mass_match_gpu.zero_()

            _abs_ts = torch.tensor([e[0] for e in c1_entries], device=device)
            _w_ts = torch.tensor([e[1] for e in c1_entries], device=device)
            _kts_gpu = [e[2].to(device) for e in c1_entries]
            _weights = torch.tensor([e[3] for e in c1_entries], device=device, dtype=torch.float32)
            _ids_gpu = torch.tensor(ids_np, device=device)
            _n_entries = len(c1_entries)

            _rate_abs_ts = torch.tensor(rate_attn_entries, device=device) if rate_attn_entries else None
            _n_rate_entries = len(rate_attn_entries)
            _rate_masks = []
            for abs_t in rate_attn_entries:
                mask_prompt, mask_analyze, mask_match = build_rate_attention_masks(
                    section_spans, prompt_length, abs_t
                )
                _rate_masks.append((mask_prompt.to(device), mask_analyze.to(device), mask_match.to(device)))

            def make_hook(layer_idx):
                def hook(module, args, output):
                    if not isinstance(output, tuple) or len(output) < 2:
                        return
                    attn_w = output[1]
                    if attn_w is None:
                        return

                    attn = attn_w[0]  # (H, S, S)
                    H, S, _ = attn.shape

                    layer_success = torch.zeros(H, device=device, dtype=torch.float32)

                    for idx in range(_n_entries):
                        abs_t = _abs_ts[idx].item()
                        if abs_t >= S:
                            continue
                        row = attn[:, abs_t, :abs_t]
                        j_stars = row.argmax(dim=-1)
                        kt_gpu = _kts_gpu[idx]
                        n_kt = kt_gpu.shape[0]
                        j_clip = j_stars.clamp(max=n_kt - 1)
                        in_kt = kt_gpu[j_clip] & (j_stars < n_kt)
                        right = _ids_gpu[j_stars] == _w_ts[idx]
                        # TF-IDF weight of the retrieved token -- content-rare
                        # tokens contribute more to g_h than common ones.
                        success = (in_kt & right).float() * _weights[idx]

                        layer_success += success

                    # Rate-stage attention-mass faithfulness -- sums raw
                    # (non-argmax) attention weight within each region, per
                    # rate token, per head.
                    rate_mass_prompt = torch.zeros(H, device=device, dtype=torch.float32)
                    rate_mass_analyze = torch.zeros(H, device=device, dtype=torch.float32)
                    rate_mass_match = torch.zeros(H, device=device, dtype=torch.float32)
                    for idx in range(_n_rate_entries):
                        abs_t = _rate_abs_ts[idx].item()
                        if abs_t >= S:
                            continue
                        row = attn[:, abs_t, :abs_t]
                        mask_prompt, mask_analyze, mask_match = _rate_masks[idx]

                        rate_mass_prompt += (row * mask_prompt.unsqueeze(0).float()).sum(dim=-1)
                        rate_mass_analyze += (row * mask_analyze.unsqueeze(0).float()).sum(dim=-1)
                        rate_mass_match += (row * mask_match.unsqueeze(0).float()).sum(dim=-1)

                    g_h_gpu[layer_idx] += layer_success
                    sample_rate_mass_prompt_gpu[layer_idx] += rate_mass_prompt
                    sample_rate_mass_analyze_gpu[layer_idx] += rate_mass_analyze
                    sample_rate_mass_match_gpu[layer_idx] += rate_mass_match

                    rest = output[2:] if len(output) > 2 else ()
                    return (output[0], None) + rest

                return hook

            hooks = [attn_modules[l].register_forward_hook(make_hook(l)) for l in range(NUM_LAYERS)]

            input_ids_dev = input_ids.to(device)
            with torch.no_grad():
                _ = model(input_ids=input_ids_dev, output_attentions=True, return_dict=True)

            for h in hooks:
                h.remove()
            hooks = []

            if _n_rate_entries > 0:
                rate_attn_mass_prompt_gpu += sample_rate_mass_prompt_gpu / _n_rate_entries
                rate_attn_mass_analyze_gpu += sample_rate_mass_analyze_gpu / _n_rate_entries
                rate_attn_mass_match_gpu += sample_rate_mass_match_gpu / _n_rate_entries
                n_samples_with_rate_token += 1

            del input_ids_dev
            torch.cuda.empty_cache()

            if (si + 1) % 50 == 0:
                elapsed = time.time() - t0
                eta = elapsed / (si + 1) * (total - si - 1)
                print(f"[{si+1:4d}/{total}]  {elapsed/60:.1f}m elapsed  eta {eta/60:.1f}m  "
                      f"events={g_h_gpu.sum().item():.0f}  top={g_h_gpu.max().item():.0f}")

        except Exception as exc:
            import traceback
            print(f"ERROR sample {sid}: {exc}")
            traceback.print_exc()
            for h in hooks:
                try:
                    h.remove()
                except Exception:
                    pass
            torch.cuda.empty_cache()
            n_skipped += 1
            continue

    elapsed_total = time.time() - t0
    print(f"\nFinished {total - n_skipped}/{total} samples in {elapsed_total/60:.1f} min (skipped {n_skipped})")

    # R_h/kappa (retrieval criticality), this is the variant
    # 03_allocation.py / run.py consume directly
    g_h = g_h_gpu.cpu().numpy().astype(np.float64)
    R_h = g_h / (total_k_size + 1e-8)
    np.save(str(out_dir / "R_h_analytical_matrix.npy"), R_h)

    avg_attn_to_prompt = rate_attn_mass_prompt_gpu.cpu().numpy().astype(np.float64) / (n_samples_with_rate_token + 1e-8)
    avg_attn_to_analyze = rate_attn_mass_analyze_gpu.cpu().numpy().astype(np.float64) / (n_samples_with_rate_token + 1e-8)
    avg_attn_to_match = rate_attn_mass_match_gpu.cpu().numpy().astype(np.float64) / (n_samples_with_rate_token + 1e-8)

    # faith_{l,h} (decision faithfulness, paper eq. 3): share of each head's
    # RATE-step attention mass directed to MATCH vs ANALYZE (= USER+ITEM) and
    # PROMPT
    faith = avg_attn_to_match / (
        avg_attn_to_match + avg_attn_to_analyze + avg_attn_to_prompt + 1e-8
    )

    np.savez(
        str(out_dir / "rate_attention_faithfulness.npz"),
        avg_attn_to_prompt=avg_attn_to_prompt,
        avg_attn_to_analyze=avg_attn_to_analyze,
        avg_attn_to_match=avg_attn_to_match,
        fine_faithfulness_match=faith,
        n_samples_with_rate_token=np.array([n_samples_with_rate_token]),
    )

    print(f"\nSaved R_h_analytical_matrix.npy, rate_attention_faithfulness.npz to {out_dir}/")
    print(f"Samples used: {total - n_skipped}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=sorted(configs.DOMAINS))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    cfg = configs.get(args.domain)
    out_dir = Path(cfg["retrieval_criticality_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    run(cfg, out_dir, args.gpu)
