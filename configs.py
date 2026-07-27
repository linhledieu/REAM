"""Central configuration for all REAM pipeline stages:

01_head_reasoning_aware.py -> 02_head_update_sensitivity.py ->
03_allocation.py -> 04_merge.py -> run.py

Each script receives --domain and loads its configuration here. To add a
domain or backbone, copy an existing entry and update the paths and settings.

Correctness-critical fields:

* chat_boundary / field_end_marker: must match the backbone's chat template;
  used to separate prompt and response and bound prompt-field masks.
* h_q / h_kv: query and KV head counts. Incorrect values silently corrupt
  GQA grouping in Fisher aggregation and merging.
* late_start / late_end: backbone-specific FFN exclusion window (§4.3).
  Re-validate it before applying the configuration to another backbone.

DOMAINS/get() serves the main pipeline. load_config()/get_defaults() provides
04_merge.py with JSON-serializable overrides because it runs as a subprocess.
"""

import json

DOMAINS = {
    "<domain_name>": {
        "backbone": "<backbone_identifier>",           # e.g. "qwen2.5-3b"
        "num_layers": None,                             # int, from model config
        "h_q": None,                                    # num_attention_heads
        "h_kv": None,                                   # num_key_value_heads
        "head_dim": None,                                # per-head dimension
        "chat_boundary": "<|im_start|>assistant",       # must match backbone's chat template
        "field_end_marker": "<|im_end|>",
        "late_start": None,                              # first excluded FFN layer index
        "late_end": None,                                # one past the last excluded FFN layer index

        "model_r_path": "<path_to_slow_thinking_checkpoint>",       # theta_S
        "base_path": "<path_to_shared_base_checkpoint>",             # theta_B
        "tallrec_path": "<path_to_fast_thinking_checkpoint>",        # theta_F
        "task_vector_path": "<path_to_task_vector_pickle>",          # built by utils/build_task_vectors.py
        "dr_masks_path": "<path_to_span_masks_pickle>",               # or None if not needed to rerun

        "retrieval_criticality_dir": "<path_to_retrieval_criticality_output_dir>",
        "step1_val_predictions_path": "<path_to_validation_predictions_jsonl>", # or None
        "fisher_base": "<path_to_fisher_sensitivity_output_dir>",

        "test_data": "<path_to_test_split_parquet_or_equivalent>",

        # Optional, only if this backbone/dtype combination needs it:
        # "step1_dtype": "bfloat16",  # override if float16 causes numerical
        #                              # issues (e.g. attention-softmax overflow)
        #                              # for your specific backbone.
    },
}

# Shared REAM recipe hyperparameters (identical across domains/backbones in
# all production runs reported in the paper). The paper's s_b =
# exp(gamma*(kappa_b + faith_b)) * d_b uses a single shared GAMMA scaling
# both kappa and faith -- not two separate coefficients -- so there is
# deliberately no separate "beta_faith" constant here.
ALPHA_BAR = 1.0   # bar-alpha: per-coefficient cap
GAMMA = 3.0       # gamma: exponential-multiplier strength
FRAC = 0.30       # rho: injection-budget fraction
LATE_CEIL = 0.0   # merge coefficient enforced for excluded late FFN layers


def get(domain: str) -> dict:
    if domain not in DOMAINS:
        raise ValueError(f"Unknown domain {domain!r}. Choices: {sorted(DOMAINS)}")
    return DOMAINS[domain]


def get_defaults() -> dict:
    """Defaults for 04_merge.py, overridden via load_config's JSON string."""
    return {
        "model_r_path": "",          # path to RecZero reasoning model dir
        "task_vector_path": "",       # path to raw fast-thinking task vector pickle (Delta_F)
        "dtype_str": "bfloat16",
        "coefficients_dir": "outputs/coefficients",
        "checkpoint_dir": "outputs/checkpoints",
    }


def load_config(override_json_str: str = None) -> dict:
    cfg = get_defaults()
    if override_json_str is not None:
        cfg.update(json.loads(override_json_str))
    return cfg