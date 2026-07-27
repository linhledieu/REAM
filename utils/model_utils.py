import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _dtype(cfg):
    return getattr(torch, cfg["dtype_str"])


def load_reasoning_model(cfg):
    """cfg["attn_implementation"] defaults to "eager" -- required by any
    caller that reads model(...).attentions (e.g. 01_head_reasoning_aware.py's
    Cond.1/Cond.2 retrieval criterion). Callers that never request
    output_attentions (e.g. 02_head_update_sensitivity.py's Fisher pass,
    which only needs logits/gradients) can pass "sdpa" for faster, lower-
    memory forward+backward -- SDPA doesn't expose per-head attention
    weights, so it's unsafe for anything reading .attentions."""
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_r_path"],
        torch_dtype=_dtype(cfg),
        device_map=cfg["device"],
        attn_implementation=cfg.get("attn_implementation", "eager"),
    )
    model.requires_grad_(True)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_r_path"])
    return model, tokenizer


def get_head_config(model):
    mc = model.config
    num_attention_heads = mc.num_attention_heads
    num_key_value_heads = getattr(mc, "num_key_value_heads", num_attention_heads)
    head_dim = mc.hidden_size // num_attention_heads
    return {
        "num_layers": mc.num_hidden_layers,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
        "kv_head_dim": head_dim,
    }


def get_qkvo_param_names(model):
    pattern = re.compile(r"^(.+\.layers\.)(\d+)(\.self_attn\.(q|k|v|o)_proj\.weight)$")
    layer_proj: dict[str, dict[int, str]] = {
        "q_proj": {}, "k_proj": {}, "v_proj": {}, "o_proj": {}
    }
    for key in model.state_dict().keys():
        m = pattern.match(key)
        if m:
            layer_idx = int(m.group(2))
            proj = m.group(4) + "_proj"
            layer_proj[proj][layer_idx] = key

    num_layers = max(max(d.keys()) for d in layer_proj.values() if d) + 1

    result = {}
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        assert len(layer_proj[proj]) == num_layers, (
            f"{proj}: found {len(layer_proj[proj])} layers, expected {num_layers}"
        )
        result[proj] = [layer_proj[proj][l] for l in range(num_layers)]
    return result
