import torch


def average_kv_group_deltas(
    per_query_head_delta: torch.Tensor, H_q: int, H_kv: int, head_axis: int = 0
) -> torch.Tensor:
    """ 
    Average per-query-head deltas into per-KV-head deltas via contiguous GQA grouping.

    per_query_head_delta: tensor with a `head_axis` dim of size H_q, e.g.
        [H_q, h_dim, in_features] for k/v (head_axis=0), or
        [out_features, H_q, h_dim] for o-style layout (head_axis=1).
        Other dims are preserved.
    H_q, H_kv: query/kv head counts; gqa_ratio = H_q // H_kv must be exact.
    head_axis: axis of `per_query_head_delta` indexing query heads.

    Returns: same tensor with `head_axis` reduced to size H_kv; group kv_h
    is the mean of query heads [kv_h*ratio, (kv_h+1)*ratio).

    Grouping: query head h -> kv-head (h // gqa_ratio), CONTIGUOUS (matches
    HF's repeat_kv). Do NOT use h % H_kv (interleaved, confirmed buggy).
    """
    assert per_query_head_delta.shape[head_axis] == H_q, (
        f"expected size {H_q} on axis {head_axis}, got shape {tuple(per_query_head_delta.shape)}"
    )
    assert H_q % H_kv == 0, f"H_q={H_q} not divisible by H_kv={H_kv}"
    gqa_ratio = H_q // H_kv

    moved = per_query_head_delta.movedim(head_axis, 0)  # [H_q, ...]
    trailing_shape = moved.shape[1:]
    grouped = moved.reshape(H_kv, gqa_ratio, *trailing_shape)  # [H_kv, ratio, ...]
    averaged = grouped.mean(dim=1)  # [H_kv, ...]
    return averaged.movedim(0, head_axis)
