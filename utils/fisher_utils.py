import torch


def accumulate_head_risk(
    grad: torch.Tensor, delta_sq: torch.Tensor, H: int, h_dim: int, proj_type: str
) -> torch.Tensor:
    """
    Per-head injection risk d_h = sum_i F_{h,i} * Delta_i^2 (elementwise product
    before the sum -- NOT sum(F) * sum(Delta^2), which was the old, wrong,
    scalar-collapse formula).

    grad: raw gradient tensor for this projection's weight matrix
          ([H*h_dim, in_features] for q/k/v, [out_features, H*h_dim] for o).
    delta_sq: pre-squared, pre-reshaped Delta_F slice for this same weight
              matrix, already reshaped to match grad_r below (NOT raw grad shape).
    Returns: [H] tensor, one risk value per head.
    """
    if proj_type in ("q", "k", "v"):
        grad_r = grad.view(H, h_dim, -1)
        assert delta_sq.shape == grad_r.shape, (
            f"delta_sq shape {tuple(delta_sq.shape)} != grad_r shape {tuple(grad_r.shape)}"
        )
        return ((grad_r ** 2) * delta_sq).sum(dim=(1, 2))
    elif proj_type == "o":
        out_features = grad.shape[0]
        grad_r = grad.view(out_features, H, h_dim)
        assert delta_sq.shape == grad_r.shape, (
            f"delta_sq shape {tuple(delta_sq.shape)} != grad_r shape {tuple(grad_r.shape)}"
        )
        return ((grad_r ** 2) * delta_sq).sum(dim=(0, 2))
    else:
        raise ValueError(f"unknown proj_type {proj_type!r}")
