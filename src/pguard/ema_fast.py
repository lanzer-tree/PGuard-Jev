# Chunked multi-scale causal EMA, mathematically identical to
# PGuard's FrozenCausalEMA token loop (PlugGuard EMA architecture).
#
# y_t = alpha * x_t + (1 - alpha) * y_{t-1},  y_{-1} = 0
#
# Within a chunk of length C starting at s, with b = 1 - alpha:
#   y_{s+j} = b^{j+1} * y_{s-1} + b^j * cumsum_i(alpha * x_{s+i} / b^i)
# Chunk carries are propagated sequentially, so the result equals the
# per-token recurrence up to fp32 rounding. Inputs are frozen-backbone
# features (no autograd), so this is a forward-only kernel.

import torch


def chunked_causal_ema(x, padding_mask, alphas, sent_mask, chunk_size):
    """x: (N, S, H) fp32; padding_mask: (N, S) or None; alphas: (n_heads, H).

    sent_mask: (S,) bool or None. Returns a list of (N, S', H) tensors, one
    per EMA scale, holding outputs at sent_mask positions (all positions if
    sent_mask is None).
    """
    N, S, H = x.shape
    n_heads = alphas.shape[0]
    device = x.device
    dtype = x.dtype

    if padding_mask is not None:
        x = x * padding_mask.unsqueeze(-1).to(dtype)

    if sent_mask is None:
        keep_positions = torch.arange(S, device=device)
    else:
        keep_positions = sent_mask.nonzero(as_tuple=True)[0]
    n_keep = keep_positions.numel()

    # per-chunk position tables
    j = torch.arange(chunk_size, device=device, dtype=dtype)  # (C,)
    outputs = []
    for head_idx in range(n_heads):
        alpha = alphas[head_idx].to(device=device, dtype=dtype)  # (H,)
        b = 1.0 - alpha
        # b^p for p in [0, chunk_size]; inverse powers stay modest because
        # chunk_size << shortest effective length is not required, only
        # chunk_size / tau_min <= ~6 keeps fp32 well conditioned
        powers = b.unsqueeze(0).pow(j.unsqueeze(1))  # (C, H)
        inv_powers = b.unsqueeze(0).pow(-j.unsqueeze(1))  # (C, H)
        b_chunk = b.pow(chunk_size)  # (H,)

        carry = torch.zeros(N, H, device=device, dtype=dtype)
        kept = []
        for start in range(0, S, chunk_size):
            end = min(start + chunk_size, S)
            clen = end - start
            xc = x[:, start:end, :]  # (N, c, H)
            p = powers[:clen]  # (c, H)
            ip = inv_powers[:clen]
            scaled = xc * alpha * ip  # (N, c, H)
            csum = torch.cumsum(scaled, dim=1)  # (N, c, H)
            # y_j = b^{j+1} * carry + b^j * csum_j
            yc = carry.unsqueeze(1) * (p * b) + csum * p  # (N, c, H)
            carry = yc[:, -1, :]
            if n_keep > 0:
                local = keep_positions[(keep_positions >= start) & (keep_positions < end)] - start
                if local.numel() > 0:
                    kept.append(yc[:, local, :])
        if n_keep > 0:
            outputs.append(torch.cat(kept, dim=1))
        else:
            outputs.append(torch.zeros(N, 0, H, device=device, dtype=dtype))
    return outputs