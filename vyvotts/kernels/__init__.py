"""
Flash Attention 3 support for VyvoTTS via the `kernels` library.

Provides FA3 when available, falls back to PyTorch SDPA otherwise.
Override with environment variable:
  VYVO_USE_FA3=0  - force SDPA instead of Flash Attention 3
"""

import os
import pathlib

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Flash Attention 3 via `kernels` library
# ---------------------------------------------------------------------------
_HAS_FA3 = False
_fa3_kernel = None
_FA3_DTYPES = (torch.float16, torch.bfloat16)

if os.environ.get("VYVO_USE_FA3") != "0":
    try:
        # Ensure HF Hub cache is writable
        _hf_home = os.environ.get("HF_HOME", "")
        if not _hf_home or not os.access(_hf_home, os.W_OK):
            os.environ["HF_HOME"] = str(pathlib.Path.home() / ".cache" / "huggingface")
        from kernels import get_kernel
        _fa3_kernel = get_kernel("kernels-community/flash-attn3")
        _HAS_FA3 = True
    except Exception:
        _HAS_FA3 = False


def flash_attention(q, k, v, attn_mask=None, is_causal=False):
    """Flash Attention dispatch: FA3 when available, SDPA fallback otherwise.

    FA3 is used when all conditions are met:
      - kernels-community/flash-attn3 loaded successfully
      - no arbitrary attention mask (attn_mask is None)
      - dtype is fp16 or bf16 (FA3 requirement)

    Otherwise falls back to PyTorch SDPA (which uses FA2 internally when possible).

    Args:
        q, k, v: [B, S, H, D] (BSHD format)
        attn_mask: optional attention mask
        is_causal: causal masking

    Returns:
        [B, S, H, D]
    """
    if _HAS_FA3 and attn_mask is None and q.dtype in _FA3_DTYPES:
        return _fa3_kernel.flash_attn_func(
            q, k, v, softmax_scale=None, causal=is_causal,
        )
    # SDPA fallback - transpose to BHSD format
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        attn_mask=attn_mask, is_causal=is_causal,
    )
    return out.transpose(1, 2)


# Expose for introspection
USING_FA3 = _HAS_FA3

__all__ = ["flash_attention", "USING_FA3"]
