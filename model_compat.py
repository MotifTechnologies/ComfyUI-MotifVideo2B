"""Checkpoint-layout compatibility helpers for Motif-Video.

The official Hugging Face checkpoint changed its attention key layout after
the original ComfyUI integration was written.  Keep detection and key
normalization independent from ComfyUI imports so the compatibility contract
can be tested with lightweight shape-only fixtures.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

_ATTENTION_HEAD_DIM = 128
_DEFAULT_DECODER_LAYERS = 8
_MOTIF_MARKERS = (
    "x_embedder.proj.weight",
    "context_embedder.linear_1.weight",
    "proj_out.weight",
)
_WRAPPER_PREFIXES = (
    "",
    "transformer.",
    "model.diffusion_model.",
    "diffusion_model.",
)
_BLOCK_RE = r"(?P<block>(?:single_)?transformer_blocks\.\d+)"
_NESTED_CROSS_RE = re.compile(
    rf"^{_BLOCK_RE}\.attn\."
    r"(?P<name>cross_attn_query_proj|cross_attn_query_norm|cross_attn_out_proj)\."
    r"(?P<param>weight|bias)$"
)


def _ordered_unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _candidate_prefixes(key_prefix: str) -> list[str]:
    base = key_prefix or ""
    candidates = [base]
    if base:
        candidates.extend(f"{base}{suffix}" for suffix in _WRAPPER_PREFIXES[1:])
    else:
        candidates.extend(_WRAPPER_PREFIXES[1:])
    return _ordered_unique(candidates)


def _shape(value: Any) -> tuple[int, ...] | None:
    try:
        return tuple(int(dimension) for dimension in value.shape)
    except (AttributeError, TypeError, ValueError):
        return None


def find_motif_weight_prefix(
    state_dict: Mapping[str, Any], key_prefix: str = ""
) -> str | None:
    """Return the prefix that contains a Motif transformer state dict."""

    for prefix in _candidate_prefixes(key_prefix):
        if not all(f"{prefix}{marker}" in state_dict for marker in _MOTIF_MARKERS):
            continue
        if any(
            isinstance(key, str)
            and key.startswith(
                (
                    f"{prefix}transformer_blocks.",
                    f"{prefix}single_transformer_blocks.",
                )
            )
            for key in state_dict
        ):
            return prefix
    return None


def _count_contiguous_blocks(
    state_dict: Mapping[str, Any], prefix: str, stem: str
) -> int:
    pattern = re.compile(rf"^{re.escape(prefix + stem)}\.(\d+)\.")
    indexes = {
        int(match.group(1))
        for key in state_dict
        if isinstance(key, str) and (match := pattern.match(key)) is not None
    }
    if not indexes:
        return 0
    expected = set(range(max(indexes) + 1))
    return len(indexes) if indexes == expected else 0


def _cross_attention_layout(
    state_dict: Mapping[str, Any], prefix: str, stem: str
) -> str | None:
    escaped = re.escape(prefix + stem)
    layouts = (
        ("legacy", re.compile(rf"^{escaped}\.\d+\.cross_attn_query_proj\.weight$")),
        (
            "nested",
            re.compile(rf"^{escaped}\.\d+\.attn\.cross_attn_query_proj\.weight$"),
        ),
        ("dedicated", re.compile(rf"^{escaped}\.\d+\.cross_attn\.to_q\.weight$")),
    )
    for layout, pattern in layouts:
        if any(isinstance(key, str) and pattern.match(key) for key in state_dict):
            return layout
    return None


def _runtime_cross_attention_layout(detected_layout: str | None) -> str:
    # The intermediate nested layout normalizes to the original local modules.
    return "dedicated" if detected_layout == "dedicated" else "legacy"


def detect_motif_unet_config(
    state_dict: Mapping[str, Any],
    key_prefix: str = "",
) -> dict[str, Any] | None:
    """Detect Motif architecture parameters from checkpoint key shapes.

    Supports the original block-level Shared Cross-Attention keys, the
    intermediate ``attn.cross_attn_*`` conversion, the current dedicated
    ``cross_attn.*`` Diffusers layout, and common wrapper prefixes.
    """

    prefix = find_motif_weight_prefix(state_dict, key_prefix)
    if prefix is None:
        return None

    x_shape = _shape(state_dict[f"{prefix}x_embedder.proj.weight"])
    context_shape = _shape(state_dict[f"{prefix}context_embedder.linear_1.weight"])
    output_shape = _shape(state_dict[f"{prefix}proj_out.weight"])
    if x_shape is None or context_shape is None or output_shape is None:
        return None
    if len(x_shape) != 5 or len(context_shape) != 2 or len(output_shape) != 2:
        return None
    if any(dimension <= 0 for dimension in (*x_shape, *context_shape, *output_shape)):
        return None

    inner_dim = x_shape[0]
    if inner_dim % _ATTENTION_HEAD_DIM != 0:
        return None
    if context_shape[0] != inner_dim or output_shape[1] != inner_dim:
        return None

    patch_size_t = x_shape[2]
    patch_size = x_shape[3]
    if x_shape[4] != patch_size:
        return None
    patch_volume = patch_size_t * patch_size * patch_size
    if output_shape[0] % patch_volume != 0:
        return None

    num_layers = _count_contiguous_blocks(state_dict, prefix, "transformer_blocks")
    num_single_layers = _count_contiguous_blocks(
        state_dict, prefix, "single_transformer_blocks"
    )
    if num_layers == 0 or num_single_layers == 0:
        return None

    dual_layout = _cross_attention_layout(state_dict, prefix, "transformer_blocks")
    single_layout = _cross_attention_layout(
        state_dict, prefix, "single_transformer_blocks"
    )

    image_shape = None
    image_weight = state_dict.get(f"{prefix}image_embedder.linear_1.weight")
    if image_weight is not None:
        image_shape = _shape(image_weight)
        if (
            image_shape is None
            or len(image_shape) != 2
            or any(dimension <= 0 for dimension in image_shape)
            or image_shape[0] != image_shape[1]
        ):
            return None

    return {
        "image_model": "motif_video",
        "in_channels": x_shape[1],
        "out_channels": output_shape[0] // patch_volume,
        "num_attention_heads": inner_dim // _ATTENTION_HEAD_DIM,
        "attention_head_dim": _ATTENTION_HEAD_DIM,
        "num_layers": num_layers,
        "num_single_layers": num_single_layers,
        "num_decoder_layers": min(_DEFAULT_DECODER_LAYERS, num_single_layers),
        "text_embed_dim": context_shape[1],
        "image_embed_dim": image_shape[1] if image_shape is not None else None,
        "patch_size": patch_size,
        "patch_size_t": patch_size_t,
        # RoPE parameters are architecture constants and are not encoded in weights.
        "rope_axes_dim": [16, 56, 56],
        "rope_theta": 10000.0,
        "enable_text_cross_attention_dual": dual_layout is not None,
        "enable_text_cross_attention_single": single_layout is not None,
        "cross_attention_layout_dual": _runtime_cross_attention_layout(dual_layout),
        "cross_attention_layout_single": _runtime_cross_attention_layout(single_layout),
    }


def _nested_alias_target(key: str) -> str | None:
    match = _NESTED_CROSS_RE.match(key)
    if match is None:
        return None
    return f"{match['block']}.{match['name']}.{match['param']}"


def normalize_motif_state_dict(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize wrappers and intermediate aliases to local model keys.

    Current dedicated ``cross_attn.*`` keys are intentionally retained so the
    corresponding ops-aware module receives every checkpoint weight. Canonical
    legacy keys take precedence over intermediate aliases. The input mapping is
    never mutated.
    """

    prefix = find_motif_weight_prefix(state_dict, "") or ""
    stripped: dict[str, Any] = {}
    for key, value in state_dict.items():
        normalized_key = (
            key[len(prefix) :]
            if prefix and isinstance(key, str) and key.startswith(prefix)
            else key
        )
        stripped[normalized_key] = value

    output: dict[str, Any] = {}
    aliases: list[tuple[str, Any]] = []
    for key, value in stripped.items():
        target = _nested_alias_target(key) if isinstance(key, str) else None
        if target is None:
            output[key] = value
        else:
            aliases.append((target, value))

    for target, value in aliases:
        output.setdefault(target, value)
    return output


__all__ = [
    "detect_motif_unet_config",
    "find_motif_weight_prefix",
    "normalize_motif_state_dict",
]
