from __future__ import annotations

from dataclasses import dataclass

import pytest

from model_compat import (
    detect_motif_unet_config,
    find_motif_weight_prefix,
    normalize_motif_state_dict,
)


@dataclass(frozen=True)
class FakeWeight:
    shape: tuple[int, ...]


def _add_cross_attention(
    state: dict[str, FakeWeight],
    *,
    prefix: str,
    stem: str,
    index: int,
    layout: str,
) -> None:
    block = f"{prefix}{stem}.{index}"
    if layout in {"legacy", "nested"}:
        middle = ".attn" if layout == "nested" else ""
        state[f"{block}{middle}.cross_attn_query_proj.weight"] = FakeWeight(
            (1536, 1536)
        )
        state[f"{block}{middle}.cross_attn_query_proj.bias"] = FakeWeight((1536,))
        state[f"{block}{middle}.cross_attn_query_norm.weight"] = FakeWeight((1536,))
        state[f"{block}{middle}.cross_attn_query_norm.bias"] = FakeWeight((1536,))
        state[f"{block}{middle}.cross_attn_out_proj.weight"] = FakeWeight((1536, 1536))
        state[f"{block}{middle}.cross_attn_out_proj.bias"] = FakeWeight((1536,))
        return

    if layout == "dedicated":
        for projection in ("to_q", "to_k", "to_v"):
            state[f"{block}.cross_attn.{projection}.weight"] = FakeWeight((1536, 1536))
            state[f"{block}.cross_attn.{projection}.bias"] = FakeWeight((1536,))
        state[f"{block}.cross_attn.norm_q.weight"] = FakeWeight((128,))
        state[f"{block}.cross_attn.norm_k.weight"] = FakeWeight((128,))
        state[f"{block}.cross_attn.to_out.0.weight"] = FakeWeight((1536, 1536))
        state[f"{block}.cross_attn.to_out.0.bias"] = FakeWeight((1536,))
        return

    raise ValueError(layout)


def make_state_dict(
    *,
    prefix: str = "",
    single_layout: str | None = "legacy",
    dual_layout: str | None = None,
    image: bool = True,
) -> dict[str, FakeWeight]:
    state = {
        f"{prefix}x_embedder.proj.weight": FakeWeight((1536, 33, 1, 2, 2)),
        f"{prefix}context_embedder.linear_1.weight": FakeWeight((1536, 2560)),
        f"{prefix}proj_out.weight": FakeWeight((64, 1536)),
    }
    if image:
        state[f"{prefix}image_embedder.linear_1.weight"] = FakeWeight((1152, 1152))

    for index in range(12):
        state[f"{prefix}transformer_blocks.{index}.norm1.linear.weight"] = FakeWeight(
            (9216, 1536)
        )
        if dual_layout is not None:
            _add_cross_attention(
                state,
                prefix=prefix,
                stem="transformer_blocks",
                index=index,
                layout=dual_layout,
            )

    for index in range(24):
        state[f"{prefix}single_transformer_blocks.{index}.attn.to_k.weight"] = (
            FakeWeight((1536, 1536))
        )
        # The final eight single-stream blocks are decoder blocks.
        if single_layout is not None and index < 16:
            _add_cross_attention(
                state,
                prefix=prefix,
                stem="single_transformer_blocks",
                index=index,
                layout=single_layout,
            )
    return state


def test_detects_original_shared_attention_layout():
    config = detect_motif_unet_config(make_state_dict(single_layout="legacy"))

    assert config == {
        "image_model": "motif_video",
        "in_channels": 33,
        "out_channels": 16,
        "num_attention_heads": 12,
        "attention_head_dim": 128,
        "num_layers": 12,
        "num_single_layers": 24,
        "num_decoder_layers": 8,
        "text_embed_dim": 2560,
        "image_embed_dim": 1152,
        "patch_size": 2,
        "patch_size_t": 1,
        "rope_axes_dim": [16, 56, 56],
        "rope_theta": 10000.0,
        "enable_text_cross_attention_dual": False,
        "enable_text_cross_attention_single": True,
        "cross_attention_layout_dual": "legacy",
        "cross_attention_layout_single": "legacy",
    }


def test_detects_current_official_checkpoint_architecture():
    config = detect_motif_unet_config(make_state_dict(single_layout="dedicated"))

    assert config == {
        "image_model": "motif_video",
        "in_channels": 33,
        "out_channels": 16,
        "num_attention_heads": 12,
        "attention_head_dim": 128,
        "num_layers": 12,
        "num_single_layers": 24,
        "num_decoder_layers": 8,
        "text_embed_dim": 2560,
        "image_embed_dim": 1152,
        "patch_size": 2,
        "patch_size_t": 1,
        "rope_axes_dim": [16, 56, 56],
        "rope_theta": 10000.0,
        "enable_text_cross_attention_dual": False,
        "enable_text_cross_attention_single": True,
        "cross_attention_layout_dual": "legacy",
        "cross_attention_layout_single": "dedicated",
    }


def test_detects_intermediate_nested_layout_as_legacy_runtime_layout():
    config = detect_motif_unet_config(make_state_dict(single_layout="nested"))

    assert config is not None
    assert config["enable_text_cross_attention_single"] is True
    assert config["cross_attention_layout_single"] == "legacy"


@pytest.mark.parametrize(
    "prefix",
    ["transformer.", "model.diffusion_model.", "diffusion_model."],
)
def test_detects_current_dedicated_layout_with_known_wrappers(prefix: str):
    state = make_state_dict(prefix=prefix, single_layout="dedicated")

    config = detect_motif_unet_config(state)

    assert config is not None
    assert find_motif_weight_prefix(state) == prefix
    assert config["enable_text_cross_attention_single"] is True
    assert config["cross_attention_layout_single"] == "dedicated"


def test_combines_comfy_key_prefix_with_transformer_wrapper():
    prefix = "model.diffusion_model.transformer."
    state = make_state_dict(prefix=prefix, single_layout="dedicated")

    config = detect_motif_unet_config(state, "model.diffusion_model.")

    assert config is not None
    assert config["cross_attention_layout_single"] == "dedicated"


def test_detects_dedicated_dual_attention_layout():
    config = detect_motif_unet_config(
        make_state_dict(single_layout=None, dual_layout="dedicated")
    )

    assert config is not None
    assert config["enable_text_cross_attention_dual"] is True
    assert config["enable_text_cross_attention_single"] is False
    assert config["cross_attention_layout_dual"] == "dedicated"


def test_image_embedder_is_optional_for_detection():
    config = detect_motif_unet_config(
        make_state_dict(single_layout="legacy", image=False)
    )

    assert config is not None
    assert config["image_embed_dim"] is None


@pytest.mark.parametrize(
    ("key", "shape"),
    [
        ("x_embedder.proj.weight", (1536, 33, 1, 2)),
        ("x_embedder.proj.weight", (1536, 33, 1, 2, 3)),
        ("context_embedder.linear_1.weight", (1024, 2560)),
        ("proj_out.weight", (63, 1536)),
        ("image_embedder.linear_1.weight", (1152,)),
    ],
)
def test_rejects_inconsistent_architecture_shapes(key: str, shape: tuple[int, ...]):
    state = make_state_dict(single_layout="dedicated")
    state[key] = FakeWeight(shape)

    assert detect_motif_unet_config(state) is None


def test_rejects_sparse_block_indexes():
    state = make_state_dict(single_layout="dedicated")
    state = {
        key: value
        for key, value in state.items()
        if not key.startswith("single_transformer_blocks.1.")
    }

    assert detect_motif_unet_config(state) is None


def test_rejects_unrelated_state_dict():
    assert detect_motif_unet_config({"foo.weight": FakeWeight((1,))}) is None


def test_normalizes_all_intermediate_cross_attention_aliases():
    state = make_state_dict(single_layout="nested")

    normalized = normalize_motif_state_dict(state)

    assert len(normalized) == len(state)
    for index in range(16):
        prefix = f"single_transformer_blocks.{index}"
        assert f"{prefix}.cross_attn_query_proj.weight" in normalized
        assert f"{prefix}.cross_attn_query_norm.weight" in normalized
        assert f"{prefix}.cross_attn_out_proj.weight" in normalized
    assert not any(".attn.cross_attn_" in key for key in normalized)


def test_dedicated_layout_preserves_every_weight_while_removing_wrapper():
    state = make_state_dict(prefix="transformer.", single_layout="dedicated")
    representative = state[
        "transformer.single_transformer_blocks.0.cross_attn.to_k.weight"
    ]

    normalized = normalize_motif_state_dict(state)

    assert len(normalized) == len(state)
    assert not any(key.startswith("transformer.") for key in normalized)
    assert (
        normalized["single_transformer_blocks.0.cross_attn.to_k.weight"]
        is representative
    )
    dedicated_keys = [key for key in normalized if ".cross_attn." in key]
    assert len(dedicated_keys) == 16 * 10


def test_canonical_legacy_key_wins_over_intermediate_alias():
    state = make_state_dict(single_layout="nested")
    canonical_key = "single_transformer_blocks.0.cross_attn_query_proj.weight"
    canonical_value = FakeWeight((7, 7))
    state[canonical_key] = canonical_value

    normalized = normalize_motif_state_dict(state)

    assert normalized[canonical_key] is canonical_value


def test_normalization_does_not_mutate_input_mapping():
    state = make_state_dict(prefix="transformer.", single_layout="dedicated")
    before = dict(state)

    normalize_motif_state_dict(state)

    assert state == before


def test_non_motif_normalization_is_a_shallow_copy():
    value = FakeWeight((1,))
    state = {"foo.weight": value}

    normalized = normalize_motif_state_dict(state)

    assert normalized == state
    assert normalized is not state
    assert normalized["foo.weight"] is value
