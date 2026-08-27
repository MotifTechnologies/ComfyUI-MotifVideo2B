# Register MotifVideo19B model config with ComfyUI at startup.
try:
    import comfy.supported_models
    from .config import MotifVideo19B
    _before = len(comfy.supported_models.models)
    comfy.supported_models.models.append(MotifVideo19B)
    _after = len(comfy.supported_models.models)
    print(
        f"[ComfyUI-MotifVideo1.9B] MotifVideo19B registered "
        f"(supported_models.models: {_before} -> {_after}, "
        f"last={comfy.supported_models.models[-1].__name__})"
    )
except Exception as e:
    import traceback
    print(f"[ComfyUI-MotifVideo1.9B] WARNING: Failed to register model config: {e}")
    traceback.print_exc()
# detect_unet_config() is called by comfy.sd.load_diffusion_model() through the
# Load Diffusion Model node. Extend it without changing detection for other models.
try:
    import comfy.model_detection

    from .model_compat import detect_motif_unet_config

    _original_detect_unet_config = comfy.model_detection.detect_unet_config

    def _detect_unet_config_with_motif(state_dict, key_prefix, metadata=None):
        motif_config = detect_motif_unet_config(state_dict, key_prefix)
        if motif_config is not None:
            return motif_config
        return _original_detect_unet_config(state_dict, key_prefix, metadata=metadata)

    comfy.model_detection.detect_unet_config = _detect_unet_config_with_motif
    print("[ComfyUI-MotifVideo1.9B] detect_unet_config monkey-patch applied.")
except Exception as e:
    print(f"[ComfyUI-MotifVideo1.9B] WARNING: Failed to patch model_detection: {e}")

try:
    from .nodes.loader import MotifTextEncoderLoader
    from .nodes.text_encode import MotifTextEncode
    from .nodes.latent import EmptyMotifLatent
    from .nodes.vae_loader import MotifVAELoader
    from .nodes.image_encode import MotifImageEncode

    NODE_CLASS_MAPPINGS = {
        "MotifTextEncoderLoader": MotifTextEncoderLoader,
        "MotifTextEncode": MotifTextEncode,
        "EmptyMotifLatent": EmptyMotifLatent,
        "MotifVAELoader": MotifVAELoader,
        "MotifImageEncode": MotifImageEncode,
    }

    NODE_DISPLAY_NAME_MAPPINGS = {
        "MotifTextEncoderLoader": "Load MotifVideo Text Encoder",
        "MotifTextEncode": "MotifVideo Text Encode",
        "EmptyMotifLatent": "Empty MotifVideo Latent",
        "MotifVAELoader": "Load MotifVideo VAE",
        "MotifImageEncode": "MotifVideo Image Encode",
    }

except Exception as e:
    print(f"[ComfyUI-MotifVideo1.9B] ERROR: Failed to load nodes: {e}")
    NODE_CLASS_MAPPINGS = {}
    NODE_DISPLAY_NAME_MAPPINGS = {}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
