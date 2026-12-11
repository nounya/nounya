"""Model construction and checkpoint files shared by training, benchmark and export.

The architecture is read from the same ``F5TTS_v1_Base.yaml`` the inference adapter
uses, so a fine-tuned checkpoint always loads back into ``HabibiEngine``.
"""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path
from typing import Any

# Keys of an EMA state dict that are counters, not weights.
_COUNTERS = ("initted", "step")


def architecture(*, checkpoint_activations: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (DiT arguments, mel spectrogram arguments) of Habibi / F5-TTS v1 Base."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(str(files("f5_tts").joinpath("configs/F5TTS_v1_Base.yaml")))
    arch = OmegaConf.to_container(cfg.model.arch, resolve=True)
    mel = OmegaConf.to_container(cfg.model.mel_spec, resolve=True)
    assert isinstance(arch, dict) and isinstance(mel, dict)
    arch = {str(k): v for k, v in arch.items()}
    arch["checkpoint_activations"] = checkpoint_activations
    return arch, {str(k): v for k, v in mel.items()}


def build_model(vocab_path: Path, *, checkpoint_activations: bool = False) -> Any:
    from f5_tts.model import CFM, DiT
    from f5_tts.model.utils import get_tokenizer

    vocab_char_map, vocab_size = get_tokenizer(str(vocab_path), "custom")
    arch, mel = architecture(checkpoint_activations=checkpoint_activations)
    return CFM(
        transformer=DiT(**arch, text_num_embeds=vocab_size, mel_dim=mel["n_mel_channels"]),
        mel_spec_kwargs=mel,
        vocab_char_map=vocab_char_map,
    )


def read_ema_state(path: Path) -> dict[str, Any]:
    """EMA weights of a checkpoint (``.safetensors`` release or trainer ``.pt``)."""
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return dict(load_file(str(path), device="cpu"))
    import torch

    checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
    return dict(checkpoint["ema_model_state_dict"])


def model_weights(ema_state: dict[str, Any]) -> dict[str, Any]:
    """Weights to load into a bare model, the way inference does it."""
    return {k.removeprefix("ema_model."): v for k, v in ema_state.items() if k not in _COUNTERS}


def save_ema(ema_state: dict[str, Any], out_path: Path, *, dtype: str = "float32") -> Path:
    """Write EMA weights as a ``.safetensors`` file shaped like the original release.

    ``float16`` halves the size. Inference on GPU already runs in float16, so nothing
    is lost there; keep ``float32`` to continue training from the file.
    """
    import torch
    from safetensors.torch import save_file

    target = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
    tensors = {
        k: (v.detach().to(target) if v.is_floating_point() else v.detach()).contiguous().cpu()
        for k, v in ema_state.items()
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial = out_path.with_suffix(".partial")
    save_file(tensors, str(partial))
    partial.replace(out_path)  # a run cut mid-write never leaves a broken export
    return out_path
