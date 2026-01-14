"""Audio Encoder module - wraps reference-style encoder from notebook.

Provides:
- encode_audio(pcm16_16khz) -> (discrete_tokens, continuous_embeddings)

The encoder consists of:
1. CosyvoiceEncoder: Discrete audio tokenizer (FSQ-based)
2. Qwen2AudioEncoder: Continuous audio features
3. AudioProjector: Projects continuous features to LLM hidden size
"""
import json
import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import librosa

logger = logging.getLogger(__name__)

# Import model classes from notebook (we'll define stubs or copy them)
DEFAULT_SAMPLE_RATE = 16000


def _require_weights(path: Path, label: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {label} weights at {path}. Run scripts/prepare_models.py to generate it."
        )
    return path


def prepare_audio_weights(cache_root: Path) -> Path:
    """Return continuous audio encoder weights path if present."""
    return _require_weights(cache_root / "audio_weights.pt", "audio encoder")


def prepare_audio_projector_weights(cache_root: Path) -> Path:
    """Return audio projector weights path if present."""
    return _require_weights(cache_root / "audio_projector_weights.pt", "audio projector")


def prepare_discrete_weights(cache_root: Path) -> Path:
    """Return discrete audio encoder weights path if present."""
    return _require_weights(cache_root / "discrete_audio_weights.pt", "discrete audio encoder")


def get_llm_hidden_size(model_dir: Path, fallback: int = 4096) -> int:
    """Get LLM hidden size from config."""
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        return fallback
    with open(cfg_path) as f:
        cfg = json.load(f)
    return int(cfg.get("hidden_size", fallback))


class AudioProjector(nn.Module):
    """Project audio features to LLM hidden size."""

    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


class AudioEncoder:
    """
    Reference-style audio encoder that produces both discrete and continuous embeddings.

    This wrapper handles:
    1. Audio preprocessing (resampling to 16kHz)
    2. Discrete tokenization (CosyvoiceEncoder)
    3. Continuous feature extraction (Qwen2Audio + Projector)
    """

    def __init__(
        self,
        continuous_audio_config_path: str,
        continuous_audio_weight_path: str,
        discrete_audio_weight_path: str,
        audio_processor_path: str,
        audio_projector_weight_path: str,
        llm_hidden_size: int,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        self.device = torch.device(device)
        self.sample_rate = DEFAULT_SAMPLE_RATE
        self.dtype = dtype

        # Import here to avoid circular imports
        from transformers import AutoModel, WhisperFeatureExtractor
        from transformers.models.qwen2_audio import Qwen2AudioEncoderConfig

        # Import CosyvoiceEncoder from notebook models
        from .notebook_models import CosyvoiceEncoder

        # Load continuous audio encoder config
        with open(continuous_audio_config_path, "r") as f:
            config_dict = json.load(f)
        audio_config = Qwen2AudioEncoderConfig.from_dict(config_dict)

        # Set attention implementation
        try:
            import flash_attn
            audio_config._attn_implementation = "flash_attention_2"
        except Exception:
            try:
                from transformers.utils import is_torch_sdpa_available
                if is_torch_sdpa_available():
                    audio_config._attn_implementation = "sdpa"
                else:
                    audio_config._attn_implementation = "eager"
            except Exception:
                audio_config._attn_implementation = "eager"

        # Load continuous audio model
        self.continuous_audio_model = AutoModel.from_config(audio_config, trust_remote_code=True)
        state_dict = torch.load(continuous_audio_weight_path, map_location="cpu")
        self.continuous_audio_model.load_state_dict(state_dict, strict=True)
        self.continuous_audio_model = self.continuous_audio_model.to(self.device).to(self.dtype).eval()

        # Load discrete audio encoder
        self.discrete_audio_model = CosyvoiceEncoder.from_pretrained(discrete_audio_weight_path)
        self.discrete_audio_model = self.discrete_audio_model.to(self.device).to(self.dtype).eval()

        # Load audio processor (WhisperFeatureExtractor)
        self.audio_processor = WhisperFeatureExtractor.from_pretrained(audio_processor_path)

        # Load audio projector
        audio_d_model = int(config_dict.get("d_model", 1280))
        self.audio_projector = AudioProjector(
            audio_d_model, hidden_features=audio_d_model, out_features=llm_hidden_size
        )
        projector_state = torch.load(audio_projector_weight_path, map_location="cpu")
        self.audio_projector.load_state_dict(projector_state, strict=True)
        self.audio_projector = self.audio_projector.to(self.device).to(self.dtype).eval()

        logger.info("[AudioEncoder] Initialized successfully")

    def encode(
        self,
        audio: np.ndarray,
        sample_rate: int = DEFAULT_SAMPLE_RATE
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode audio to discrete tokens and continuous embeddings.

        Args:
            audio: Audio waveform as numpy array (float32, normalized)
            sample_rate: Sample rate of input audio

        Returns:
            Tuple of (discrete_tokens, continuous_embeddings)
        """
        # Resample if needed
        if sample_rate != self.sample_rate:
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=self.sample_rate)

        audio_np = audio.astype(np.float32)
        autocast_enabled = self.device.type == "cuda"
        autocast_device = "cuda" if autocast_enabled else "cpu"

        # Continuous audio encoding
        with torch.no_grad(), torch.autocast(device_type=autocast_device, dtype=self.dtype, enabled=autocast_enabled):
            chunk_size = 30 * self.sample_rate
            chunks = []
            for i in range(0, len(audio_np), chunk_size):
                chunks.append(audio_np[i:i + chunk_size])

            processed_chunks = self.audio_processor(
                chunks,
                sampling_rate=self.sample_rate,
                return_attention_mask=True,
                padding="max_length",
            )
            mel_spectrograms = torch.from_numpy(processed_chunks.input_features).to(device=self.device)
            attention_masks = torch.from_numpy(processed_chunks.attention_mask).to(device=self.device)

            batch_size, _num_mel_bins, max_mel_seq_len = mel_spectrograms.shape
            audio_feat_lengths, audio_output_lengths = self.continuous_audio_model._get_feat_extract_output_lengths(
                attention_masks.sum(-1)
            )
            max_seq_len = (max_mel_seq_len - 2) // 2 + 1

            seq_range = (
                torch.arange(0, max_seq_len, dtype=audio_feat_lengths.dtype, device=audio_feat_lengths.device)
                .unsqueeze(0)
                .expand(batch_size, max_seq_len)
            )
            lengths_expand = audio_feat_lengths.unsqueeze(1).expand(batch_size, max_seq_len)
            audio_masks_1d = (seq_range < lengths_expand).long()

            attn_impl = getattr(self.continuous_audio_model.config, "_attn_implementation", "eager")
            if attn_impl == "flash_attention_2":
                attention_mask = audio_masks_1d
            else:
                mask_dtype = self.continuous_audio_model.conv1.weight.dtype
                attention_mask = (1.0 - audio_masks_1d.to(dtype=mask_dtype)) * torch.finfo(mask_dtype).min
                attention_mask = attention_mask[:, None, None, :]

            audio_outputs = self.continuous_audio_model(mel_spectrograms, attention_mask=attention_mask)
            audio_features = audio_outputs.last_hidden_state

            continuous_features_list = []
            for b_idx in range(batch_size):
                output_length = audio_output_lengths[b_idx].item()
                actual_length = audio_features.shape[1]
                extract_length = min(output_length, actual_length)
                continuous_feature_chunk = audio_features[b_idx, :extract_length]
                continuous_features_list.append(continuous_feature_chunk)

            continuous_feature = torch.cat(continuous_features_list, dim=0)
            continuous_feature = self.audio_projector(continuous_feature)

        # Discrete audio encoding
        with torch.no_grad(), torch.autocast(device_type=autocast_device, dtype=self.dtype, enabled=autocast_enabled):
            audio_tensor = torch.from_numpy(audio_np).float().to(self.device)
            chunk_size = 80 * self.sample_rate
            audio_length_samples = audio_tensor.shape[-1]

            discrete_tokens_list = []
            if audio_length_samples > chunk_size:
                for i in range(0, audio_length_samples, chunk_size):
                    chunk = audio_tensor[i:i + chunk_size]
                    discrete_tokens_chunk = self.discrete_audio_model(chunk)
                    discrete_tokens_list.append(discrete_tokens_chunk)
                discrete_tokens = torch.cat(discrete_tokens_list, dim=-1)
            else:
                discrete_tokens = self.discrete_audio_model(audio_tensor)

        return discrete_tokens.squeeze(0).detach(), continuous_feature.detach()

    def encode_pcm16(self, pcm16_audio: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode PCM16 audio (16-bit signed integers).

        Args:
            pcm16_audio: PCM16 audio array

        Returns:
            Tuple of (discrete_tokens, continuous_embeddings)
        """
        # Convert PCM16 to float [-1, 1]
        audio_float = pcm16_audio.astype(np.float32) / 32768.0
        return self.encode(audio_float, sample_rate=self.sample_rate)
