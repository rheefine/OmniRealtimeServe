"""Model classes extracted from HyperCLOVAX_S2S.ipynb notebook.

Contains:
- CosyvoiceEncoder: Discrete audio tokenizer
- BigVGAN/AudioDecoder: Audio decoder
"""
import json
import math
import re
import zipfile
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
from torch.nn.utils.parametrizations import weight_norm

import librosa
from einops import rearrange

DEFAULT_SAMPLE_RATE = 16000
BIGVGAN_SAMPLE_RATE = 24000


# =============================================================================
# CosyvoiceEncoder (discrete audio tokenizer)
# =============================================================================
@dataclass
class CosyvoiceConfig:
    n_mels: int = 128
    n_audio_ctx: int = 1500
    n_audio_state: int = 1280
    n_audio_head: int = 20
    n_audio_layer: int = 6
    n_codebook_size: int = 6561  # 3**8
    use_sdpa: bool = True


def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return torch.cat((freqs_cis, freqs_cis), dim=-1)


class LayerNorm(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.float()).type(x.dtype)


class Linear(nn.Linear):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))


class Conv1d(nn.Conv1d):
    def _conv_forward(self, x, weight, bias):
        return super()._conv_forward(x, weight.to(x.dtype), None if bias is None else bias.to(x.dtype))


class FSQCodebook(nn.Module):
    def __init__(self, dim: int, level: int = 3):
        super().__init__()
        self.project_down = nn.Linear(dim, 8)
        self.level = level

    @torch.inference_mode()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        x = rearrange(x, "... d -> (...) d")
        h = self.project_down(x).float()
        h = h.tanh() * 0.9990000128746033
        h = h.round() + 1
        powers = torch.pow(self.level, torch.arange(8, device=x.device, dtype=h.dtype))
        mu = torch.sum(h * powers.unsqueeze(0), dim=-1)
        return mu.reshape(x_shape[0], x_shape[1]).int()


class FSMNMultiHeadAttention(nn.Module):
    def __init__(self, n_state: int, n_head: int, kernel_size: int = 31, use_sdpa: bool = True):
        super().__init__()
        self.n_head = n_head
        self.query = Linear(n_state, n_state)
        self.key = Linear(n_state, n_state, bias=False)
        self.value = Linear(n_state, n_state)
        self.out = Linear(n_state, n_state)
        self.fsmn_block = nn.Conv1d(n_state, n_state, kernel_size, stride=1, padding=0, groups=n_state, bias=False)
        self.left_padding = (kernel_size - 1) // 2
        self.right_padding = kernel_size - 1 - self.left_padding
        self.pad_fn = nn.ConstantPad1d((self.left_padding, self.right_padding), 0.0)
        self.use_sdpa = use_sdpa

    def forward_fsmn(self, inputs: torch.Tensor, mask: Optional[torch.Tensor] = None):
        b, t, _, _ = inputs.size()
        inputs = inputs.view(b, t, -1)
        if mask is not None and mask.size(2) > 0:
            inputs = inputs * mask
        x = inputs.transpose(1, 2)
        x = self.pad_fn(x)
        x = self.fsmn_block(x)
        x = x.transpose(1, 2)
        x += inputs
        return x * mask if mask is not None else x

    def forward(self, x: torch.Tensor, mask=None, mask_pad=None, freqs_cis=None):
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        _, _, D = q.shape
        scale = (D // self.n_head) ** -0.25
        q = q.view(*q.shape[:2], self.n_head, -1)
        k = k.view(*k.shape[:2], self.n_head, -1)
        v = v.view(*v.shape[:2], self.n_head, -1)

        if freqs_cis is not None:
            real = torch.view_as_real(freqs_cis)
            cos, sin = real[:, :, 0], real[:, :, 1]
            cos = cos.unsqueeze(0).unsqueeze(2)
            sin = sin.unsqueeze(0).unsqueeze(2)
            D_q = q.shape[-1]
            half_l, half_r = q[:, :, :, :D_q//2], q[:, :, :, D_q//2:]
            q_r = torch.cat((-half_r, half_l), dim=-1)
            q = q * cos + q_r * sin
            D_k = k.shape[-1]
            half_l, half_r = k[:, :, :, :D_k//2], k[:, :, :, D_k//2:]
            k_r = torch.cat((-half_r, half_l), dim=-1)
            k = k * cos + k_r * sin

        fsm_memory = self.forward_fsmn(v, mask_pad)
        q = q.permute(0, 2, 1, 3) * scale
        v = v.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3) * scale

        output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, scale=1.0)
        output = output.transpose(1, 2).contiguous().view(q.size(0), -1, D)
        return self.out(output) + fsm_memory, None


class ResidualAttentionBlock(nn.Module):
    def __init__(self, n_state: int, n_head: int, kernel_size: int = 31, use_sdpa: bool = True):
        super().__init__()
        self.attn = FSMNMultiHeadAttention(n_state, n_head, kernel_size, use_sdpa=use_sdpa)
        self.attn_ln = LayerNorm(n_state, eps=1e-6)
        n_mlp = n_state * 4
        self.mlp = nn.Sequential(Linear(n_state, n_mlp), nn.GELU(), Linear(n_mlp, n_state))
        self.mlp_ln = LayerNorm(n_state)

    def forward(self, x, mask=None, mask_pad=None, freqs_cis=None):
        x = x + self.attn(self.attn_ln(x), mask=mask, mask_pad=mask_pad, freqs_cis=freqs_cis)[0]
        x = x + self.mlp(self.mlp_ln(x))
        return x


class AudioEncoderV2(nn.Module):
    def __init__(self, n_mels, n_state, n_head, n_layer, stride, use_sdpa):
        super().__init__()
        self.stride = stride
        self.conv1 = Conv1d(n_mels, n_state, kernel_size=3, stride=stride, padding=1)
        self.conv2 = Conv1d(n_state, n_state, kernel_size=3, stride=2, padding=1)
        self.freqs_cis = precompute_freqs_cis(64, 1024 * 2)
        self.blocks = nn.ModuleList([ResidualAttentionBlock(n_state, n_head, use_sdpa=use_sdpa) for _ in range(n_layer)])

    @staticmethod
    def make_non_pad_mask(lengths: torch.Tensor, max_len: int = 0):
        batch_size = lengths.size(0)
        max_len = max_len if max_len > 0 else int(lengths.max().item())
        seq_range = torch.arange(0, max_len, dtype=torch.int64, device=lengths.device)
        seq_range_expand = seq_range.unsqueeze(0).expand(batch_size, max_len)
        seq_length_expand = lengths.unsqueeze(-1)
        return ~(seq_range_expand >= seq_length_expand)

    @staticmethod
    def mask_to_bias(mask: torch.Tensor, dtype):
        mask = mask.to(dtype)
        return (1.0 - mask) * -1.0e10

    def forward(self, x: torch.Tensor, x_len: torch.Tensor):
        mask = self.make_non_pad_mask(x_len).unsqueeze(1)
        x = F.gelu(self.conv1(x * mask))
        x_len = (x_len + 2 - 1 * (3 - 1) - 1) // self.stride + 1
        mask = self.make_non_pad_mask(x_len).unsqueeze(1)
        x = F.gelu(self.conv2(x * mask))
        x_len = (x_len + 2 - 1 * (3 - 1) - 1) // 2 + 1
        mask = self.make_non_pad_mask(x_len).unsqueeze(1)
        x = x.permute(0, 2, 1)
        freqs_cis = self.freqs_cis.to(x.device)
        mask_pad = mask.transpose(1, 2)
        mask = self.mask_to_bias(mask, x.dtype)
        for block in self.blocks:
            x = block(x, mask.unsqueeze(1), mask_pad, freqs_cis[:x.size(1)])
        return x, x_len


class CosyvoiceEncoder(nn.Module):
    def __init__(self, config: CosyvoiceConfig = CosyvoiceConfig()):
        super().__init__()
        self.config = config
        self.encoder = AudioEncoderV2(config.n_mels, config.n_audio_state, config.n_audio_head, config.n_audio_layer, 2, config.use_sdpa)
        self.quantizer = FSQCodebook(config.n_audio_state, level=3)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        mel = self.mel_spectrogram(wav, n_mels=self.config.n_mels)
        mel_len = torch.tensor([mel.shape[-1]], device=wav.device)
        hidden, _ = self.encoder(mel, mel_len)
        return self.quantizer.encode(hidden)

    @staticmethod
    def mel_spectrogram(wav: torch.Tensor, n_mels: int = 128) -> torch.Tensor:
        device = wav.device
        window = torch.hann_window(400).to(device)
        stft = torch.stft(wav, 400, 160, window=window, return_complex=True)
        mag = stft[..., :-1].abs() ** 2
        filters = torch.from_numpy(librosa.filters.mel(sr=16000, n_fft=400, n_mels=n_mels)).to(device)
        mel_spec = filters @ mag
        log_spec = torch.clamp(mel_spec, min=1e-10).log10()
        log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
        return (log_spec + 4.0) / 4.0

    @classmethod
    def from_pretrained(cls, path: str):
        model = cls()
        state_dict = torch.load(path, map_location="cpu")
        try:
            model.load_state_dict(state_dict, strict=True)
        except RuntimeError:
            if any(k.startswith("quantizer._codebook.") for k in state_dict):
                remapped = {}
                for k, v in state_dict.items():
                    if k.startswith("quantizer._codebook."):
                        remapped["quantizer." + k[len("quantizer._codebook."):]] = v
                    else:
                        remapped[k] = v
                model.load_state_dict(remapped, strict=True)
            else:
                raise
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        return model


# =============================================================================
# Utility functions
# =============================================================================
def extract_audio_token_map(tokenizer) -> Tuple[Dict[int, int], Optional[int]]:
    """Extract audio token mapping from tokenizer vocab."""
    vocab = tokenizer.get_vocab()
    audio_token_ids = {}
    for token, idx in vocab.items():
        if token.startswith("<|audio") and token.endswith("|>"):
            mm = re.match(r"<\|audio(\d+)\|>", token)
            if mm:
                audio_token_ids[int(mm.group(1))] = idx
    base = min(audio_token_ids.values()) if audio_token_ids else None
    return audio_token_ids, base


def units_to_token_ids(units: torch.Tensor, token_map: Dict[int, int]) -> List[int]:
    """Convert audio units to token IDs."""
    unit_list = units.detach().cpu().tolist()
    token_ids = []
    missing = []
    for u in unit_list:
        u_int = int(u)
        tok_id = token_map.get(u_int)
        if tok_id is None:
            missing.append(u_int)
        else:
            token_ids.append(tok_id)
    if missing:
        raise ValueError(f"Missing {len(missing)} audio tokens in vocab. Example: {missing[:5]}")
    return token_ids


# =============================================================================
# Audio info parsing (from LLM output)
# =============================================================================
_AUDIO_TOKEN_PATTERN = re.compile(r"<\|audio(\d+)\|>")
_SPEAKER_INFO_TAG_PATTERN = re.compile(r'<speaker_info>(\{[^{}]+\})</speaker_info>')
_SPEAKER_INFO_PATTERN = re.compile(r'\n\n(\{[^{}]+\})(?:\n\n)?$')


def extract_audio_info(content: str) -> Tuple[Optional[str], dict, Optional[List[int]]]:
    """Extract (text_part, speaker_info, audio_units) from LLM output."""
    if not content:
        return None, {}, None

    speaker_info = {}
    m = _SPEAKER_INFO_TAG_PATTERN.search(content)
    if m:
        try:
            speaker_info = json.loads(m.group(1))
        except Exception:
            speaker_info = {}
        content = _SPEAKER_INFO_TAG_PATTERN.sub('', content)
    else:
        m2 = _SPEAKER_INFO_PATTERN.search(content)
        if m2:
            try:
                speaker_info = json.loads(m2.group(1))
                content = content[:m2.start()]
            except Exception:
                speaker_info = {}

    audio_units = [int(x) for x in _AUDIO_TOKEN_PATTERN.findall(content)]
    text_part = _AUDIO_TOKEN_PATTERN.sub("", content).strip()
    return text_part, speaker_info, audio_units if audio_units else None
