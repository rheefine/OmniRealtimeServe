"""Audio Decoder module - TorchServe-compatible BigVGAN decoder.

Provides:
- AudioDecoder.from_mar(...)
- decode(units, speaker) -> waveform tensor
- decode_to_pcm16(...)
"""
import functools
import io
import json
import logging
import math
import os
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
from torch.nn.utils import remove_weight_norm
from torch.nn.utils.parametrizations import weight_norm

logger = logging.getLogger(__name__)

BIGVGAN_SAMPLE_RATE = 24000


class AttrDict(dict):
    """Attribute dictionary for hyperparameters."""

    def __init__(self, *args, **kwargs):
        super(AttrDict, self).__init__(*args, **kwargs)
        self.__dict__ = self


def sinc(x: torch.Tensor) -> torch.Tensor:
    """Compute sin(pi * x) / (pi * x)."""
    return torch.where(
        x == 0,
        torch.tensor(1.0, device=x.device, dtype=x.dtype),
        torch.sin(math.pi * x) / math.pi / x,
    )


def kaiser_sinc_filter1d(cutoff: float, half_width: float, kernel_size: int) -> torch.Tensor:
    """Return a lowpass filter kernel."""
    even = kernel_size % 2 == 0
    half_size = kernel_size // 2

    delta_f = 4 * half_width
    A = 2.285 * (half_size - 1) * math.pi * delta_f + 7.95
    if A > 50.0:
        beta = 0.1102 * (A - 8.7)
    elif A >= 21.0:
        beta = 0.5842 * (A - 21) ** 0.4 + 0.07886 * (A - 21.0)
    else:
        beta = 0.0
    window = torch.kaiser_window(kernel_size, beta=beta, periodic=False)

    if even:
        time = torch.arange(-half_size, half_size) + 0.5
    else:
        time = torch.arange(kernel_size) - half_size

    if cutoff == 0:
        filter_ = torch.zeros_like(time)
    else:
        filter_ = 2 * cutoff * window * sinc(2 * cutoff * time)
        total = filter_.sum()
        if total.abs().item() > 0:
            filter_ = filter_ / total

    return filter_.view(1, 1, kernel_size)


class LowPassFilter1d(nn.Module):
    """Low-pass filter used by resampling layers."""

    def __init__(
        self,
        cutoff: float = 0.5,
        half_width: float = 0.6,
        stride: int = 1,
        padding: bool = True,
        padding_mode: str = "replicate",
        kernel_size: int = 12,
        causal: bool = False,
    ):
        super().__init__()
        if cutoff < 0.0:
            raise ValueError("Minimum cutoff must be larger than zero.")
        if cutoff > 0.5:
            raise ValueError("A cutoff above 0.5 does not make sense.")
        self.kernel_size = kernel_size
        self.causal = causal
        if self.causal:
            self.pad_left = kernel_size - 1
            self.pad_right = 0
        else:
            self.even = kernel_size % 2 == 0
            self.pad_left = kernel_size // 2 - int(self.even)
            self.pad_right = kernel_size // 2
        self.stride = stride
        self.padding = padding
        self.padding_mode = padding_mode
        filter_ = kaiser_sinc_filter1d(cutoff, half_width, kernel_size)
        self.register_buffer("filter", filter_)

    def forward(self, x: torch.Tensor, hidden_states: Optional[torch.Tensor] = None):
        _, channels, _ = x.shape
        hs = x[..., -self.pad_left :]

        if self.padding:
            if self.causal:
                if hidden_states is not None:
                    assert hidden_states.shape[-1] >= self.pad_left
                    hidden_states = hidden_states[..., -self.pad_left :]
                    x = torch.cat([hidden_states, x], dim=-1)
                else:
                    x = F.pad(x, (self.pad_left, 0), mode="constant", value=0.0)
            else:
                x = F.pad(x, (self.pad_left, self.pad_right), mode=self.padding_mode)

        out = F.conv1d(x, self.filter.expand(channels, -1, -1), stride=self.stride, groups=channels)
        return out, hs


class UpSample1d(nn.Module):
    def __init__(self, ratio: int = 2, kernel_size: Optional[int] = None, causal: bool = False):
        super().__init__()
        self.ratio = ratio
        self.kernel_size = int(6 * ratio // 2) * 2 if kernel_size is None else kernel_size
        self.stride = ratio
        self.pad = self.kernel_size // ratio - 1
        self.causal = causal

        self.half_left = (self.kernel_size - ratio) // 2
        self.half_right = (self.kernel_size - ratio + 1) // 2

        filter_ = kaiser_sinc_filter1d(cutoff=0.5 / ratio, half_width=0.6 / ratio, kernel_size=self.kernel_size)
        self.register_buffer("filter", filter_)

    def forward(self, x: torch.Tensor, hidden_states: Optional[torch.Tensor] = None):
        _, channels, _ = x.shape
        hs = x[..., -self.pad :]

        pad_left = self.pad
        pad_right = 0 if self.causal else self.pad

        if hidden_states is not None:
            assert hidden_states.shape[-1] >= self.pad
            hidden_states = hidden_states[..., -self.pad :]
            x = torch.cat([hidden_states, x], dim=-1)
            if pad_right > 0:
                x = F.pad(x, (0, pad_right), mode="replicate")
        else:
            x = F.pad(x, (pad_left, pad_right), mode="replicate")

        x = self.ratio * F.conv_transpose1d(x, self.filter.expand(channels, -1, -1), stride=self.stride, groups=channels)

        crop_left = pad_left * self.stride + self.half_left
        crop_right = pad_right * self.stride + self.half_right
        if crop_right > 0:
            x = x[..., crop_left:-crop_right]
        else:
            x = x[..., crop_left:]

        return x, hs.detach()


class DownSample1d(nn.Module):
    def __init__(self, ratio: int = 2, kernel_size: Optional[int] = None, causal: bool = False):
        super().__init__()
        self.ratio = ratio
        self.kernel_size = int(6 * ratio // 2) * 2 if kernel_size is None else kernel_size
        self.lowpass = LowPassFilter1d(
            cutoff=0.5 / ratio,
            half_width=0.6 / ratio,
            stride=ratio,
            kernel_size=self.kernel_size,
            causal=causal,
        )

    def forward(self, x: torch.Tensor, hidden_states: Optional[torch.Tensor] = None):
        out, hs = self.lowpass(x, hidden_states)
        return out, hs.detach()


class SnakeBeta(nn.Module):
    """SnakeBeta activation with trainable alpha/beta."""

    def __init__(self, in_features: int, alpha: float = 1.0, alpha_trainable: bool = True, alpha_logscale: bool = False):
        super().__init__()
        self.in_features = in_features
        self.alpha_logscale = alpha_logscale
        if self.alpha_logscale:
            self.alpha = Parameter(torch.zeros(in_features) * alpha)
            self.beta = Parameter(torch.zeros(in_features) * alpha)
        else:
            self.alpha = Parameter(torch.ones(in_features) * alpha)
            self.beta = Parameter(torch.ones(in_features) * alpha)
        self.alpha.requires_grad = alpha_trainable
        self.beta.requires_grad = alpha_trainable
        self.no_div_by_zero = 1e-9

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.unsqueeze(0).unsqueeze(-1)
        beta = self.beta.unsqueeze(0).unsqueeze(-1)
        if self.alpha_logscale:
            alpha = torch.exp(alpha)
            beta = torch.exp(beta)
        x = x + (1.0 / (beta + self.no_div_by_zero)) * torch.pow(torch.sin(x * alpha), 2)
        return x


class Activation1d(nn.Module):
    def __init__(
        self,
        activation: nn.Module,
        up_ratio: int = 2,
        down_ratio: int = 2,
        up_kernel_size: int = 12,
        down_kernel_size: int = 12,
        causal: bool = False,
    ):
        super().__init__()
        self.up_ratio = up_ratio
        self.down_ratio = down_ratio
        self.act = activation
        self.upsample = UpSample1d(up_ratio, up_kernel_size, causal)
        self.downsample = DownSample1d(down_ratio, down_kernel_size, causal)

    def forward(self, x: torch.Tensor, hidden_states: Optional[List[torch.Tensor]] = None):
        if hidden_states is None:
            hidden_states = [None] * 2
        else:
            assert len(hidden_states) == 2

        x, h_up = self.upsample(x, hidden_states[0])
        x = self.act(x)
        x, h_down = self.downsample(x, hidden_states[-1])

        return x, (h_up.detach(), h_down.detach())


class Res2Conv1dReluBn(nn.Module):
    """Res2Conv1d + BatchNorm1d + ReLU."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 1,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        bias: bool = False,
        scale: int = 4,
    ):
        super().__init__()
        assert channels % scale == 0, f"{channels} % {scale} != 0"
        self.scale = scale
        self.width = channels // scale
        self.nums = scale if scale == 1 else scale - 1

        convs = []
        bns = []
        for _ in range(self.nums):
            convs.append(
                nn.Conv1d(
                    self.width,
                    self.width,
                    kernel_size,
                    stride,
                    padding,
                    dilation,
                    bias=bias,
                )
            )
            bns.append(nn.BatchNorm1d(self.width))
        self.convs = nn.ModuleList(convs)
        self.bns = nn.ModuleList(bns)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = []
        x_splits = torch.split(x, self.width, 1)
        for i in range(self.nums):
            if i == 0:
                split = x_splits[i]
            else:
                split = split + x_splits[i]
            split = self.convs[i](split)
            split = self.bns[i](F.relu(split))
            out.append(split)
        if self.scale != 1:
            out.append(x_splits[self.nums])
        out = torch.cat(out, dim=1)
        return out


class Conv1dReluBn(nn.Module):
    """Conv1d + BatchNorm1d + ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        bias: bool = False,
    ):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, dilation, bias=bias)
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(F.relu(self.conv(x)))


class SE_Connect(nn.Module):
    """Squeeze-and-excitation for 1D."""

    def __init__(self, channels: int, bottleneck_dim: int):
        super().__init__()
        self.linear1 = nn.Linear(channels, bottleneck_dim)
        self.linear2 = nn.Linear(bottleneck_dim, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x.mean(dim=2)
        out = F.relu(self.linear1(out))
        out = torch.sigmoid(self.linear2(out))
        out = x * out.unsqueeze(2)
        return out


class SE_Res2Block(nn.Module):
    """SE-Res2Block of ECAPA-TDNN."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        padding: int,
        dilation: int,
        scale: int,
        se_bottleneck_dim: int,
    ):
        super().__init__()
        self.Conv1dReluBn1 = Conv1dReluBn(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.Res2Conv1dReluBn = Res2Conv1dReluBn(
            out_channels, kernel_size, stride, padding, dilation, scale=scale
        )
        self.Conv1dReluBn2 = Conv1dReluBn(out_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.SE_Connect = SE_Connect(out_channels, se_bottleneck_dim)

        self.shortcut = None
        if in_channels != out_channels:
            self.shortcut = nn.Conv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        if self.shortcut:
            residual = self.shortcut(x)

        x = self.Conv1dReluBn1(x)
        x = self.Res2Conv1dReluBn(x)
        x = self.Conv1dReluBn2(x)
        x = self.SE_Connect(x)

        return x + residual


class AttentiveStatsPool(nn.Module):
    def __init__(self, in_dim: int, attention_channels: int = 128, global_context_att: bool = False):
        super().__init__()
        self.global_context_att = global_context_att

        if global_context_att:
            self.linear1 = nn.Conv1d(in_dim * 3, attention_channels, kernel_size=1)
        else:
            self.linear1 = nn.Conv1d(in_dim, attention_channels, kernel_size=1)
        self.linear2 = nn.Conv1d(attention_channels, in_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.global_context_att:
            context_mean = torch.mean(x, dim=-1, keepdim=True).expand_as(x)
            context_std = torch.sqrt(torch.var(x, dim=-1, keepdim=True) + 1e-10).expand_as(x)
            x_in = torch.cat((x, context_mean, context_std), dim=1)
        else:
            x_in = x

        alpha = torch.tanh(self.linear1(x_in))
        alpha = torch.softmax(self.linear2(alpha), dim=2)
        mean = torch.sum(alpha * x, dim=2)
        residuals = torch.sum(alpha * (x ** 2), dim=2) - mean ** 2
        std = torch.sqrt(residuals.clamp(min=1e-9))
        return torch.cat([mean, std], dim=1)


class ECAPA_TDNN(nn.Module):
    def __init__(self, in_channel: int = 100, hidden_channel: int = 512, emb_dim: int = 256, global_context_att: bool = False):
        super().__init__()
        self.instance_norm = nn.InstanceNorm1d(in_channel)
        self.channels = [hidden_channel] * 4 + [hidden_channel * 3]

        self.layer1 = Conv1dReluBn(in_channel, self.channels[0], kernel_size=5, padding=2)
        self.layer2 = SE_Res2Block(
            self.channels[0],
            self.channels[1],
            kernel_size=3,
            stride=1,
            padding=2,
            dilation=2,
            scale=8,
            se_bottleneck_dim=128,
        )
        self.layer3 = SE_Res2Block(
            self.channels[1],
            self.channels[2],
            kernel_size=3,
            stride=1,
            padding=3,
            dilation=3,
            scale=8,
            se_bottleneck_dim=128,
        )
        self.layer4 = SE_Res2Block(
            self.channels[2],
            self.channels[3],
            kernel_size=3,
            stride=1,
            padding=4,
            dilation=4,
            scale=8,
            se_bottleneck_dim=128,
        )

        cat_channels = hidden_channel * 3
        self.conv = nn.Conv1d(cat_channels, self.channels[-1], kernel_size=1)
        self.pooling = AttentiveStatsPool(self.channels[-1], attention_channels=128, global_context_att=global_context_att)
        self.bn = nn.BatchNorm1d(self.channels[-1] * 2)
        self.linear = nn.Linear(self.channels[-1] * 2, emb_dim)
        self.bn_out = nn.BatchNorm1d(emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out1 = self.layer1(x)
        out2 = self.layer2(out1)
        out3 = self.layer3(out2)
        out4 = self.layer4(out3)

        out = torch.cat([out2, out3, out4], dim=1)
        out = F.relu(self.conv(out))
        out = self.bn(self.pooling(out))
        out = self.linear(out)
        out = self.bn_out(out)
        return out


def init_weights(m, mean: float = 0.0, std: float = 0.01):
    if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
        m.weight.data.normal_(mean, std)


def get_padding(kernel_size: int, dilation: int = 1) -> int:
    return int((kernel_size * dilation - dilation) / 2)


class CausalConv1d(nn.Module):
    """1D causal convolution."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        pad_buffer: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.conv = weight_norm(
            nn.Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=0,
                dilation=dilation,
                groups=groups,
                bias=bias,
            )
        )
        self.stride = stride
        self.pad_length = (kernel_size - 1) * dilation

        if pad_buffer is None:
            pad_buffer = torch.zeros(1, in_channels, self.pad_length)
        self.register_buffer("pad_buffer", pad_buffer)

    def forward(self, x: torch.Tensor, hidden_states: Optional[torch.Tensor] = None):
        if hidden_states is None:
            x = F.pad(x, (self.pad_length, 0), "constant", value=0.0)
        else:
            assert hidden_states.shape[-1] >= self.pad_length
            hidden_states = hidden_states[:, :, -self.pad_length :]
            x = torch.cat((hidden_states, x), -1)
        return self.conv(x), x[:, :, -self.pad_length :].detach()


class CausalConvTranspose1d(nn.Module):
    """1D causal transpose convolution."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        padding: int = 0,
        output_padding: int = 0,
        groups: int = 1,
        bias: bool = True,
        pad_buffer: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.deconv = weight_norm(
            nn.ConvTranspose1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=0,
                output_padding=0,
                groups=groups,
                bias=bias,
            )
        )
        self.stride = stride
        self.pad_length = math.ceil(kernel_size / stride) - 1
        self.pad = nn.ReplicationPad1d((self.pad_length, 0))

        if pad_buffer is None:
            pad_buffer = torch.zeros(1, in_channels, self.pad_length)
        self.register_buffer("pad_buffer", pad_buffer)

    def forward(self, x: torch.Tensor, hidden_states: Optional[torch.Tensor] = None):
        if hidden_states is None:
            x = self.pad(x)
        else:
            assert hidden_states.shape[-1] >= self.pad_length
            hidden_states = hidden_states[:, :, -self.pad_length :]
            x = torch.cat((hidden_states, x), -1)
        return (
            self.deconv(x)[:, :, self.stride : -self.stride],
            x[:, :, -self.pad_length :].detach(),
        )


class NonCausalConv1d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.conv = weight_norm(
            nn.Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=bias,
                **kwargs,
            )
        )
        self.pad_length = ((kernel_size - 1) * dilation) // 2

    def forward(self, x: torch.Tensor, hidden_states: Optional[torch.Tensor] = None):
        if hidden_states is None:
            out = self.conv(x)
        else:
            assert hidden_states.shape[-1] >= self.pad_length
            hidden_states = hidden_states[:, :, -self.pad_length :]
            x_ = torch.cat((hidden_states, x), -1)
            out = self.conv(x_)[:, :, self.pad_length :]
        return out, x[:, :, -self.pad_length :].detach()


class NonCausalConvTranspose1d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        output_padding: int = 0,
        groups: int = 1,
        bias: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.deconv = weight_norm(
            nn.ConvTranspose1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                output_padding=output_padding,
                groups=groups,
                bias=bias,
                **kwargs,
            )
        )
        self.stride = stride
        self.pad_length = (kernel_size - stride) // 2

    def forward(self, x: torch.Tensor, hidden_states: Optional[torch.Tensor] = None):
        if hidden_states is None:
            out = self.deconv(x)
        else:
            assert hidden_states.shape[-1] >= self.pad_length
            hidden_states = hidden_states[:, :, -self.pad_length :]
            x_ = torch.cat((hidden_states, x), -1)
            out = self.deconv(x_)[:, :, self.pad_length * self.stride :]
        return out, x[:, :, -self.pad_length :].detach()


class AMPBlock1(nn.Module):
    """AMPBlock with SnakeBeta activations."""

    def __init__(
        self,
        h: AttrDict,
        channels: int,
        kernel_size: int = 3,
        dilation: tuple = (1, 3, 5),
        activation: Optional[str] = None,
        causal: bool = False,
    ):
        super().__init__()
        conv1d = CausalConv1d if causal else NonCausalConv1d

        self.h = h

        self.convs1 = nn.ModuleList(
            [
                conv1d(
                    channels,
                    channels,
                    kernel_size,
                    stride=1,
                    dilation=d,
                    padding=get_padding(kernel_size, d),
                )
                for d in dilation
            ]
        )
        self.convs1.apply(init_weights)

        self.convs2 = nn.ModuleList(
            [
                conv1d(
                    channels,
                    channels,
                    kernel_size,
                    stride=1,
                    dilation=1,
                    padding=get_padding(kernel_size, 1),
                )
                for _ in range(len(dilation))
            ]
        )
        self.convs2.apply(init_weights)

        self.num_layers = len(self.convs1) + len(self.convs2)

        if activation == "snakebeta":
            self.activations = nn.ModuleList(
                [
                    Activation1d(
                        activation=SnakeBeta(channels, alpha_logscale=h.snake_logscale),
                        causal=False,
                    )
                    for _ in range(self.num_layers)
                ]
            )
        else:
            raise NotImplementedError("activation incorrectly specified")

    def forward(self, x: torch.Tensor, hidden_states: Optional[List] = None):
        if hidden_states is None:
            hidden_states = [(None, None, None, None)] * len(self.convs1)

        hidden_states_new = []
        acts1, acts2 = self.activations[::2], self.activations[1::2]
        for c1, c2, a1, a2, (h_a1, h_c1, h_a2, h_c2) in zip(
            self.convs1, self.convs2, acts1, acts2, hidden_states
        ):
            xt, ht_a1 = a1(x, h_a1)
            xt, ht_c1 = c1(xt, h_c1)
            xt, ht_a2 = a2(xt, h_a2)
            xt, ht_c2 = c2(xt, h_c2)
            x = xt + x
            hidden_states_new.append((ht_a1, ht_c1, ht_a2, ht_c2))

        return x, hidden_states_new

    def remove_weight_norm(self):
        for l in self.convs1:
            try:
                remove_weight_norm(l.conv)
            except ValueError:
                pass
        for l in self.convs2:
            try:
                remove_weight_norm(l.conv)
            except ValueError:
                pass


class BigVGAN(nn.Module):
    """BigVGAN vocoder model."""

    def __init__(self, h: AttrDict):
        super().__init__()
        self.h = h

        self.causal = h.get("causal", True)
        conv1d = CausalConv1d if self.causal else NonCausalConv1d
        convtranspose1d = CausalConvTranspose1d if self.causal else NonCausalConvTranspose1d

        self.num_kernels = len(h.resblock_kernel_sizes)
        self.num_upsamples = len(h.upsample_rates)

        self.finetune = getattr(h, "finetune", False)
        if not self.finetune:
            self.spk_emb = ECAPA_TDNN(
                in_channel=h.num_mels,
                hidden_channel=h.spk_hidden_dim,
                emb_dim=h.spk_emb_dim,
                global_context_att=h.global_context_att,
            )
        else:
            self.spk_emb = nn.Embedding(h.num_spk, h.spk_emb_dim)

        self.unit_emb = nn.Embedding(h.num_units, h.unit_emb_dim)
        self.unit_emb_dim = h.unit_emb_dim

        self.conv_pre = conv1d(
            h.unit_emb_dim + h.spk_emb_dim, h.upsample_initial_channel, 7, 1, padding=3
        )

        if h.resblock == "1":
            resblock_class = AMPBlock1
        else:
            raise ValueError(f"Incorrect resblock class specified: {h.resblock}")

        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(h.upsample_rates, h.upsample_kernel_sizes)):
            self.ups.append(
                nn.ModuleList(
                    [
                        convtranspose1d(
                            h.upsample_initial_channel // (2 ** i),
                            h.upsample_initial_channel // (2 ** (i + 1)),
                            k,
                            u,
                            padding=math.ceil((k - u) / 2),
                            output_padding=(k - u) % 2,
                        )
                    ]
                )
            )

        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            ch = h.upsample_initial_channel // (2 ** (i + 1))
            for k, d in zip(h.resblock_kernel_sizes, h.resblock_dilation_sizes):
                self.resblocks.append(resblock_class(h, ch, k, d, activation=h.activation, causal=self.causal))

        activation_post = SnakeBeta(ch, alpha_logscale=h.snake_logscale) if h.activation == "snakebeta" else None
        if activation_post is None:
            raise NotImplementedError("activation incorrectly specified")

        self.activation_post = Activation1d(activation=activation_post, causal=False)

        self.use_bias_at_final = h.get("use_bias_at_final", True)
        self.conv_post = conv1d(ch, 1, 7, 1, padding=3, bias=self.use_bias_at_final)

        for i in range(len(self.ups)):
            self.ups[i].apply(init_weights)
        self.conv_post.apply(init_weights)

        self.use_tanh_at_final = h.get("use_tanh_at_final", True)

        self.num_layers = self.num_upsamples + self.num_upsamples * self.num_kernels + 3

    def forward(self, x: torch.Tensor, spk_emb: torch.Tensor, hidden_states: Optional[List] = None):
        if hidden_states is None:
            hidden_states = [None] * self.num_layers
        else:
            assert len(hidden_states) == self.num_layers, (
                f"Expected hidden_states to have {self.num_layers} elements, got {len(hidden_states)}."
            )

        hidden_state_iter = iter(hidden_states)
        hidden_states_new = []

        x = self.unit_emb(x).transpose(1, 2) * (self.unit_emb_dim ** -0.5)
        if self.finetune:
            spk_emb = spk_emb.transpose(1, 2).expand(-1, -1, x.shape[-1])
        else:
            spk_emb = spk_emb.unsqueeze(2).expand(-1, -1, x.shape[-1])

        x = torch.cat([x, spk_emb], dim=1)
        x, h = self.conv_pre(x, next(hidden_state_iter))
        hidden_states_new.append(h)

        for i, up_layers in enumerate(self.ups):
            for up_layer in up_layers:
                x, h = up_layer(x, next(hidden_state_iter))
                hidden_states_new.append(h)

            resblock_outputs = [
                self.resblocks[i * self.num_kernels + j](x, next(hidden_state_iter))
                for j in range(self.num_kernels)
            ]
            x = sum(o for o, _ in resblock_outputs) / self.num_kernels
            hidden_states_new.extend([h for _, h in resblock_outputs])

        x, h = self.activation_post(x, next(hidden_state_iter))
        hidden_states_new.append(h)
        x, h = self.conv_post(x, next(hidden_state_iter))
        hidden_states_new.append(h)

        if self.use_tanh_at_final:
            x = torch.tanh(x)
        else:
            x = torch.clamp(x, min=-1.0, max=1.0)

        return x, hidden_states_new

    def remove_weight_norm(self):
        try:
            for up_layers in self.ups:
                for up in up_layers:
                    target = up.deconv if hasattr(up, "deconv") else up
                    try:
                        remove_weight_norm(target)
                    except ValueError:
                        pass
            for block in self.resblocks:
                block.remove_weight_norm()
            for layer in (self.conv_pre, self.conv_post):
                target = layer.conv if hasattr(layer, "conv") else layer
                try:
                    remove_weight_norm(target)
                except ValueError:
                    pass
        except ValueError:
            pass

    @classmethod
    def from_pretrained(cls, ckpt_path: str, config_path: Optional[str] = None, map_location: str = "cpu"):
        if config_path is None:
            config_path = Path(ckpt_path).with_name("config.json")

        with open(config_path) as f:
            h = AttrDict(json.load(f))

        model = cls(h)
        checkpoint_dict = torch.load(ckpt_path, map_location=map_location)

        try:
            model.load_state_dict(checkpoint_dict["generator"])
        except RuntimeError:
            model.remove_weight_norm()
            model.load_state_dict(checkpoint_dict["generator"])

        return model


@functools.cache
def _ts_get_pad_multiple() -> Optional[int]:
    pad_multiple_str = os.getenv("AUDIOLLM_PAD_MULTIPLE")
    if not pad_multiple_str:
        return None
    try:
        pad_multiple = int(pad_multiple_str)
    except ValueError:
        return None
    if pad_multiple <= 0:
        return None
    return pad_multiple


@functools.cache
def _ts_get_pad_token_id() -> Optional[int]:
    pad_token_id_str = os.getenv("AUDIOLLM_PAD_TOKEN_ID")
    if not pad_token_id_str:
        return None
    try:
        pad_token_id = int(pad_token_id_str)
    except ValueError:
        return None
    if pad_token_id < 0:
        return None
    return pad_token_id


def ts_pad(unit: torch.Tensor):
    pad_multiple = _ts_get_pad_multiple()
    if not pad_multiple:
        return unit, 1.0
    pad_token_id = _ts_get_pad_token_id()
    if pad_token_id is None:
        return unit, 1.0
    overflow = unit.shape[1] % pad_multiple
    pad_amount = pad_multiple - overflow
    padded = torch.nn.functional.pad(unit, (0, pad_amount), mode="constant", value=pad_token_id)
    return padded, unit.shape[-1] / padded.shape[-1]


def ts_unpad(x: torch.Tensor, original_portion: float) -> torch.Tensor:
    return x[..., : math.ceil(x.shape[-1] * original_portion)]


class ConcreteUnitbigvganDecoder(nn.Module):
    SAMPLE_RATE: int = BIGVGAN_SAMPLE_RATE

    def __init__(self, model: BigVGAN, speakers: Optional[List[str]]):
        super().__init__()
        self.model = model
        self._spk_emb = model.spk_emb
        speakers = speakers or []
        self.speaker_map = {spk: i for i, spk in enumerate(speakers)}

    def forward(self, unit: torch.LongTensor, speaker: str = "fkms") -> torch.Tensor:
        if len(unit.size()) == 1:
            unit = unit.unsqueeze(0)
        elif len(unit.size()) == 2:
            if unit.size(0) != 1:
                raise ValueError("Batch inference is not supported.")
        else:
            raise ValueError("unit must be 1D or 2D tensor.")

        padded_unit, original_portion = ts_pad(unit)

        if self.speaker_map:
            speaker_id = self.speaker_map.get(speaker, 0)
        else:
            speaker_id = 0
        speaker_id = torch.tensor([speaker_id], dtype=torch.long, device=unit.device)
        speaker_id = speaker_id.unsqueeze(0)
        spk_emb = self._spk_emb(speaker_id)

        padded_out, _hidden = self.model(padded_unit, spk_emb)
        out = ts_unpad(padded_out, original_portion)
        return out


def _read_manifest(zf: zipfile.ZipFile) -> dict:
    if "MAR-INF/MANIFEST.json" not in zf.namelist():
        return {}
    try:
        return json.loads(zf.read("MAR-INF/MANIFEST.json"))
    except Exception:
        return {}


def _resolve_name(namelist: List[str], target: Optional[str]) -> Optional[str]:
    if not target:
        return None
    if target in namelist:
        return target
    base = target.split("/")[-1].split("\\")[-1]
    matches = [n for n in namelist if n.split("/")[-1] == base]
    return matches[0] if matches else None


def load_ts_decoder_from_mar(mar_path: str, device: str, dtype: torch.dtype) -> ConcreteUnitbigvganDecoder:
    mar_path = Path(mar_path)
    with zipfile.ZipFile(mar_path, "r") as zf:
        namelist = zf.namelist()
        manifest = _read_manifest(zf)
        model_meta = (manifest or {}).get("model", {}) if manifest else {}

        serialized = (
            model_meta.get("serializedFile")
            or model_meta.get("serialized-file")
            or model_meta.get("serialized_file")
        )
        ckpt_name = _resolve_name(namelist, serialized)
        if ckpt_name is None:
            pt_infos = [
                zi for zi in zf.infolist()
                if zi.filename.endswith((".pt", ".pth", ".bin")) and not zi.filename.startswith("MAR-INF/")
            ]
            if not pt_infos:
                raise FileNotFoundError(f"No weight file found in {mar_path.name}.")
            ckpt_name = max(pt_infos, key=lambda zi: zi.file_size).filename

        cfg_name = None
        for cand in ["config.json", "model/config.json", "conf/config.json"]:
            cfg_name = _resolve_name(namelist, cand)
            if cfg_name:
                break
        if cfg_name is None:
            raise FileNotFoundError(f"config.json not found in {mar_path.name}.")

        raw = json.loads(zf.read(cfg_name))
        cfg = raw
        for key in ("h", "config", "generator", "model", "bigvgan", "hparams"):
            if isinstance(raw, dict) and key in raw and isinstance(raw[key], dict) and "resblock_kernel_sizes" in raw[key]:
                cfg = raw[key]
                break

        spk_name = _resolve_name(namelist, "spk_list.txt")
        speakers = None
        if spk_name:
            spk_txt = zf.read(spk_name).decode("utf-8", errors="ignore").strip().splitlines()
            speakers = [name.strip() for name in spk_txt if name.strip()]

        ckpt = torch.load(io.BytesIO(zf.read(ckpt_name)), map_location="cpu")

    model = BigVGAN(AttrDict(cfg))
    state = ckpt.get("generator", ckpt) if isinstance(ckpt, dict) else ckpt

    try:
        incompatible = model.load_state_dict(state, strict=False)
    except RuntimeError:
        model.remove_weight_norm()
        incompatible = model.load_state_dict(state, strict=False)

    missing = getattr(incompatible, "missing_keys", [])
    unexpected = getattr(incompatible, "unexpected_keys", [])
    if missing or unexpected:
        logger.warning(
            "[AudioDecoder] Incompatible keys for %s: missing=%d unexpected=%d",
            mar_path.name,
            len(missing),
            len(unexpected),
        )

    decoder = ConcreteUnitbigvganDecoder(model, speakers)
    decoder = decoder.to(device).to(dtype).eval()

    if not speakers:
        logger.info("[AudioDecoder] No spk_list.txt in %s; using speaker_id=0.", mar_path.name)
    else:
        logger.info("[AudioDecoder] Loaded %s with %d speakers", mar_path.name, len(decoder.speaker_map))

    return decoder


class AudioDecoder:
    """Audio decoder wrapper for BigVGAN."""

    SAMPLE_RATE = BIGVGAN_SAMPLE_RATE

    def __init__(self, core: ConcreteUnitbigvganDecoder, device: str, dtype: torch.dtype):
        self.core = core
        self.device = torch.device(device)
        self.dtype = dtype
        self.speaker_map: Dict[str, int] = getattr(core, "speaker_map", {})

    @property
    def unit_hop_size(self) -> Optional[int]:
        model = getattr(self.core, "model", None)
        hparams = getattr(model, "h", None)
        hop = getattr(hparams, "unit_hop_size", None) if hparams is not None else None
        if hop is None and isinstance(hparams, dict):
            hop = hparams.get("unit_hop_size")
        try:
            return int(hop) if hop is not None else None
        except (TypeError, ValueError):
            return None

    def decode(self, units: torch.Tensor, speaker: str = "fkms") -> torch.Tensor:
        if not isinstance(units, torch.Tensor):
            units = torch.tensor(units, dtype=torch.long)
        units = units.to(dtype=torch.long)
        if len(units.shape) == 1:
            units = units.unsqueeze(0)

        units = units.to(self.device)
        with torch.no_grad():
            wav = self.core(units, speaker)

        if wav.dim() == 3:
            wav = wav.squeeze(1)
        return wav

    def decode_to_pcm16(self, units: torch.Tensor, speaker: str = "fkms") -> bytes:
        wav = self.decode(units, speaker)
        wav_int16 = (wav.clamp(-1.0, 1.0) * 32767).to(torch.int16)
        return wav_int16.cpu().numpy().tobytes()

    @classmethod
    def from_mar(cls, mar_path: str, device: str = "cuda", dtype: torch.dtype = torch.float16):
        core = load_ts_decoder_from_mar(mar_path, device=device, dtype=dtype)
        return cls(core, device, dtype)
