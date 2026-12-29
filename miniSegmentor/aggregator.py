import torch
import torch.nn as nn
from torch.nn.functional import interpolate
from miniSegmentor.attention import (
    build_attention,
    BoundarySensitiveAttention,
    make_region_masks_from_logits,
)


def _is_attention_active(attention):
    return attention is not None and str(attention).lower() not in ('', 'none')


def _make_attention(attention, channels, heads, attention_kwargs):
    if not _is_attention_active(attention):
        return None
    if str(attention).lower() == 'bsa':
        raise ValueError(
            "BSA attention needs an initial prediction to build boundary/interior "
            "masks. Use build_aggregator(..., attention='bsa') or "
            "BoundarySensitiveRefinementHead to wrap a base aggregator."
        )
    return build_attention(attention, channels, heads=heads, **(attention_kwargs or {}))


def _attach_input_attention(module, attention, in_channels, attention_where,
                            attention_heads, attention_kwargs):
    """Create module.attn_in for 'input' / 'all' attention placement."""
    module.attention_kind = (attention or 'none').lower()
    module.attention_where = attention_where
    if module.attention_kind not in ('none', 'bsa') and attention_where in ('input', 'all'):
        module.attn_in = _make_attention(attention, in_channels, attention_heads, attention_kwargs)
    else:
        module.attn_in = None


def _stage_attention(attention, attention_where, channels, attention_heads, attention_kwargs):
    """Return an attention layer to append after a stage, or None."""
    if (attention is not None
            and str(attention).lower() not in ('', 'none', 'bsa')
            and attention_where in ('each', 'all')):
        return _make_attention(attention, channels, attention_heads, attention_kwargs)
    return None


class PointwiseCNN(nn.Module):
    def __init__(self, in_channels=256, out_channels=2, output_size=(512, 512),
                 attention='none', attention_where='input', attention_heads=8,
                 attention_kwargs=None):
        super().__init__()
        self.pointwise_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.output_size = tuple(output_size)
        _attach_input_attention(self, attention, in_channels, attention_where,
                                attention_heads, attention_kwargs)

    def forward(self, x):
        if self.attn_in is not None:
            x = self.attn_in(x)
        out = self.pointwise_conv(x)
        if out.shape[-2:] != self.output_size:
            out = interpolate(out, size=self.output_size, mode='bilinear', align_corners=False)
        return out


class Upsample(nn.Module):
    def __init__(self, scale_factor, mode, align_corners=False):
        super().__init__()
        self.interp = interpolate
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        kwargs = {'scale_factor': self.scale_factor, 'mode': self.mode}
        if self.mode in ('bilinear', 'bicubic'):
            kwargs['align_corners'] = self.align_corners
        x = self.interp(x, **kwargs)
        return x


class ConvUpsample(nn.Module):
    def __init__(self, in_channels=256, out_channels=2, upsample_factors=None,
                 attention='none', attention_where='input', attention_heads=8,
                 attention_kwargs=None):
        super().__init__()
        if upsample_factors is None:
            upsample_factors = [2, 2]
        _attach_input_attention(self, attention, in_channels, attention_where,
                                attention_heads, attention_kwargs)
        layers = []
        current_channels = in_channels

        for factor in upsample_factors:
            layers.append(nn.Conv2d(current_channels, current_channels // 2, kernel_size=1))
            layers.append(Upsample(scale_factor=factor, mode='bilinear', align_corners=False))
            current_channels = current_channels // 2
            attn = _stage_attention(attention, attention_where, current_channels,
                                    attention_heads, attention_kwargs)
            if attn is not None:
                layers.append(attn)

        layers.append(nn.Conv2d(current_channels, out_channels, kernel_size=1))
        self.upsample_net = nn.Sequential(*layers)

    def forward(self, x):
        if self.attn_in is not None:
            x = self.attn_in(x)
        return self.upsample_net(x)


class TransposeConvUpsample(nn.Module):
    def __init__(self, in_channels=256, out_channels=2, upsample_factors=None,
                 attention='none', attention_where='input', attention_heads=8,
                 attention_kwargs=None):
        super().__init__()
        if upsample_factors is None:
            upsample_factors = [2, 2]
        _attach_input_attention(self, attention, in_channels, attention_where,
                                attention_heads, attention_kwargs)
        layers = []
        current_channels = in_channels

        for factor in upsample_factors:
            layers.append(nn.Conv2d(current_channels, current_channels // 2, kernel_size=1))
            layers.append(nn.ConvTranspose2d(current_channels // 2, current_channels // 2,
                                             kernel_size=factor, stride=factor))
            current_channels = current_channels // 2
            attn = _stage_attention(attention, attention_where, current_channels,
                                    attention_heads, attention_kwargs)
            if attn is not None:
                layers.append(attn)

        layers.append(nn.Conv2d(current_channels, out_channels, kernel_size=1))
        self.upsample_net = nn.Sequential(*layers)

    def forward(self, x):
        if self.attn_in is not None:
            x = self.attn_in(x)
        return self.upsample_net(x)


class ConvTwoUpsample(nn.Module):
    def __init__(self, in_channels=256, out_channels=2, upsample_factors=None, relu=False,
                 attention='none', attention_where='input', attention_heads=8,
                 attention_kwargs=None):
        super().__init__()
        if upsample_factors is None:
            upsample_factors = [2, 2]
        _attach_input_attention(self, attention, in_channels, attention_where,
                                attention_heads, attention_kwargs)
        layers = []
        current_channels = in_channels
        for factor in upsample_factors:
            layers.append(nn.Conv2d(current_channels, current_channels // 2, kernel_size=1))
            if relu:
                layers.append(nn.ReLU())
            layers.append(nn.Conv2d(current_channels // 2, current_channels // 2, kernel_size=1))
            layers.append(Upsample(scale_factor=factor, mode='bilinear', align_corners=False))
            current_channels = current_channels // 2
            attn = _stage_attention(attention, attention_where, current_channels,
                                    attention_heads, attention_kwargs)
            if attn is not None:
                layers.append(attn)
        layers.append(nn.Conv2d(current_channels, out_channels, kernel_size=1))
        self.upsample_net = nn.Sequential(*layers)

    def forward(self, x):
        if self.attn_in is not None:
            x = self.attn_in(x)
        return self.upsample_net(x)


class DeepConvUpsample(nn.Module):
    def __init__(self, in_channels=256, out_channels=2, upsample_factors=None,
                 attention='none', attention_where='input', attention_heads=8,
                 attention_kwargs=None):
        super().__init__()
        if upsample_factors is None:
            upsample_factors = [2, 2]
        _attach_input_attention(self, attention, in_channels, attention_where,
                                attention_heads, attention_kwargs)
        layers = []
        current_channels = in_channels
        for factor in upsample_factors:
            layers.append(nn.Conv2d(current_channels, current_channels, kernel_size=3, padding=1))
            layers.append(nn.BatchNorm2d(current_channels))
            layers.append(nn.ReLU())
            layers.append(nn.Conv2d(current_channels, current_channels // 2, kernel_size=1))
            layers.append(nn.BatchNorm2d(current_channels // 2))
            layers.append(nn.ReLU())
            layers.append(Upsample(scale_factor=factor, mode='bilinear', align_corners=False))
            current_channels = current_channels // 2
            attn = _stage_attention(attention, attention_where, current_channels,
                                    attention_heads, attention_kwargs)
            if attn is not None:
                layers.append(attn)
        layers.append(nn.Conv2d(current_channels, out_channels, kernel_size=1))
        self.upsample_net = nn.Sequential(*layers)

    def forward(self, x):
        if self.attn_in is not None:
            x = self.attn_in(x)
        return self.upsample_net(x)


class BoundarySensitiveRefinementHead(nn.Module):
    """
    Polyper-style Boundary Sensitive Refinement wrapper around any aggregator.

    Forward:
        1. Initial prediction: init_logits = base(x)   (no grad, mask extraction)
        2. Region Separation: boundary/interior masks from init_logits, resized
           to the embedding resolution x.shape[-2:].
        3. BSA: x_ref = BoundarySensitiveAttention(x, boundary_mask, interior_mask)
        4. Final prediction: base(x_ref)   (base weights shared with step 1)

    This mirrors Polyper's PBE -> RS -> BSR pipeline while keeping the base
    aggregator architecture unchanged.
    """

    def __init__(self, base, in_channels, heads=8, iterations=4, threshold=0.5,
                 kernel_size=3, use_spatial=True, use_channel=True):
        super().__init__()
        if not (use_spatial or use_channel):
            raise ValueError("BoundarySensitiveRefinementHead requires use_spatial or use_channel")
        self.base = base
        self.iterations = int(iterations)
        self.threshold = float(threshold)
        self.kernel_size = int(kernel_size)
        self.bsa = BoundarySensitiveAttention(
            in_channels, heads=heads, use_spatial=use_spatial, use_channel=use_channel)

    def forward(self, x):
        with torch.no_grad():
            init_logits = self.base(x)
            boundary_mask, interior_mask = make_region_masks_from_logits(
                init_logits, x.shape[-2:], threshold=self.threshold,
                kernel_size=self.kernel_size, iterations=self.iterations)
        x_ref = self.bsa(x, boundary_mask, interior_mask)
        return self.base(x_ref)


def build_aggregator(segmentor_type, in_channels, out_channels, output_size=None,
                     upsample_factors=None, attention='none', attention_where='input',
                     attention_heads=8, attention_kwargs=None, bsa_kwargs=None):
    """Build an aggregator head with optional attention (including BSA wrapper)."""
    if upsample_factors is None:
        upsample_factors = [2, 2]
    attention = (attention or 'none').lower()
    base_attention = 'none' if attention == 'bsa' else attention
    common = dict(
        attention=base_attention,
        attention_where=attention_where,
        attention_heads=attention_heads,
        attention_kwargs=attention_kwargs,
    )

    if segmentor_type == 'PointwiseConv':
        base = PointwiseCNN(in_channels=in_channels, out_channels=out_channels,
                            output_size=output_size if output_size is not None else (512, 512),
                            **common)
    elif segmentor_type == 'ConvUpsample':
        base = ConvUpsample(in_channels=in_channels, out_channels=out_channels,
                            upsample_factors=upsample_factors, **common)
    elif segmentor_type == 'TransposeConvUpsample':
        base = TransposeConvUpsample(in_channels=in_channels, out_channels=out_channels,
                                     upsample_factors=upsample_factors, **common)
    elif segmentor_type == 'ConvTwoUpsample':
        base = ConvTwoUpsample(in_channels=in_channels, out_channels=out_channels,
                               upsample_factors=upsample_factors, relu=True, **common)
    elif segmentor_type == 'DeepConvUpsample':
        base = DeepConvUpsample(in_channels=in_channels, out_channels=out_channels,
                                upsample_factors=upsample_factors, **common)
    else:
        raise ValueError(
            f"Segmentor '{segmentor_type}' not implemented. Choose from: PointwiseConv, "
            f"ConvUpsample, TransposeConvUpsample, ConvTwoUpsample, DeepConvUpsample."
        )

    if attention == 'bsa':
        kwargs = dict(bsa_kwargs or {})
        heads = kwargs.pop('heads', attention_heads)
        return BoundarySensitiveRefinementHead(base=base, in_channels=in_channels,
                                               heads=heads, **kwargs)
    return base
