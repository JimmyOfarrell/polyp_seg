"""
Attention modules for SGPL aggregator heads.

Implemented attention types (selected with --aggregator_attention):
    - none     : no attention (baseline behaviour, default)
    - se       : Squeeze-and-Excitation channel attention
    - eca      : Efficient Channel Attention (1D conv over channel descriptor)
    - cbam     : CBAM (channel + spatial attention)
    - channel  : Restormer-style transposed channel self-attention (O(C^2 * N))
    - spatial  : efficient global spatial self-attention (pooled grid, O(N_p^2))
    - bsa      : Polyper-style Boundary Sensitive Attention (spatial cross-attention
                 boundary->interior + channel attention) driven by differentiable
                 morphological Region Separation on an initial prediction.

All modules are pure PyTorch (no einops / cv2 / numpy) and work on (B, C, H, W)
feature maps, so they are compatible with AMP/GPU/batch execution.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _valid_heads(channels, heads):
    """Return the largest divisor of ``channels`` not exceeding ``heads``."""
    heads = max(1, int(heads))
    while heads > 1 and channels % heads != 0:
        heads -= 1
    return heads


class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm for (B, C, H, W) feature maps (Restormer style)."""

    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        dtype = x.dtype
        xf = x.float()
        mean = xf.mean(dim=1, keepdim=True)
        var = (xf - mean).pow(2).mean(dim=1, keepdim=True)
        y = (xf - mean) / torch.sqrt(var + self.eps)
        y = y * self.weight.float() + self.bias.float()
        return y.to(dtype)


# ---------------------------------------------------------------------------
# Channel attention
# ---------------------------------------------------------------------------
class SELayer(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, x):
        s = F.adaptive_avg_pool2d(x, 1)
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s), inplace=True)))
        return x * s


class ECALayer(nn.Module):
    """Efficient Channel Attention (ECA-Net): 1D conv over the channel axis."""

    def __init__(self, channels, kernel_size=3):
        super().__init__()
        k = int(kernel_size)
        if k % 2 == 0:
            k += 1
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        # identity-like initialisation: uniform weights summing ~1
        with torch.no_grad():
            self.conv.weight.fill_(1.0 / k)

    def forward(self, x):
        # (B, C, 1) -> (B, 1, C) -> 1D conv across channels -> (B, C, 1, 1)
        s = F.adaptive_avg_pool2d(x, 1).flatten(2)          # B, C, 1
        s = s.permute(0, 2, 1)                              # B, 1, C
        s = torch.sigmoid(self.conv(s))                     # B, 1, C
        s = s.permute(0, 2, 1).unsqueeze(-1)                # B, C, 1, 1
        return x * s


# ---------------------------------------------------------------------------
# CBAM (channel + spatial)
# ---------------------------------------------------------------------------
class CBAM(nn.Module):
    """Convolutional Block Attention Module (channel then spatial)."""

    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
        )
        k = int(kernel_size)
        if k % 2 == 0:
            k += 1
        self.spatial = nn.Conv2d(2, 1, kernel_size=k, padding=k // 2, bias=False)

    def forward(self, x):
        # Channel attention
        avg_out = self.mlp(F.adaptive_avg_pool2d(x, 1))
        max_out = self.mlp(F.adaptive_max_pool2d(x, 1))
        x = x * torch.sigmoid(avg_out + max_out)
        # Spatial attention
        avg_map = x.mean(dim=1, keepdim=True)
        max_map = x.max(dim=1, keepdim=True).values
        sa = torch.sigmoid(self.spatial(torch.cat([avg_map, max_map], dim=1)))
        return x * sa


# ---------------------------------------------------------------------------
# Self-attention variants
# ---------------------------------------------------------------------------
class ChannelSelfAttention(nn.Module):
    """
    Restormer-style transposed (channel) self-attention.

    Attention is computed across channels (C_h x C_h matrix) with keys/queries
    L2-normalised along the spatial dimension, giving O(C^2 * N) complexity
    instead of O(N^2 * C). Residual connection included.
    """

    def __init__(self, channels, heads=8, bias=False, temperature=True):
        super().__init__()
        heads = _valid_heads(channels, heads)
        self.heads = heads
        self.c_per_head = channels // heads
        self.norm = LayerNorm2d(channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=bias)
        self.proj_out = nn.Conv2d(channels, channels, kernel_size=1, bias=bias)
        if temperature:
            self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        else:
            self.register_parameter('temperature', None)

    def forward(self, x):
        b, c, h, w = x.shape
        n = h * w
        y = self.qkv(self.norm(x))                 # B, 3C, H, W
        q, k, v = y.chunk(3, dim=1)
        q = q.reshape(b, self.heads, self.c_per_head, n)
        k = k.reshape(b, self.heads, self.c_per_head, n)
        v = v.reshape(b, self.heads, self.c_per_head, n)
        # normalise along spatial dimension (like Restormer / Polyper channel branch)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = q @ k.transpose(-2, -1)             # B, heads, c_h, c_h
        if self.temperature is not None:
            attn = attn * self.temperature
        attn = attn.softmax(dim=-1)
        out = attn @ v                             # B, heads, c_h, N
        out = out.reshape(b, c, h, w).to(x.dtype)
        out = self.proj_out(out)
        return x + out.to(x.dtype)


class SpatialSelfAttention(nn.Module):
    """
    Efficient global spatial self-attention.

    Self-attention is computed on an average-pooled grid of size
    (H/downsample, W/downsample) and the result is bilinearly upsampled and
    added residually to the full-resolution feature map. This captures
    long-range spatial context without the O((HW)^2) cost of full non-local
    attention at stride-4 resolutions.
    """

    def __init__(self, channels, heads=4, downsample=4, max_tokens=1024, bias=False):
        super().__init__()
        heads = _valid_heads(channels, heads)
        self.heads = heads
        self.c_per_head = channels // heads
        self.downsample = max(1, int(downsample))
        self.max_tokens = max(1, int(max_tokens))
        self.scale = self.c_per_head ** -0.5
        self.norm = LayerNorm2d(channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=bias)
        self.proj_out = nn.Conv2d(channels, channels, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        y = self.norm(x)
        ds = min(self.downsample, h, w)
        # Adaptively increase pooling until the token count is bounded, so the
        # N_p x N_p attention matrix cannot explode at high resolutions.
        while ds > 1 and math.ceil(h / ds) * math.ceil(w / ds) > self.max_tokens:
            ds *= 2
        if ds > 1:
            y_pool = F.avg_pool2d(y, kernel_size=ds, stride=ds, ceil_mode=True)
        else:
            y_pool = y
        _, _, hp, wp = y_pool.shape
        n = hp * wp
        qkv = self.qkv(y_pool).reshape(b, 3, self.heads, self.c_per_head, n)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]   # B, heads, c_h, N_p
        q_t = q.transpose(-2, -1)                   # B, heads, N_p, c_h
        k_t = k.transpose(-2, -1)
        v_t = v.transpose(-2, -1)
        attn = (q_t @ k_t.transpose(-2, -1)) * self.scale   # B, heads, N_p, N_p
        attn = attn.softmax(dim=-1)
        out = attn @ v_t                            # B, heads, N_p, c_h
        out = out.transpose(-2, -1).reshape(b, c, hp, wp)
        if (hp, wp) != (h, w):
            out = F.interpolate(out, size=(h, w), mode='bilinear', align_corners=False)
        out = out.to(x.dtype)
        out = self.proj_out(out)
        return x + out.to(x.dtype)


# ---------------------------------------------------------------------------
# Differentiable morphological Region Separation
# ---------------------------------------------------------------------------
def morphology_dilate(x, kernel_size=3, iterations=1):
    """Differentiable dilation via max-pooling (x: B,1,H,W)."""
    p = kernel_size // 2
    out = x
    for _ in range(int(iterations)):
        out = F.max_pool2d(out, kernel_size, stride=1, padding=p)
    return out


def morphology_erode(x, kernel_size=3, iterations=1):
    """Differentiable erosion via negated max-pooling (x: B,1,H,W)."""
    p = kernel_size // 2
    out = x
    for _ in range(int(iterations)):
        out = -F.max_pool2d(-out, kernel_size, stride=1, padding=p)
    return out


def region_separation(mask, kernel_size=3, iterations=4):
    """
    Polyper-style region separation.

    Args:
        mask: (B, 1, H, W) foreground probability / binary mask.
        kernel_size: morphology kernel (3 keeps spatial alignment).
        iterations: number of erosion/dilation iterations (boundary width).

    Returns:
        interior: eroded mask (PCR)
        boundary: dilate - erode (PBR), clamped to [0, 1]
    Both outputs are differentiable w.r.t. ``mask`` and stay binary-valued if
    ``mask`` is binary.
    """
    eroded = morphology_erode(mask, kernel_size=kernel_size, iterations=iterations)
    dilated = morphology_dilate(mask, kernel_size=kernel_size, iterations=iterations)
    interior = eroded
    boundary = (dilated - eroded).clamp(0.0, 1.0)
    return interior, boundary


def make_region_masks_from_logits(logits, target_size, threshold=0.5,
                                  kernel_size=3, iterations=4):
    """
    Build hard (detached) boundary/interior masks from an initial prediction.

    Args:
        logits: (B, 1, H, W) raw logits from an initial segmentation head.
        target_size: (H_t, W_t) resolution of the features to be refined.
        threshold: foreground probability threshold.
        kernel_size / iterations: morphology parameters for region separation.

    Returns:
        boundary_mask, interior_mask: (B, 1, H_t, W_t) float tensors in {0, 1}.
    """
    target_size = tuple(target_size)
    # Project uses 2 output channels (background, polyp): use the polyp channel.
    if logits.shape[1] > 1:
        logits = logits[:, 1:2]
    probs = torch.sigmoid(logits.float())
    if tuple(probs.shape[-2:]) != target_size:
        probs = F.interpolate(probs, size=target_size, mode='bilinear',
                              align_corners=False)
    binary = (probs > float(threshold)).float()
    interior, boundary = region_separation(binary, kernel_size=kernel_size,
                                           iterations=iterations)
    return boundary.detach(), interior.detach()


# ---------------------------------------------------------------------------
# Polyper Boundary Sensitive Attention (BSA)
# ---------------------------------------------------------------------------
class BoundarySensitiveAttention(nn.Module):
    """
    Boundary Sensitive Attention (Polyper, AAAI 2024).

    Two parallel branches on LayerNorm-ed features:
      * Spatial branch: boundary pixels are queries, interior polyp pixels are
        keys/values (cosine-normalised attention restricted to those pixels,
        with query residual). Computed only over the selected pixels, so the
        cost is O(N_boundary * N_interior) instead of O((HW)^2).
      * Channel branch: transposed attention where queries come from
        boundary+background features (x * (1 - interior_mask)) and keys/values
        from interior+background features (x * (1 - boundary_mask)).

    Output: x + proj_sa(F_s) + proj_ca(F_c), matching Eq. (6) of the paper.
    Empty boundary/interior sets are handled gracefully (branch skipped).
    """

    def __init__(self, channels, heads=8, use_spatial=True, use_channel=True):
        super().__init__()
        if not use_spatial and not use_channel:
            raise ValueError("BoundarySensitiveAttention requires use_spatial=True or use_channel=True")
        heads = _valid_heads(channels, heads)
        self.channels = channels
        self.heads = heads
        self.c_per_head = channels // heads
        self.use_spatial = bool(use_spatial)
        self.use_channel = bool(use_channel)
        self.norm = LayerNorm2d(channels)
        self.proj_sa = nn.Conv2d(channels, channels, kernel_size=1) if self.use_spatial else None
        self.proj_ca = nn.Conv2d(channels, channels, kernel_size=1) if self.use_channel else None

    def forward(self, x, boundary_mask, interior_mask):
        """
        Args:
            x: (B, C, H, W) features.
            boundary_mask, interior_mask: (B, 1, H, W) masks in {0, 1} (or soft).
        """
        b, c, h, w = x.shape
        # Make sure masks are on the same device/dtype and resolution as x.
        boundary_mask = boundary_mask.to(device=x.device)
        interior_mask = interior_mask.to(device=x.device)
        if tuple(boundary_mask.shape[-2:]) != (h, w):
            boundary_mask = F.interpolate(boundary_mask.float(), size=(h, w), mode='nearest')
        if tuple(interior_mask.shape[-2:]) != (h, w):
            interior_mask = F.interpolate(interior_mask.float(), size=(h, w), mode='nearest')
        boundary_mask = boundary_mask.float()
        interior_mask = interior_mask.float()

        x_norm = self.norm(x)
        out = x

        # ---------------- spatial branch ----------------
        if self.use_spatial:
            fs = x_norm.new_zeros(b, c, h, w)
            for i in range(b):
                b_idx = boundary_mask[i, 0] > 0.5       # (H, W) bool
                i_idx = interior_mask[i, 0] > 0.5
                if not (b_idx.any() and i_idx.any()):
                    continue
                # Compute attention in float32 for numerical stability under AMP,
                # then cast back to the feature dtype before the in-place scatter.
                fb = x_norm[i][:, b_idx].transpose(0, 1).float()   # (Nb, C)
                fi = x_norm[i][:, i_idx].transpose(0, 1).float()   # (Ni, C)
                q = fb.reshape(-1, self.heads, self.c_per_head).permute(1, 0, 2)  # (heads, Nb, c_h)
                k = fi.reshape(-1, self.heads, self.c_per_head).permute(1, 0, 2)  # (heads, Ni, c_h)
                v = k
                q = F.normalize(q, dim=-1)
                k = F.normalize(k, dim=-1)
                attn = torch.softmax(q @ k.transpose(-2, -1), dim=-1)  # (heads, Nb, Ni)
                o = attn @ v + q                                        # (heads, Nb, c_h)
                o = o.permute(1, 0, 2).reshape(-1, c)                   # (Nb, C)
                sample_fs = x_norm.new_zeros(c, h, w)
                sample_fs[:, b_idx] = o.transpose(0, 1).to(sample_fs.dtype)
                fs[i] = sample_fs
            out = out + self.proj_sa(fs).to(out.dtype)

        # ---------------- channel branch ----------------
        if self.use_channel:
            # float32 math for AMP/Half safety
            y1 = x_norm.float() * (1.0 - interior_mask)   # boundary + background
            y2 = x_norm.float() * (1.0 - boundary_mask)   # interior + background
            n = h * w
            q = y1.flatten(2).reshape(b, self.heads, self.c_per_head, n)
            k = y2.flatten(2).reshape(b, self.heads, self.c_per_head, n)
            v = k
            # normalise along spatial dimension (each channel map has unit norm)
            q = F.normalize(q, dim=-1)
            k = F.normalize(k, dim=-1)
            attn = torch.softmax(q @ k.transpose(-2, -1), dim=-1)  # (B, heads, c_h, c_h)
            o = (attn @ v).reshape(b, c, h, w).to(x.dtype)
            out = out + self.proj_ca(o).to(out.dtype)

        return out


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def build_attention(kind, channels, heads=8, **kwargs):
    """Build an attention module by name. Returns None for 'none'."""
    kind = (kind or 'none').lower()
    if kind in ('none', ''):
        return None
    if kind == 'se':
        return SELayer(channels, reduction=kwargs.get('reduction', 16))
    if kind == 'eca':
        return ECALayer(channels, kernel_size=kwargs.get('kernel_size', 3))
    if kind == 'cbam':
        return CBAM(channels, reduction=kwargs.get('reduction', 16),
                    kernel_size=kwargs.get('cbam_kernel_size', 7))
    if kind in ('channel', 'mdta', 'channel_self'):
        return ChannelSelfAttention(channels, heads=heads,
                                    temperature=kwargs.get('temperature', True))
    if kind in ('spatial', 'self', 'ssa'):
        return SpatialSelfAttention(channels, heads=heads,
                                    downsample=kwargs.get('spatial_downsample', 4),
                                    max_tokens=kwargs.get('spatial_max_tokens', 1024))
    if kind == 'bsa':
        return BoundarySensitiveAttention(
            channels, heads=heads,
            use_spatial=kwargs.get('use_spatial', True),
            use_channel=kwargs.get('use_channel', True),
        )
    raise ValueError(
        f"Unknown attention kind '{kind}'. Choose from: none, se, eca, cbam, "
        f"channel, spatial, bsa."
    )
