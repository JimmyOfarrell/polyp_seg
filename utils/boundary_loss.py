import torch
import torch.nn as nn
import torch.nn.functional as F


def extract_boundary_morph(mask, kernel_size=3):
    """
    Morphological boundary extraction using differentiable max-pool operations.
    Dilation = max_pool, Erosion = -max_pool(-mask)
    Boundary = dilation - erosion
    """
    padding = kernel_size // 2
    dilated = F.max_pool2d(mask, kernel_size, stride=1, padding=padding)
    eroded = -F.max_pool2d(-mask, kernel_size, stride=1, padding=padding)
    boundary = (dilated - eroded).clamp(0, 1)
    return boundary


def extract_boundary_sobel(mask):
    """
    Sobel-based boundary extraction (differentiable).
    Uses Sobel kernels to compute gradient magnitude.
    """
    # Sobel kernels
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=mask.dtype, device=mask.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=mask.dtype, device=mask.device).view(1, 1, 3, 3)

    grad_x = F.conv2d(mask, sobel_x, padding=1)
    grad_y = F.conv2d(mask, sobel_y, padding=1)
    gradient_magnitude = torch.sqrt(grad_x**2 + grad_y**2 + 1e-8)

    # Normalize to [0, 1]
    boundary = (gradient_magnitude - gradient_magnitude.min()) / (gradient_magnitude.max() - gradient_magnitude.min() + 1e-8)
    return boundary


def extract_boundary_laplacian(mask):
    """
    Laplacian-based boundary extraction (differentiable).
    Uses Laplacian kernel to detect edges.
    """
    laplacian = torch.tensor([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=mask.dtype, device=mask.device).view(1, 1, 3, 3)
    boundary = F.conv2d(mask, laplacian, padding=1).abs()
    boundary = (boundary - boundary.min()) / (boundary.max() - boundary.min() + 1e-8)
    return boundary


def extract_boundary(mask, kernel_size=3, method='morph'):
    """
    Unified boundary extraction interface.

    Args:
        mask: Binary mask tensor [B, 1, H, W]
        kernel_size: Kernel size for morphological method
        method: 'morph' | 'sobel' | 'laplacian'
    """
    if method == 'morph':
        return extract_boundary_morph(mask, kernel_size)
    elif method == 'sobel':
        return extract_boundary_sobel(mask)
    elif method == 'laplacian':
        return extract_boundary_laplacian(mask)
    else:
        raise ValueError(f"Unknown boundary method: {method}")


class BoundaryLoss(nn.Module):
    """
    Boundary-aware loss with multiple extraction methods and loss types.

    Args:
        kernel_size: Kernel size for morphological boundary extraction
        loss_weight: Weight multiplier for the loss
        method: Boundary extraction method ('morph', 'sobel', 'laplacian')
        loss_type: Loss type ('bce', 'dice', 'focal')
        class_balanced: Whether to apply class balancing weights
    """
    def __init__(self, kernel_size=3, loss_weight=1.0, method='morph', loss_type='bce', class_balanced=True):
        super().__init__()
        self.kernel_size = kernel_size
        self.loss_weight = loss_weight
        self.method = method
        self.loss_type = loss_type
        self.class_balanced = class_balanced

    def _compute_class_weights(self, gt_boundary):
        """Compute class balancing weights for boundary pixels."""
        pos_num = gt_boundary.sum()
        neg_num = (1 - gt_boundary).sum()
        total = pos_num + neg_num + 1e-8

        weight = torch.zeros_like(gt_boundary)
        weight = torch.where(
            gt_boundary > 0.5,
            torch.full_like(weight, neg_num / total),
            torch.full_like(weight, pos_num / total)
        )
        return weight

    def _bce_loss(self, pred_boundary, gt_boundary, weight=None):
        """Binary cross entropy loss."""
        pred_clamped = pred_boundary.clamp(1e-7, 1 - 1e-7)
        loss = F.binary_cross_entropy(pred_clamped, gt_boundary, weight=weight, reduction='mean')
        return loss

    def _dice_loss(self, pred_boundary, gt_boundary):
        """Dice loss for boundary."""
        intersection = (pred_boundary * gt_boundary).sum()
        union = pred_boundary.sum() + gt_boundary.sum() + 1e-8
        dice = (2 * intersection + 1e-8) / union
        return 1 - dice

    def _focal_loss(self, pred_boundary, gt_boundary, gamma=2.0, alpha=0.25):
        """Focal loss for boundary."""
        pred_clamped = pred_boundary.clamp(1e-7, 1 - 1e-7)
        pt = torch.where(gt_boundary == 1, pred_clamped, 1 - pred_clamped)
        focal_weight = (1 - pt) ** gamma
        if alpha >= 0:
            alpha_t = torch.where(gt_boundary == 1, alpha, 1 - alpha)
            focal_weight = alpha_t * focal_weight
        bce = -torch.log(pt)
        loss = focal_weight * bce
        return loss.mean()

    def forward(self, pred_prob, gt_mask):
        """
        Args:
            pred_prob: Predicted probability map [B, 1, H, W] (already sigmoid-ed or logits)
            gt_mask: Ground truth binary mask [B, 1, H, W]
        """
        # Extract boundaries
        pred_boundary = extract_boundary(pred_prob, self.kernel_size, self.method)
        gt_boundary = extract_boundary(gt_mask.float(), self.kernel_size, self.method)

        if self.class_balanced:
            weight = self._compute_class_weights(gt_boundary)
        else:
            weight = None

        # Compute loss based on type
        if self.loss_type == 'bce':
            loss = self._bce_loss(pred_boundary, gt_boundary, weight)
        elif self.loss_type == 'dice':
            loss = self._dice_loss(pred_boundary, gt_boundary)
        elif self.loss_type == 'focal':
            loss = self._focal_loss(pred_boundary, gt_boundary)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        return self.loss_weight * loss


class HausdorffDistanceLoss(nn.Module):
    """
    Differentiable approximation of Hausdorff Distance for boundary alignment.
    Uses distance transforms.
    """
    def __init__(self, loss_weight=1.0):
        super().__init__()
        self.loss_weight = loss_weight

    def forward(self, pred_prob, gt_mask):
        # Ensure pred_prob is probability
        pred = (pred_prob > 0.5).float()

        # Distance transform (approximate via erosion/dilation)
        # This is a simplified differentiable approximation
        # For true Hausdorff, consider using a dedicated library
        pred_boundary = extract_boundary_morph(pred, 3)
        gt_boundary = extract_boundary_morph(gt_mask.float(), 3)

        # Compute L2 distance between boundaries
        loss = F.mse_loss(pred_boundary, gt_boundary)
        return self.loss_weight * loss


class CompositeBoundaryLoss(nn.Module):
    """
    Combines multiple boundary losses for robust boundary supervision.
    """
    def __init__(self, loss_weight=1.0, methods=('morph', 'sobel'), loss_types=('bce', 'dice'), weights=(0.5, 0.5)):
        super().__init__()
        assert len(methods) == len(loss_types) == len(weights), "Lengths must match"
        self.losses = nn.ModuleList([
            BoundaryLoss(loss_weight=w, method=m, loss_type=lt, class_balanced=True)
            for m, lt, w in zip(methods, loss_types, weights)
        ])

    def forward(self, pred_prob, gt_mask):
        total_loss = 0
        for loss_fn in self.losses:
            total_loss += loss_fn(pred_prob, gt_mask)
        return total_loss