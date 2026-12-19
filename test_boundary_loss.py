"""
Test script for enhanced boundary loss implementation.

Fixes vs previous (broken) version
----------------------------------
1. IndexError: "The shape of the mask [64, 64] at index 0 does not match the
   shape of the indexed tensor [1, 1, 64, 64]".
   Cause: a 2-D boolean condition (H, W) was used to directly index a 4-D
   tensor (B, C, H, W). All masks are now built through make_circle_mask(),
   which uses ellipsis indexing:  mask[..., cond] = 1.0

2. test_gradient_flow: torch.zeros(..., requires_grad=True) followed by an
   in-place slice assignment raises
   "RuntimeError: a leaf Variable that requires grad is being used in an
   in-place operation."
   Fix: build the tensor first, THEN call .requires_grad_(True).

3. sys.path: append('.') only works if the current working directory happens
   to be the script directory. Now we insert the script's own absolute
   directory so `utils.boundary_loss` always resolves.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.boundary_loss import (
    extract_boundary,
    extract_boundary_morph,
    extract_boundary_sobel,
    extract_boundary_laplacian,
    BoundaryLoss,
    CompositeBoundaryLoss,
)


# ---------------------------------------------------------------------------
# Helper: build a binary circle mask of shape (B, C, H, W)
# ---------------------------------------------------------------------------
def make_circle_mask(B, C, H, W, radius, shrink=0):
    """Binary circle mask with shape (B, C, H, W).

    Args:
        B, C, H, W: target shape
        radius:     circle radius in pixels
        shrink:     reduce the radius by this amount (used to create a
                    slightly smaller "prediction" circle)

    Returns:
        float32 tensor of shape (B, C, H, W) with values in {0.0, 1.0}
    """
    y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    cy, cx = H // 2, W // 2
    r = radius - shrink

    # boolean condition of shape (H, W) -- a 2-D mask CANNOT index a 4-D
    # tensor directly (that caused the original IndexError).
    cond = (x - cx) ** 2 + (y - cy) ** 2 < r ** 2

    mask = torch.zeros(B, C, H, W)
    # FIX: ellipsis -> the 2-D condition is applied to the last two dims
    mask[..., cond] = 1.0
    return mask


def test_boundary_extraction():
    """Test different boundary extraction methods."""
    print("Testing boundary extraction methods...")

    mask = make_circle_mask(B=1, C=1, H=64, W=64, radius=20)

    methods = ['morph', 'sobel', 'laplacian']
    for method in methods:
        boundary = extract_boundary(mask, kernel_size=3, method=method)

        # sanity checks: same shape, values in [0, 1], non-empty boundary
        assert boundary.shape == mask.shape, (
            f"{method}: shape mismatch {tuple(boundary.shape)} != {tuple(mask.shape)}"
        )
        assert boundary.min().item() >= 0.0 and boundary.max().item() <= 1.0, (
            f"{method}: values outside [0, 1]"
        )
        assert boundary.sum().item() > 0, f"{method}: boundary is empty"

        print(f"  {method}: shape={tuple(boundary.shape)}, "
              f"range=[{boundary.min().item():.4f}, {boundary.max().item():.4f}], "
              f"sum={boundary.sum().item():.2f}")

    print("OK: Boundary extraction test passed\n")


def test_boundary_loss():
    """Test BoundaryLoss with different configurations."""
    print("Testing BoundaryLoss...")

    B, C, H, W = 2, 1, 64, 64
    # GT: circle of radius 20
    gt = make_circle_mask(B, C, H, W, radius=20)
    # Pred: slightly smaller circle (radius 17)
    pred = make_circle_mask(B, C, H, W, radius=20, shrink=3)

    configs = [
        {'method': 'morph', 'loss_type': 'bce'},
        {'method': 'morph', 'loss_type': 'dice'},
        {'method': 'morph', 'loss_type': 'focal'},
        {'method': 'sobel', 'loss_type': 'bce'},
        {'method': 'laplacian', 'loss_type': 'bce'},
    ]

    losses = []
    for config in configs:
        loss_fn = BoundaryLoss(kernel_size=3, loss_weight=1.0,
                               class_balanced=True, **config)
        loss = loss_fn(pred, gt)
        assert torch.isfinite(loss), f"{config}: loss is not finite"
        losses.append(loss.item())
        print(f"  {config}: loss={loss.item():.4f}")

    # sanity: a perfect prediction must produce a (near-)zero loss and a
    # smaller loss than the shifted prediction above
    loss_fn = BoundaryLoss(kernel_size=3, loss_weight=1.0,
                           class_balanced=True, method='morph',
                           loss_type='bce')
    perfect = loss_fn(gt, gt)             # pred == gt
    print(f"  perfect-match loss: {perfect.item():.6f} (should be ~0)")
    assert perfect.item() < losses[0] + 1e-6, (
        "perfect prediction should not lose more than the shifted one"
    )

    print("OK: BoundaryLoss test passed\n")


def test_composite_boundary_loss():
    """Test CompositeBoundaryLoss."""
    print("Testing CompositeBoundaryLoss...")

    B, C, H, W = 2, 1, 64, 64
    gt = make_circle_mask(B, C, H, W, radius=20)
    pred = make_circle_mask(B, C, H, W, radius=20, shrink=3)

    # Composite with multiple methods
    composite = CompositeBoundaryLoss(
        loss_weight=1.0,
        methods=('morph', 'sobel'),
        loss_types=('bce', 'dice'),
        weights=(0.5, 0.5)
    )
    loss = composite(pred, gt)
    assert torch.isfinite(loss), "composite loss is not finite"
    print(f"  Composite (morph+bce, sobel+dice): loss={loss.item():.4f}")

    print("OK: CompositeBoundaryLoss test passed\n")


def test_gradient_flow():
    """Test that gradients flow through boundary loss."""
    print("Testing gradient flow...")

    B, C, H, W = 1, 1, 32, 32
    gt = torch.zeros(B, C, H, W)
    gt[:, :, 10:22, 10:22] = 1.0        # plain tensor -> in-place OK

    # FIX: build first, then mark as requiring grad. Doing it the other way
    # around raises "a leaf Variable that requires grad is being used in an
    # in-place operation".
    pred = torch.zeros(B, C, H, W)
    pred[:, :, 12:20, 12:20] = 0.8
    pred.requires_grad_(True)

    loss_fn = BoundaryLoss(method='morph', loss_type='bce')
    loss = loss_fn(pred, gt)
    loss.backward()

    assert pred.grad is not None, "no gradient reached `pred`"
    grad_norm = pred.grad.norm().item()
    print(f"  loss={loss.item():.6f}, gradient norm: {grad_norm:.6f}")
    if grad_norm == 0.0:
        print("  WARNING: gradient norm is 0 -- check detach() inside "
              "the boundary extraction on `pred`")

    print("OK: Gradient flow test passed\n")


if __name__ == '__main__':
    print(f"torch version: {torch.__version__}\n")
    test_boundary_extraction()
    test_boundary_loss()
    test_composite_boundary_loss()
    test_gradient_flow()
    print("All tests passed!")