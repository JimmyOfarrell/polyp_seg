"""
Test script for enhanced boundary loss implementation.
"""
import torch
import sys
sys.path.append('.')

from utils.boundary_loss import (
    extract_boundary,
    extract_boundary_morph,
    extract_boundary_sobel,
    extract_boundary_laplacian,
    BoundaryLoss,
    CompositeBoundaryLoss
)


def test_boundary_extraction():
    """Test different boundary extraction methods."""
    print("Testing boundary extraction methods...")

    # Create a simple binary mask with a circle
    B, C, H, W = 1, 1, 64, 64
    mask = torch.zeros(B, C, H, W)
    y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    center_y, center_x = H // 2, W // 2
    radius = 20
    mask[(x - center_x)**2 + (y - center_y)**2 < radius**2] = 1.0

    methods = ['morph', 'sobel', 'laplacian']
    for method in methods:
        boundary = extract_boundary(mask, kernel_size=3, method=method)
        print(f"  {method}: shape={boundary.shape}, range=[{boundary.min():.4f}, {boundary.max():.4f}], sum={boundary.sum():.2f}")

    print("✓ Boundary extraction test passed\n")


def test_boundary_loss():
    """Test BoundaryLoss with different configurations."""
    print("Testing BoundaryLoss...")

    B, C, H, W = 2, 1, 64, 64
    # GT: circle
    gt = torch.zeros(B, C, H, W)
    y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    center_y, center_x = H // 2, W // 2
    radius = 20
    gt[(x - center_x)**2 + (y - center_y)**2 < radius**2] = 1.0

    # Pred: slightly smaller circle
    pred = torch.zeros(B, C, H, W)
    pred[(x - center_x)**2 + (y - center_y)**2 < (radius - 3)**2] = 1.0

    configs = [
        {'method': 'morph', 'loss_type': 'bce'},
        {'method': 'morph', 'loss_type': 'dice'},
        {'method': 'morph', 'loss_type': 'focal'},
        {'method': 'sobel', 'loss_type': 'bce'},
        {'method': 'laplacian', 'loss_type': 'bce'},
    ]

    for config in configs:
        loss_fn = BoundaryLoss(kernel_size=3, loss_weight=1.0, class_balanced=True, **config)
        loss = loss_fn(pred, gt)
        print(f"  {config}: loss={loss.item():.4f}")

    print("✓ BoundaryLoss test passed\n")


def test_composite_boundary_loss():
    """Test CompositeBoundaryLoss."""
    print("Testing CompositeBoundaryLoss...")

    B, C, H, W = 2, 1, 64, 64
    gt = torch.zeros(B, C, H, W)
    y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    center_y, center_x = H // 2, W // 2
    radius = 20
    gt[(x - center_x)**2 + (y - center_y)**2 < radius**2] = 1.0

    pred = torch.zeros(B, C, H, W)
    pred[(x - center_x)**2 + (y - center_y)**2 < (radius - 3)**2] = 1.0

    # Composite with multiple methods
    composite = CompositeBoundaryLoss(
        loss_weight=1.0,
        methods=('morph', 'sobel'),
        loss_types=('bce', 'dice'),
        weights=(0.5, 0.5)
    )
    loss = composite(pred, gt)
    print(f"  Composite (morph+bce, sobel+dice): loss={loss.item():.4f}")

    print("✓ CompositeBoundaryLoss test passed\n")


def test_gradient_flow():
    """Test that gradients flow through boundary loss."""
    print("Testing gradient flow...")

    B, C, H, W = 1, 1, 32, 32
    gt = torch.zeros(B, C, H, W)
    gt[:, :, 10:22, 10:22] = 1.0

    pred = torch.zeros(B, C, H, W, requires_grad=True)
    pred[:, :, 12:20, 12:20] = 0.8

    loss_fn = BoundaryLoss(method='morph', loss_type='bce')
    loss = loss_fn(pred, gt)
    loss.backward()

    assert pred.grad is not None
    print(f"  Gradient norm: {pred.grad.norm().item():.4f}")
    print("✓ Gradient flow test passed\n")


if __name__ == '__main__':
    test_boundary_extraction()
    test_boundary_loss()
    test_composite_boundary_loss()
    test_gradient_flow()
    print("All tests passed! ✓")