import torch
import torch.nn as nn
import torch.nn.functional as F

def extract_boundary(mask, kernel_size=3):
    padding = kernel_size // 2
    # Dilation = max_pool (differentiable)
    dilated = F.max_pool2d(mask, kernel_size, stride=1, padding=padding)
    # Erosion = -max_pool(-mask) (differentiable)
    eroded = -F.max_pool2d(-mask, kernel_size, stride=1, padding=padding)
    # Boundary = dilation - erosion
    boundary = (dilated - eroded).clamp(0, 1)
    return boundary

class BoundaryLoss(nn.Module):
    def __init__(self, kernel_size=3, loss_weight=1.0):
        super().__init__()
        self.kernel_size = kernel_size
        self.loss_weight = loss_weight
    
    def forward(self, pred_prob, gt_mask):
        # Extract boundaries (differentiable)
        pred_boundary = extract_boundary(pred_prob, self.kernel_size)
        gt_boundary = extract_boundary(gt_mask.float(), self.kernel_size)
        
        # Class balancing
        pos_num = gt_boundary.sum()
        neg_num = (1 - gt_boundary).sum()
        total = pos_num + neg_num + 1e-8
        
        weight = torch.zeros_like(gt_boundary)
        # boundary pixels → weight = neg/total (بالا چون اقلیت)
        weight = torch.where(
            gt_boundary > 0.5,
            torch.full_like(weight, neg_num / total),
            torch.full_like(weight, pos_num / total)
        )
        
        # BCE loss (avoid log(0) with clamp)
        loss = F.binary_cross_entropy(
            pred_boundary.clamp(1e-7, 1 - 1e-7),
            gt_boundary,
            weight,
            reduction='mean'
        )
        
        return self.loss_weight * loss 