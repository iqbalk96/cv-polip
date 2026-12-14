import torch


def dice_loss(logits, target, eps=1e-6):
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    return 1 - ((2 * inter + eps) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + eps)).mean()


@torch.no_grad()
def scores(logits, target, eps=1e-6):
    """Rata-rata Dice, IoU, precision, recall per batch (threshold 0.5)."""
    p = (torch.sigmoid(logits) > 0.5).float()
    tp = (p * target).sum((1, 2, 3))
    fp = (p * (1 - target)).sum((1, 2, 3))
    fn = ((1 - p) * target).sum((1, 2, 3))
    return {
        "dice": ((2 * tp + eps) / (2 * tp + fp + fn + eps)).mean().item(),
        "iou": ((tp + eps) / (tp + fp + fn + eps)).mean().item(),
        "precision": ((tp + eps) / (tp + fp + eps)).mean().item(),
        "recall": ((tp + eps) / (tp + fn + eps)).mean().item(),
    }
