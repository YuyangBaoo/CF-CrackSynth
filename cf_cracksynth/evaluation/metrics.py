from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation
from skimage.morphology import skeletonize


def binary_boundary(mask: np.ndarray) -> np.ndarray:
    """Return a one-pixel boundary band for a binary mask."""
    mask = mask.astype(bool)
    dilated = binary_dilation(mask, iterations=1)
    eroded_background = binary_dilation(~mask, iterations=1)
    return dilated & eroded_background


def crack_segmentation_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """Compute binary crack-segmentation metrics used by the release scripts."""
    pred = pred.astype(bool)
    target = target.astype(bool)
    tp = np.logical_and(pred, target).sum()
    fp = np.logical_and(pred, ~target).sum()
    fn = np.logical_and(~pred, target).sum()
    tn = np.logical_and(~pred, ~target).sum()
    eps = 1e-8

    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    fp_rate = (fp + eps) / (fp + tn + eps)

    pred_skel = skeletonize(pred)
    target_skel = skeletonize(target)
    tprec = (np.logical_and(pred_skel, target).sum() + eps) / (pred_skel.sum() + eps)
    tsens = (np.logical_and(target_skel, pred).sum() + eps) / (target_skel.sum() + eps)
    cldice = (2 * tprec * tsens + eps) / (tprec + tsens + eps)

    pred_boundary = binary_boundary(pred)
    target_boundary = binary_boundary(target)
    pred_match = np.logical_and(binary_dilation(pred_boundary, iterations=2), target_boundary).sum()
    target_match = np.logical_and(binary_dilation(target_boundary, iterations=2), pred_boundary).sum()
    bprec = (pred_match + eps) / (pred_boundary.sum() + eps)
    brec = (target_match + eps) / (target_boundary.sum() + eps)
    boundary_f1 = (2 * bprec * brec + eps) / (bprec + brec + eps)

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "cldice": float(cldice),
        "boundary_f1": float(boundary_f1),
        "fp_rate": float(fp_rate),
    }
