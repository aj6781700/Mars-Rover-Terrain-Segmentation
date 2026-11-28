import numpy as np

def metrics_from_cm(cm):
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    gt, pr = cm.sum(1), cm.sum(0)
    union = gt + pr - tp
    iou = np.where(union > 0, tp / np.maximum(union, 1), np.nan)
    prec = np.where(pr > 0, tp / np.maximum(pr, 1), np.nan)
    rec = np.where(gt > 0, tp / np.maximum(gt, 1), np.nan)
    f1 = np.where(
        np.isnan(prec) | np.isnan(rec),
        np.nan,
        np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    )
    return {
        "pixel_acc": float(tp.sum() / max(cm.sum(), 1)),
        "iou": iou.tolist(),
        "miou": float(np.nanmean(iou)),
        "precision": prec.tolist(),
        "recall": rec.tolist(),
        "f1": f1.tolist(),
        "cm": cm.astype(np.int64).tolist()
    }
