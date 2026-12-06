"""ShapeNetPart IoU, averaged over parts within each individual object."""
import numpy as np

from data import NAMES, PARTS


NUM_PARTS = max(max(parts) for parts in PARTS.values()) + 1
VALID_PARTS = np.zeros((len(NAMES), NUM_PARTS), dtype=bool)
for index, name in enumerate(NAMES):
    VALID_PARTS[index, PARTS[name]] = True


def _shape_scores(pred, target, categories):
    # A separate block of 50 bins for each object keeps instances independent.
    batch_size = len(categories)
    offsets = NUM_PARTS * np.arange(batch_size)[:, None]
    pred_ids = pred + offsets
    target_ids = target + offsets
    correct = pred == target

    def histogram(ids):
        counts = np.bincount(ids.ravel(), minlength=batch_size * NUM_PARTS)
        return counts.reshape(batch_size, NUM_PARTS)

    intersection = histogram(target_ids[correct])
    union = histogram(pred_ids) + histogram(target_ids) - intersection
    iou = np.ones(union.shape, dtype=np.float64)
    np.divide(intersection, union, out=iou, where=union != 0)
    legal = VALID_PARTS[categories]
    return (iou * legal).sum(axis=1) / legal.sum(axis=1), int(correct.sum())


def shape_iou(pred, target, category):
    scores, _ = _shape_scores(np.asarray(pred)[None], np.asarray(target)[None],
                              np.asarray([category], dtype=np.intp))
    return float(scores[0])


class Metrics:
    def __init__(self):
        self.sums = np.zeros(len(NAMES), dtype=np.float64)
        self.counts = np.zeros(len(NAMES), dtype=np.int64)
        self.correct = 0
        self.total = 0

    def update(self, pred, target, categories):
        pred, target = np.asarray(pred), np.asarray(target)
        categories = np.asarray(categories, dtype=np.intp)
        if (pred.ndim != 2 or not pred.size or pred.shape != target.shape
                or categories.shape != (len(pred),)):
            raise ValueError("Expected two [batch, points] arrays and one category per shape")
        if (min(pred.min(), target.min()) < 0 or max(pred.max(), target.max()) >= NUM_PARTS
                or categories.min() < 0 or categories.max() >= len(NAMES)):
            raise ValueError("Part or object category ID is out of range")
        scores, correct = _shape_scores(pred, target, categories)
        self.sums += np.bincount(categories, weights=scores, minlength=len(NAMES))
        self.counts += np.bincount(categories, minlength=len(NAMES))
        self.correct += correct
        self.total += target.size

    def result(self):
        present = self.counts > 0
        if not present.any():
            raise ValueError("No objects were evaluated")
        averages = np.divide(self.sums, self.counts, out=np.zeros_like(self.sums), where=present)
        return {
            "instance_miou": float(self.sums.sum() / self.counts.sum()),
            "class_miou": float(averages[present].mean()),
            "accuracy": self.correct / self.total,
            "per_class_iou": {name: float(averages[i]) if present[i] else None
                              for i, name in enumerate(NAMES)},
            "class_count": int(present.sum()),
            "instance_count": int(self.counts.sum()),
        }
