"""Detection accuracy against DeepPCB annotations.

An annotation file has one defect per line: "x1 y1 x2 y2 label" (pixels in the 640 x 640 image).
Labels 1 (open) and 2 (short) are the classes the detector knows. Labels 3-6 (mousebite, spur,
spurious copper, pin-hole) are outside its classes: a detection on one of them is neither right
nor wrong and is left out of precision.

A detection is a fixed 32 x 32 window. It hits a defect when the defect's centre lies inside the
window (the training notebook centred each defect in its 32 x 32 patch). Matching is one-to-one
and greedy by confidence, as in standard object-detection evaluation:
  true positive   the window hits an unmatched defect of the same class
  false positive  it hits nothing, hits a defect of the other class, or hits a defect that a more
                  confident window already matched (duplicate)
  false negative  an open/short defect that no window matched
"""
from dataclasses import dataclass, field

KNOWN = {1: "open", 2: "short"}
DEFECT_NAMES = {1: "open", 2: "short", 3: "mousebite", 4: "spur", 5: "spurious copper", 6: "pin-hole"}


def read_annotations(path):
    boxes = []
    with open(path, encoding="utf-8") as file:
        for row in file:
            parts = row.replace(",", " ").split()
            if not parts:
                continue
            x1, y1, x2, y2, label = map(int, parts[:5])
            if not (x1 < x2 and y1 < y2 and 1 <= label <= 6):
                raise ValueError(f"Invalid annotation line in {path}: {row.strip()}")
            boxes.append((x1, y1, x2, y2, label))
    return boxes


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    ignored: int = 0
    per_class: dict = field(default_factory=lambda: {c: [0, 0, 0] for c in KNOWN})  # tp, fp, fn

    def add(self, other):
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        self.ignored += other.ignored
        for c in KNOWN:
            for i in range(3):
                self.per_class[c][i] += other.per_class[c][i]

    @staticmethod
    def _rates(tp, fp, fn):
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
        return precision, recall, f1

    def rates(self, class_id=None):
        if class_id is None:
            return self._rates(self.tp, self.fp, self.fn)
        return self._rates(*self.per_class[class_id])


def _centre(box):
    x1, y1, x2, y2, _ = box
    return (x1 + x2) / 2, (y1 + y2) / 2


def _hits(window, box):
    x, y, w, h = window
    cx, cy = _centre(box)
    return x <= cx < x + w and y <= cy < y + h


def evaluate(detections, annotations):
    """detections: iterable of (x, y, w, h, class_id, score). Returns (Counts, per-box outcome lists)."""
    counts = Counts()
    matched = [False] * len(annotations)
    order = sorted(range(len(detections)), key=lambda i: -detections[i][5])
    result = [None] * len(detections)
    for i in order:
        x, y, w, h, class_id, _ = detections[i]
        window = (x, y, w, h)
        hit = [j for j, box in enumerate(annotations) if _hits(window, box)]
        free = [j for j in hit if annotations[j][4] == class_id and not matched[j]]
        if free:
            wx, wy = x + w / 2, y + h / 2
            j = min(free, key=lambda k: (_centre(annotations[k])[0] - wx) ** 2 + (_centre(annotations[k])[1] - wy) ** 2)
            matched[j] = True
            counts.tp += 1
            counts.per_class[class_id][0] += 1
            result[i] = "tp"
        elif hit and all(annotations[j][4] not in KNOWN for j in hit):
            counts.ignored += 1
            result[i] = "ignored"
        else:
            counts.fp += 1
            counts.per_class[class_id][1] += 1
            result[i] = "fp"
    missed = []
    for j, box in enumerate(annotations):
        if box[4] in KNOWN and not matched[j]:
            counts.fn += 1
            counts.per_class[box[4]][2] += 1
            missed.append(j)
    return counts, result, missed


def percent(value):
    return "–" if value is None else f"{100 * value:.1f}%"
