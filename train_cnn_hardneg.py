"""Retrain the PCB CNN for full-image scanning (same architecture and weights.bin format).

The original notebook trains on centred defect patches and only 3 random normal patches per image.
A sliding-window scan checks 23,409 windows per image, so that model meets many normal patterns it
never saw and raises false alarms. This script keeps the architecture and split, and changes the data:
  * positives: each open/short defect, centred plus 4 jittered copies (centre stays in the window's middle)
  * negatives: 60 random normal windows per image, then two rounds of hard-negative mining: windows that
    the current model calls a defect but that touch no annotated defect are added as "normal"
The threshold is picked on the validation split (best F1 of the full-image scan); the test split is
used only for the final report.

Usage:  python3 train_cnn_hardneg.py --data DeepPCB/PCBData --out artifacts_hardneg
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent / "bench"))
from accuracy import Counts, evaluate, percent  # noqa: E402

SEED = 42


def manifest(data, name):
    pairs = []
    for row in (data / name).read_text().splitlines():
        if row.strip():
            image, annotation = row.split()
            stem = data / image
            pairs.append((stem.with_name(stem.stem + "_test.jpg"), stem.with_name(stem.stem + "_temp.jpg"),
                          data / annotation))
    return pairs


def load(pair):
    images = np.stack([np.asarray(Image.open(p).convert("L")) for p in pair[:2]])
    boxes = [tuple(map(int, r.split()[:5])) for r in pair[2].read_text().splitlines() if r.strip()]
    return images, boxes


def overlaps(x, y, box, margin=0):
    x1, y1, x2, y2, _ = box
    return x < x2 + margin and x + 32 > x1 - margin and y < y2 + margin and y + 32 > y1 - margin


class PCBNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(2, 8, 3)
        self.conv2 = nn.Conv2d(8, 16, 3)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(576, 3)

    def forward(self, x):
        x = self.pool(self.conv1(x).relu())
        x = self.pool(self.conv2(x).relu())
        return self.fc(x.flatten(1))

    @torch.inference_mode()
    def scan(self, images, stride=4):
        """Class probabilities for every 32x32 window at stride 4 (fully convolutional, like scan_shared)."""
        assert stride == 4
        x = torch.from_numpy(images).float().unsqueeze(0) / 255
        x = self.pool(self.conv2(self.pool(self.conv1(x).relu())).relu())
        weight = self.fc.weight.view(3, 16, 6, 6)
        logits = nn.functional.conv2d(x, weight, self.fc.bias)[0]  # 3 x H x W
        return logits.softmax(0).numpy()


def positives(images, boxes, rng, copies=4):
    out = []
    limit = images.shape[-1] - 32
    for i, (x1, y1, x2, y2, label) in enumerate(boxes):
        if label not in (1, 2):
            continue
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        offsets = [(0, 0)] + [(rng.randint(-6, 6), rng.randint(-6, 6)) for _ in range(copies)]
        for dx, dy in offsets:
            x = min(limit, max(0, cx - 16 + dx))
            y = min(limit, max(0, cy - 16 + dy))
            if any(overlaps(x, y, b) for j, b in enumerate(boxes) if j != i):
                continue
            out.append((images[:, y:y + 32, x:x + 32], label))
    return out


def random_negatives(images, boxes, rng, count=60):
    out, limit = [], images.shape[-1] - 32
    for _ in range(count * 5):
        x, y = rng.randint(0, limit), rng.randint(0, limit)
        if not any(overlaps(x, y, b, margin=4) for b in boxes):
            out.append((images[:, y:y + 32, x:x + 32], 0))
            if len(out) == count:
                break
    return out


def mine(model, cache, per_image=40, threshold=0.5):
    out = []
    model.eval()
    for images, boxes in cache:
        prob = model.scan(images)
        defect = 1 - prob[0]
        ys, xs = np.where(defect > threshold)
        order = np.argsort(-defect[ys, xs])
        taken = 0
        for k in order:
            x, y = int(xs[k]) * 4, int(ys[k]) * 4
            if any(overlaps(x, y, b, margin=4) for b in boxes):
                continue
            out.append((images[:, y:y + 32, x:x + 32], 0))
            taken += 1
            if taken == per_image:
                break
    return out


def train(samples, epochs=15, seed=SEED):
    torch.manual_seed(seed)
    x = torch.from_numpy(np.stack([s[0] for s in samples])).float() / 255
    y = torch.tensor([s[1] for s in samples])
    weights = (1.0 / torch.bincount(y, minlength=3).clamp(min=1).float())[y]
    model = PCBNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        model.train()
        idx = torch.multinomial(weights, len(y), replacement=True, generator=gen)
        total = 0.0
        for start in range(0, len(idx), 256):
            batch = idx[start:start + 256]
            optimizer.zero_grad()
            loss = loss_fn(model(x[batch]), y[batch])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        print(f"  epoch {epoch + 1:2d} loss {total / len(idx):.4f}", flush=True)
    return model.eval()


def nms(windows, iou=0.3):
    """Class-wise greedy NMS on 32x32 windows, like the C++ detector."""
    keep = []
    for w in sorted(windows, key=lambda d: -d[5]):
        ok = True
        for k in keep:
            if k[4] != w[4]:
                continue
            ix = max(0, 32 - abs(k[0] - w[0]))
            iy = max(0, 32 - abs(k[1] - w[1]))
            inter = ix * iy
            if inter / (2048 - inter) > iou:
                ok = False
                break
        if ok:
            keep.append(w)
    return keep


def full_scan_metrics(model, cache, thresholds):
    totals = {t: Counts() for t in thresholds}
    for images, boxes in cache:
        prob = model.scan(images)
        cls = prob[1:].argmax(0) + 1
        score = prob[1:].max(0)
        best = prob.argmax(0)
        for t in thresholds:
            ys, xs = np.where((best != 0) & (score >= t))
            windows = [(int(x) * 4, int(y) * 4, 32, 32, int(cls[y, x]), float(score[y, x])) for y, x in zip(ys, xs)]
            counts, _, _ = evaluate(nms(windows), boxes)
            totals[t].add(counts)
    return totals


def export_fixture(model, cache, path):
    """One normal, one open and one short patch with their logits, for bench/check_parity.py."""
    rng = random.Random(SEED)
    picked = {}
    for images, boxes in cache:
        for patch, label in positives(images, boxes, rng, copies=0) + random_negatives(images, boxes, rng, 1):
            picked.setdefault(label, patch)
        if len(picked) == 3:
            break
    patches = np.stack([picked[label] for label in range(3)]).astype(np.uint8)
    with torch.inference_mode():
        logits = model(torch.from_numpy(patches).float() / 255).numpy()
    np.savez(path, patches=patches, labels=np.arange(3), logits=logits)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("DeepPCB/PCBData"))
    parser.add_argument("--out", type=Path, default=Path("artifacts_hardneg"))
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()

    trainval = manifest(args.data, "trainval.txt")
    ids = list(range(len(trainval)))
    random.Random(SEED).shuffle(ids)
    cut = len(ids) // 5
    train_pairs = [trainval[i] for i in ids[cut:]]
    val_pairs = [trainval[i] for i in ids[:cut]]
    print(f"train {len(train_pairs)}  val {len(val_pairs)}")
    train_cache = [load(p) for p in train_pairs]
    val_cache = [load(p) for p in val_pairs]

    rng = random.Random(SEED)
    samples = []
    for images, boxes in train_cache:
        samples += positives(images, boxes, rng) + random_negatives(images, boxes, rng)
    print("initial samples", np.bincount([s[1] for s in samples], minlength=3))
    model = train(samples)
    for r in range(args.rounds):
        hard = mine(model, train_cache)
        samples += hard
        print(f"round {r + 1}: +{len(hard)} hard negatives, samples", np.bincount([s[1] for s in samples], minlength=3))
        model = train(samples)

    thresholds = [0.5, 0.7, 0.9, 0.95, 0.99]
    val = full_scan_metrics(model, val_cache, thresholds)
    for t in thresholds:
        p, rc, f = val[t].rates()
        print(f"val threshold {t}: precision {percent(p)} recall {percent(rc)} F1 {percent(f)}")
    best = max(thresholds, key=lambda t: val[t].rates()[2] or 0)
    print("chosen threshold (best validation F1):", best)

    args.out.mkdir(parents=True, exist_ok=True)
    state = model.state_dict()
    order = ("conv1.weight", "conv1.bias", "conv2.weight", "conv2.bias", "fc.weight", "fc.bias")
    np.concatenate([state[k].numpy().ravel() for k in order]).astype("<f4").tofile(args.out / "weights.bin")
    torch.save(state, args.out / "pcb_cnn.pt")
    export_fixture(model, val_cache, args.out / "parity_fixture.npz")
    (args.out / "threshold.json").write_text(json.dumps({"threshold": best}))
    print(f"wrote {args.out / 'weights.bin'}")


if __name__ == "__main__":
    main()
