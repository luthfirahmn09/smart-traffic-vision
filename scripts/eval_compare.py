"""Fase 2 — Langkah 4: bandingkan model baseline vs fine-tuned di val set.

Ground truth = label guru (YOLOv8x @ res tinggi). Metrik: recall & precision
proxy per model (greedy matching IoU >= 0.5, tanpa memperhatikan kelas untuk
recall kasar + dengan kelas untuk yang ketat).

Cara pakai:
    python scripts/eval_compare.py --data dataset/ct01 \
        --baseline yolov8s.pt --finetuned models/yolov8s_ct01_ft.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

# mapping COCO -> kelas dataset (untuk model baseline 80-kelas)
COCO_REMAP = {2: 0, 3: 1, 5: 2, 7: 3, 1: 4}


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def load_gt(label_path: Path, w: int, h: int):
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
        boxes.append((cls, ((cx - bw / 2) * w, (cy - bh / 2) * h,
                            (cx + bw / 2) * w, (cy + bh / 2) * h)))
    return boxes


def evaluate(model_path: str, images: list[Path], labels_dir: Path,
             imgsz: int, conf: float, device: str, is_coco: bool):
    model = YOLO(model_path)
    tp = fp = fn = 0
    for img_path in images:
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        gt = load_gt(labels_dir / (img_path.stem + ".txt"), w, h)
        kwargs = dict(imgsz=imgsz, conf=conf, device=device, verbose=False)
        if is_coco:
            kwargs["classes"] = list(COCO_REMAP.keys())
        r = model.predict(img, **kwargs)[0]
        preds = []
        for box, cls in zip(r.boxes.xyxy.cpu().numpy(),
                            r.boxes.cls.cpu().numpy().astype(int)):
            c = COCO_REMAP[int(cls)] if is_coco else int(cls)
            preds.append((c, tuple(box)))

        matched = set()
        for ci, bi in preds:
            best_j, best_iou = -1, 0.5
            for j, (cj, bj) in enumerate(gt):
                if j in matched or ci != cj:
                    continue
                v = iou(bi, bj)
                if v >= best_iou:
                    best_iou, best_j = v, j
            if best_j >= 0:
                matched.add(best_j)
                tp += 1
            else:
                fp += 1
        fn += len(gt) - len(matched)

    recall = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    return recall, precision, tp, fp, fn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="folder dataset (berisi images/val)")
    parser.add_argument("--baseline", default="yolov8s.pt")
    parser.add_argument("--finetuned", required=True)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    data = Path(args.data)
    images = sorted((data / "images/val").glob("*.jpg"))
    labels = data / "labels/val"
    print(f"Val set: {len(images)} gambar (GT = label guru YOLOv8x)\n")

    for name, path, is_coco in [("BASELINE " + args.baseline, args.baseline, True),
                                ("FINE-TUNED " + args.finetuned, args.finetuned, False)]:
        r, p, tp, fp, fn = evaluate(path, images, labels, args.imgsz,
                                    args.conf, args.device, is_coco)
        print(f"{name}\n  recall={r:.3f}  precision={p:.3f}  "
              f"(TP={tp} FP={fp} FN={fn})\n")


if __name__ == "__main__":
    main()
