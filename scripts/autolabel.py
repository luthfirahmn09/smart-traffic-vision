"""Fase 2 — Langkah 2: auto-label frame dengan model besar (pseudo-label).

Model besar (YOLOv8x) pada resolusi tinggi jauh lebih akurat dari model
kecil yang dipakai real-time — hasil deteksinya dipakai sebagai label awal
(knowledge distillation). Untuk hasil terbaik, review manual label ini di
CVAT/Roboflow/Label Studio (format YOLO langsung kompatibel) sebelum training.

Split train/val dilakukan TEMPORAL (bukan acak): frame bertetangga hampir
identik, split acak membuat metrik val menipu.

Cara pakai:
    python scripts/autolabel.py --frames dataset/raw_frames \
        --out dataset/ct01 --model yolov8x.pt --imgsz 1280 --conf 0.15
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

from ultralytics import YOLO

# COCO id -> (class id dataset baru, nama)
CLASS_REMAP = {
    2: (0, "car"),
    3: (1, "motorcycle"),
    5: (2, "bus"),
    7: (3, "truck"),
    1: (4, "bicycle"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True)
    parser.add_argument("--out", default="dataset/ct01")
    parser.add_argument("--model", default="yolov8x.pt")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    frames = sorted(Path(args.frames).glob("*.jpg"))
    if not frames:
        raise SystemExit(f"Tidak ada frame di {args.frames}")

    out = Path(args.out)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    n_val = max(1, int(len(frames) * args.val_ratio))
    split_at = len(frames) - n_val  # temporal: frame terakhir jadi val

    model = YOLO(args.model)
    n_boxes = 0
    for i, img_path in enumerate(frames):
        split = "train" if i < split_at else "val"
        result = model.predict(str(img_path), imgsz=args.imgsz, conf=args.conf,
                               classes=list(CLASS_REMAP.keys()),
                               device=args.device, verbose=False)[0]
        lines = []
        h, w = result.orig_shape
        for box, cls in zip(result.boxes.xywh.cpu().numpy(),
                            result.boxes.cls.cpu().numpy().astype(int)):
            new_cls = CLASS_REMAP[int(cls)][0]
            cx, cy, bw, bh = box
            lines.append(f"{new_cls} {cx / w:.6f} {cy / h:.6f} "
                         f"{bw / w:.6f} {bh / h:.6f}")
        n_boxes += len(lines)

        shutil.copy(img_path, out / "images" / split / img_path.name)
        label_path = out / "labels" / split / (img_path.stem + ".txt")
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""))
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(frames)} frame, {n_boxes} box")

    names = {v[0]: v[1] for v in CLASS_REMAP.values()}
    data_yaml = out / "data.yaml"
    data_yaml.write_text(
        f"path: {out.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"names:\n" + "".join(f"  {k}: {v}\n" for k, v in sorted(names.items()))
    )
    print(f"Selesai: {len(frames)} frame ({split_at} train / {n_val} val), "
          f"{n_boxes} box -> {data_yaml}")
    print("Disarankan: review label di CVAT/Roboflow sebelum training final.")


if __name__ == "__main__":
    main()
