"""Fase 2 — Langkah 3: fine-tune YOLOv8s pada dataset kamera lokal.

Backbone dibekukan (freeze=10) karena dataset kecil — hanya head yang
beradaptasi ke kondisi kamera (sudut, pencahayaan malam, jenis kendaraan
lokal). Learning rate kecil agar tidak merusak fitur pre-trained.

Cara pakai:
    python scripts/train_finetune.py --data dataset/ct01/data.yaml \
        --epochs 25 --imgsz 960 --batch 8 --device mps
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--base", default="yolov8s.pt")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--name", default="ct01")
    parser.add_argument("--out", default="models",
                        help="Folder tujuan bobot terbaik")
    args = parser.parse_args()

    model = YOLO(args.base)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        freeze=10,           # bekukan backbone: dataset kecil
        lr0=1e-3,
        patience=8,
        project="runs/finetune",
        name=args.name,
        exist_ok=True,
        verbose=True,
    )

    best = Path(results.save_dir) / "weights" / "best.pt"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{Path(args.base).stem}_{args.name}_ft.pt"
    shutil.copy(best, dest)
    print(f"\nBobot terbaik disalin ke: {dest}")
    print("Pakai di config: model.weights: " + str(dest))
    print("PENTING: model fine-tuned punya 5 kelas baru -> ganti mapping "
          "classes di config menjadi {0: car, 1: motorcycle, 2: bus, "
          "3: truck, 4: bicycle}")


if __name__ == "__main__":
    main()
