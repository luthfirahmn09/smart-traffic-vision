"""Fase 2 — Langkah 1: ekstrak frame dari video rekaman untuk dataset.

Frame diambil dengan jarak waktu tetap (frame berdekatan hampir identik,
tidak menambah informasi). Enhancement yang SAMA dengan inference wajib
diterapkan agar distribusi data train == data saat dipakai.

Cara pakai:
    python scripts/collect_frames.py --videos data/videos/*.mp4 \
        --out dataset/raw_frames --interval 1.5 --enhance
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils.enhance import NightEnhancer  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--out", default="dataset/raw_frames")
    parser.add_argument("--interval", type=float, default=1.5,
                        help="Jarak antar frame yang diambil (detik)")
    parser.add_argument("--enhance", action="store_true",
                        help="Terapkan CLAHE+gamma (samakan dengan inference)")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    enhancer = NightEnhancer() if args.enhance else None

    total = 0
    for video in args.videos:
        stem = Path(video).stem
        cap = cv2.VideoCapture(video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, int(fps * args.interval))
        idx = saved = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                if enhancer:
                    frame = enhancer.apply(frame)
                cv2.imwrite(str(out_dir / f"{stem}_{idx:06d}.jpg"), frame,
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
                saved += 1
            idx += 1
        cap.release()
        print(f"{video}: {saved} frame")
        total += saved
    print(f"Total: {total} frame -> {out_dir}")


if __name__ == "__main__":
    main()
