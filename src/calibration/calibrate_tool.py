"""Tool interaktif kalibrasi homografi.

Cara pakai:
    python -m src.calibration.calibrate_tool --source data/videos/cam01.mp4

1. Klik >= 4 titik di frame yang lokasinya di dunia nyata Anda ketahui
   (misal sudut-sudut marka lajur; lebar lajur standar ~3.5 m).
2. Untuk tiap titik, masukkan koordinat dunia "x y" dalam meter di terminal.
3. Hasil dicetak sebagai blok JSON siap tempel ke config/zones/<cam>.json.
"""

from __future__ import annotations

import argparse
import json

import cv2

clicked: list[list[int]] = []


def _on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked.append([x, y])
        print(f"Titik #{len(clicked)}: pixel ({x}, {y})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Path video / index kamera / URL RTSP")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Tidak bisa membaca frame dari {args.source}")

    win = "Kalibrasi - klik titik, tekan q jika selesai"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, _on_mouse)
    while True:
        display = frame.copy()
        for i, (x, y) in enumerate(clicked):
            cv2.circle(display, (x, y), 6, (0, 0, 255), -1)
            cv2.putText(display, str(i + 1), (x + 8, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow(win, display)
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()

    if len(clicked) < 4:
        raise SystemExit("Butuh minimal 4 titik")

    world_points = []
    print("\nMasukkan koordinat dunia (meter) untuk tiap titik, format: x y")
    for i, px in enumerate(clicked):
        raw = input(f"Titik #{i + 1} {px} -> ").strip().split()
        world_points.append([float(raw[0]), float(raw[1])])

    block = {"homography": {"image_points": clicked, "world_points": world_points}}
    print("\nTempel blok berikut ke config/zones/<camera>.json:\n")
    print(json.dumps(block, indent=2))


if __name__ == "__main__":
    main()
