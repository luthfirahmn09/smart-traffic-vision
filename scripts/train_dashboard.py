"""Dashboard pemantau training live (tanpa dependensi tambahan).

Membaca results.csv Ultralytics yang di-update tiap epoch, menyajikan
halaman HTML auto-refresh berisi tabel metrik + grafik SVG (mAP & loss) +
contoh batch training. Buka di browser saat training berjalan.

Cara pakai:
    python scripts/train_dashboard.py --run runs/detect/runs/finetune/ct01 --port 8091
"""

from __future__ import annotations

import argparse
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

RUN_DIR = Path("runs/detect/runs/finetune/ct01")
TOTAL_EPOCHS = 30


def read_rows():
    csv_path = RUN_DIR / "results.csv"
    if not csv_path.exists():
        return []
    with csv_path.open() as f:
        return [{k.strip(): v.strip() for k, v in row.items()}
                for row in csv.DictReader(f)]


def sparkline_svg(values, color, w=520, h=120, label=""):
    if len(values) < 2:
        return f"<svg width={w} height={h}></svg>"
    vmin, vmax = min(values), max(values)
    rng = (vmax - vmin) or 1.0
    pts = []
    for i, v in enumerate(values):
        x = 40 + i * (w - 60) / (len(values) - 1)
        y = h - 20 - (v - vmin) / rng * (h - 40)
        pts.append(f"{x:.1f},{y:.1f}")
    poly = " ".join(pts)
    return f"""<svg width={w} height={h} style="background:#1b1b1b;border-radius:8px">
  <polyline fill="none" stroke="{color}" stroke-width="2" points="{poly}"/>
  <text x="8" y="16" fill="#888" font-size="12">{label}</text>
  <text x="8" y="{h-4}" fill="#666" font-size="11">{vmin:.3f}</text>
  <text x="8" y="28" fill="#666" font-size="11">{vmax:.3f}</text>
</svg>"""


def build_page():
    rows = read_rows()
    if not rows:
        return ("<html><meta http-equiv=refresh content=3>"
                "<body style='background:#111;color:#eee;font-family:sans-serif'>"
                "<h2>Menunggu epoch pertama...</h2></body></html>")

    def col(name):
        out = []
        for r in rows:
            key = next((k for k in r if k == name), None)
            if key:
                try:
                    out.append(float(r[key]))
                except ValueError:
                    pass
        return out

    map50 = col("metrics/mAP50(B)")
    map5095 = col("metrics/mAP50-95(B)")
    recall = col("metrics/recall(B)")
    prec = col("metrics/precision(B)")
    box_loss = col("train/box_loss")
    cls_loss = col("train/cls_loss")
    done = len(rows)
    last = rows[-1]

    charts = (
        sparkline_svg(map50, "#4caf50", label="mAP50") +
        sparkline_svg(map5095, "#2196f3", label="mAP50-95") +
        sparkline_svg(recall, "#ff9800", label="recall") +
        sparkline_svg(cls_loss, "#e91e63", label="cls_loss (turun = bagus)")
    )

    def m(name, keyopt):
        key = next((k for k in last if k == keyopt), None)
        return last[key] if key else "-"

    pct = int(done / TOTAL_EPOCHS * 100)
    batch_img = ("<img src='/batch' style='width:100%;max-width:900px;"
                 "border-radius:8px;margin-top:12px'>"
                 if (RUN_DIR / "train_batch0.jpg").exists() else "")

    return f"""<!doctype html><html><head>
<meta http-equiv=refresh content=4>
<title>Training CT-01 - Live</title>
<style>
 body{{margin:0;background:#111;color:#eee;font-family:system-ui,sans-serif}}
 header{{padding:12px 20px;background:#1b1b1b}}
 .wrap{{max-width:1100px;margin:0 auto;padding:16px}}
 .bar{{height:22px;background:#333;border-radius:11px;overflow:hidden;margin:10px 0}}
 .bar>div{{height:100%;background:#4caf50;width:{pct}%;transition:width .5s}}
 .metrics{{display:flex;gap:20px;flex-wrap:wrap;margin:14px 0}}
 .metrics div{{background:#1b1b1b;padding:12px 18px;border-radius:8px}}
 .metrics b{{font-size:22px;color:#4caf50}}
 .charts{{display:flex;gap:12px;flex-wrap:wrap}}
</style></head><body>
<header>🚦 <b>Fine-tune YOLOv8s CT-01</b> — pemantauan langsung</header>
<div class=wrap>
 <h3>Epoch {done} / {TOTAL_EPOCHS} ({pct}%)</h3>
 <div class=bar><div></div></div>
 <div class=metrics>
   <div>mAP50<br><b>{m('mAP50','metrics/mAP50(B)')}</b></div>
   <div>mAP50-95<br><b>{m('mAP50-95','metrics/mAP50-95(B)')}</b></div>
   <div>recall<br><b>{m('recall','metrics/recall(B)')}</b></div>
   <div>precision<br><b>{m('precision','metrics/precision(B)')}</b></div>
 </div>
 <div class=charts>{charts}</div>
 <h3>Contoh batch training (dengan augmentasi)</h3>
 {batch_img}
</div></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/batch":
            img = RUN_DIR / "train_batch0.jpg"
            if img.exists():
                data = img.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_response(404)
                self.end_headers()
            return
        body = build_page().encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    global RUN_DIR, TOTAL_EPOCHS
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=str(RUN_DIR))
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    RUN_DIR = Path(args.run)
    TOTAL_EPOCHS = args.epochs

    httpd = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    httpd.daemon_threads = True
    print(f"[dashboard] buka di http://localhost:{args.port}/")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
