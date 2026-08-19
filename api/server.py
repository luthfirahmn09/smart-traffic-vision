"""Backend API sederhana: baca event JSONL, expose REST + WebSocket alert stream.

Jalankan:
    uvicorn api.server:app --reload --port 8000

Endpoint:
    GET  /events?camera_id=cam01&type=violation&limit=100
    GET  /status/{camera_id}      -> status kemacetan terakhir
    GET  /watch                   -> halaman tonton video hasil (browser)
    GET  /videos/<nama>.mp4       -> file video hasil (mendukung seek/range)
    GET  /snapshots/<nama>.jpg    -> snapshot bukti pelanggaran
    WS   /ws/alerts               -> push event baru secara real-time (polling file)
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

EVENTS_DIR = Path("data/events")
OUTPUT_DIR = Path("output")
SNAPSHOTS_DIR = Path("data/snapshots")

app = FastAPI(title="Smart Traffic Monitoring API")

for d in (EVENTS_DIR, OUTPUT_DIR, SNAPSHOTS_DIR):
    d.mkdir(parents=True, exist_ok=True)
# StaticFiles (Starlette) mendukung HTTP Range -> video bisa di-seek di browser
app.mount("/videos", StaticFiles(directory=OUTPUT_DIR), name="videos")
app.mount("/snapshots", StaticFiles(directory=SNAPSHOTS_DIR), name="snapshots")


@app.get("/watch", response_class=HTMLResponse)
def watch():
    """Halaman sederhana untuk menonton semua video hasil anotasi."""
    # nama tampilan ramah per file video (fallback: nama file tanpa ekstensi)
    display_names = {
        "ct01-ft_annotated.mp4": "Cikampek 1",
        "ct01-siang_annotated.mp4": "Cikampek Siang",
        "seattle_annotated.mp4": "Seattle Crashes (uji kecelakaan)",
    }
    vids = sorted(OUTPUT_DIR.glob("*.mp4"))
    cards = "".join(
        f"<div class='card'><h3>{display_names.get(v.name, v.stem)}</h3>"
        f"<video autoplay muted loop playsinline preload='auto' "
        f"src='/videos/{v.name}'></video>"
        f"<p>{v.stat().st_size / 1e6:.1f} MB</p></div>"
        for v in vids
    ) or "<p>Belum ada video di folder output/. Jalankan pipeline dulu.</p>"
    return f"""<!doctype html>
<html><head><title>Video Hasil - Smart Traffic Monitoring</title>
<style>
  body {{ margin:0; background:#111; color:#eee; font-family:system-ui,sans-serif; }}
  header {{ padding:12px 20px; background:#1b1b1b; }}
  .card {{ max-width:1100px; margin:20px auto; padding:0 16px; }}
  video {{ width:100%; border-radius:8px; background:#000; }}
  h3 {{ margin:8px 0; font-weight:500; }}
  p {{ color:#999; }}
</style></head>
<body><header>🚦 <b>Smart Traffic Monitoring</b> — Video Hasil</header>
{cards}
</body></html>"""


def _read_events(camera_id: Optional[str] = None) -> list[dict]:
    events = []
    files = [EVENTS_DIR / f"{camera_id}.jsonl"] if camera_id \
        else sorted(EVENTS_DIR.glob("*.jsonl"))
    for f in files:
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events


@app.get("/events")
def get_events(camera_id: Optional[str] = None, type: Optional[str] = None,
               limit: int = 100):
    events = _read_events(camera_id)
    if type:
        events = [e for e in events if e.get("type") == type]
    return events[-limit:]


@app.get("/status/{camera_id}")
def get_status(camera_id: str):
    for e in reversed(_read_events(camera_id)):
        if e.get("type") == "congestion":
            return e
    return {"camera_id": camera_id, "status": "unknown",
            "detail": "belum ada event kemacetan"}


@app.websocket("/ws/alerts")
async def ws_alerts(ws: WebSocket):
    """Stream event baru: tail sederhana atas file JSONL (cukup untuk 1 server).
    Untuk multi-worker/multi-kamera skala kota, ganti dengan Redis pub/sub."""
    await ws.accept()
    offsets: dict[Path, int] = {}
    try:
        while True:
            for f in EVENTS_DIR.glob("*.jsonl"):
                size = f.stat().st_size
                prev = offsets.get(f)
                if prev is None:
                    offsets[f] = size  # mulai dari ekor, jangan replay lama
                    continue
                if size > prev:
                    with f.open() as fh:
                        fh.seek(prev)
                        for line in fh:
                            line = line.strip()
                            if line:
                                await ws.send_text(line)
                    offsets[f] = size
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        pass
