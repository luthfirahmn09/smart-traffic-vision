"""Live view di browser: MJPEG server ringan tanpa dependensi tambahan.

Dipakai main.py lewat flag --serve <port>. Buka http://localhost:<port>/
untuk menonton hasil anotasi secara real-time.

Endpoint:
    /             halaman HTML berisi <img> stream
    /stream       multipart/x-mixed-replace MJPEG
    /snapshot.jpg frame anotasi terakhir (503 jika belum ada)
"""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2


class MJPEGServer:
    def __init__(self, port: int = 8090, quality: int = 80,
                 cameras: list[dict] | None = None,
                 on_switch=None, current_id: str | None = None):
        """cameras: list {id, name} untuk dropdown pilih kamera (opsional).
        on_switch: callback(id) dipanggil saat user memilih kamera lain.
        """
        self.port = port
        self.quality = quality
        self.cameras = cameras or []
        self.on_switch = on_switch
        self.current_id = current_id
        self._jpeg: bytes | None = None
        self._cond = threading.Condition()
        self._httpd: ThreadingHTTPServer | None = None
        self._stopping = False

    def _build_page(self) -> str:
        dropdown = ""
        if self.cameras:
            opts = "".join(
                f"<option value='{c['id']}'"
                f"{' selected' if c['id'] == self.current_id else ''}>"
                f"{c['name']}</option>"
                for c in self.cameras
            )
            dropdown = (
                "<form method='get' action='/switch' style='display:inline'>"
                "<select name='cam' onchange='this.form.submit()' "
                "style='font-size:15px;padding:6px 10px;border-radius:6px;"
                "background:#222;color:#eee;border:1px solid #444'>"
                f"{opts}</select></form>"
            )
        return f"""<!doctype html>
<html><head><title>Smart Traffic Monitoring - Live</title>
<style>
  html, body {{ height:100%; margin:0; }}
  body {{ background:#111; color:#eee; font-family:system-ui, sans-serif;
          display:flex; flex-direction:column; overflow:hidden; }}
  header {{ padding:10px 16px; background:#1b1b1b; font-size:15px;
           display:flex; gap:16px; align-items:center; flex-wrap:wrap;
           flex:0 0 auto; }}
  header span {{ color:#4caf50; }}
  .hint {{ color:#888; font-size:13px; padding:4px 16px; flex:0 0 auto; }}
  .stage {{ flex:1 1 auto; min-height:0; display:flex;
            align-items:center; justify-content:center; padding:12px; }}
  img {{ max-width:100%; max-height:100%; object-fit:contain;
         border-radius:8px; }}
</style></head>
<body>
<header>🚦 <b>Smart Traffic Monitoring</b> — <span>LIVE</span>
  &nbsp; Kamera: {dropdown}
</header>
<div class="hint">Ganti kamera lewat dropdown (butuh beberapa detik memuat model & stream).</div>
<div class="stage"><img src="/stream" alt="live stream"></div>
</body></html>
"""

    def update(self, frame_bgr) -> None:
        ok, buf = cv2.imencode(".jpg", frame_bgr,
                               [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            return
        with self._cond:
            self._jpeg = buf.tobytes()
            self._cond.notify_all()

    def start(self) -> None:
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # jangan spam stdout pipeline
                pass

            def do_GET(self):
                path = urlparse(self.path).path
                if path in ("/", "/index.html"):
                    body = server._build_page().encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == "/switch":
                    qs = parse_qs(urlparse(self.path).query)
                    cam = qs.get("cam", [None])[0]
                    if cam and server.on_switch:
                        server.on_switch(cam)
                    self.send_response(303)
                    self.send_header("Location", "/")
                    self.end_headers()
                elif path == "/snapshot.jpg":
                    with server._cond:
                        jpeg = server._jpeg
                    if jpeg is None:
                        self.send_response(503)
                        self.end_headers()
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpeg)))
                    self.end_headers()
                    self.wfile.write(jpeg)
                elif self.path == "/stream":
                    self.send_response(200)
                    self.send_header(
                        "Content-Type",
                        "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    try:
                        while not server._stopping:
                            with server._cond:
                                server._cond.wait(timeout=2.0)
                                if server._stopping:
                                    break
                                jpeg = server._jpeg
                            if jpeg is None:
                                continue
                            self.wfile.write(b"--frame\r\n"
                                             b"Content-Type: image/jpeg\r\n"
                                             b"Content-Length: " +
                                             str(len(jpeg)).encode() +
                                             b"\r\n\r\n" + jpeg + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        pass  # viewer menutup tab
                else:
                    self.send_response(404)
                    self.end_headers()

        self._httpd = ThreadingHTTPServer(("0.0.0.0", self.port), Handler)
        # handler thread harus daemon: tanpa ini, viewer yang masih terhubung
        # membuat proses tidak pernah mati dan port tetap terkunci (zombie)
        self._httpd.daemon_threads = True
        thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        thread.start()
        print(f"[live] tonton di http://localhost:{self.port}/")

    def stop(self) -> None:
        self._stopping = True
        with self._cond:
            self._cond.notify_all()
        if self._httpd:
            self._httpd.shutdown()
            self._httpd.server_close()  # lepaskan port
