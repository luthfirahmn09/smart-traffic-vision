#!/usr/bin/env bash
# Rekam potongan live stream (HLS/RTSP) ke file mp4 TANPA re-encode (stream copy).
#
# Cara pakai:
#   ./scripts/record_stream.sh <url> [durasi_detik] [output.mp4]
# Contoh:
#   ./scripts/record_stream.sh "https://its.binamarga.pu.go.id:8989/play/hls/CT-01/index.m3u8" 60 data/videos/ct01_1min.mp4
set -euo pipefail

URL="${1:?URL stream wajib diisi}"
DUR="${2:-60}"
OUT="${3:-data/videos/rekaman_$(date +%Y%m%d_%H%M%S).mp4}"

mkdir -p "$(dirname "$OUT")"
echo "Merekam ${DUR}s dari: $URL"
# -rw_timeout 10s (mikrodetik): batalkan jika stream stall, jangan hang selamanya.
# fragmented mp4: moov ditulis di depan -> file tetap terbaca walau proses mati di tengah.
# -reconnect: sambung ulang otomatis jika koneksi HTTP putus sesaat.
ffmpeg -y -loglevel error -stats \
  -rw_timeout 10000000 \
  -reconnect 1 -reconnect_streamed 1 -reconnect_delay_max 5 \
  -i "$URL" -t "$DUR" -c copy \
  -movflags +frag_keyframe+empty_moov+default_base_moof \
  "$OUT"
echo "Tersimpan: $OUT"
