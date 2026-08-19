"""Dashboard Streamlit sederhana untuk memantau event.

Jalankan:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

EVENTS_DIR = Path("data/events")

st.set_page_config(page_title="Smart Traffic Monitoring", layout="wide")
st.title("🚦 Smart Traffic Monitoring")

live_url = st.sidebar.text_input(
    "URL live view (jalankan pipeline dengan --serve 8090)",
    value="http://localhost:8090/stream")
if st.sidebar.checkbox("Tampilkan live view", value=True):
    st.markdown(
        f'<img src="{live_url}" style="width:100%;border-radius:8px" '
        f'onerror="this.style.display=\'none\'">',
        unsafe_allow_html=True)

files = sorted(EVENTS_DIR.glob("*.jsonl"))
if not files:
    st.info("Belum ada event. Jalankan pipeline dulu: `python -m src.main --source <video>`")
    st.stop()

camera = st.sidebar.selectbox("Kamera", [f.stem for f in files])
auto = st.sidebar.checkbox("Auto-refresh (5s)", value=False)
if auto:
    st.markdown("<meta http-equiv='refresh' content='5'>", unsafe_allow_html=True)

rows = []
for line in (EVENTS_DIR / f"{camera}.jsonl").read_text().splitlines():
    try:
        rows.append(json.loads(line))
    except json.JSONDecodeError:
        continue

df = pd.json_normalize(rows)
if df.empty:
    st.info("File event kosong.")
    st.stop()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total event", len(df))
col2.metric("Pelanggaran", int((df["type"] == "violation").sum()))
col3.metric("Kecelakaan", int((df["type"] == "accident").sum()))
last_cong = df[df["type"] == "congestion"]
col4.metric("Status terakhir",
            last_cong.iloc[-1].get("data.to", "-") if not last_cong.empty else "-")

st.subheader("Distribusi tipe event")
st.bar_chart(df["type"].value_counts())

if "data.rule" in df.columns:
    st.subheader("Pelanggaran per aturan")
    st.bar_chart(df[df["type"] == "violation"]["data.rule"].value_counts())

st.subheader("Event terbaru")
st.dataframe(df.tail(50).iloc[::-1], use_container_width=True)

st.subheader("Video hasil anotasi")
videos = sorted(Path("output").glob("*.mp4"))
if videos:
    pilihan = st.selectbox("Pilih video", [v.name for v in videos])
    st.video(str(Path("output") / pilihan))
else:
    st.caption("Belum ada video di folder output/.")

st.subheader("Snapshot bukti terbaru")
snaps = df.get("snapshot")
if snaps is not None:
    recent = [s for s in snaps.dropna().tolist()[-6:] if Path(s).exists()]
    for col, snap in zip(st.columns(3) * 2, reversed(recent)):
        col.image(snap, caption=Path(snap).name, use_container_width=True)
