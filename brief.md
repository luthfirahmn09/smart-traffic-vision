# Prompt: Project Computer Vision — Sistem Deteksi Lalu Lintas Cerdas

Gunakan prompt di bawah ini untuk diberikan ke AI coding assistant (Claude Code, Cursor, ChatGPT, dll) atau sebagai brief internal tim.

---

## PROMPT

Saya ingin membangun sebuah sistem **Computer Vision untuk Smart Traffic Monitoring** yang mampu mendeteksi:

1. **Kemacetan (traffic congestion)** — mengukur kepadatan kendaraan per ruas jalan/lane dan mengklasifikasikan status (lancar / padat / macet) berdasarkan jumlah kendaraan, kecepatan rata-rata, dan waktu tempuh.
2. **Kecelakaan (accident detection)** — mendeteksi kejadian anomali seperti tabrakan, kendaraan terguling, atau kendaraan berhenti mendadak di tengah jalur cepat.
3. **Estimasi kecepatan kendaraan (speed estimation)** — menghitung kecepatan tiap kendaraan menggunakan kalibrasi kamera (homografi) dan tracking antar-frame, lalu menandai kendaraan yang melebihi batas kecepatan.
4. **Pelanggaran lalu lintas (traffic violation detection)**, meliputi:
   - Menerobos lampu merah (red-light running)
   - Melawan arus (wrong-way driving)
   - Melanggar marka/garis (lane violation, menyalip di garis solid)
   - Parkir/berhenti di area larangan
   - Tidak menggunakan helm (untuk motor) — opsional
   - Kendaraan masuk jalur busway/khusus

### Tolong bantu saya dengan hal-hal berikut:

**1. Arsitektur sistem**
- Rancang pipeline end-to-end: input video/CCTV → preprocessing → object detection → tracking → analytics/rule engine → alert & dashboard.
- Rekomendasikan apakah pemrosesan dilakukan secara real-time (edge/streaming) atau batch, beserta trade-off-nya.

**2. Model & teknik yang digunakan**
- Object detection: rekomendasi model (misalnya YOLOv8/YOLOv11, atau alternatif ringan untuk edge device seperti YOLO-Nano/Tiny) untuk mendeteksi kelas kendaraan (mobil, motor, bus, truk, pejalan kaki).
- Multi-object tracking: SORT/DeepSORT/ByteTrack untuk melacak ID kendaraan antar-frame (dibutuhkan untuk speed estimation & wrong-way detection).
- Speed estimation: metode kalibrasi kamera (perspective transform / homografi) untuk mengonversi pixel-distance ke real-world distance, lalu speed = distance/time antar-frame.
- Accident detection: pendekatan berbasis anomali (perubahan mendadak trajectory, overlap bounding box antar kendaraan, sudden stop) atau model klasifikasi terpisah (CNN/temporal model seperti LSTM/3D-CNN pada video clip).
- Violation rules: rule-based logic menggunakan garis/zona virtual (ROI polygon) yang digambar di atas frame kalibrasi (misal garis stop untuk lampu merah, arah panah untuk wrong-way).

**3. Dataset**
- Sumber dataset publik yang relevan (misal: UA-DETRAC, BDD100K, COCO untuk vehicle, CADP untuk accident, atau dataset CCTV lokal).
- Strategi anotasi tambahan jika perlu fine-tuning (format YOLO/COCO), termasuk anotasi garis lampu merah dan zona virtual.

**4. Tech stack**
- Bahasa & framework: Python, PyTorch/Ultralytics, OpenCV.
- Deployment: FastAPI/Flask untuk backend, WebSocket untuk streaming alert real-time, database (PostgreSQL/TimescaleDB) untuk log kejadian, dashboard (React/Streamlit) untuk visualisasi.
- Opsi edge deployment: ONNX/TensorRT untuk optimasi inference di perangkat seperti Jetson Nano/Xavier jika dipasang langsung di kamera CCTV.

**5. Struktur proyek**
- Buatkan struktur folder project (modul detection, tracking, calibration, rules_engine, alerting, dashboard, dan tests).
- Sertakan contoh kode awal untuk salah satu modul inti (misalnya speed estimation atau red-light violation) sebagai starting point.

**6. Evaluasi & metrik**
- Metrik evaluasi yang relevan: mAP untuk deteksi, MOTA/IDF1 untuk tracking, precision/recall untuk violation detection, error rate untuk speed estimation dibanding ground truth (misal radar gun).

**7. Tantangan & mitigasi**
- Jelaskan tantangan umum (kondisi cuaca/pencahayaan, oklusi kendaraan, kalibrasi kamera yang tidak presisi, false positive pada violation detection) beserta cara mitigasinya.

### Output yang saya harapkan:
- Penjelasan arsitektur dalam bentuk diagram/alur.
- Rekomendasi model & tools beserta alasannya.
- Contoh struktur kode/project (boilerplate).
- Roadmap pengerjaan bertahap (MVP → fitur lanjutan).

Konteks tambahan (isi sesuai kebutuhan Anda):
- Sumber video: [CCTV existing / kamera baru / video rekaman]
- Target deployment: [cloud / edge device / on-premise server]
- Skala: [1 kamera uji coba / multi-kamera kota]
- Prioritas fitur: [urutkan dari yang terpenting]

---

### Cara pakai
Salin bagian **PROMPT** di atas, isi bagian "Konteks tambahan" sesuai kebutuhan proyek Anda, lalu tempelkan ke AI assistant pilihan (Claude, ChatGPT, dll) untuk mendapatkan rancangan lengkap atau bahkan kode awal project-nya.