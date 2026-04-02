# AI Video Sentiment Analyzer 🎬

Proyek ini adalah prototipe aplikasi cerdas (MVP) berbasis Kecerdasan Buatan (AI) yang mampu menganalisis video dan komentar pengguna berbahasa Indonesia. Aplikasi ini murni dibangun menggunakan gabungan model NLP mutakhir yang berjalan secara *lokal*, tanpa mengandalkan layanan berbayar seperti OpenAI API. 

## ✨ Fitur Utama

- **Transkripsi Otomatis (Speech-to-Text)**: Mengkonversi audio dari URL YouTube/TikTok/IG atau file video/audio (.mp4, .mp3) langsung menjadi teks tertulis berbahasa Indonesia.
- **Ringkasan Cerdas (Summarization)**: Meringkas seluruh inti pembicaraan di dalam video dalam satu/dua paragraf ringkas menggunakan BART.
- **Analisis Sentimen Komentar**: Mendeteksi emosi (*Positif, Negatif, Netral*) dari kumpulan komentar netizen / pengguna menggunakan IndoBERT yang dikhususkan untuk Bahasa Indonesia.
- **Ekstraksi Topik & Keyword**: Menemukan kata kunci utama yang dilontarkan dari obrolan netizen menggunakan KeyBERT.
- **Insight Gabungan**: Secara deterministik menggabungkan persentase sentimen, ringkasan video, dan kata kunci ke dalam satu insight siap baca.
- **Akselerasi GPU/Hardware**: Secara cerdas otomatis menggunakan akselerasi Metal (MPS) milik Apple Silicon (Chip seri M) jika sedang berjalan di Mac, atau CUDA jika tersedia.

---

## 🛠️ Stack Teknologi

**Backend (Python):**
- [FastAPI](https://fastapi.tiangolo.com/) - Framework super cepat pembangun REST API.
- [OpenAI Whisper](https://github.com/openai/whisper) (`base` model) - Transkrip audio secara deterministik dengan `language="id"`.
- [HuggingFace Transformers](https://huggingface.co/) (`BART`, `IndoBERT`) - Untuk peringkasan dan analisis klasifikasi sentimen kelas berat.
- [KeyBERT](https://maartengr.github.io/KeyBERT/) - Ekstraksi subjek / kata kunci spesifik.
- [yt-dlp](https://github.com/yt-dlp/yt-dlp) - Ekstraktor link untuk sosial media.

**Frontend (HTML/JS):**
- Vanilla Javascript + CSS - *No framework overhead*.
- [Chart.js](https://www.chartjs.org/) - Cepat, interaktif pie chart untuk visualisasi rasio sentimen.

---

## 🚀 Panduan Instalasi dan Penggunaan

Instruksi di bawah berasumsi bahwa Anda sudah memiliki `python >= 3.10` dan `ffmpeg` yang terpasang di sistem operasi Anda. (Bagi pengguna Mac: `brew install ffmpeg`).

### 1. Masuk ke environment dan Install Dependencies
Buat *virtual environment* jika diperlukan, lalu install keseluruhan dependensi dengan pip:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Jalankan Server API Backend
Semua model AI (`whisper`, `BART`, `IndoBERT`) diatur untuk men-download bobot/timbangan datanya otomatis pada putaran pertama aplikasi menyala. Pastikan Anda memiliki ruang disk setidaknya ~2.5 GB untuk menampung *cache* model AI pelokalan HF (~/.cache/huggingface...).
```bash
uvicorn backend.main:app --reload --port 8000
```
Jika Anda menggunakan Mac M1/M2/M3, Anda mungkin akan melihat log konsol bertuliskan `[video.py] Mengatur device ke: MPS`.

### 3. Jalankan Aplikasi Web (Frontend)
Karena arsitekturnya API dan Frontend dipisah (CORS telah diizinkan), maka Anda dapat menyajikan file `frontend/index.html` dengan *Live Server* extensions milik VSCode.

**Alternatif:** Jalankan dengan Python `http.server`:
```bash
cd frontend
python -m http.server 5500
# Kemudian buka browser: http://localhost:5500
```

---

## 💡 Limitasi yang Disadari

- **Limitasi Platform Eksternal (TikTok / Instagram)**: Beberapa link URL *Reels* atau *Shorts* bisa diblokir secara otomatis oleh bot-protection bawaan TikTok/IG. Ketika IP diblok, server akan mengembalikan peringatan wajar HTML 400 kepada klien. Gunakan tab **Upload** video original jika URL ditolak oleh platform target.
- **Cold Boot Time**: Pada start pertama aplikasi berjalan, API akan membaca *weight variables* NLP dari storage ke memori VRAM. Request API partamma akan lebih lama (~10s).
