FROM python:3.10-slim

# Install FFMpeg untuk membaca audio dari Whisper
RUN apt-get update && apt-get install -y ffmpeg

# Copy dependensi python dan install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy semua file program ke dalam server (titik ke titik)
COPY . .

# Buat direktori cache dengan hak baca tulis untuk huggingface models
RUN mkdir -p /.cache/huggingface && chmod -R 777 /.cache/huggingface

EXPOSE 7860

# Jalankan Uvicorn FastAPI. Port wajib 7860 untuk HuggingFace.
# Perhatikan bahwa bagian "backend.main:app" berubah menjadi "main:app"
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
