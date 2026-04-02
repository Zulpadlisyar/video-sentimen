"""
main.py
─────────────────────────────────────────────────────────────────────────────
FastAPI entry point untuk AI Video Analysis App.

Endpoint:
  POST /analyze — Menerima video (URL atau file) + komentar (text atau CSV),
                  mengembalikan transcript, summary, topics, sentiment,
                  keywords, dan insight dalam format JSON.

Jalankan:
  uvicorn backend.main:app --reload --port 8000
"""

import io
import os
import tempfile
import asyncio
from typing import Annotated, Optional

import pandas as pd
import aiofiles
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Import layanan internal
from backend.services.video import transcribe_video, summarize_and_extract_topics
from backend.services.sentiment import analyze_sentiment
from backend.services.keyword import extract_keywords
from backend.services.insight import generate_insight

# ─── Inisialisasi App ──────────────────────────────────────────────────────────
app = FastAPI(
    title="AI Video Sentiment Analyzer",
    description="Analisis konten video dan sentimen komentar berbahasa Indonesia.",
    version="1.0.0",
)

# ─── CORS (agar frontend HTML biasa bisa mengakses API) ───────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],    # Untuk MVP, izinkan semua origin
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Custom 422 handler: tampilkan detail error validasi di response ───────────
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Kembalikan detail error 422 agar mudah di-debug dari browser Network tab."""
    return JSONResponse(
        status_code=422,
        content={"detail": exc.errors()},
    )


# ─── Helper: Parse komentar dari text atau CSV ─────────────────────────────────
def _parse_comments(
    comments_text: Optional[str],
    csv_bytes: Optional[bytes],
) -> list[str]:
    """
    Mengekstrak daftar komentar dari input text dan/atau CSV.

    CSV harus memiliki kolom bernama 'comment', 'komentar', atau kolom pertama.

    Returns:
        list of komentar string.
    """
    comments: list[str] = []

    # 1. Komentar dari text (tiap baris adalah satu komentar)
    if comments_text and comments_text.strip():
        lines = [line.strip() for line in comments_text.splitlines() if line.strip()]
        comments.extend(lines)

    # 2. Komentar dari CSV
    if csv_bytes:
        try:
            df = pd.read_csv(io.BytesIO(csv_bytes))
            # Deteksi kolom komentar secara fleksibel
            col_map = {c.lower(): c for c in df.columns}
            if "comment" in col_map:
                col = col_map["comment"]
            elif "komentar" in col_map:
                col = col_map["komentar"]
            else:
                # Fallback: kolom pertama
                col = df.columns[0]
            comments.extend(df[col].dropna().astype(str).tolist())
        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail=f"Gagal membaca CSV: {str(e)}",
            )

    return comments


# ─── Endpoint Utama ────────────────────────────────────────────────────────────
@app.post("/analyze", summary="Analisis video dan komentar")
async def analyze(
    # Annotated[] adalah satu-satunya cara yang reliabel di semua versi FastAPI
    # untuk Optional multipart field yang boleh tidak dikirim oleh client
    video_url:     Annotated[Optional[str],        Form()] = None,
    video_file:    Annotated[Optional[UploadFile], File()] = None,
    comments_text: Annotated[Optional[str],        Form()] = None,
    comments_csv:  Annotated[Optional[UploadFile], File()] = None,
):
    """
    Endpoint utama analisis.

    - **video_url** atau **video_file**: sumber video (salah satu wajib ada jika ingin transcript)
    - **comments_text**: komentar teks langsung (dipisahkan baris)
    - **comments_csv**: file CSV dengan kolom 'comment' atau 'komentar'
    """

    # Normalisasi: UploadFile tanpa nama dianggap tidak ada
    # (browser kadang mengirim file field kosong saat tidak diisi)
    if video_file is not None and not (video_file.filename or "").strip():
        video_file = None
    if comments_csv is not None and not (comments_csv.filename or "").strip():
        comments_csv = None

    # ── Validasi: minimal ada video atau komentar ──────────────────────────────
    has_video    = bool(video_url and video_url.strip()) or (video_file is not None)
    has_comments = bool(comments_text and comments_text.strip()) or (comments_csv is not None)

    if not has_video and not has_comments:
        raise HTTPException(
            status_code=400,
            detail="Wajib menyertakan video (URL atau file) dan/atau komentar.",
        )

    # ─── Langkah 1: Proses Video ───────────────────────────────────────────────
    transcript = ""
    summary    = ""
    topics: list[str] = []

    import time
    t_start_total = time.time()

    if has_video:
        tmp_path = None
        try:
            if video_file is not None:
                # Simpan upload ke file temp
                suffix = os.path.splitext(video_file.filename or "video.mp4")[-1] or ".mp4"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp_path = tmp.name
                    content = await video_file.read()
                    tmp.write(content)

            elif video_url:
                # Gunakan yt-dlp untuk ekstrak video stream
                import yt_dlp
                import uuid
                # Buat temporary path yang aman tanpa suffix palsu
                tmp_dir = tempfile.mkdtemp()
                vid_id = str(uuid.uuid4())
                
                def extract_video(url, out_dir):
                    ydl_opts = {
                        "format": "bestaudio/best",
                        "outtmpl": f"{out_dir}/{vid_id}.%(ext)s",
                        "quiet": True,
                        "no_warnings": True,
                        "http_headers": {
                            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
                        }
                    }
                    try:
                        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                            info = ydl.extract_info(url, download=True)
                            return ydl.prepare_filename(info)
                    except yt_dlp.utils.DownloadError as e:
                        raise ValueError(f"Gagal mengunduh dari URL tersebut. Server mungkin diblokir oleh platform (IG/TikTok), atau video bersifat private. Silakan unduh video secara manual dan gunakan opsi Upload File. Error asli: {str(e)}")

                # Dapatkan path abs file yang berhasil di-download
                print(f"[DEBUG] Mulai yt-dlp download: {video_url}")
                t0 = time.time()
                tmp_path = await asyncio.get_event_loop().run_in_executor(
                    None, extract_video, video_url, tmp_dir
                )
                print(f"[DEBUG] Selesai yt-dlp ({time.time()-t0:.2f} detik)")

            # Transkripsi menggunakan Whisper (CPU-heavy, jalankan di thread pool)
            print("[DEBUG] Mulai transkripsi Whisper...")
            t0 = time.time()
            transcript = await asyncio.get_event_loop().run_in_executor(
                None, transcribe_video, tmp_path
            )
            print(f"[DEBUG] Selesai transkripsi ({time.time()-t0:.2f} detik)")

            # Summarization + topik
            print("[DEBUG] Mulai BART summarization...")
            t0 = time.time()
            video_result = await asyncio.get_event_loop().run_in_executor(
                None, summarize_and_extract_topics, transcript
            )
            print(f"[DEBUG] Selesai summarization ({time.time()-t0:.2f} detik)")
            summary = video_result["summary"]
            topics  = video_result["topics"]

        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Gagal memproses video: {str(e)}")
        finally:
            # Hapus file temp
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    # ─── Langkah 2: Parsing Komentar ──────────────────────────────────────────
    csv_bytes: Optional[bytes] = None
    if comments_csv is not None:
        csv_bytes = await comments_csv.read()

    comments = _parse_comments(comments_text, csv_bytes)

    # ─── Langkah 3: Analisis Sentimen ─────────────────────────────────────────
    sentiment_result: dict = {"distribution": {"positif": 0.0, "negatif": 0.0, "netral": 0.0}, "detail": [], "total": 0}
    if comments:
        print("[DEBUG] Mulai analisis sentimen...")
        t0 = time.time()
        sentiment_result = await asyncio.get_event_loop().run_in_executor(
            None, analyze_sentiment, comments
        )
        print(f"[DEBUG] Selesai sentimen ({time.time()-t0:.2f} detik)")

    # ─── Langkah 4: Ekstrak Keyword ───────────────────────────────────────────
    keywords: list[dict] = []
    if comments:
        print("[DEBUG] Mulai KeyBERT keyword extraction...")
        t0 = time.time()
        keywords = await asyncio.get_event_loop().run_in_executor(
            None, extract_keywords, comments
        )
        print(f"[DEBUG] Selesai KeyBERT ({time.time()-t0:.2f} detik)")

    # ─── Langkah 5: Generate Insight ──────────────────────────────────────────
    insight = generate_insight(
        summary=summary,
        topics=topics,
        sentiment=sentiment_result["distribution"],
        keywords=keywords,
    )

    print(f"[DEBUG] Total waktu proses: {time.time()-t_start_total:.2f} detik")

    # ─── Response ─────────────────────────────────────────────────────────────
    return JSONResponse(
        content={
            "transcript": transcript,
            "summary": summary,
            "topics": topics,
            "sentiment": sentiment_result["distribution"],
            "sentiment_detail": sentiment_result["detail"][:20],  # max 20 item
            "total_comments": sentiment_result["total"],
            "keywords": keywords,
            "insight": insight,
        }
    )


# ─── Health Check ──────────────────────────────────────────────────────────────
@app.get("/health", summary="Health check")
def health():
    return {"status": "ok"}
