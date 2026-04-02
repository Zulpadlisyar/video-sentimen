"""
video.py
─────────────────────────────────────────────────────────────────────────────
Service untuk:
  1. Transkripsi video menggunakan OpenAI Whisper
  2. Summarization transkrip menggunakan HuggingFace (BART)
  3. Ekstraksi topik sederhana dari ringkasan

Catatan: Model Whisper "small" dipilih sebagai keseimbangan akurasi vs kecepatan.
"""

import os
import ssl
import tempfile
import whisper
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ─── Fix SSL Verify Failed (macOS) saat download Whisper model ───────────────
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context


# ─── Load Model (dilakukan sekali saat module diimpor) ────────────────────────
import torch
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"[video.py] Mengatur device ke: {device.upper()}")

print(f"[video.py] Loading Whisper model 'base' on {device} ...")
_whisper_model = whisper.load_model("base", device=device)

print(f"[video.py] Loading summarization model (facebook/bart-large-cnn) on {device} ...")
_tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large-cnn")
_summarizer_model = AutoModelForSeq2SeqLM.from_pretrained("facebook/bart-large-cnn").to(device)


# ─── Fungsi Transkripsi ────────────────────────────────────────────────────────
def transcribe_video(video_path: str) -> str:
    """
    Menjalankan Whisper untuk menghasilkan transkrip dari path video.

    Args:
        video_path: Path lengkap ke file video/audio.

    Returns:
        String teks transkrip.
    """
    result = _whisper_model.transcribe(video_path, fp16=False, language="id", temperature=0.0)
    return result.get("text", "").strip()


# ─── Fungsi Summarization & Topik ─────────────────────────────────────────────
def summarize_and_extract_topics(transcript: str) -> dict:
    """
    Menghasilkan ringkasan dan daftar topik dari transkrip.

    Args:
        transcript: Teks transkrip dari Whisper.

    Returns:
        dict dengan kunci 'summary' (str) dan 'topics' (list[str]).
    """
    if not transcript or len(transcript.split()) < 20:
        return {
            "summary": transcript or "Transkrip terlalu pendek atau kosong.",
            "topics": [],
        }

    # Batas maksimum token BART ~1024. Potong transkrip jika terlalu panjang.
    words = transcript.split()
    if len(words) > 900:
        transcript_trimmed = " ".join(words[:900])
    else:
        transcript_trimmed = transcript

    # Jalankan summarization manual dgn tokenizer & model
    inputs = _tokenizer(
        transcript_trimmed,
        max_length=1024,
        truncation=True,
        return_tensors="pt"
    ).to(device)
    
    summary_ids = _summarizer_model.generate(
        inputs["input_ids"],
        max_length=200,
        min_length=40,
        length_penalty=2.0,
        num_beams=4,
        early_stopping=True
    )
    summary = _tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    if not summary:
        summary = transcript_trimmed[:300]

    # Ekstraksi topik sederhana: ambil noun phrase dari kalimat ringkasan
    topics = _extract_topics_from_summary(summary)

    return {"summary": summary, "topics": topics}


def _extract_topics_from_summary(summary: str) -> list[str]:
    """
    Ekstraksi topik naif: ambil frasa kapital dan kata benda umum dari ringkasan.
    Tidak memerlukan model tambahan.
    """
    import re

    # Split kalimat, lalu cari noun phrases (kata yang diawali huruf besar)
    sentences = re.split(r"[.!?]", summary)
    topics = set()

    for sentence in sentences:
        # Cari kata yang diawali huruf besar (selain awal kalimat)
        words_in_sent = sentence.strip().split()
        for i, word in enumerate(words_in_sent):
            clean = re.sub(r"[^a-zA-Z]", "", word)
            if i > 0 and clean and clean[0].isupper() and len(clean) > 3:
                topics.add(clean)

        # Juga ambil frasa 2 kata yang keduanya kapital
        for i in range(len(words_in_sent) - 1):
            w1 = re.sub(r"[^a-zA-Z]", "", words_in_sent[i])
            w2 = re.sub(r"[^a-zA-Z]", "", words_in_sent[i + 1])
            if (
                i > 0
                and w1
                and w2
                and w1[0].isupper()
                and w2[0].isupper()
                and len(w1) > 2
                and len(w2) > 2
            ):
                topics.add(f"{w1} {w2}")

    # Kembalikan maksimal 5 topik, diurutkan berdasarkan panjang (lebih deskriptif)
    return sorted(list(topics), key=len, reverse=True)[:5]
