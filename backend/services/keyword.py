"""
keyword.py
─────────────────────────────────────────────────────────────────────────────
Service untuk ekstraksi keyword utama dari kumpulan komentar.
Menggunakan KeyBERT dengan model multilingual untuk mendukung Bahasa Indonesia.

Model: paraphrase-multilingual-MiniLM-L12-v2 (ringan, mendukung 50+ bahasa)
"""

import torch
from keybert import KeyBERT
from sentence_transformers import SentenceTransformer

# ─── Load Model Sekali ─────────────────────────────────────────────────────────
device_id = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"[keyword.py] Loading KeyBERT model (multilingual) on {device_id}...")
_SentenceModel = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", device=device_id)
_kw_model = KeyBERT(model=_SentenceModel)


# ─── Fungsi Utama ──────────────────────────────────────────────────────────────
def extract_keywords(comments: list[str], top_n: int = 10) -> list[dict]:
    """
    Mengekstrak keyword paling relevan dari gabungan komentar.

    Args:
        comments : Daftar string komentar pengguna.
        top_n    : Jumlah keyword yang dikembalikan (default: 10).

    Returns:
        List of dict: [{'keyword': str, 'score': float}, ...]
        Diurutkan dari skor tertinggi ke terendah.
    """
    if not comments:
        return []

    # Gabungkan semua komentar menjadi satu dokumen
    combined_text = " ".join([c.strip() for c in comments if c.strip()])
    if len(combined_text.split()) < 3:
        return []

    # Jalankan KeyBERT
    # keyphrase_ngram_range=(1,2) → ambil unigram dan bigram
    # stop_words=None karena kita ingin mendukung Bahasa Indonesia
    raw_keywords = _kw_model.extract_keywords(
        combined_text,
        keyphrase_ngram_range=(1, 2),
        stop_words=None,
        top_n=top_n,
        use_maxsum=True,      # diversifikasi keyword
        nr_candidates=20,
    )

    return [
        {"keyword": kw, "score": round(score, 4)}
        for kw, score in raw_keywords
    ]
