"""
sentiment.py
─────────────────────────────────────────────────────────────────────────────
Service untuk analisis sentimen komentar berbahasa Indonesia.
Model: w11wo/indonesian-roberta-base-sentiment-classifier
  Output label: negative, neutral, positive

Catatan: Model diload sekali saat module diimpor untuk efisiensi.
"""

import torch
from transformers import pipeline

# ─── Load Model Sekali ─────────────────────────────────────────────────────────
device_id = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"[sentiment.py] Loading IndoBERT sentiment model on {device_id}...")
_sentiment_pipeline = pipeline(
    "text-classification",
    model="w11wo/indonesian-roberta-base-sentiment-classifier",
    truncation=True,
    max_length=512,
    device=device_id
)

# Mapping label model → label yang mudah dibaca
_LABEL_MAP = {
    "negative": "negatif",
    "neutral": "netral",
    "positive": "positif",
}


# ─── Fungsi Utama ──────────────────────────────────────────────────────────────
def analyze_sentiment(comments: list[str]) -> dict:
    """
    Menganalisis sentimen dari daftar komentar.

    Args:
        comments: Daftar string komentar.

    Returns:
        dict dengan:
          - 'distribution': {'positif': %, 'negatif': %, 'netral': %}
          - 'detail'      : list per komentar dengan label dan skor
          - 'total'       : jumlah komentar yang dianalisis
    """
    if not comments:
        return {
            "distribution": {"positif": 0.0, "negatif": 0.0, "netral": 0.0},
            "detail": [],
            "total": 0,
        }

    # Filter komentar kosong
    valid_comments = [c.strip() for c in comments if c.strip()]
    if not valid_comments:
        return {
            "distribution": {"positif": 0.0, "negatif": 0.0, "netral": 0.0},
            "detail": [],
            "total": 0,
        }

    # Jalankan inference
    results = _sentiment_pipeline(valid_comments)

    # Hitung distribusi
    counts = {"positif": 0, "negatif": 0, "netral": 0}
    detail = []

    for comment, res in zip(valid_comments, results):
        label = _LABEL_MAP.get(res["label"], "netral")
        counts[label] += 1
        detail.append(
            {
                "comment": comment[:150],  # potong untuk response yang ringkas
                "sentiment": label,
                "score": round(res["score"], 4),
            }
        )

    total = len(valid_comments)
    distribution = {k: round((v / total) * 100, 1) for k, v in counts.items()}

    return {
        "distribution": distribution,
        "detail": detail,
        "total": total,
    }
