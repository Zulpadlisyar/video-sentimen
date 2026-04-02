"""
insight.py
─────────────────────────────────────────────────────────────────────────────
Service untuk menggabungkan semua hasil analisis menjadi insight naratif.
Pendekatan: template-based (tidak membutuhkan LLM tambahan).

Contoh output:
  "Video membahas topik Teknologi AI dan Machine Learning.
   Mayoritas komentar bersifat positif (75.0%). Kata kunci yang banyak
   dibahas penonton: bagus, informatif, keren. Terdapat beberapa komentar
   negatif (10.0%) yang menyentuh isu: kurang jelas, membosankan."
"""


def generate_insight(
    summary: str,
    topics: list[str],
    sentiment: dict,
    keywords: list[dict],
) -> str:
    """
    Membuat insight naratif dari hasil semua model.

    Args:
        summary   : Ringkasan video dari BART.
        topics    : Daftar topik yang diekstrak dari ringkasan.
        sentiment : Dict distribusi sentimen {'positif': %, 'negatif': %, 'netral': %}.
        keywords  : List dict [{'keyword': str, 'score': float}, ...].

    Returns:
        String insight dalam Bahasa Indonesia.
    """
    parts = []

    # ── Bagian 1: Topik video ──────────────────────────────────────────────────
    if topics:
        topik_str = ", ".join(topics[:3])
        parts.append(f"Video membahas topik utama seputar **{topik_str}**.")
    elif summary:
        # Ambil kalimat pertama dari summary sebagai fallback
        first_sentence = summary.split(".")[0].strip()
        parts.append(f"Video membahas: {first_sentence}.")

    # ── Bagian 2: Sentimen dominan ─────────────────────────────────────────────
    positif = sentiment.get("positif", 0.0)
    negatif = sentiment.get("negatif", 0.0)
    netral  = sentiment.get("netral", 0.0)

    dominant = max(sentiment, key=sentiment.get)
    dominant_pct = sentiment[dominant]

    sentiment_label = {
        "positif": "positif",
        "negatif": "negatif",
        "netral": "netral",
    }.get(dominant, "beragam")

    parts.append(
        f"Mayoritas respons penonton bersifat **{sentiment_label}** "
        f"({dominant_pct}% dari total komentar)."
    )

    # ── Bagian 3: Keyword utama ────────────────────────────────────────────────
    if keywords:
        kw_list = [kw["keyword"] for kw in keywords[:5]]
        kw_str = ", ".join(f"*{k}*" for k in kw_list)
        parts.append(f"Kata kunci yang paling banyak dibicarakan: {kw_str}.")

    # ── Bagian 4: Catatan negatif (jika signifikan) ────────────────────────────
    if negatif >= 15:
        parts.append(
            f"Perlu diperhatikan bahwa {negatif}% komentar bersifat negatif, "
            "yang mungkin mencerminkan ketidakpuasan terhadap sebagian konten."
        )

    # ── Bagian 5: Kesimpulan keselarasan konten & audiens ─────────────────────
    if positif >= 60:
        parts.append(
            "Secara keseluruhan, konten video dinilai baik dan relevan oleh audiens."
        )
    elif negatif >= 40:
        parts.append(
            "Konten video mendapat respons yang kurang baik dari sebagian besar audiens. "
            "Pertimbangkan untuk meninjau kembali penyampaian konten."
        )
    else:
        parts.append(
            "Respons audiens terhadap konten video cukup beragam."
        )

    return " ".join(parts)
