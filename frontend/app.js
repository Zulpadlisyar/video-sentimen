/**
 * app.js
 * ─────────────────────────────────────────────────────────────────────────────
 * Logika frontend untuk AI Video Sentiment Analyzer.
 * Menangani: form submit, fetch API, render hasil, Chart.js pie chart.
 */

const API_URL = "https://jo-lll-ai-video-analyzer-api.hf.space/analyze";

// ─── State tab UI ─────────────────────────────────────────────────────────────
let activeVideoTab   = "url";   // "url" | "file"
let activeCommentTab = "text";  // "text" | "csv"
let chartInstance    = null;    // referensi Chart.js instance
let thumbDebounce    = null;    // debounce timer untuk thumbnail preview

// ─── Inisialisasi Event Listener (setelah DOM siap) ───────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  const urlInput = document.getElementById("videoUrl");

  // Debounce: tunggu 400ms setelah user berhenti mengetik baru tampilkan thumbnail
  urlInput.addEventListener("input", () => {
    clearTimeout(thumbDebounce);
    const url = urlInput.value.trim();
    if (!url) {
      clearThumbnailPreview();
      return;
    }
    thumbDebounce = setTimeout(() => showThumbnailPreview(url), 400);
  });

  // Bersihkan preview jika input dikosongkan
  urlInput.addEventListener("change", () => {
    if (!urlInput.value.trim()) clearThumbnailPreview();
  });
});

/**
 * Ganti tab sumber video (URL ↔ upload file).
 */
function switchVideoTab(tab) {
  activeVideoTab = tab;
  document.getElementById("videoUrlPanel").style.display  = tab === "url"  ? "block" : "none";
  document.getElementById("videoFilePanel").style.display = tab === "file" ? "block" : "none";
  document.getElementById("tabUrl").classList.toggle("active",  tab === "url");
  document.getElementById("tabFile").classList.toggle("active", tab === "file");
  // Sembunyikan thumbnail saat switch ke file tab
  if (tab === "file") clearThumbnailPreview();
}

/**
 * Ganti tab input komentar (text ↔ CSV).
 */
function switchCommentTab(tab) {
  activeCommentTab = tab;
  document.getElementById("commentTextPanel").style.display = tab === "text" ? "block" : "none";
  document.getElementById("commentCsvPanel").style.display  = tab === "csv"  ? "block" : "none";
  document.getElementById("tabText").classList.toggle("active", tab === "text");
  document.getElementById("tabCsv").classList.toggle("active",  tab === "csv");
}

// ─── Utilitas UI ──────────────────────────────────────────────────────────────
function setLoading(on) {
  document.getElementById("loading").style.display  = on ? "flex" : "none";
  document.getElementById("analyzeBtn").disabled    = on;
  document.getElementById("results").style.display  = "none";
  document.getElementById("errorBox").style.display = "none";
}

function showError(msg) {
  const box = document.getElementById("errorBox");
  box.textContent = `⚠️ ${msg}`;
  box.style.display = "block";
}

function setLoadingMsg(msg) {
  document.getElementById("loadingMsg").textContent = msg;
}

/** Tampilkan/sembunyikan card hasil */
function showCard(id, show) {
  document.getElementById(id).style.display = show ? "block" : "none";
}

// ─── Thumbnail Preview ────────────────────────────────────────────────────────

/**
 * Ekstrak YouTube Video ID dari berbagai format URL.
 * Mendukung:
 *   youtube.com/watch?v=VIDEO_ID
 *   youtu.be/VIDEO_ID
 *   youtube.com/shorts/VIDEO_ID
 *   youtube.com/embed/VIDEO_ID
 *
 * Selalu mengembalikan tepat 11 karakter atau null.
 */
function extractYouTubeId(url) {
  // Satu regex komprehensif untuk semua format YouTube
  const match = url.match(
    /(?:youtube\.com\/(?:watch\?(?:.*&)?v=|shorts\/|embed\/)|youtu\.be\/)([a-zA-Z0-9_-]{11})/
  );
  return match ? match[1] : null;
}

/**
 * Tampilkan thumbnail preview berdasarkan URL.
 * - YouTube → thumbnail langsung dari img.youtube.com
 * - URL lain → tampilkan URL dan badge "Link"
 */
function showThumbnailPreview(url) {
  const preview  = document.getElementById("thumbPreview");
  const img      = document.getElementById("thumbImg");
  const badge    = document.getElementById("thumbBadge");
  const status   = document.getElementById("thumbStatus");
  const urlLabel = document.getElementById("thumbUrl");

  // Reset animasi: force reflow agar animasi ulang tiap URL baru
  preview.style.display = "none";
  void preview.offsetWidth;
  preview.style.display = "block";

  const ytId = extractYouTubeId(url);

  if (ytId) {
    // ── YouTube ──────────────────────────────────────────────────────────────
    badge.className = "thumb-badge yt";
    badge.textContent = "▶ YouTube";
    status.innerHTML = "<span class='thumb-ready-flag'>✅ Thumbnail ditemukan</span>";
    urlLabel.textContent = url.length > 60 ? url.slice(0, 60) + "…" : url;

    img.className = "loading";
    img.style.display = "block";

    // Coba maxresdefault, fallback ke hqdefault jika gagal load
    const maxres = `https://img.youtube.com/vi/${ytId}/maxresdefault.jpg`;
    const hq     = `https://img.youtube.com/vi/${ytId}/hqdefault.jpg`;
    img.src = maxres;
    img.onload = () => { img.className = ""; };
    img.onerror = () => {
      img.src = hq;
      img.onload = () => { img.className = ""; };
      img.onerror = () => {
        img.style.display = "none";
        status.textContent = "Thumbnail tidak tersedia";
      };
    };

  } else {
    // ── URL Generik (bukan YouTube) ───────────────────────────────────────────
    badge.className = "thumb-badge generic";
    try {
      const u = new URL(url);
      badge.textContent = `🌐 ${u.hostname}`;
    } catch {
      badge.textContent = "🔗 URL";
    }
    status.textContent = "Link video terdeteksi — siap dianalisis";
    urlLabel.textContent = url.length > 80 ? url.slice(0, 80) + "…" : url;
    // Sembunyikan img untuk URL non-YouTube (tidak ada thumbnail publik)
    img.style.display = "none";
  }
}

/** Sembunyikan dan reset thumbnail preview. */
function clearThumbnailPreview() {
  const preview = document.getElementById("thumbPreview");
  preview.style.display = "none";
  document.getElementById("thumbImg").src = "";
  document.getElementById("thumbImg").style.display = "block";
}

// ─── Fungsi Utama: Kirim request & render hasil ───────────────────────────────
async function runAnalysis() {
  // Validasi: harus ada video atau komentar
  const videoUrl    = document.getElementById("videoUrl").value.trim();
  const videoFile   = document.getElementById("videoFile").files[0];
  const commentText = document.getElementById("commentsText").value.trim();
  const commentCSV  = document.getElementById("commentsCSV").files[0];

  const hasVideo    = (activeVideoTab === "url" && videoUrl) ||
                      (activeVideoTab === "file" && videoFile);
  const hasComments = (activeCommentTab === "text" && commentText) ||
                      (activeCommentTab === "csv"  && commentCSV);

  if (!hasVideo && !hasComments) {
    showError("Mohon masukkan minimal satu video atau komentar.");
    return;
  }

  // ── Build FormData ───────────────────────────────────────────────────────────
  const form = new FormData();

  if (activeVideoTab === "url" && videoUrl) {
    form.append("video_url", videoUrl);
  }
  if (activeVideoTab === "file" && videoFile) {
    form.append("video_file", videoFile);
  }
  if (activeCommentTab === "text" && commentText) {
    form.append("comments_text", commentText);
  }
  if (activeCommentTab === "csv" && commentCSV) {
    form.append("comments_csv", commentCSV);
  }

  // ── Tampilkan loading ────────────────────────────────────────────────────────
  setLoading(true);
  setLoadingMsg("Memproses… Whisper sedang mentranskrip video.");

  // Update pesan loading secara berkala agar UX tidak beku
  const loadingMsgs = [
    "Whisper sedang mentranskrip audio…",
    "Meringkas konten video…",
    "Analisis sentimen komentar…",
    "Mengekstrak keyword…",
    "Menyusun insight…",
  ];
  let msgIdx = 0;
  const msgInterval = setInterval(() => {
    msgIdx = (msgIdx + 1) % loadingMsgs.length;
    setLoadingMsg(loadingMsgs[msgIdx]);
  }, 4000);

  try {
    const response = await fetch(API_URL, {
      method: "POST",
      body: form,
    });

    clearInterval(msgInterval);

    if (!response.ok) {
      const err = await response.json().catch(() => ({ detail: response.statusText }));
      throw new Error(err.detail || "Terjadi kesalahan di server.");
    }

    const data = await response.json();
    renderResults(data);

  } catch (err) {
    clearInterval(msgInterval);
    showError(err.message || "Gagal terhubung ke server. Pastikan backend berjalan.");
  } finally {
    setLoading(false);
  }
}

// ─── Render Hasil ─────────────────────────────────────────────────────────────
function renderResults(data) {
  const results = document.getElementById("results");
  results.style.display = "block";

  // Stat boxes
  document.getElementById("statComments").textContent = data.total_comments ?? "—";
  document.getElementById("statTopics").textContent   = (data.topics ?? []).length || "—";
  document.getElementById("statKeywords").textContent = (data.keywords ?? []).length || "—";

  // ── Summary & Transcript ─────────────────────────────────────────────────────
  if (data.summary) {
    document.getElementById("summaryText").textContent    = data.summary;
    document.getElementById("transcriptText").textContent = data.transcript || "(tidak tersedia)";
    showCard("summaryCard", true);
  } else {
    showCard("summaryCard", false);
  }

  // ── Topics ───────────────────────────────────────────────────────────────────
  const topics = data.topics ?? [];
  if (topics.length > 0) {
    const container = document.getElementById("topicsContainer");
    container.innerHTML = topics
      .map(t => `<span class="topic-tag">${escapeHtml(t)}</span>`)
      .join("");
    showCard("topicsCard", true);
  } else {
    showCard("topicsCard", false);
  }

  // ── Sentiment ────────────────────────────────────────────────────────────────
  const sentiment = data.sentiment ?? {};
  const positif   = sentiment.positif ?? 0;
  const negatif   = sentiment.negatif ?? 0;
  const netral    = sentiment.netral  ?? 0;

  if (data.total_comments > 0) {
    // Bar fills
    document.getElementById("pctPositif").textContent = `${positif}%`;
    document.getElementById("pctNegatif").textContent = `${negatif}%`;
    document.getElementById("pctNetral").textContent  = `${netral}%`;
    document.getElementById("barPositif").style.width = `${positif}%`;
    document.getElementById("barNegatif").style.width = `${negatif}%`;
    document.getElementById("barNetral").style.width  = `${netral}%`;

    // Chart.js Pie
    renderSentimentChart(positif, negatif, netral);
    showCard("sentimentCard", true);
  } else {
    showCard("sentimentCard", false);
  }

  // ── Keywords ─────────────────────────────────────────────────────────────────
  const keywords = data.keywords ?? [];
  if (keywords.length > 0) {
    const container = document.getElementById("keywordsContainer");
    container.innerHTML = keywords
      .map(kw =>
        `<span class="keyword-tag">
          ${escapeHtml(kw.keyword)}
          <span class="keyword-score">${(kw.score * 100).toFixed(0)}%</span>
        </span>`
      )
      .join("");
    showCard("keywordsCard", true);
  } else {
    showCard("keywordsCard", false);
  }

  // ── Insight ──────────────────────────────────────────────────────────────────
  if (data.insight) {
    // Render markdown bold (**text**) dan italic (*text*) dari insight
    const formatted = data.insight
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/\*(.+?)\*/g, "<em>$1</em>");
    document.getElementById("insightText").innerHTML = formatted;
    showCard("insightCard", true);
  } else {
    showCard("insightCard", false);
  }

  // Scroll ke hasil
  results.scrollIntoView({ behavior: "smooth", block: "start" });
}

// ─── Chart.js Pie Chart ───────────────────────────────────────────────────────
function renderSentimentChart(positif, negatif, netral) {
  // Hancurkan chart lama jika ada
  if (chartInstance) {
    chartInstance.destroy();
    chartInstance = null;
  }

  const ctx = document.getElementById("sentimentChart").getContext("2d");
  chartInstance = new Chart(ctx, {
    type: "doughnut",
    data: {
      labels: ["Positif", "Negatif", "Netral"],
      datasets: [{
        data: [positif, negatif, netral],
        backgroundColor: ["#22c55e", "#f43f5e", "#64748b"],
        borderColor: "#1e2235",
        borderWidth: 3,
        hoverOffset: 6,
      }],
    },
    options: {
      cutout: "60%",
      plugins: {
        legend: {
          display: false,
        },
        tooltip: {
          callbacks: {
            label: ctx => ` ${ctx.label}: ${ctx.parsed}%`,
          },
        },
      },
      animation: {
        animateRotate: true,
        duration: 800,
      },
    },
  });
}

// ─── Util: escape HTML ────────────────────────────────────────────────────────
function escapeHtml(str) {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}
