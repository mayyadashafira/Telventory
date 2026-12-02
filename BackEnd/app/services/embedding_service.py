import os
import tempfile
import threading
import time
from typing import Any

from app.core.config import settings

# ---------------------------------------------------------------------------
# Di Vercel (serverless) filesystem-nya READ-ONLY, kecuali /tmp. Kalau cache
# model HuggingFace/fastembed dibiarkan di lokasi default (home user), unduhan
# model gagal "Read-only file system" lalu fastembed mengulang 3x dengan jeda
# 3 + 9 + 27 detik = ~39 detik. Itulah penyebab chatbot lambat.
#
# Solusi: arahkan SEMUA cache ke direktori sementara (di Vercel = /tmp).
# Ini harus dijalankan SEBELUM fastembed / huggingface_hub di-import.
# tempfile.gettempdir() dipakai supaya tetap jalan di lokal (Windows/Linux/Mac).
# ---------------------------------------------------------------------------
_TMP = tempfile.gettempdir()
_CACHE_DIR = os.path.join(_TMP, "fastembed_cache")

os.environ.setdefault("HF_HOME", os.path.join(_TMP, "huggingface"))
os.environ.setdefault("HF_HUB_CACHE", os.path.join(_TMP, "huggingface", "hub"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(_TMP, ".cache"))
os.environ.setdefault("FASTEMBED_CACHE_PATH", _CACHE_DIR)
# hf-xet menulis log ke home (read-only di Vercel) -> matikan, pakai unduhan HTTP biasa.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

_model = None
_model_lock = threading.Lock()
_last_failure_at = 0.0
_RETRY_AFTER_SECONDS = 300  # kalau gagal load, jangan coba lagi selama 5 menit


class EmbeddingUnavailable(RuntimeError):
    """Model embedding tidak bisa dimuat (mis. gagal unduh)."""


def _get_model():
    """Load model sekali per instance. Kalau gagal, 'ingat' kegagalannya
    sehingga request berikutnya langsung gagal-cepat (bukan menunggu ~39 detik
    lagi), dan chatbot tetap menjawab memakai ringkasan agregat saja."""
    global _model, _last_failure_at

    if _model is not None:
        return _model

    with _model_lock:
        if _model is not None:
            return _model

        if time.time() - _last_failure_at < _RETRY_AFTER_SECONDS:
            raise EmbeddingUnavailable("Model embedding sedang tidak tersedia (gagal dimuat baru-baru ini).")

        try:
            # Import di dalam fungsi supaya start server tidak menunggu fastembed.
            from fastembed import TextEmbedding

            _model = TextEmbedding(model_name=settings.embedding_model, cache_dir=_CACHE_DIR)
            return _model
        except Exception:
            _last_failure_at = time.time()
            raise


def embed_text(text: str) -> list[float]:
    """Ubah 1 string jadi vector embedding (list of float)."""
    if not text or not text.strip():
        text = " "  # fastembed tidak suka string kosong total
    model = _get_model()
    # fastembed.embed() adalah generator; ambil hasil pertama.
    vector = next(model.embed([text]))
    return vector.tolist()


# Kolom master_assets yang dipakai untuk membangun "teks pencarian" per
# baris aset — gabungan kolom-kolom yang paling relevan untuk dicari
# lewat bahasa natural ("SSD Samsung yang rusak di divisi END", dst).
# Pakai nama KOLOM ASLI (snake_case) karena dipanggil dari assets.py
# tepat sebelum INSERT/UPDATE, saat row masih berbentuk dict kolom DB.
_SEARCH_COLUMNS = (
    "entity_id",
    "serial_number",
    "category",
    "sub_category",
    "sub_sub",
    "brand",
    "manufacture",
    "type",
    "size",
    "capacity",
    "speed",
    "condition",
    "action",
    "health",
    "dept",
    "location",
    "device_type",
    "assign_to",
    "pc_name",
    "employed_name",
    "pic",
    "notes",
)


def build_search_text(resource: str, db_row: dict[str, Any]) -> str:
    """Gabungkan kolom-kolom relevan dari 1 baris master_assets (format
    kolom DB asli, snake_case) jadi 1 string, siap di-embed."""
    from app.utils.resources import RESOURCE_LABELS

    parts = [RESOURCE_LABELS.get(resource, resource)]
    for column in _SEARCH_COLUMNS:
        value = db_row.get(column)
        if value not in (None, ""):
            parts.append(str(value))
    return " | ".join(parts)


def safe_embed_row(resource: str, db_row: dict[str, Any]) -> list[float] | None:
    """Sama seperti embed_text(build_search_text(...)), tapi tidak
    pernah raise exception — kalau fastembed gagal (mis. model belum
    ke-download / tidak ada disk space), CRUD aset tetap jalan tanpa
    embedding (best-effort), bukan malah gagal total."""
    try:
        return embed_text(build_search_text(resource, db_row))
    except Exception:  # noqa: BLE001 — sengaja luas, ini best-effort
        return None
