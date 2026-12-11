"""Konfigurasi terpusat untuk pipeline live API PIHPS & aplikasi Streamlit."""

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
LIVE_DATA_DIR = ROOT_DIR / "data" / "live"
PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed"
MODEL_DIR = ROOT_DIR / "models"

API_BASE_URL = os.environ.get(
    "PIHPS_API_BASE_URL",
    "https://api-harga-pangan-data-science.vercel.app",
).rstrip("/")

# API cadangan (mirror fly.dev): hanya dipakai bila API utama kosong/gagal.
API_FALLBACK_BASE_URL = os.environ.get(
    "PIHPS_API_FALLBACK_BASE_URL",
    "https://harga-pangan.fly.dev",
).rstrip("/")

COMMODITY_ID = "com_16"  # Cabai Rawit Merah (Pasar Tradisional PIHPS)
COMMODITY_NAME = "Cabai Rawit Merah"
DEFAULT_HISTORY_DAYS = 30
REQUEST_TIMEOUT_SEC = 30

JAVA_PROVINCES = [
    "Banten",
    "DKI Jakarta",
    "Jawa Barat",
    "Jawa Tengah",
    "DI Yogyakarta",
    "Jawa Timur",
]
