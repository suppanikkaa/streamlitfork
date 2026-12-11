"""Klien API Harga Pangan Indonesia (agregator PIHPS Bank Indonesia) untuk data historis live.

Catatan desain:
- Hanya memakai endpoint `/harga/historis` (bukan `/harga/terbaru`) agar deret waktu
  30 hari dan harga hari terakhir konsisten dari satu sumber yang sama.
- Agregasi 6 provinsi di Pulau Jawa dan imputasi forward-fill mengikuti protokol
  `src/data_loader.py` (anti-leakage).
- Jika API utama (Vercel) kosong/gagal, otomatis beralih ke API cadangan fly.dev;
  cache lokal baru dipakai bila keduanya gagal.
"""

from pathlib import Path
from typing import Any
import pandas as pd
import requests

from src.config import (
    API_BASE_URL,
    API_FALLBACK_BASE_URL,
    COMMODITY_ID,
    DEFAULT_HISTORY_DAYS,
    JAVA_PROVINCES,
    LIVE_DATA_DIR,
    REQUEST_TIMEOUT_SEC,
)


def _fetch_province_series(
    province: str,
    komoditas: str,
    hari: int,
    base_url: str,
    timeout: int,
) -> tuple[pd.Series, dict[str, Any]]:
    resp = requests.get(
        f"{base_url}/harga/historis",
        params={"komoditas": komoditas, "provinsi": province, "hari": hari},
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()

    meta = {
        "sumber": payload.get("sumber", "PIHPS Bank Indonesia"),
        "tanggal_update": payload.get("tanggal_update", ""),
        "disclaimer": payload.get("disclaimer", ""),
    }

    # Pilih entri level provinsi yang cocok agar tidak tercampur data kabupaten/kota
    series_rows = []
    for item in payload.get("data", []):
        wil = item.get("wilayah") or {}
        prov_name = (wil.get("provinsi") or wil.get("nama") or "").lower()
        if wil.get("level") == "provinsi" and prov_name == province.lower():
            series_rows = item.get("riwayat", [])
            break
    if not series_rows:
        for item in payload.get("data", []):
            wil = item.get("wilayah") or {}
            prov_name = (wil.get("provinsi") or wil.get("nama") or "").lower()
            if prov_name == province.lower() and item.get("riwayat"):
                series_rows = item.get("riwayat", [])
                break

    if not series_rows:
        return pd.Series(dtype=float, name=province), meta

    df_p = pd.DataFrame(series_rows)
    df_p["tanggal"] = pd.to_datetime(df_p["tanggal"])
    df_p = df_p.sort_values("tanggal").drop_duplicates("tanggal", keep="last")
    s = df_p.set_index("tanggal")["harga"].astype(float)
    s.name = province
    return s, meta


def _fetch_from_api(
    base_url: str,
    hari: int,
    komoditas: str,
    timeout: int,
    cache_file: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Satu kali percobaan ambil deret dari satu base URL; raise jika kosong/gagal."""
    series_list = []
    meta: dict[str, Any] = {}
    found_provinces = []
    for prov in JAVA_PROVINCES:
        s, m = _fetch_province_series(prov, komoditas, hari, base_url, timeout)
        if m.get("tanggal_update") and not meta:
            meta = m
        elif not meta:
            meta = m
        if not s.empty:
            series_list.append(s)
            found_provinces.append(prov)

    if not series_list:
        if not meta.get("tanggal_update"):
            if base_url == API_BASE_URL:
                raise ValueError(
                    "Database API PIHPS (Vercel /tmp) sedang kosong (cold start). "
                    "Jalankan endpoint /internal/cron/scrape terlebih dahulu atau gunakan fallback."
                )
            raise ValueError("API cadangan tidak mengembalikan data (database kosong).")
        raise ValueError("API tidak mengembalikan riwayat harga untuk 6 provinsi Jawa.")

    df = pd.concat(series_list, axis=1).sort_index()
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="D", name="tanggal")
    df = df.reindex(full_idx).ffill().bfill()
    df["harga"] = df[found_provinces].mean(axis=1).round(2)
    df = df.reset_index()

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_file, index=False)

    meta["provinces_found"] = found_provinces
    meta["from_cache"] = False
    meta["api_base_url"] = base_url
    return df, meta


def fetch_java_historis(
    hari: int = DEFAULT_HISTORY_DAYS,
    komoditas: str = COMMODITY_ID,
    base_url: str = API_BASE_URL,
    fallback_base_url: str = API_FALLBACK_BASE_URL,
    cache_path: Path | None = None,
    timeout: int = REQUEST_TIMEOUT_SEC,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Ambil deret historis N hari untuk 6 provinsi Jawa, reindex harian, ffill, dan rata-ratakan.

    Urutan sumber: API utama (Vercel) dulu; jika gagal/kosong, otomatis mencoba API
    cadangan (fly.dev); jika keduanya gagal dan cache lokal tersedia, memakai cache.
    """
    cache_file = cache_path or (LIVE_DATA_DIR / "cabai_rawit_live_cache.csv")
    last_exc: Exception | None = None
    for attempt_url in [base_url, fallback_base_url]:
        if not attempt_url:
            continue
        try:
            df, meta = _fetch_from_api(attempt_url, hari, komoditas, timeout, cache_file)
            if attempt_url != base_url:
                meta["sumber"] = f"{meta.get('sumber', 'PIHPS Bank Indonesia')} (via API cadangan fly.dev)"
            return df, meta
        except Exception as exc:
            last_exc = exc
            continue
    if cache_file.exists():
        df_cached = pd.read_csv(cache_file, parse_dates=["tanggal"])
        return df_cached, {
            "sumber": "Cache Lokal (API tidak terjangkau)",
            "tanggal_update": "",
            "disclaimer": f"Menggunakan cache lokal karena error API: {last_exc}",
            "provinces_found": [p for p in JAVA_PROVINCES if p in df_cached.columns],
            "from_cache": True,
        }
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Gagal mengambil data live.")
