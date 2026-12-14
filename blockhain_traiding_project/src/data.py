"""Загрузка публичных архивов и подготовка часовых наблюдений без будущих данных."""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
POOL = "aa70268e-4b52-42bf-a116-608b370f9501"


def get_bytes(url: str) -> bytes:
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=Retry(
            total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
        response = session.get(url, timeout=60)
        response.raise_for_status()
        return response.content


def archive_jobs() -> list[tuple[str, str]]:
    jobs = []
    for month in range(1, 13):
        suffix = f"2024-{month:02d}"
        for kind, location, filename in [
            ("spot", "spot/monthly/klines/BTCUSDT/1h", f"BTCUSDT-1h-{suffix}.zip"),
            ("mark", "futures/um/monthly/markPriceKlines/BTCUSDT/1h", f"BTCUSDT-1h-{suffix}.zip"),
            ("funding", "futures/um/monthly/fundingRate/BTCUSDT", f"BTCUSDT-fundingRate-{suffix}.zip"),
        ]:
            jobs.append((f"{kind}_{suffix}.zip", f"https://data.binance.vision/data/{location}/{filename}"))
    return jobs


def download() -> None:
    """Сохраняет оригиналы и SHA256; существующие снимки не перезаписывает."""
    raw = ROOT / "data/raw"
    raw.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / "data/manifest.json"
    old = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    old_entries = {e["file"]: e for e in old.get("sources", [])}
    jobs = archive_jobs() + [("aave_usdc.json", f"https://yields.llama.fi/chart/{POOL}")]

    def fetch(job):
        name, url = job
        path = raw / name
        existed = path.exists()
        if not existed:
            content = get_bytes(url)
            if name.endswith(".zip"):
                # У Binance для каждого ZIP опубликована отдельная контрольная сумма.
                expected = get_bytes(url + ".CHECKSUM").decode().split()[0]
                if hashlib.sha256(content).hexdigest() != expected:
                    raise ValueError(f"Checksum mismatch: {url}")
            path.write_bytes(content)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if existed and name in old_entries:
            entry = old_entries[name]
            if digest != entry["sha256"]:
                raise ValueError(f"Local source was modified: {name}")
            return entry
        return {"file": name, "url": url, "sha256": digest,
                "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                "binance_checksum_verified": name.endswith(".zip") and not existed}

    with ThreadPoolExecutor(max_workers=6) as pool:
        entries = list(pool.map(fetch, jobs))
    manifest_path.write_text(json.dumps({"sources": entries, "aave_pool": POOL}, indent=2), encoding="utf-8")


def read_zip(path: Path, header: bool) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        return pd.read_csv(io.BytesIO(archive.read(archive.namelist()[0])), header=0 if header else None)


def price_frame(kind: str) -> pd.DataFrame:
    frames = []
    for path in sorted((ROOT / "data/raw").glob(f"{kind}_*.zip")):
        frame = read_zip(path, header=kind == "mark")
        frame = frame.iloc[:, :5].copy()
        frame.columns = ["timestamp", "open", "high", "low", "close"]
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
        frames.append(frame.set_index("timestamp").astype(float))
    return pd.concat(frames).sort_index()


def align_lending(timestamps: pd.DatetimeIndex, history: pd.DataFrame) -> pd.DataFrame:
    """На начало интервала доступна только последняя уже опубликованная APY."""
    history = history[["timestamp", "apyBase"]].dropna().copy()
    history["rate_timestamp"] = pd.to_datetime(history.pop("timestamp"), utc=True)
    history = history.sort_values("rate_timestamp").drop_duplicates("rate_timestamp", keep="last")
    # Ставка, известная в t-1, применяется к интервалу (t-1,t].
    left = pd.DataFrame({"interval_start": timestamps - pd.Timedelta(hours=1)})
    aligned = pd.merge_asof(left, history, left_on="interval_start", right_on="rate_timestamp",
                            direction="backward", tolerance=pd.Timedelta(hours=72))
    if aligned["apyBase"].isna().any():
        raise ValueError("Aave history has a gap exceeding 72 hours")
    aligned.index = timestamps
    aligned["lending_rate"] = np.expm1(np.log1p(aligned["apyBase"] / 100) / (365 * 24))
    return aligned[["lending_rate", "apyBase", "rate_timestamp"]]


def prepare() -> pd.DataFrame:
    manifest = json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["sources"]:
        path = ROOT / "data/raw" / entry["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Source checksum mismatch: {path.name}")
    spot, mark = price_frame("spot"), price_frame("mark")
    index = pd.date_range("2024-01-01", "2024-12-31 23:00", freq="h", tz="UTC", name="timestamp")
    for name, frame in [("spot", spot), ("mark", mark)]:
        if not frame.index.equals(index):
            raise ValueError(f"Missing, duplicate or unexpected hourly {name} rows")
        if not np.isfinite(frame.to_numpy()).all() or (frame <= 0).any().any():
            raise ValueError(f"Invalid {name} prices")
    funding = pd.concat([read_zip(p, True) for p in sorted((ROOT / "data/raw").glob("funding_*.zip"))])
    exact_times = pd.to_datetime(funding["calc_time"], unit="ms", utc=True)
    # Архив содержит отклонения timestamp на несколько миллисекунд от расчётного часа.
    rounded = exact_times.dt.round("h")
    if ((exact_times - rounded).abs() > pd.Timedelta(seconds=5)).any():
        raise ValueError("Funding settlement timestamp is too far from an hourly boundary")
    funding.index = pd.DatetimeIndex(rounded)
    if funding.index.has_duplicates or len(funding) != 366 * 3:
        raise ValueError("Funding history is incomplete or has duplicates")
    expected_funding = pd.date_range(index[0], index[-1], freq="8h", tz="UTC")
    if not funding.sort_index().index.equals(expected_funding):
        raise ValueError("Unexpected funding schedule")
    result = pd.DataFrame({"spot": spot["open"], "mark": mark["open"],
                           "previous_mark_high": mark["high"].shift(1)}, index=index)
    result["previous_mark_high"] = result["previous_mark_high"].fillna(result["mark"])
    result["funding_rate"] = funding["last_funding_rate"].reindex(index, fill_value=0)
    aave = pd.DataFrame(json.loads((ROOT / "data/raw/aave_usdc.json").read_text())["data"])
    result = result.join(align_lending(index, aave))
    (ROOT / "data/processed").mkdir(parents=True, exist_ok=True)
    result.to_csv(ROOT / "data/processed/market_2024.csv", lineterminator="\n")
    quality = {"hourly_rows": len(result), "funding_events": len(funding),
               "processed_sha256": hashlib.sha256((ROOT / "data/processed/market_2024.csv").read_bytes()).hexdigest(),
               "missing_prices": int(result[["spot", "mark"]].isna().sum().sum()),
               "negative_funding_events": int((funding["last_funding_rate"] < 0).sum()),
               "max_lending_rate_age_hours": float(((result.index - pd.Timedelta(hours=1)) -
                     pd.DatetimeIndex(result["rate_timestamp"])).total_seconds().max() / 3600),
               "start": str(index[0]), "end": str(index[-1]),
               "funding_timestamp_policy": "nearest hour, verified deviation <= 5 seconds"}
    (ROOT / "data/quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    return result


def load_market() -> pd.DataFrame:
    path = ROOT / "data/processed/market_2024.csv"
    quality = json.loads((ROOT / "data/quality.json").read_text(encoding="utf-8"))
    if quality.get("processed_sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("Processed CSV checksum mismatch: run with --prepare")
    return pd.read_csv(path, index_col="timestamp", parse_dates=["timestamp"])
