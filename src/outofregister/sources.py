"""Fetch three public vendor files at pinned commits and put them in one schema.

Every vendor ends up as (sym, date, open, high, low, close, volume), one row per
symbol and day. Yahoo also keeps `cap`, the day the row was captured, because the
same day was captured twice and the two captures do not always agree.
"""
from __future__ import annotations

import io
import json
import re
import subprocess
import tarfile
from pathlib import Path

import polars as pl

from . import FIELDS

REPOS = {
    # name: (url, pinned commit, paths to check out)
    "yahoo": ("https://github.com/eliangcs/pystock-data", "79fd5f4d805c8b45768225fe2a7c7eb1e5bd8cba", ["2015", "2016", "2017"]),
    "google": ("https://github.com/szrlee/Stock-Time-Series-Analysis", "8da42f14ae64fca79b9b8b51208e98674fc3d4e9", ["data"]),
    "kaggle": ("https://github.com/plotly/datasets", "0c447c47b757ad74edecab31f0d72f849d2e67c2", ["all_stocks_5yr.csv"]),
    "members": ("https://github.com/fja05680/sp500", "f4ded53582bf937f7c002fb0f27640603f8c841e", ["S&P 500 Ticker Intervals.csv"]),
}
NUM = FIELDS + ["volume"]
SCHEMA = ["sym", "date", *NUM]


def fetch(root: Path) -> None:
    """Clone only the needed paths of each repository, at the pinned commit."""
    root.mkdir(parents=True, exist_ok=True)
    for name, (url, commit, paths) in REPOS.items():
        dest = root / name
        if (dest / ".complete").exists():
            print(f"{name:8} already there")
            continue
        if dest.exists():
            raise RuntimeError(f"{dest} exists but is incomplete. Remove that folder and fetch again.")
        print(f"{name:8} fetching {url}")
        run = lambda *a: subprocess.run(["git", "-c", "gc.auto=0", *a], check=True)  # noqa: E731
        run("clone", "-q", "--filter=blob:none", "--no-checkout", url, str(dest))
        run("-C", str(dest), "checkout", "-q", commit, "--", *paths)
        (dest / ".complete").write_text(commit)


def _numeric(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        pl.col("date").str.to_date("%Y-%m-%d", strict=False),
        *[pl.col(c).cast(pl.Float64, strict=False) for c in NUM],
    ).filter(pl.col("date").is_not_null() & pl.col("sym").is_not_null())


def read_vendor_csv(src) -> pl.DataFrame:
    """Read any OHLCV csv whose headers are recognisable, whatever their case."""
    df = pl.read_csv(src, infer_schema_length=0)
    alias = {"symbol": "sym", "name": "sym", "ticker": "sym", "timestamp": "date", "day": "date", "vol": "volume"}
    names = {c: alias.get(c.strip().lower(), c.strip().lower()) for c in df.columns}
    if len(set(names.values())) < len(names):
        raise ValueError(f"two columns mean the same thing in {src}: {df.columns}")
    df = df.rename(names)
    missing = [c for c in SCHEMA if c not in df.columns and c != "volume"]
    if missing:
        raise ValueError(f"{src}: missing column(s) {', '.join(missing)}. Found: {', '.join(df.columns)}")
    if "volume" not in df.columns:
        df = df.with_columns(volume=pl.lit(None, pl.String))
    out = _numeric(df.select(SCHEMA))
    if out.is_empty():
        raise ValueError(f"{src}: no usable row. Dates must look like 2014-08-01.")
    return out


def load_kaggle(root: Path) -> pl.DataFrame:
    return read_vendor_csv(root / "kaggle" / "all_stocks_5yr.csv").sort("sym", "date")


def load_google(root: Path) -> pl.DataFrame:
    files = sorted((root / "google" / "data").glob("*_2006-01-01_to_2018-01-01.csv"))
    files = [f for f in files if not f.name.startswith("all_")]
    return pl.concat([read_vendor_csv(f) for f in files]).sort("sym", "date")


def _members(path: Path):
    with tarfile.open(path) as tar:
        for m in tar.getmembers():
            if m.isfile():
                yield Path(m.name).name, tar.extractfile(m).read()


def load_yahoo(root: Path) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, dict[str, str]]]:
    """Return (every captured price row, every captured SEC report, names per capture day)."""
    prices, reports, names = [], [], {}
    keep = ["symbol", "end_date", "amend", "period_focus", "fiscal_year", "doc_type", "revenues", "net_income", "assets"]
    for path in sorted((root / "yahoo").glob("201[567]/*.tar.gz")):
        stamp = re.match(r"(\d{8})\.", path.name)
        cap = stamp.group(1) if stamp else None
        for name, blob in _members(path):
            if name == "prices.csv" and blob.strip():
                df = pl.read_csv(io.BytesIO(blob), infer_schema_length=0).rename({"symbol": "sym"})
                prices.append(_numeric(df).with_columns(cap=pl.lit(cap, pl.String).str.to_date("%Y%m%d")))
            elif name == "reports.csv" and cap and blob.startswith(b"symbol,"):
                reports.append(pl.read_csv(io.BytesIO(blob), infer_schema_length=0).select(keep).with_columns(cap=pl.lit(cap)))
            elif name == "symbols.txt" and cap:
                lines = blob.decode("utf8", "replace").splitlines()
                names[cap] = dict(line.split("\t", 1) for line in lines if "\t" in line)
    return pl.concat(prices, how="diagonal_relaxed"), pl.concat(reports), names


def build(raw: Path, clean: Path) -> dict[str, int]:
    """Write one parquet per vendor. Yahoo's published row is its latest capture."""
    clean.mkdir(parents=True, exist_ok=True)
    kaggle, google = load_kaggle(raw), load_google(raw)
    every, reports, names = load_yahoo(raw)
    every = every.unique(["sym", "date", "cap"], keep="last", maintain_order=True).sort("sym", "date", "cap")
    yahoo = every.unique(["sym", "date"], keep="last", maintain_order=True)
    kaggle.write_parquet(clean / "kaggle.parquet")
    google.write_parquet(clean / "google.parquet")
    yahoo.write_parquet(clean / "yahoo.parquet")
    every.filter(pl.col("cap").is_not_null()).write_parquet(clean / "yahoo_captures.parquet")
    reports.write_parquet(clean / "reports.parquet")
    (clean / "names.json").write_text(json.dumps(names))
    members = pl.read_csv(raw / "members" / "S&P 500 Ticker Intervals.csv", infer_schema_length=0)
    members.write_parquet(clean / "members.parquet")
    return {"yahoo": every.height, "google": google.height, "kaggle": kaggle.height, "reports": reports.height}
