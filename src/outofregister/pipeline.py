"""The whole study, from three clean files to a folder of results."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import polars as pl

from . import FIELDS, bench, clock, cost, displace, identity, witness
from . import align as al
from . import arbitrate as ar

FEATURED = [
    ("IBM", "2014-09-30"), ("GS", "2014-10-30"), ("DIS", "2014-08-28"), ("HD", "2014-07-17"), ("ABT", "2014-07-17"),
    ("LNT", "2016-05-19"), ("AAPL", "2015-04-30"), ("INTC", "2014-08-05"), ("SPG", "2014-05-28"), ("PFE", "2015-01-15"),
]


def differing(a: pl.DataFrame, b: pl.DataFrame) -> int:
    j = a.join(b.select("sym", "date", *FIELDS), on=["sym", "date"], suffix="_b")
    return sum(j.filter((pl.col(c) - pl.col(c + "_b")).abs() > 0.011).height for c in FIELDS)


def _round(df: pl.DataFrame, cols: list[str], n: int = 4) -> pl.DataFrame:
    return df.with_columns([pl.col(c).round(n) for c in cols])


def ticker_table(marks: pl.DataFrame, relabelled: pl.DataFrame, names: dict, members: pl.DataFrame) -> pl.DataFrame:
    """Tickers that point to another company or an older name, with both kinds of evidence."""
    latest: dict[str, str] = {}
    first: dict[str, str] = {}
    for cap in sorted(names):
        for s, n in names[cap].items():
            latest[s] = n
            first.setdefault(s, n)
    company = {r["ticker"]: r["company"] for r in members.sort("start_date").iter_rows(named=True)}
    moves = (
        relabelled.filter(pl.col("sym") != pl.col("label")).group_by("sym", "label")
        .agg(pl.col("date").min().alias("from"), pl.col("date").max().alias("to"), pl.len().alias("days")).sort("sym")
    )
    share = marks.filter(pl.col("share") >= 0.8).group_by("sym", pl.col("match").alias("label")).agg(pl.col("share").mean())
    rows = []
    for r in moves.join(share, on=["sym", "label"], how="left").iter_rows(named=True):
        file_name = company.get(r["sym"], latest.get(r["sym"], ""))
        feed_name = first.get(r["label"], "")
        same_ticker_name = first.get(r["sym"])
        rows.append(r | {
            "name_by_ticker": same_ticker_name, "name_by_prices": feed_name, "company_in_index_list": file_name,
            "text_similarity": identity.similarity(file_name, feed_name) if file_name and feed_name else None,
        })
    return pl.DataFrame(rows)


def window(w: pl.DataFrame, sym: str, date, moved: pl.DataFrame, vendors: list[str], pad: int = 10) -> dict:
    s = w.filter(pl.col("sym") == sym).with_row_index("i")
    i = s.filter(pl.col("date") == date)["i"][0]
    hit = moved.filter((pl.col("sym") == sym) & (pl.col("date") == date))
    reach = int(hit["offset"][0]) if hit.height else 0
    s = s.filter(pl.col("i").is_between(max(0, i - pad), i + max(pad, reach + 4)))
    out = {"dates": [str(x) for x in s["date"]], "at": s["date"].to_list().index(date), "offset": reach or None}
    for v in vendors:
        cols = s.select([pl.col(f"{v}_{f}").round(3) for f in FIELDS])
        out[v] = None if cols[f"{v}_close"].null_count() == cols.height else [list(r) for r in cols.iter_rows()]
    return out


def run(clean: Path, out: Path, seeds: int = 5) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    read = lambda n: pl.read_parquet(clean / f"{n}.parquet")  # noqa: E731
    k, g, y = read("kaggle"), read("google"), read("yahoo")
    start, stop = k["date"].min(), y["date"].max()
    y = y.filter(pl.col("date") >= start)
    vendors = ["kaggle", "yahoo", "google"]
    S: dict = {"period": [str(start), str(stop)], "rows": {"kaggle": k.height, "google": g.height, "yahoo": read("yahoo").height}}

    print("1/7 who is each ticker")
    marks = identity.fingerprint(k, y)
    ty = identity.resolve(k, y, marks)
    names = json.loads((clean / "names.json").read_text())
    tickers = ticker_table(marks, ty, names, read("members"))
    tickers.write_csv(out / "tickers.csv", float_precision=3)
    best = marks.sort("share").group_by("sym").agg(pl.col("share").median())
    S["identity"] = {
        "symbols": k["sym"].n_unique(), "other_ticker": tickers.height,
        "no_match": best.filter(pl.col("share") < 0.3)["sym"].sort().to_list(),
        "weakest_match": round(float(marks.filter(pl.col("share") >= 0.8)["share"].min()), 3),
        "strongest_non_match": round(float(marks.filter((pl.col("share") < 0.8) & (pl.col("days") >= 20) & (pl.col("sym").is_in(["BRK.B", "BF.B"])))["share"].max()), 3),
        "share_histogram": marks.filter(pl.col("days") >= 20).group_by((pl.col("share") * 20).floor().clip(0, 19).alias("b")).len().sort("b").rows(),
    }

    print("2/7 bring prices to one level")
    ky = al.align(k, ty)
    lost = ky.group_by("sym").agg(pl.col("settled").first(), pl.len().alias("days")).filter(pl.col("settled") < al.SETTLED)
    ky = ky.filter(pl.col("settled") >= al.SETTLED)
    kg = al.align(k, g)
    stairs = al.levels(ky)
    stairs.write_csv(out / "levels.csv", float_precision=6)
    S["levels"] = {"steps": stairs.height, "symbols": stairs["sym"].n_unique(), "unsettled": lost.sort("sym").to_dicts()}

    print("3/7 look for rows under the wrong date")
    moved = displace.displaced(ky)
    back = displace.displaced(al.align(ty.drop("label"), k).filter(pl.col("settled") >= al.SETTLED))
    later = displace.displaced(kg.filter(pl.col("date") > stop))
    vol = (
        moved.join(k.select("sym", "date", "volume"), on=["sym", "date"])
        .join(ky.select("sym", pl.col("date").alias("found"), "volume_b", "level"), on=["sym", "found"])
        .with_columns(r=pl.col("volume") * pl.col("level") / pl.col("volume_b"))
    )
    moved.write_csv(out / "moved_rows.csv")
    S["moved"] = {
        "rows": moved.height, "symbols": moved["sym"].n_unique(), "days": moved["date"].n_unique(),
        "from_future": int((moved["offset"] > 0).sum()), "from_past": int((moved["offset"] < 0).sum()), "yahoo_rows": back.height,
        "volume_agrees": round(float(((vol["r"] - 1).abs() < 0.02).mean()), 4),
        "offsets": moved.group_by("offset").len().sort("offset").rows(),
        "by_day": [[str(a), b, c] for a, b, c in moved.group_by("date", "offset").len().sort("len", "date", descending=[True, False]).head(8).rows()],
        "after_yahoo_ends": [[r["sym"], str(r["date"]), str(r["found"]), r["offset"]] for r in later.iter_rows(named=True)],
        "self_repeats": displace.repeats_next(k).height,
    }

    print("4/7 weigh the witnesses")
    w = witness.wide(k.join(ky.select("sym", "date"), on=["sym", "date"], how="semi"), {"yahoo": ky, "google": kg})
    three = w.drop_nulls(["google_close"])
    S["witness"] = {
        "odd_one_out": witness.odd_one_out(three).to_dicts(), "hat": witness.three_cornered_hat(three),
        "open_outside_bar": witness.outside_bar(three), "three_vendor_rows": three.height,
    }

    print("5/7 settle the disputes")
    d = ar.arbitrate(w, vendors, {"kaggle": moved, "yahoo": back})
    _round(d, [*vendors, "kept"], 3).write_csv(out / "disputes.csv")
    gold = ar.golden(w, d, vendors)
    gold.write_parquet(clean / "golden.parquet")
    settled = d.filter(pl.col("why") != "undecided").height
    S["arbitration"] = {
        "rows": w.height, "symbols": w["sym"].n_unique(), "cells": 4 * w.height,
        "naive": differing(k, y), "naive_all": differing(k, ty),
        "disputed": d.height, "settled": settled, "undecided": d.height - settled,
        "verdicts": d.group_by("why", "blame").len().sort("len", "why", descending=True).rows(),
        "undecided_by_field": d.filter(pl.col("why") == "undecided").group_by("field").len().sort("len", descending=True).rows(),
        "undecided_top_days": [[str(a), f, n] for a, f, n in d.filter(pl.col("why") == "undecided").group_by("date", "field").len().sort("len", "date", descending=True).head(6).rows()],
        "quarantined_rows": gold.filter(pl.col("quarantined") != "").height,
    }

    print("6/7 plant faults and score the verdicts")
    triple = bench.clean_rows(k, {"yahoo": y, "google": g})
    pick = sorted(ky["sym"].unique())[::4]
    double = bench.clean_rows(k.filter(pl.col("sym").is_in(pick)), {"yahoo": y})
    b3, b2 = bench.run(triple, seeds), bench.run(double, max(1, seeds // 2))
    pl.concat([b3.with_columns(vendors=pl.lit(3)), b2.with_columns(vendors=pl.lit(2))]).write_csv(out / "benchmark.csv")
    S["bench"] = {"three": b3.to_dicts(), "two": b2.to_dicts(), "rows_three": triple["kaggle"].height, "rows_two": double["kaggle"].height, "seeds": seeds}

    print("7/7 clocks, names and consequences")
    truth = w.select("sym", "date", pl.col("yahoo_close").alias("close"))
    raw = cost.daily_ic(w.select("sym", "date", pl.col("kaggle_close").alias("close")), truth)
    fixed = cost.daily_ic(gold, truth)
    ic = raw.join(fixed, on="date", suffix="_gold")
    worst = ic.with_columns(d=(pl.col("ic") - pl.col("ic_gold")).abs()).sort("d", descending=True).head(5)
    S["cost"] = {"days": ic.height, "mean_raw": float(ic["ic"].mean()), "mean_gold": float(ic["ic_gold"].mean()),
                 "worst": [[str(r["date"]), round(r["ic"], 3), round(r["ic_gold"], 3)] for r in worst.iter_rows(named=True)]}
    S["revisions"] = clock.revisions(read("yahoo_captures"))
    lag = clock.filing_lag(read("reports"))
    S["lag"] = {t: {"n": x.height, "p5": x["lag"].quantile(0.05), "median": x["lag"].median(), "p95": x["lag"].quantile(0.95),
                    "hist": x.filter(pl.col("lag") <= 120).group_by((pl.col("lag") // 3 * 3).alias("b")).len().sort("b").rows()}
                for t in ("10-Q", "10-K") for x in [lag.filter(pl.col("doc_type") == t)]}
    ch = clock.name_changes(names)
    peak = ch.group_by("cap").len().sort("len", "cap", descending=[True, False]).head(4)
    S["names"] = {"captures": len(names), "changes": ch.height, "reverted": int(ch["reverted"].sum()), "symbols": ch["sym"].n_unique(), "peak_days": sorted(peak.rows())}

    order = w.group_by("sym").agg(pl.col("google_close").is_not_null().any().alias("g"), pl.len().alias("n")).sort("g", "sym", descending=[True, False])

    cases = [{"sym": s, "date": x} | window(w, s, dt.date.fromisoformat(x), moved, vendors) for s, x in FEATURED]
    page = {
        "summary": S, "cases": cases, "order": order["sym"].to_list(), "three": int(order["g"].sum()),
        "days": [str(x) for x in w["date"].unique().sort()],
        "present": spans(w), "disputes": disputes_for_page(d, w), "tickers": tickers.with_columns(pl.col("from", "to").cast(pl.String)).to_dicts(),
    }
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=str))
    (clean / "page.json").write_text(json.dumps(page, default=str, separators=(",", ":")))
    return S


def spans(w: pl.DataFrame) -> list:
    """First and last index of the days each company is present, for the sheet."""
    days = {x: i for i, x in enumerate(w["date"].unique().sort())}
    s = w.group_by("sym").agg(pl.col("date").min().alias("a"), pl.col("date").max().alias("z"))
    return [[r["sym"], days[r["a"]], days[r["z"]]] for r in s.sort("sym").iter_rows(named=True)]


def disputes_for_page(d: pl.DataFrame, w: pl.DataFrame) -> list:
    """One entry per disputed company and day: verdicts by field, and the three bars."""
    code = {"moved": "m", "impossible": "i", "implausible": "p", "outvoted": "o", "undecided": "u"}
    head = d.group_by("sym", "date", maintain_order=True).agg("field", "why", "blame", pl.col("found_on").drop_nulls().first())
    vals = w.select("sym", "date", *[pl.col(f"{v}_{f}").round(3) for v in ("kaggle", "yahoo", "google") for f in FIELDS])
    out = []
    for r in head.join(vals, on=["sym", "date"]).iter_rows(named=True):
        bars = [[r[f"{v}_{f}"] for f in FIELDS] if r[f"{v}_close"] is not None else 0 for v in ("kaggle", "yahoo", "google")]
        verdict = [f[0] + code[x] + (b or "-")[0] for f, x, b in zip(r["field"], r["why"], r["blame"], strict=True)]
        out.append([r["sym"], str(r["date"]), verdict, bars, str(r["found_on"]) if r["found_on"] else 0])
    return out
