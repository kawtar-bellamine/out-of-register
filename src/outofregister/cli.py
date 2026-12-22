"""Command line: fetch, build, run, report, compare."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

RAW, CLEAN, RESULTS, PAGE = Path("data/raw"), Path("data/clean"), Path("results"), Path("docs/index.html")
REPO = "https://github.com/kawtar-bellamine/out-of-register"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="oor", description="Find which price vendor is wrong when nobody holds the truth.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="download the three public vendor files at pinned versions (about 600 MB on disk)")
    sub.add_parser("build", help="put them in one schema")
    r = sub.add_parser("run", help="run the study and write results/ and docs/index.html")
    r.add_argument("--seeds", type=int, default=5, help="benchmark repetitions (default 5)")
    c = sub.add_parser("compare", help="apply the method to two csv files of your own")
    c.add_argument("first", type=Path)
    c.add_argument("second", type=Path)
    c.add_argument("--out", type=Path, default=Path("comparison"))
    a = p.parse_args(argv)
    try:
        if a.cmd == "fetch":
            from .sources import fetch
            fetch(RAW)
        elif a.cmd == "build":
            if not (RAW / "yahoo").exists():
                raise FileNotFoundError("data/raw is empty. Run: oor fetch")
            from .sources import build
            for name, n in build(RAW, CLEAN).items():
                print(f"{name:8} {n:>12,} rows")
        elif a.cmd == "run":
            if a.seeds < 1:
                raise ValueError("--seeds must be at least 1")
            if not (CLEAN / "members.parquet").exists():
                raise FileNotFoundError("data/clean is empty. Run: oor fetch, then oor build")
            from . import pipeline, report
            s = pipeline.run(CLEAN, RESULTS, a.seeds)
            page = report.write(CLEAN / "page.json", PAGE, REPO)
            x, m = s["arbitration"], s["moved"]
            print(f"\n{x['cells']:,} cells compared, {x['disputed']:,} disputed, {x['settled']:,} settled, {x['undecided']:,} withheld")
            print(f"{m['rows']} rows filed under the wrong date: {m['from_future']} from the future, {m['from_past']} from the past")
            print(f"open {page}")
        else:
            for f in (a.first, a.second):
                if not f.is_file():
                    raise FileNotFoundError(f"{f} is not a file")
            from .compare import compare
            s = compare(a.first, a.second, a.out)
            la, lb = s["vendors"]
            print(f"{la} against {lb}: {s['rows']:,} rows, {s['symbols']} symbol(s), {s['levels']} price level step(s)")
            for v, n in s["duplicates"].items():
                if n:
                    print(f"  {v}: {n} rows repeat a symbol and day, the last one was kept")
            if s["unsettled"]:
                print(f"  left out, the two files seem to price different companies: {', '.join(s['unsettled'])}")
            if s["short"]:
                print(f"  under 30 common days, read with care: {', '.join(s['short'])}")
            print(f"  {s['disputed']} of {s['cells']:,} cells disputed")
            for why, blame, n in s["verdicts"]:
                print(f"    {n:>6}  {why}" + (f", {blame} is wrong" if blame else ", withheld"))
            print(f"written: {a.out}/disputes.csv, golden.csv, levels.csv")
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as e:
        print(f"error: git failed ({' '.join(e.cmd[:5])}). Check the network and that git is installed.", file=sys.stderr)
        return 2
    except Exception as e:
        import polars as pl
        if isinstance(e, (pl.exceptions.PolarsError, json.JSONDecodeError, UnicodeDecodeError)):
            print(f"error: a file could not be read: {str(e).splitlines()[0]}", file=sys.stderr)
            return 2
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
