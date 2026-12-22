"""Settle every disagreement with evidence, or refuse to settle it.

Rules, in order. The first that applies gives the verdict.

  moved       the vendor's whole row is found on another date in a different vendor
  impossible  the value breaks a bar on which two vendors of independent origin agree
  implausible the value sits more than 35% away from the rest of the day's bar,
              while another vendor's value sits within 20% of it
  outvoted    two vendors of independent origin agree against it
  undecided   nothing above applies: the cell is quarantined, not averaged

A majority whose two members share an origin is not a majority. `kin` lists them.
"""
from __future__ import annotations

import polars as pl

from . import FIELDS
from .witness import gap

KIN = [{"google", "kaggle"}]
TICK = 1.1


def _kin(a: str, b: str, kin) -> bool:
    return any({a, b} <= s for s in kin)


def impossible(w: pl.DataFrame, v: str, o: str, f: str) -> pl.Expr:
    """True when v's value contradicts the parts of the bar on which v and o agree."""
    x, eps = pl.col(f"{v}_{f}"), 0.011
    ok = lambda c: (gap(v, o, c, w) <= TICK).fill_null(False)  # noqa: E731
    if f in ("open", "close"):
        return (ok("high") & (x > pl.col(f"{o}_high") + eps)) | (ok("low") & (x < pl.col(f"{o}_low") - eps))
    tests = []
    for c in FIELDS:
        if c == f:
            continue
        inside = pl.col(f"{o}_{c}")
        tests.append(ok(c) & ((x < inside - eps) if f == "high" else (x > inside + eps)))
    return pl.any_horizontal(tests)


def distance(w: pl.DataFrame, v: str, o: str, f: str) -> pl.Expr:
    """How far v's value sits from the middle of the prices v and o agree on, in log terms."""
    rest = [pl.when((gap(v, o, c, w) <= TICK).fill_null(False)).then(pl.col(f"{o}_{c}")) for c in FIELDS if c != f]
    return (pl.col(f"{v}_{f}") / pl.mean_horizontal(rest)).log().abs()


def arbitrate(w: pl.DataFrame, vendors: list[str], moved: dict[str, pl.DataFrame], kin=KIN) -> pl.DataFrame:
    """Long table with one line per disputed cell: who is wrong, why, and the value kept.

    `vendors[0]` and `vendors[1]` must cover every row. A third vendor may be absent.
    """
    d = w
    for v in vendors:
        m = moved.get(v)
        flag = m.select("sym", "date", pl.col("found").alias(f"{v}_moved")) if m is not None and m.height else None
        d = d.join(flag, on=["sym", "date"], how="left") if flag is not None else d.with_columns(pl.lit(None, pl.Date).alias(f"{v}_moved"))
    out = []
    pairs = [(a, b) for i, a in enumerate(vendors) for b in vendors[i + 1:]]

    def key(a: str, b: str) -> tuple[str, str]:
        return (a, b) if (a, b) in pairs else (b, a)

    for f in FIELDS:
        differ = {p: (gap(*p, f, d) > TICK).fill_null(False) for p in pairs}
        same = {p: (gap(*p, f, d) <= TICK).fill_null(False) for p in pairs}
        x = d.filter(pl.any_horizontal(list(differ.values())))
        if x.is_empty():
            continue
        blame, why = pl.lit(None, pl.String), pl.lit("undecided")
        rules = []
        for v in vendors:
            rest = [o for o in vendors if o != v]
            against = pl.any_horizontal([differ[key(v, o)] for o in rest])
            rules.append((pl.col(f"{v}_moved").is_not_null() & against, v, "moved"))
        for v in vendors:
            rest = [o for o in vendors if o != v]
            free = [o for o in rest if not _kin(v, o, kin)]
            against = pl.any_horizontal([differ[key(v, o)] for o in rest])
            broken = pl.any_horizontal([impossible(d, v, o, f).fill_null(False) for o in free])
            clean = ~pl.any_horizontal([impossible(d, a, b, f).fill_null(False) & differ[key(v, a)]
                                        for a in rest for b in vendors if a != b and not _kin(a, b, kin)])
            rules.append((against & broken & clean, v, "impossible"))
        for v in vendors:
            free = [o for o in vendors if o != v and not _kin(v, o, kin)]
            far = pl.any_horizontal([differ[key(v, o)] & (distance(d, v, o, f) > 0.35).fill_null(False)
                                     & (distance(d, o, v, f) < 0.20).fill_null(False) for o in free])
            rules.append((far, v, "implausible"))
        for v in vendors:
            rest = [o for o in vendors if o != v]
            if len(rest) == 2 and not _kin(*rest, kin):
                rules.append((differ[key(v, rest[0])] & differ[key(v, rest[1])] & same[key(*rest)], v, "outvoted"))
        for cond, v, reason in reversed(rules):
            blame = pl.when(cond).then(pl.lit(v)).otherwise(blame)
            why = pl.when(cond).then(pl.lit(reason)).otherwise(why)
        x = x.with_columns(blame=blame, why=why, field=pl.lit(f))
        # kept value: the first vendor that is not blamed and does not repeat the blamed value
        keep = pl.coalesce([
            pl.when((pl.col("why") != "undecided") & (pl.col("blame") != v) & pl.col(f"{v}_moved").is_null()
                    & pl.any_horizontal([(pl.col("blame") == o) & differ[key(v, o)] for o in vendors if o != v])
                    ).then(pl.col(f"{v}_{f}")) for v in vendors
        ])
        out.append(x.select(
            "sym", "date", "field", *[pl.col(f"{v}_{f}").alias(v) for v in vendors],
            "blame", "why", keep.alias("kept"),
            pl.coalesce([pl.when(pl.col("blame") == v).then(pl.col(f"{v}_moved")) for v in vendors]).alias("found_on"),
        ))
    if not out:
        return pl.DataFrame(schema={"sym": pl.String, "date": pl.Date, "field": pl.String, **{v: pl.Float64 for v in vendors}, "blame": pl.String, "why": pl.String, "kept": pl.Float64, "found_on": pl.Date})
    return pl.concat(out).sort("sym", "date", "field")


def golden(w: pl.DataFrame, disputes: pl.DataFrame, vendors: list[str]) -> pl.DataFrame:
    """One clean row per day. Undecided cells stay empty and are named in `quarantined`."""
    long = pl.concat([
        w.select("sym", "date", pl.lit(f).alias("field"), pl.coalesce([pl.col(f"{v}_{f}") for v in vendors]).alias("value")) for f in FIELDS
    ]).join(disputes.select("sym", "date", "field", "kept", "why"), on=["sym", "date", "field"], how="left")
    long = long.with_columns(
        value=pl.when(pl.col("why").is_null()).then("value").otherwise("kept"),
        q=pl.when(pl.col("why") == "undecided").then(pl.col("field")),
    )
    vals = long.pivot(on="field", index=["sym", "date"], values="value")
    q = long.group_by("sym", "date").agg(pl.col("q").drop_nulls().sort().str.join(",").alias("quarantined"))
    return vals.join(q, on=["sym", "date"]).select("sym", "date", *FIELDS, "quarantined").sort("sym", "date")
