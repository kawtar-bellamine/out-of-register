import polars as pl
import pytest
from market import put, row, simulate

from outofregister import FIELDS, bench, identity, witness
from outofregister.align import align, levels, snap
from outofregister.arbitrate import arbitrate, golden
from outofregister.displace import displaced, repeats_next


def judge(a, b):
    j = align(a, b)
    w = witness.wide(a, {"yahoo": j})
    return arbitrate(w, ["kaggle", "yahoo"], {"kaggle": displaced(j), "yahoo": displaced(align(b, a))}), w


def bar(r):
    return {f: r[f] for f in [*FIELDS, "volume"]}


@pytest.mark.parametrize("ratio,expected", [(0.142858, 1 / 7), (0.49999, 0.5), (4.0001, 4.0), (0.98039, 50 / 51), (0.7312, 0.7312)])
def test_ratios_snap_only_to_simple_fractions(ratio, expected):
    assert snap(ratio) == pytest.approx(expected, rel=1e-6)


def test_split_is_a_level_not_a_fault():
    b = simulate()
    cut = b["date"][80]
    before = (pl.col("sym") == "AAA") & (pl.col("date") < cut)
    a = b.with_columns([pl.when(before).then(pl.col(c) / 4).otherwise(pl.col(c)).round(4).alias(c) for c in FIELDS])
    d, _ = judge(a, b)
    assert d.height == 0
    s = levels(align(a, b))
    assert s["level"].to_list() == [0.25] and s["days"].to_list() == [80]


def test_row_from_the_future_is_found_and_dated():
    b = simulate()
    a = put(b, "AAA", 50, **bar(row(b, "AAA", 59)))
    m = displaced(align(a, b))
    assert m.height == 1 and m["offset"][0] == 9 and m["found"][0] == row(b, "AAA", 59)["date"]
    d, w = judge(a, b)
    assert set(d["blame"]) == {"kaggle"} and set(d["why"]) == {"moved"}
    g = golden(w, d, ["kaggle", "yahoo"])
    assert {f: row(g, "AAA", 50)[f] for f in FIELDS} == pytest.approx({f: row(b, "AAA", 50)[f] for f in FIELDS})


def test_repeat_is_seen_from_inside_one_file():
    b = simulate()
    a = put(b, "BBB", 20, **bar(row(b, "BBB", 21)))
    assert repeats_next(b).height == 0
    assert repeats_next(a)["date"].to_list() == [row(b, "BBB", 20)["date"]]


def test_impossible_open_is_blamed_on_the_right_vendor():
    b = simulate()
    a = put(b, "AAA", 30, open=round(row(b, "AAA", 30)["high"] * 1.05, 2))
    d, _ = judge(a, b)
    assert d.select("field", "blame", "why").rows() == [("open", "kaggle", "impossible")]
    d, _ = judge(b, a)
    assert d.select("field", "blame", "why").rows() == [("open", "yahoo", "impossible")]


def test_plausible_gap_is_withheld_not_averaged():
    b = simulate()
    r = row(b, "AAA", 30)
    a = put(b, "AAA", 30, open=round((r["open"] + r["close"]) / 2, 2))
    d, w = judge(a, b)
    assert d["why"].to_list() == ["undecided"] and d["kept"].to_list() == [None]
    g = row(golden(w, d, ["kaggle", "yahoo"]), "AAA", 30)
    assert g["open"] is None and g["quarantined"] == "open" and g["close"] == r["close"]


def test_two_kin_against_one_do_not_win():
    y = simulate()
    r = row(y, "AAA", 40)
    wrong = round((r["open"] * 2 + r["close"]) / 3, 2)
    bad = put(y, "AAA", 40, open=wrong)
    frames = {"kaggle": bad, "yahoo": y, "google": bad}
    assert bench.majority(frames)["blame"].to_list() == ["yahoo"]
    assert bench.judge(frames)["why"].to_list() == ["undecided"]
    frames = {"kaggle": bad, "yahoo": y, "google": y}
    assert bench.judge(frames).select("blame", "why").rows() == [("kaggle", "outvoted")]


def test_fingerprint_sees_through_a_renamed_ticker():
    b = simulate(("AAA", "BBB", "CCC"), days=190)
    a = b.filter(pl.col("sym") != "BBB").with_columns(sym=pl.col("sym").replace({"CCC": "NEW"}))
    f = identity.fingerprint(a, b)
    assert set(f.filter(pl.col("sym") == "NEW")["match"]) == {"CCC"}
    r = identity.resolve(a, b, f)
    assert set(r.filter(pl.col("sym") == "NEW")["label"]) == {"CCC"} and r.height == a.height


def test_unknown_company_matches_nobody():
    f = identity.fingerprint(simulate(("ZZZ",), seed=9, days=190), simulate(("AAA", "BBB", "CCC"), days=190))
    assert f["share"].max() < 0.3 if f.height else True


def test_name_similarity():
    assert identity.similarity("Chubb Corporation (The)", "D/B/A Chubb Limited New") == 1.0
    assert identity.similarity("Tapestry", "Coach") == 0.0


def test_hat_recovers_known_noise():
    import numpy as np
    rng = np.random.default_rng(3)
    n, base = 40000, rng.uniform(1e6, 9e6, 40000)
    w = pl.DataFrame({f"{v}_volume": base * np.exp(rng.normal(0, s, n)) for v, s in (("yahoo", 0.03), ("google", 0.01), ("kaggle", 0.02))})
    got = witness.three_cornered_hat(w)["noise_pct"]
    assert got["yahoo"] == pytest.approx(3, abs=0.2) and got["google"] == pytest.approx(1, abs=0.3) and got["kaggle"] == pytest.approx(2, abs=0.2)


def test_benchmark_counts_add_up():
    b = simulate(("AAA", "BBB", "CCC", "DDD"), days=250)
    r = bench.run({"kaggle": b, "yahoo": b, "google": b}, seeds=1, rate=0.05)
    real = r.filter(pl.col("kind") != "untouched cells blamed")
    assert (real["right"] + real["wrong"] + real["withheld"] == real["cells"]).all()
    assert r.filter(pl.col("method") == "evidence")["wrong"].sum() <= 3
