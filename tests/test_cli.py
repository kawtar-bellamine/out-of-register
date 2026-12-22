import csv

import polars as pl
import pytest
from market import put, row, simulate

from outofregister import FIELDS
from outofregister.cli import main


@pytest.fixture
def files(tmp_path):
    b = simulate()
    a = put(b, "AAA", 50, **{f: row(b, "AAA", 53)[f] for f in FIELDS})
    a.rename({"sym": "Symbol", "date": "Date"}).write_csv(tmp_path / "left.csv")
    b.write_csv(tmp_path / "right.csv")
    return tmp_path


def test_compare_writes_three_files(files, capsys):
    out = files / "out"
    assert main(["compare", str(files / "left.csv"), str(files / "right.csv"), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "moved, left is wrong" in text
    d = list(csv.DictReader((out / "disputes.csv").open()))
    assert d and {x["blame"] for x in d} == {"left"}
    assert pl.read_csv(out / "golden.csv").height == 320


@pytest.mark.parametrize("content,words", [
    ("a,b\n1,2\n", "missing column"), ("", "could not be read"), ("sym,date,open,high,low,close\nAAA,soon,1,1,1,1\n", "no usable row"),
    ("sym,date,open,high,low,close\nZZZ,2020-01-01,1,1,1,1\n", "no symbol in common"), ("sym,date,open,high,low,close\nAAA,1999-01-01,1,1,1,1\n", "no day"),
])
def test_bad_files_get_a_sentence(files, capsys, content, words):
    (files / "bad.csv").write_text(content)
    assert main(["compare", str(files / "bad.csv"), str(files / "right.csv"), "--out", str(files / "o")]) == 2
    assert words in capsys.readouterr().err


def test_missing_file_and_missing_data(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["compare", "no.csv", "no2.csv"]) == 2
    assert main(["run"]) == 2
    assert main(["build"]) == 2
    assert "oor fetch" in capsys.readouterr().err
