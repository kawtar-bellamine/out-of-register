<p align="center"><img src="docs/hero.png" alt="Three vendors printed on top of each other. Black where they agree, coloured where one is wrong." width="100%"></p>

# Out of register

**Three market data vendors disagree. Nobody holds the truth. Which one is wrong?**

Print the prices of three vendors on top of each other, one in cyan, one in magenta, one in yellow. Where they agree the ink is black. Where one is wrong, its colour shows. Printers call that *out of register*.

**[Open the interactive sheet](https://kawtar-bellamine.github.io/out-of-register/)**: move the loupe over any mark, click, and read the evidence.

[![tests](https://github.com/kawtar-bellamine/out-of-register/actions/workflows/tests.yml/badge.svg)](https://github.com/kawtar-bellamine/out-of-register/actions/workflows/tests.yml)

## What it found in real data

Yahoo, Google and a widely used Kaggle file, 495 large US companies, February 2013 to March 2017, 2,024,832 cells compared.

| Finding | Number |
|---|---|
| Rows of the Kaggle file that hold the prices of a **later** day | **701**, up to 86 sessions ahead, 338 companies |
| Rows that hold the prices of an earlier day | 0 |
| Tickers that stand for another symbol in the Yahoo captures, found from prices alone | 11 (CB is ACE until January 2016) |
| Cells that differ when files are joined on ticker and date | 112,460 |
| Cells that still differ once companies and price levels are matched | 6,224 |
| Of those, settled with a reason / withheld | 3,049 / 3,175 |

<p align="center"><img src="docs/evidence.png" alt="Goldman Sachs on 30 October 2014: the Kaggle row holds the prices of 12 November" width="92%"></p>

Goldman Sachs, 30 October 2014. Yahoo and Google agree (green). The Kaggle row carries the four prices of 12 November, nine sessions later. A model trained on it has seen the future.

<p align="center"><img src="docs/offsets.png" alt="Histogram of offsets, all of them later days" width="70%"></p>

Volume was kept out of the search and used as a check: in 97% of the 701 rows, it also matches the later day within 2%.

## Why not a simple majority?

Because two of the three witnesses may be the same voice. Google and the Kaggle file report the same volume, to the last share, on 70% of days. The three-cornered hat, the method used to rate atomic clocks without a perfect clock, gives Google a variance below zero: the assumption of three independent vendors does not hold.

So each verdict needs a reason, tried in this order:

| Verdict | Evidence |
|---|---|
| `moved` | the whole row is found on another date in a different vendor |
| `impossible` | the price breaks a daily range on which two vendors of independent origin agree |
| `implausible` | the price sits more than 35% from the rest of the bar, the other vendor's within 20% |
| `outvoted` | two vendors of independent origin agree against it |
| `undecided` | none of these. The cell is left empty and named, never averaged |

Known faults were planted in 30,828 clean rows, five times:

<p align="center"><img src="docs/benchmark.png" alt="Majority against this project on planted faults" width="92%"></p>

The majority is perfect when a fault belongs to one vendor and always wrong when two vendors share it. These rules give up about one verdict in ten on small faults, and in exchange never blamed the innocent vendor for a shared one. Full counts, with two vendors as well: [`results/benchmark.csv`](results/benchmark.csv).

## How it works

```mermaid
flowchart LR
  A[vendor files] --> B[one schema]
  B --> C[who is this ticker?<br/>daily returns as fingerprint]
  C --> D[same price level<br/>splits found from the ratio]
  D --> E[rows under<br/>the wrong date]
  E --> F[verdict with a reason]
  F --> G[clean file<br/>+ withheld cells]
  F --> H[interactive sheet]
```

| File | Role |
|---|---|
| `sources.py` | download at pinned versions, read, one schema |
| `identity.py` | match companies by returns, compare their names as text |
| `align.py` | find split and dividend steps, snap them to simple fractions |
| `displace.py` | find rows filed under the wrong date |
| `witness.py` | shared sources, three-cornered hat |
| `arbitrate.py` | the rules above and the clean file |
| `clock.py` | overnight revisions, reporting delays, unstable names |
| `bench.py` | planted faults |

Everything is written in polars. The 13.8 million Yahoo captures and the two other files are read in about 20 seconds, the study takes about 15.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q

oor compare examples/vendor_a.csv examples/vendor_b.csv   # two small simulated files
```

`compare` works on any two csv files with a symbol, a date and open, high, low, close. It writes `disputes.csv` (who is wrong and why), `golden.csv` (the clean rows) and `levels.csv` (the splits found).

To rebuild the whole study:

```bash
oor fetch    # about 600 MB on disk, from public GitHub repositories
oor build
oor run      # writes results/ and docs/index.html
```

## Limits

- Vendors are judged through public copies. A fault may come from the copy and not from the vendor.
- Google covers 30 companies. For the others there are two witnesses, so a small unexplained gap is withheld.
- If all vendors agree on a wrong price, nothing here will notice.
- The planted faults resemble those found first in the real files. The benchmark measures the rules on faults they were built for.
- JCI, NEE and UA never settle at one price level against Yahoo and are left out.
- Most withheld cells are opening prices. None of the files says whether it holds the first trade or the opening auction.
- The return study on the page measures damage. It is not a trading idea.

## Data

No raw vendor file is redistributed here. `oor fetch` reads [eliangcs/pystock-data](https://github.com/eliangcs/pystock-data) (Yahoo captures, SEC reports, company names), [szrlee/Stock-Time-Series-Analysis](https://github.com/szrlee/Stock-Time-Series-Analysis) (Google Finance), [plotly/datasets](https://github.com/plotly/datasets) (the Kaggle S&P 500 five-year file) and [fja05680/sp500](https://github.com/fja05680/sp500) (index members). Check their terms before any other use.

Code under MIT. The page is set in Archivo, SIL Open Font License.
