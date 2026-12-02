# Rich valuation into bonds, then a held SPY repurchase

Two decisions in one book. When the lagged price-to-earnings ratio of the S&P 500 sits above the level where 21-session declines of 5 percent or worse clustered in the training window, SPY is cut from 60 percent toward an equity floor and the freed weight is split between TLT and IEF. The ratio is price over trailing earnings, lagged one calendar month. A high dollar earnings print is not the signal.

SPY is bought only after a close on which VIX rose, and only if the five-day decline is not a free-fall. A falling VIX does not open a new buy. Once the book is overweight, that SPY weight is kept while the probability that the trailing mean SPY return is positive stays at or above a cutoff. The lookback and the cutoff are chosen on the training window and frozen on the test. A five-day drop of 10 percent or worse still forces the level to zero. While that probability is alive, a rich multiple does not cut SPY back through 60 percent. Level 1 (VIX at least 20) refills SPY to 60 percent. Level 2 (25) takes SPY to 75 percent, level 3 (32, term structure inverted) to 85 percent, and level 4 (40) to 95 percent. The purchase is SPY, funded by the bond sleeve. PKW is not used. The book that earns day \(t\) was fixed at the close of \(t-1\).

## Walk-forward result

Prices are adjusted closes from Yahoo Finance, inner join of SPY, TLT, IEF, PKW, VIX and VIX3M, 20 December 2006 to 30 November 2026. The first out-of-sample day is 22 December 2009, so 2008 is inside the first training block and is not a live test. The stitched test path has 4,260 returns. Each training window drops its last 21 sessions before labeling falls, picks the price-to-earnings cutoff with the largest gap in fall rates, then picks the equity floor, the momentum lookback and the probability cutoff by training Sharpe. Those four numbers are frozen on the test. The valuation-only book uses the same frozen valuation line and the same floor, with the repurchase and the hold switched off. Training Sharpe is an in-sample score of that fit. Sharpe in the table uses a zero risk-free rate. CVaR 99% is the daily historical shortfall.

| Book | CAGR | Volatility | Sharpe | Sortino | Max DD | CVaR 99% | Calmar |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Integrated | 8.11% | 9.53% | 0.87 | 1.23 | −27.44% | −2.41% | 0.30 |
| Valuation only | 6.08% | 8.56% | 0.73 | 1.06 | −26.66% | −1.82% | 0.23 |
| Static 60/40 | 9.78% | 9.96% | 0.99 | 1.41 | −24.09% | −2.48% | 0.41 |
| SPY | 13.76% | 17.11% | 0.84 | 1.18 | −33.72% | −4.40% | 0.41 |

Every fold froze the equity floor at 20 percent. Thirteen of the seventeen folds froze a 21-session momentum window and a probability cutoff of 0.60. The other four froze 63 sessions and 0.50. SPY was above 60 percent on 123 of the 4,260 sessions, in 69 spells, with a median length of one session and a maximum of ten. The maximum SPY weight was 95 percent. PKW stayed at zero. The mean SPY weight was 50.8 percent, and SPY was below 40 percent on 1,036 sessions. The repurchase and the hold added about 2.0 points of CAGR against the valuation-only book. Both still trail the static 60/40 on CAGR and on Sharpe.

From 15 February to 30 April 2020 the valuation book gained 14.4 percent, the integrated book gained 2.3 percent, the 60/40 lost 2.5 percent and SPY lost 13.5 percent. In calendar 2022 the integrated book lost 24.6 percent, the valuation book 21.5 percent, the 60/40 19.7 percent and SPY 18.2 percent.

Shiller's last earnings month in the file is June 2023. From July 2023 the ratio is that stale earnings number scaled by price. The same table and the figures are in `04_guide/technical_note.pdf`.

## How to run

```text
pip install -r requirements.txt
python 01_code/main.py
python -m pytest tests -q
pdflatex -interaction=nonstopmode technical_note.tex
```

`python 01_code/main.py` reuses `00_data/prices.parquet` and `00_data/ie_data.xls` when they exist. `--refresh` downloads prices again. `--synthetic` forces the heavy-tailed panel and is not historical evidence. Compile the note from `04_guide/`, twice, so the figure references resolve.

`tests/test_no_leakage.py` checks the one-day shift, a same-day shock, truncation, the free-fall block, the earnings lag, that a falling VIX does not open a buy, that an existing overweight is held while the swing probability stays up, and that a shock after the training end does not move the frozen floor, the rich line, or the momentum parameters.

This is a research record of one policy on one sample. It is not an investment recommendation.
