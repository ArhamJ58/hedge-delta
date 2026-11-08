# Hedge Delta: exploratory checks

Written after the primary result was known. These checks were specified in the pre-registration addendum (`prereg-v1.1`, plus A4.6 in `prereg-v1.2`) before they were run, and every one is reported here whatever it showed. None of them is a test of the hypothesis and none changes the verdict in results.md. The code for A4.1 to A4.5 was written after the `prereg-v1.1` tag. Those items were run once before A4.6 was added and again, with the same code, for the final numbers below; the two runs gave identical results.

## A4.1 Which years drive the result

SP's lead over H-matched comes mostly from three years: 2024 (+5.0pt), 2022 (+2.7pt) and 2016 (+2.5pt). The other 8 years add −0.5pt between them. The gains line up with three moves: the yen rally in the first half of 2016, the dollar's climb through 2022, and the July to August 2024 reversal. SP raises its hedge as the dollar falls and cuts it as the dollar rises, so it gains when a move runs far in one direction or turns sharply. Large moves do not guarantee a gain. Realised volatility beat the forecast by more in the first quarter of 2020 than in any other test quarter, and SP still lost 1.1 points that year; 2023 had a wide range and only a small gain.

| Year | SP | H-matched | Difference (pt) | ΔSharpe without this year | ΔCVaR5 without this year (pts) |
|---|---:|---:|---:|---:|---:|
| 2016 | 1.1% | −1.5% | +2.5 | 0.14 | −0.64 |
| 2017 | −2.3% | −1.7% | −0.6 | 0.18 | −0.62 |
| 2018 | 0.4% | −0.6% | +0.9 | 0.16 | −0.72 |
| 2019 | 0.3% | 0.5% | −0.2 | 0.18 | −0.72 |
| 2020 | −3.9% | −2.8% | −1.1 | 0.20 | −0.69 |
| 2021 | 6.7% | 6.1% | +0.6 | 0.16 | −0.66 |
| 2022 | 12.0% | 9.3% | +2.7 | 0.14 | −0.56 |
| 2023 | 8.6% | 7.9% | +0.7 | 0.17 | −0.59 |
| 2024 | 16.0% | 11.0% | +5.0 | 0.10 | −0.26 |
| 2025 | 2.6% | 2.6% | 0.0 | 0.18 | −0.45 |
| 2026 | 1.9% | 2.7% | −0.8 | 0.19 | −0.47 |

Leaving out any one year, ΔSharpe stays between 0.10 and 0.20, and the tail-loss gap stays negative (−0.72 to −0.26 points). Without 2024 the tail-loss gap shrinks to about half.

![SP minus H-matched return by year](charts/fig10_year_split.png)

JPY return of SP minus H-matched in each calendar year of the test period. 2016 starts at the last close of 2015; 2026 runs to 30 Oct.

## A4.2 A benchmark that could have been traded

H-matched uses SP's average hedge ratio over the test period, which nobody knew in 2016. A constant hedge at SP's design-period average (47.3%) gives ΔSharpe +0.17 (interval +0.02 to +0.31) and ΔCVaR5 −0.41pt (interval −0.85 to +0.08), close to the primary numbers.

## A4.3 Variants against their own matched hedge

| Variant | Matched ratio | ΔSharpe | Sharpe 95% CI | ΔCVaR5 (pts) | CVaR5 95% CI (pts) |
|---|---:|---:|---:|---:|---:|
| SP-ATM | 56.2% | 0.15 | [−0.06, 0.36] | −0.28 | [−1.15, 0.11] |
| SP-trail | 46.6% | 0.18 | [0.02, 0.34] | −0.50 | [−1.09, 0.03] |
| SP-jump | 46.7% | 0.12 | [−0.04, 0.28] | −0.34 | [−0.83, 0.34] |

SP-ATM sets the strike at spot, so it hedges more on average (56%) and its gaps are noisier. SP-trail behaves like SP. The jump add-on lowers ΔSharpe and widens the tail interval.

## A4.4 How much data would settle it

The primary tail-loss interval is about 0.50 points wide on the side facing zero, against a gap of 0.47. Scaling the width by 1/√n, a sample about 1.15 times as long (12 years) would put the interval just clear of zero if the gap stayed the same, and one about 2.3 times as long (25 years) would give an 80% chance of clearing it if the true gap is 0.47 points. Tail loss is the average of the worst 6 of 134 periods, so the estimate moves a lot with a single bad month.

## A4.5 Japanese life insurers' hedge ratios (context)

| Half-year end | Life insurers | SP that day | SP, 6-month average |
|---|---:|---:|---:|
| Mar 2020 | 63.0% | 44.1% | 41.8% |
| Mar 2023 | 52.7% | 38.8% | 49.8% |
| Sep 2023 | 47.8% | 26.9% | 38.7% |
| Mar 2024 | 47.0% | 13.2% | 38.0% |
| Sep 2024 | 45.2% | 76.5% | 50.9% |
| Mar 2025 | 44.4% | 59.7% | 39.1% |

SP's average over the test period was 46.2%. The nine largest life insurers reported between 44% and 53% from 2023 to 2025, down from 63% in March 2020 as hedging got more expensive. SP moves far more within a quarter than any insurer would. The insurers hedge whole foreign portfolios, mostly bonds, and these numbers come from press reports of their filings, so this is a comparison of levels only.

![SP and life insurers' hedge ratios](charts/fig11_lifers.png)

SP's daily hedge ratio and the share of foreign securities hedged by nine large Japanese life insurers at each half-year end, from Bloomberg compilations of their earnings reports.

Sources: Bloomberg via BNN Bloomberg, 19 Jun 2024 (March 2020 and March 2024); Bloomberg Law, 1 Dec 2023 (March and September 2023); Bloomberg via FXStreet, 29 May 2025 (September 2024 and March 2025). Years for some figures are inferred from the publication dates.

## A4.6 Resizing the asset every month

In the locked run, forward gains and losses go into yen cash and the USD asset is never resized. Hedged books lost on their forwards for most of the test period as the yen weakened, so their cash went negative and their USD holdings grew relative to wealth:

| Strategy | USD assets / wealth, Jan 2016 | Oct 2026 | Maximum |
|---|---:|---:|---:|
| SP | 1.06 | 1.18 | 1.20 |
| H-matched | 1.06 | 1.29 | 1.31 |
| H0 | 1.00 | 1.00 | 1.00 |
| H100 | 1.14 | 1.97 | 2.03 |

H-matched ends up holding more dollars than SP, which adds to its losses when the yen strengthens. To separate that from the hedge rule, this check converts all yen cash into the USD asset at each month-end roll. Two small departures from an exact reset: that day's trading cost is charged after the conversion, so cash ends the day at minus the cost, and SP keeps its forward notional until its band next triggers, so its hedge on the new asset size can be off by up to 2.6 points (0.09 on average).

| Asset | Sharpe SP / H-matched | Tail loss SP / H-matched | ΔSharpe | Sharpe 95% CI | ΔCVaR5 (pts) | CVaR5 95% CI (pts) |
|---|---:|---:|---:|---:|---:|---:|
| T-bill | 0.67 / 0.51 | 2.65% / 2.94% | 0.16 | [0.03, 0.30] | −0.29 | [−0.63, 0.13] |
| 10y Treasury | 0.26 / 0.13 | 3.13% / 3.19% | 0.14 | [0.03, 0.26] | −0.07 | [−0.41, 0.07] |

The Sharpe gain holds with resizing (+0.16 on T-bills, +0.14 on the Treasury). The tail-loss gap shrinks: −0.29pt on T-bills and −0.07pt on the Treasury, both with intervals that include zero. Part of the primary tail-loss gap, about 40% of it on T-bills, came from H-matched carrying more dollars by the end rather than from the timing of the hedge.
