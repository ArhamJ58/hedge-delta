# Hedge Delta: results

Did not clear the pre-registered bar: tail loss fell in every check but the 95% interval includes zero (ΔCVaR5 −0.47pt, interval −0.92 to +0.03); risk-adjusted return improved (ΔSharpe +0.16, interval +0.02 to +0.31).

Chosen kappa is 0.01 per 1% of hedging cost. H-matched uses SP's test-period average hedge ratio, 46.2%.

ΔCVaR5 is SP's tail loss minus the baseline's. Negative means SP loses less. In the metrics table CVaR5 is the average return of the worst 5% of 21-day periods, so it is negative.

## Summary

Over the test period SP's Sharpe ratio was 0.67 against 0.51 for H-matched, the constant hedge with the same average ratio, and its maximum drawdown was 9.3% against 10.0%. Tail loss, the average loss in the worst 5% of 21-day periods, was 2.86% for SP and 3.33% for H-matched, a difference of −0.47 points with a 95% interval of −0.92 to +0.03. That interval includes zero, so the sample does not rule out no difference in tail loss. SP did better than H-matched in 5 of 6 episodes, and better than Trend on drawdown and tail loss. The pre-registered rule required the upper end of the ΔCVaR5 interval to be below 0, so the result is recorded as not a win.

## Kappa selection, design period 2006 to 2015

| kappa | avg h | ΔSharpe | ΔCVaR5 (pts) | ΔCVaR5 95% interval (pts) |
|---|---:|---:|---:|---:|
| 0.01 | 47.3% | 0.00 | 0.07 | [−0.47, 0.48] |
| 0.02 | 42.6% | 0.00 | 0.25 | [−0.37, 0.55] |
| 0.03 | 41.1% | −0.03 | 0.48 | [−0.24, 0.79] |

## Test-period metrics, 2016 to 2026

| Strategy | Return | Vol | Sharpe | Max DD | CVaR5 (21-day) | Avg h | Turnover x/yr | Costs bp | Carry bp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SP | 3.7% | 5.4% | 0.67 | −9.3% | −2.9% | 46% | 2.7 | 2.1 | 113 |
| SP-ATM | 3.0% | 4.5% | 0.64 | −9.0% | −2.5% | 56% | 2.6 | 2.3 | 154 |
| SP-trail | 3.8% | 5.3% | 0.68 | −9.4% | −2.8% | 47% | 3.0 | 2.2 | 115 |
| SP-jump | 3.6% | 5.6% | 0.63 | −9.6% | −3.0% | 47% | 4.0 | 2.7 | 115 |
| H0 | 4.8% | 9.1% | 0.53 | −17.4% | −5.5% | 0% | 0.0 | 0.0 | 0 |
| H50 | 2.7% | 5.2% | 0.50 | −9.4% | −3.1% | 50% | 0.0 | 1.2 | 130 |
| H100 | −0.2% | 0.1% | n/m | −3.0% | −0.1% | 100% | 0.0 | 2.3 | 259 |
| H-matched | 2.9% | 5.6% | 0.51 | −10.0% | −3.3% | 46% | 0.0 | 1.1 | 120 |
| Cheap-hedge | 3.9% | 9.2% | 0.45 | −20.1% | −6.0% | 48% | 0.3 | 1.2 | 37 |
| Trend | 2.3% | 6.9% | 0.34 | −19.5% | −4.5% | 44% | 8.1 | 4.2 | 96 |

Costs bp is trading cost per year. Carry bp is the hedging cost paid per year, on average notional. Sharpe is n/m where volatility is below 1%.

## Primary endpoint and Trend comparison

| Pair | ΔSharpe | Sharpe 95% CI | ΔCVaR5 (pts) | CVaR5 95% CI (pts) | Days |
|---|---:|---:|---:|---:|---:|
| SP vs H-matched | 0.16 | [0.02, 0.31] | −0.47 | [−0.92, 0.03] | 2817 |
| SP vs Trend | 0.33 | [−0.07, 0.72] | −1.66 | [−2.79, −0.66] | 2817 |

Intervals come from a stationary block bootstrap, mean block 21 days, paired draws.

## Episodes

| Episode | From | To | SP | H-matched | H0 | H100 | Trend | SP beats H-matched |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GFC | 2007-07-01 | 2008-12-31 | −13.2% | −13.4% | −23.8% | 0.5% | −6.5% | yes |
| Tohoku | 2011-03-01 | 2011-03-31 | 0.6% | 0.8% | 1.7% | 0.0% | 0.0% | no |
| 2016 risk-off | 2015-12-01 | 2016-06-30 | −8.8% | −9.3% | −16.1% | −0.1% | −2.2% | yes |
| Oct 2022 intervention | 2022-10-21 | 2023-01-31 | −7.0% | −8.0% | −12.3% | −0.2% | −11.8% | yes |
| Aug 2024 unwind | 2024-07-10 | 2024-08-05 | −4.9% | −7.2% | −10.5% | −0.1% | −8.1% | yes |
| Apr 2025 tariffs | 2025-04-02 | 2025-04-22 | −2.9% | −3.5% | −5.2% | 0.0% | 0.0% | yes |

SP beats H-matched in 5 of 6 episodes.

## Robustness, SP vs H-matched, test period

| Check | ΔSharpe | ΔCVaR5 (pts) | CVaR5 95% CI (pts) |
|---|---:|---:|---:|
| costs x1 | 0.16 | −0.47 | [−0.92, 0.03] |
| costs x2 | 0.16 | −0.46 | [−0.91, 0.04] |
| costs x4 | 0.16 | −0.45 | [−0.90, 0.05] |
| basis 0bp | 0.17 | −0.48 | [−0.91, 0.02] |
| basis 30bp | 0.16 | −0.47 | [−0.92, 0.03] |
| basis 60bp | 0.16 | −0.48 | [−0.94, 0.03] |
| basis 100bp | 0.16 | −0.49 | [−0.97, 0.03] |
| next-close execution | 0.15 | −0.53 | [−0.90, 0.04] |

## Checks

- Fail: Upper end of the ΔCVaR5 95% interval below 0, with ΔSharpe at least 0
- Pass: SP beats Trend on maximum drawdown and CVaR5
- Pass: SP beats H-matched in at least 4 of 6 episodes
- Pass: Point estimate: ΔCVaR5 below 0 and ΔSharpe ≥ 0 at 2× costs
- Pass: Point estimate: ΔCVaR5 below 0 and ΔSharpe ≥ 0 at 60bp basis

The 2× cost and 60bp basis checks read the point estimates. The pre-registration does not say whether they also need the interval to exclude zero; with the interval rule both would fail.

Win: no.

## Limitations

- The rule uses a HAR forecast of realised volatility and no implied volatility. SP holds no option; the put is only a formula for the hedge ratio.
- The forward basis is assumed at 30bp a year (robustness grid 0 to 100bp), not observed.
- One currency pair, one test window and about six episodes. Intervals come from a block bootstrap on that single sample.
- The author knew about the 2022 and 2024 episodes when the episode list was written.
- 3 of the 6 episodes (GFC, Tohoku, 2016 risk-off) start before the test period, so they are not out-of-sample for the design choices.
- H-matched uses SP's own test-period average hedge ratio, which is only known after the run.
- In the design period (2006 to 2015) no kappa lowered tail loss against H-matched: ΔCVaR5 was +0.07 to +0.48 points across the grid. Kappa 0.01 was chosen by the pre-registered rule.
- Interest rates are FRED series: a 3-month T-bill for USD and a monthly OECD interbank rate for JPY. DTB3 is quoted on a discount basis and is used as if it were a continuous rate.
- The basis is a constant. In practice it widens in stress, which is when SP raises its hedge, so the cost of those hedges is understated.
- SP-trail, which swaps the HAR forecast for trailing 63-day volatility, has a Sharpe ratio of 0.68 against 0.67 for SP. The HAR forecast adds little.
- Some episode results are within a quarter of a point of H-matched: GFC (SP −13.2%, H-matched −13.4%), Tohoku (SP 0.6%, H-matched 0.8%). The episode count treats these as full wins or losses.
- Hedge gains and losses are settled into yen cash and the USD asset is never resized, as the pre-registration specifies. A book that keeps losing on its forwards therefore borrows yen and ends up holding USD assets worth more than its wealth. Check A4.6 in exploratory.md re-runs SP against H-matched with the asset resized every month.

## Figures

![Yen wealth and drawdown, 2016 to 2026](charts/fig1_wealth_drawdown.png)

Figure 1. JPY wealth indexed to 100 on 1 Jan 2016, and decline from the running peak. H-matched holds SP's average test-period hedge ratio as a constant. Maximum drawdown: SP −9.3%, H-matched −10.0%, H0 −17.4%, H100 −3.0%.

![USD/JPY and the SP hedge ratio, 2006 to 2026](charts/fig2_hedge_ratio.png)

Figure 2. USD/JPY at the 17:00 New York close and the SP hedge ratio. Kappa was chosen on 2006-2015 only; 2016 onwards is the test period.

![21-day yen return against USD/JPY change, test period](charts/fig3_convexity.png)

Figure 3. Non-overlapping 21-day periods in the test window (134 periods). Lines join mean returns in eight bins of USD/JPY change; the outer bins hold the 6% most extreme periods.

![Returns in the six pre-registered episodes](charts/fig4_episodes.png)

Figure 4. JPY return from the last close before each episode to its end. Fully hedged returned −0.2% to +0.5% in every episode.

![Hedge ratio and gamma as a function of spot](charts/fig5_delta_profile.png)

Figure 5. Hedge ratio is the put's forward delta, gamma is its slope. Strike 153.9, volatility 8.0%, rates as of 30 Oct 2026.

![SP minus H-matched across robustness checks](charts/fig6_robustness.png)

Figure 6. Tail loss is the average of the worst 5% of non-overlapping 21-day periods. Negative tail-loss change means SP lost less. Stationary block bootstrap, mean block 21 days, 10,000 draws.

![Annualised hedge cost components, test period](charts/fig7_cost_of_protection.png)

Figure 7. Basis points a year on average USD asset value, in JPY. Carry is the cost of the forward points; hedge price P&L is forward P&L before carry; net is carry plus price P&L plus trading costs.

## Pre-declared items run after the result

These three items were listed in the pre-registration but left out of the primary run on 8 Nov. Their method was written down and tagged (`prereg-v1.1`) on 9 Nov, and the code for them was written after that tag. They have no pass or fail rule and do not change the verdict above.

### Greeks breakdown of the protection

The reference put is valued every day on the 1-year forward at the HAR volatility. Over 2016 to 2026 its theta was 181bp of notional a year: roughly what a buyer of the put would have paid for the protection at that volatility. A hedge that replicates the put pays through gamma instead, by selling after the dollar falls and buying after it rises. That cost was 164bp a year.

Realised volatility was below the HAR forecast in 30 of 43 test quarters, so on gamma and theta alone replication cost 17bp a year less than the put's decay. With the other terms added (vega, the 0.05 band, the gap between the 1-month and 1-year forwards and the expansion residual), the forwards ended within 4bp a year of the put's own value change.

| Term, 2016 to 2026 | bp of notional a year |
|---|---:|
| Put value change | −156 |
| Gamma | 164 |
| Theta | −181 |
| Vega | −17 |
| Band (held ratio minus target) | −6 |
| 1-month vs 1-year forward | −13 |
| Residual | −18 |
| Hedge P&L (forwards, before trading costs) | −160 |
| Trading costs | −2 |

Hedge P&L = put value change − gamma − theta − vega + band + forward gap + residual, exactly, day by day. The residual is minus the part of the put's move that the second-order expansion misses. Each reset sets up a fresh 1-year put worth about 358bp of spot, but SP never holds it; this is accounting under the model's own volatility.

### 10-year Treasury as the asset

| Strategy | Return | Vol | Sharpe | Max DD | Tail loss (21-day) |
|---|---:|---:|---:|---:|---:|
| SP | 1.8% | 7.1% | 0.26 | −13.7% | 3.68% |
| H-matched | 0.8% | 7.5% | 0.12 | −18.0% | 3.99% |
| H0 | 3.1% | 8.3% | 0.39 | −16.3% | 4.50% |
| H100 | −3.7% | 11.3% | −0.29 | −50.8% | 7.85% |

SP minus H-matched: ΔSharpe +0.14 (interval +0.03 to +0.26), ΔCVaR5 −0.31pt (interval −0.76 to −0.12). The tail-loss interval excludes zero here, but most of that gap disappears once the asset is resized monthly (check A4.6 in exploratory.md), so it mostly reflects the cash-settlement accounting, not the hedge rule. The fully hedged bond book is the extreme case: by 2026 it holds USD assets worth about 2.6 times its wealth.

### Whalley-Wilmott band (SP-WW)

Band half-width c·(λ·S·Γ²)^(1/3), with c = 2.504 fixed so the average band over 2006 to 2015 is 0.05. Each row compares SP-WW with a constant hedge at its own average ratio, at the same cost level.

| Costs | Avg band, test | Turnover x/yr (SP-WW / SP) | Costs bp (SP-WW / SP) | ΔSharpe | ΔCVaR5 (pts) | CVaR5 95% CI (pts) |
|---|---:|---:|---:|---:|---:|---:|
| 1x | 0.046 | 2.76 / 2.65 | 2.1 / 2.1 | 0.18 | −0.55 | [−1.01, 0.00] |
| 2x | 0.058 | 2.56 / 2.65 | 4.1 / 4.2 | 0.16 | −0.53 | [−0.96, 0.03] |
| 4x | 0.074 | 2.35 / 2.65 | 7.9 / 8.4 | 0.13 | −0.43 | [−0.88, 0.13] |

At 1x costs the upper end of the tail-loss interval is −0.0004 points, just below zero; there is no pass rule for this item. The band changes little: trading costs are a few bp a year either way, so where the band sits barely matters at these cost levels.

![Theta and gamma of the reference put by year](charts/fig8_greeks_cost.png)

Theta of the reference put at the HAR volatility (grey) and its gamma on realised moves (blue), summed per calendar year in bp of notional. 2026 runs to 30 Oct.

![Realised against forecast volatility by quarter](charts/fig9_vol_forecast.png)

Each dot is a reset quarter: realised volatility of the 1-year forward against the average HAR forecast used for the hedge ratio. First and last partial quarters left out.

Data: HistData (USD/JPY 1-minute bars), FRED (DTB3, IR3TIB01JPM156N, DGS10).
