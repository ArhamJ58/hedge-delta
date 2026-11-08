# Pre-registration: Hedge Delta

These rules are fixed before any backtest is run on real data. They are committed and tagged `prereg-v1` before the first run. Anything changed afterwards goes in the change log, and results produced after a change are labelled exploratory.

## Question

A JPY-based investor holds USD assets and hedges with rolled one-month FX forwards. Does setting the hedge ratio to the forward delta of a rolling USD/JPY put, with a strike set from hedging cost and volatility from a HAR forecast, give a better tail-risk/carry trade-off than simple hedging rules?

This is a study of a convex, trend-following hedge and what its protection costs. It is not an alpha claim. Prior on beating the best simple baseline net of costs: under 25%.

## Investor and accounting

| Item | Rule |
|---|---|
| Asset (primary) | USD 3M T-bill, accruing at DTB3 (FRED), lagged one day. This isolates the FX decision |
| Asset (robustness) | 10y par UST from DGS10, using a duration and convexity approximation |
| Notional | USD 100m at the start |
| Sample | 2006-01-02 to 2026-10-30. 2005 is burn-in for the vol model |
| Daily close | Last USD/JPY M1 bar at or before 17:00 New York (HistData, timezone-corrected) |
| Hedge | Sell USD forward, all lots maturing at calendar month-end, rolled at month-end |
| Forward | F = S·exp((r_JPY − r_USD − c)·τ) |
| Basis c | Primary 30bp a year (cost to the JPY investor). Grid {0, 60, 100}bp |
| Hedge P&L | N_{t−1}·(F_{t−1,T} − F_{t,T}), plus JPY cash accruing at r_JPY |
| JPY rate | FRED IR3TIB01JPM156N (monthly 3M interbank), used from the month after. Fallback IRSTCI01JPM156N |
| Costs | 0.5 pip per unit of USD notional traded, 0.25 pip per unit rolled. Grid ×{2, 4} |
| Execution | Decide and trade at the 17:00 NY close. Robustness: trade at the next close |

## Strategy (primary, called SP)

| Item | Rule |
|---|---|
| Option | 1-year USD/JPY put (Garman–Kohlhagen), reset on the first trading day of Jan, Apr, Jul and Oct. Remaining tenor runs down from 1.0 to 0.75 |
| Strike (original rule 1) | K = S_reset·(1 − m), where m = min(0.10, κ·cost). cost = r_USD − r_JPY + c, in % a year, averaged over the prior 63 days, floored at 0. Strike fixed within the quarter |
| κ (the only tuned parameter) | Grid {0.01, 0.02, 0.03} per 1% of cost. Chosen on 2006–2015 against the design-period H-matched hedge: the κ with the most negative ΔCVaR5 among those with ΔSharpe ≥ 0; if none qualifies, the κ with the highest ΔSharpe. Then frozen |
| Vol (original rule 2) | σ = clip(√(252·HAR forecast of mean daily RV over the next 21 days), 5%, 25%). HAR(1, 5, 22), expanding-window OLS refit monthly, using RV up to t−1 only. Daily RV is the sum of squared 5-minute log returns over the 17:00–17:00 NY day; days with fewer than 200 one-minute bars are dropped |
| Hedge ratio | h* = forward delta = N(−d1), clipped to [0, 1] |
| Band | Trade to h* only if abs(h* − h_held) > 0.05 (fixed, not tuned) |

## Pre-declared variants (ablations, reported in full)

| Variant | Change from SP |
|---|---|
| SP-ATM | κ = 0 (strike at spot on reset) |
| SP-trail | σ = trailing 63-day close-to-close vol instead of HAR |
| SP-jump (original rule 3) | If the 5-day log return of USD/JPY is −3% or worse, h = min(1, h* + 0.25). Fixed, not tuned |
| SP-WW | Whalley–Wilmott band in place of the fixed 0.05 band (stretch goal) |

## Baselines

| Name | Rule |
|---|---|
| H0, H50, H100 | Constant 0%, 50% and 100%, reset at each month-end roll |
| H-matched | Constant ratio equal to SP's average hedge ratio over the test period. This is the key benchmark |
| Cheap-hedge | h = 1 if the 63-day mean cost is below 2%, otherwise 0, checked at month-end |
| Trend | h = 1 if USD/JPY is below its 200-day moving average (yesterday's values), otherwise 0, checked daily |

## Metrics

All metrics are in JPY. Excess returns are over the JPY rate.

- Annualised return, volatility, Sharpe ratio, maximum drawdown.
- Monthly CVaR 5% (the average of the worst 5% of months).
- Average hedge ratio, annual hedge drag in bp, and turnover (sum of abs(Δh) per year).
- P&L in each episode below.

Episodes:

| From | To |
|---|---|
| 2007-07-01 | 2008-12-31 |
| 2011-03-01 | 2011-03-31 |
| 2015-12-01 | 2016-06-30 |
| 2022-10-21 | 2023-01-31 |
| 2024-07-10 | 2024-08-05 |
| 2025-04-02 | 2025-04-22 |

## Test design

- **Design period:** 2006–2015, used to choose κ and nothing else.
- **Test period:** 2016-01-01 to 2026-10-30, run once.
- **Primary endpoint (SP vs H-matched, test period):** ΔCVaR5 below 0 with ΔSharpe of at least 0.
- **Statistics:** stationary block bootstrap (mean block 21 days, 10,000 paired draws), reported as 95% CIs.
- **Win:** the primary endpoint holds with the CVaR CI excluding 0. SP also beats Trend on max drawdown and CVaR, wins in at least 4 of 6 episodes against H-matched, and still holds at 2× costs and at 60bp basis.
- **Null:** anything else. A null is reported with the Greeks breakdown of what the protection cost.
- **Caveat stated in advance:** the 2022 and 2024 episodes are known to the author, so there is no fully blind holdout.

## Data rules

- HistData's timezone changes over the sample, so each trading week is shifted by whole hours to put its first bar at the Sunday 17:00 NY open (or its last bar at the Friday 17:00 close). Done and checked before any rates were loaded.
- FX bars outside 17:00–17:00 NY trading days are dropped. Days with fewer than 200 bars are dropped from RV, but the close is kept if one exists.
- Rates are forward-filled across holidays. Monthly JPY rates are lagged one month. DTB3 is lagged one day.
- No outliers are removed beyond the timezone fix.

Note: before tagging, the pipeline was smoke-tested end to end with placeholder flat rates (not real rates) to check that the code runs. No rule or parameter was changed afterwards.

## Change log

| Date | Change | Reason |
|---|---|---|
| 2026-11-08 | Code fixes found by the test suite: premium-adjusted delta formula (unused by the strategy), episode start base, and a bar closing exactly at 17:00 NY now counts in the session it ends | Bugs, not rule changes. Fixed before any real rates were loaded |
| 2026-11-08 | ΔCVaR5 computed as the difference in tail loss (positive CVaR), so 'below 0' means SP loses less, as the endpoint intends. The code had the sign reversed | Bug, found in review before any real rates were loaded |
| 2026-11-08 | Pre-run code review fixes: forward maturity now rolls even when the book is flat (affected Trend and Cheap-hedge carry); week alignment uses wall-clock 17:00 on DST-change Sundays; sessions spanning two yearly files built in one pass (133 closes corrected); the 63-day cost average uses rate history before 2006; CVaR in the table and the endpoint both use non-overlapping 21-day periods; bootstrap uses 10,000 draws for every comparison | Bugs and consistency fixes. Done before the first real run |
