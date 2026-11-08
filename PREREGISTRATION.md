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
| 2026-11-09 | Rows 1 and 2 say "before any real rates were loaded". The FRED files were downloaded a few minutes before those fixes were committed, so the accurate claim is "before the first real run". No backtest had been run on real rates at that point | Wording correction |
| 2026-11-09 | Added the addendum below. It fixes the method for three pre-declared items that were not run on 30 Oct (Greeks breakdown, 10y UST asset, SP-WW) and for five exploratory checks. All of it was written after the primary result was known | Close gaps against this document |
| 2026-11-09 | Added exploratory check A4.6 after running items A1 to A4.5 and before running A4.6 itself. Running A2 showed that the engine settles hedge gains and losses into yen cash and never resizes the USD asset, so a hedged book that keeps losing on its forwards borrows yen and ends up holding USD assets worth more than its wealth (H100 on T-bills: 1.14 times wealth in Jan 2016, 1.97 times by Oct 2026; SP 1.18, H-matched 1.29). The primary run follows the rules as written and is not changed | Found while running the addendum |
| 2026-11-09 | Two rows above say the addendum items were "not run on 30 Oct". 30 Oct 2026 is the last day of data; the primary run itself was on 8 Nov. The addendum's A1 residual is hedge P&L minus the put change after the other terms, which is the negative of the put's own Taylor residual; results.md reports it with the addendum's sign | Wording corrections |

## Addendum (2026-11-09, tag `prereg-v1.1`)

Everything in this section was written after the primary result was known. None of it changes the primary verdict. None of it has a pass or fail rule. Kappa stays at 0.01 and nothing is re-selected. The locked run (`outputs/run.pkl`) is read and never rewritten, and a test checks that SP and H-matched rebuilt from code match it exactly.

### A1. Greeks breakdown of what the protection cost (pre-declared in "Null")

Reference put per USD 1 of notional, valued on the 1-year forward F = S·exp((r_JPY − r_USD − c)·τ) with the undiscounted Black formula, the strike and expiry in force that day, and that day's σ. Its forward delta is −N(−d1), the same number SP uses as h*. Gamma Γ = φ(d1)/(Fσ√τ), theta Θ = −½σ²F²Γ per year, vega ν = Fφ(d1)√τ.

For each day t, with Greeks from t−1 and the put that was alive at t−1 (on a reset day it is valued at t with the old strike before the new put starts):

- put change dV = V_t − V_{t−1}
- gamma term ½Γ·dF², theta term Θ·dt (dt in calendar days / 365), vega term ν·(σ_t − σ_{t−1})
- hedge P&L per USD of asset = hedge_pnl_t / asset_usd_{t−1}, with held ratio h_{t−1} = hedge_usd_{t−1} / asset_usd_{t−1}
- band term (h_{t−1} − h*_{t−1})·(−dF), forward mismatch term h_{t−1}·(dF − dF_1M), where −dF_1M is the hedge's own forward move
- residual = whatever is left of hedge P&L − dV after the terms above

Reported per calendar year in bp of notional (yen amounts divided by that day's spot): put premium at each reset, gamma, theta, vega, band, mismatch, trading costs, residual. Also per quarter: realised volatility of the 1-year forward against the average HAR σ. This is accounting under the model's own volatility. SP never buys the option.

### A2. 10y Treasury asset (pre-declared under "Asset (robustness)")

Asset return r_t = y_{t−1}·dt − D_{t−1}·Δy_t + ½·C_{t−1}·Δy_t², y = DGS10/100, dt = calendar days / 365. D and C are the modified duration and convexity of a 10-year par bond with semi-annual coupons at yield y_{t−1}, recomputed each day (no roll-down). Missing yields are carried forward. The engine takes this through one optional input that defaults to the T-bill path. The hedge rule and its inputs are unchanged, so SP's hedge-ratio path is identical to the primary run. Reported: SP, H-matched (SP's test-period average ratio), H0, H100 on the test period, and the SP vs H-matched bootstrap.

### A3. SP-WW (pre-declared stretch goal)

Half-width of the no-trade band B_t = c·(λ_t·S_t·Γ_t²)^(1/3), where Γ_t is the change in h* per 1 yen of spot, λ_t = 0.5 pip × cost scale / S_t, and c is fixed in closed form so that the average of B over 2006–2015 equals 0.05 at 1× costs, using SP's own path in the locked run. B is clipped to [0.01, 0.15]. Trade to h* when |h* − h_held| > B_t (same as SP). Same c at 2× and 4× costs, so the band widens by 2^(1/3) and 4^(1/3). Reported: SP-WW against its own matched constant at 1×, 2× and 4× costs, with turnover.

### A4. Exploratory checks (reported whatever they show)

1. SP minus H-matched return in each calendar year of the test period, and ΔSharpe and ΔCVaR5 leaving out one year at a time (point estimates).
2. A tradable benchmark: a constant hedge at SP's design-period average ratio, with the same bootstrap.
3. SP-ATM, SP-trail and SP-jump each against a constant hedge at their own test-period average ratio, with the same bootstrap.
4. A power note: roughly how much longer the sample would need to be for the ΔCVaR5 interval to exclude zero if the true gap equalled the observed one (interval width scaled by 1/√n).
5. Context only: SP's hedge ratio plotted next to the hedge ratios that nine large Japanese life insurers reported (Bloomberg compilations of earnings reports, March 2020 to March 2025). The insurers hedge whole foreign portfolios, not T-bills, so this is a comparison of levels, not a test.
6. Added 2026-11-09, tag `prereg-v1.2`, before it was run. Monthly re-sizing: at each month-end roll, after that day's hedge P&L is settled, all yen cash is converted into the USD asset at spot (no cost charged), so the USD asset equals wealth at every roll. Everything else is unchanged. SP against a constant hedge at its own test-period average ratio under the same accounting, with the same bootstrap, for the T-bill asset and the 10y Treasury asset.
