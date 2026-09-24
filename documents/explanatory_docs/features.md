# The feature matrix

A reference for every predictor the models see: what it is, how it is computed,
why it is there, and what the fitted models actually did with it.

Everything here describes `src/volume_forecast/features.py` and
`src/volume_forecast/calendar_events.py` as built by `make features`
(stage 2). The matrix is 78 predictors over 4,713 rows.

**Contents**

1. [The forecasting contract](#1-the-forecasting-contract)
2. [The target](#2-the-target)
3. [How the matrix is assembled](#3-how-the-matrix-is-assembled)
4. [Group 1 — Volume (19)](#4-group-1--volume-19)
5. [Group 2 — Price and realised volatility (13)](#5-group-2--price-and-realised-volatility-13)
6. [Group 3 — Implied volatility (9)](#6-group-3--implied-volatility-9)
7. [Group 4 — Scheduled events (14)](#7-group-4--scheduled-events-14)
8. [Group 5 — Seasonality (23)](#8-group-5--seasonality-23)
9. [What the models actually use](#9-what-the-models-actually-use)
10. [Leakage controls](#10-leakage-controls)
11. [Warm-up cost](#11-warm-up-cost)
12. [Configuration and hard dependencies](#12-configuration-and-hard-dependencies)
13. [What is deliberately absent](#13-what-is-deliberately-absent)

---

## 1. The forecasting contract

Every row of the matrix is one **decision point**. The row indexed at session
`t` holds only information observable at the close of session `t`, and its
target is the volume of session `t+1`.

```
   row index   ──▶  t          the session that has just closed
   predictors  ──▶  f(data up to and including t)
   target_date ──▶  t+1        the session being forecast
   y           ──▶  log(volume at t+1)
```

This is why so many columns carry a `next_` prefix. A calendar fact about
session `t+1` — that it is a half day, that it is a Friday, that it follows a
holiday — **is** known at time `t`, because the exchange calendar is published
years in advance. `next_is_half_day` is therefore a legitimate predictor, not
leakage. Market outcomes for `t+1` are never used.

Three bookkeeping columns ride along and are excluded from the predictor set by
`feature_columns()`: `target_date`, `v_next` (raw volume at `t+1`) and `v_today`
(raw volume at `t`, used as the persistence baseline).

---

## 2. The target

```python
y = log(volume[t+1])
```

Volume is modelled in logs for three reasons:

- **Scale.** Over 2000–2018 daily volume spans 356M to 11.5B shares. In levels
  the 2008–09 crisis dominates every squared-error objective; in logs it does
  not.
- **Multiplicativity.** Calendar effects are proportional, not additive. A half
  day removes roughly *half* of whatever volume the current regime implies, not
  a fixed number of shares.
- **Symmetry.** Log volume is close to symmetric; raw volume is strongly right
  skewed.

M2–M4 forecast `y` and are back-transformed with a smearing correction
(`transforms.LogInverter`), so all reported metrics are on the raw share scale.
M0 and M1 work directly on share counts.

---

## 3. How the matrix is assembled

`build_features()` composes five blocks onto the price index, joins the VIX
block, joins the calendar block, appends the target columns, and then drops any
row with a missing value:

```
prices (OHLCV) ──┬─▶ volume block      (19)
                 ├─▶ price block       (13)
                 └─▶ calendar block ───┬─▶ events      (14)
                                       └─▶ seasonality (23)
vix (OHLC)     ────▶ implied-vol block  (9)
                                          ───────────────
                                          78 predictors
```

The grouping is not just documentation: `feature_groups()` assigns every column
to exactly one group by prefix, and stage 2 writes the assignment to
`results/tables/feature_groups.csv`. The rule is

| Test | Group |
|---|---|
| starts with `log_v`, `dlog_v`, `spike_ratio` | volume |
| starts with `vix_` | implied_vol |
| starts with `next_dow_` / `next_month_`, or is one of six named month-position flags | seasonality |
| starts with `next_` or `today_` (everything else) | events |
| anything remaining | price |

---

## 4. Group 1 — Volume (19)

The autoregressive core. Log volume has an autocorrelation of 0.94 at lag 1 and
is **still 0.86 at lag 40** (`results/tables/log_volume_acf.csv`), so the recent
level of volume is by far the strongest thing available.

| Feature | Definition | Purpose |
|---|---|---|
| `log_v` | `log(volume[t])` | Today's level. Also the persistence anchor. |
| `log_v_lag1` … `log_v_lag5`, `log_v_lag10` | `log_v` shifted 1–5 and 10 | Short-memory autoregressive terms. |
| `log_v_mean5`, `log_v_mean22`, `log_v_mean66` | rolling means of `log_v` | Week, month and quarter regime level. |
| `log_v_dev5`, `log_v_dev22`, `log_v_dev66` | `log_v − log_v_mean{w}` | Where today sits *relative* to its regime — the mean-reverting part. |
| `log_v_ewm5`, `log_v_ewm20` | `log_v.ewm(halflife=h, adjust=False).mean()` | Smooth level with geometric decay. Recursive, so no warm-up cost. |
| `log_v_std22` | 22-session std of `log_v` | Volume-of-volume; how unsettled the regime is. |
| `dlog_v1`, `dlog_v5` | `log_v.diff(1)`, `log_v.diff(5)` | Momentum in log volume. |
| `spike_ratio22` | `volume / volume.rolling(22).max()` | Position against the monthly high, in (0, 1]. 1.0 means today set it. |

**The level/deviation split is the important structure here.** The six level
features (`log_v`, the three means, the two EWMAs) each correlate 0.93–0.94 with
the target and **0.93–0.998 with each other**. Two lags are shown alongside them
for context:

```
              log_v  lag1  mean5  mean22  mean66  ewm5  ewm20
log_v         1.000  .941   .964    .938    .930  .957   .938
log_v_mean22   .938  .942   .974   1.000    .987  .994   .995
log_v_mean66   .930  .931   .962    .987   1.000  .982    .998
log_v_ewm20    .938  .941   .972    .995    .998  .991   1.000
```

They are substitutes, not complements. The deviation features are the opposite
— they carry the residual signal and correlate only weakly with the target:

| Feature | corr. with target |
|---|---|
| `log_v_dev66` | +0.174 |
| `log_v_dev22` | +0.158 |
| `dlog_v5` | +0.105 |
| `log_v_dev5` | +0.097 |
| `log_v_std22` | +0.077 |
| `dlog_v1` | +0.059 |
| `spike_ratio22` | +0.046 |

*(Pearson correlation against `y`, over the 4,211 training rows.)*

That contrast is the whole modelling problem: the level is trivially
predictable and the deviation is not.

---

## 5. Group 2 — Price and realised volatility (13)

Volume and volatility are jointly driven — the mixture-of-distributions
hypothesis. These features carry the volatility side of that relationship.

| Feature | Definition | Purpose |
|---|---|---|
| `ret` | `log(close).diff()` | Today's return. |
| `abs_ret` | `|ret|` | Unsigned move — the volatility proxy that matters for volume. |
| `ret_sq` | `ret²` | Squared return; heavier weight on large moves. |
| `ret_sign` | `sign(ret)` | Direction, to test whether down-days trade differently. |
| `rv5`, `rv22` | rolling std of `ret` | Realised volatility over a week and a month. |
| `park_range` | `log(high / low)` | Parkinson range — an intraday volatility estimate that uses no close. |
| `park5`, `park22` | rolling means of `park_range` | Smoothed range volatility. |
| `gap` | `log(open / close[t−1])` | Overnight gap. |
| `close_loc` | `(close − low) / (high − low)` | Where the close sits in the day's range, in [0, 1]. Zero-range sessions fall back to 0.5. |
| `drawdown22` | `log(close / close.rolling(22).max())` | Distance below the monthly high; always ≤ 0. |
| `absret_x_dev22` | `abs_ret × log_v_dev22` | Explicit interaction: a big move *while* volume is already elevated. |

The strongest of these against the target are `rv5` (+0.172), `rv22` (+0.161),
`park_range` (+0.149) and `ret_sq` (+0.147) — real but an order of magnitude
weaker than the volume block. `ret_sign` is the one feature here with
essentially no univariate signal (+0.003).

`absret_x_dev22` is the only hand-built interaction in the matrix. It exists
because the linear models (M2, M3) cannot discover it; M4 can, and does not need
it.

---

## 6. Group 3 — Implied volatility (9)

VIX is the only **exogenous** input: forward-looking information not derivable
from the price series itself. It is loaded from `data/vix_daily.csv` and aligned
onto the trading calendar by `align_vix()`, which forward-fills any session with
no quote and raises if the series does not cover the first session.

| Feature | Definition | Purpose |
|---|---|---|
| `vix_log` | `log(VIX close)` | Level of expected volatility. |
| `vix_dlog1`, `vix_dlog5` | 1- and 5-day log changes | Is fear rising or falling? |
| `vix_dev22`, `vix_dev66` | `vix_log − rolling mean` | Deviation from its own regime. |
| `vix_range` | `log(high / low)`, capped above | Intraday VIX dispersion. |
| `vix_gap` | `log(open / close[t−1])`, capped both ways | Overnight repricing of volatility. |
| `vix_pct252` | percentile rank over 252 sessions, `min_periods=66` | Where VIX sits in its own year — scale-free, regime-robust. |
| `vix_minus_rv22` | `log(VIX/100/√252) − log(max(rv22, 1e-6))` | Variance risk premium: implied vs realised. |

**Both range and gap are clipped at `VIX_MOVE_CAP = log(1.5) ≈ 0.405`.** VIX
prints occasionally contain bad ticks that would otherwise produce enormous
one-day moves; the cap keeps a data error from becoming an outlier the trees
split on. The clip binds — the observed maximum of both features is exactly
0.405.

`vix_range` is the strongest of the group univariately at +0.374 — and the
strongest non-volume feature anywhere in the matrix — followed by `vix_pct252`
at +0.180. The rest sit below +0.14.

### Is the block worth its place?

`make ablation` removes all nine columns and re-scores M4. Only M4 reads them,
so M0–M3 act as a control and come back bit-identical. The first two rows hold
the current Ray-selected hyperparameters fixed; the third gives the no-VIX
variant its own grid search.

| | R² on 2017–2018 |
|---|---|
| with VIX (78 features) | 0.6531 |
| without VIX (69 features) | 0.6435 |
| without VIX, re-tuned from scratch | 0.6233 |

The held-fixed comparison is worth **+0.0096 R²**, and three tests disagree
about whether that
means anything:

| Test | What it asks | Result |
|---|---|---|
| Paired over 40 seeds | is the gap bigger than ensemble noise? | +0.0069, p = 0.00021 — **yes** |
| Paired over 6 CV years | is it consistent year to year? | −0.0033, p = 0.44 — **no** (3 up, 3 down) |
| Diebold–Mariano, 502 sessions | are the forecasts different? | p = 0.260 — **no** |

The honest reading is that the VIX block does not significantly improve the
forecast. It nudges the point estimate up reliably, but the improvement is
inside the noise band of the test period and does not repeat across validation
years. Keeping it is defensible on grounds of it being exogenous information
that costs nothing; claiming it as a contributor is not.

The result is recorded in `results/tables/vix_significance.csv` and figures
16–17. These are optional outputs of `make ablation`.

---

## 7. Group 4 — Scheduled events (14)

Known-in-advance market structure events. All are binary except
`next_gap_days`. Dates come from `calendar_events.py`, which derives them from
the calendar rather than hard-coding them — the one exception is FOMC, which is
a literal list of 152 announcement dates from 2000 to 2018.

| Feature | Definition | Fires on |
|---|---|---|
| `next_gap_days` | calendar days since the previous session | every row (1–7) |
| `next_is_after_holiday` | gap > 3 days | 2.63% |
| `next_is_long_weekend` | gap == 4 days | 2.57% |
| `next_is_opex` | third Friday of any month | 4.69% |
| `next_is_triple_witching` | third Friday of Mar/Jun/Sep/Dec | 1.57% |
| `next_is_russell_recon` | last Friday of June | 0.40% |
| `next_is_half_day` | day after Thanksgiving, 3 July, Christmas Eve (weekday-adjusted) | 0.98% |
| `next_is_fomc` | FOMC announcement day | 3.18% |
| `next_is_msci_review` | last session of May / November | 0.81% |
| `next_is_earnings_season` | Jan/Apr/Jul/Oct from the 12th, or Feb/May/Aug/Nov to the 15th | 38.85% |
| `next_is_before_holiday` | next session gap exceeds the weekday norm (NYSE calendar) | 3.63% |
| `today_is_half_day` | today was a half day | 0.98% |
| `today_is_triple_witching` | today was triple witching | 1.57% |
| `today_is_fomc` | today was an FOMC day | 3.18% |

The three `today_*` flags exist to capture the **rebound**. They are not
duplicates of their `next_` counterparts: a half day suppresses volume, and the
session *after* one recovers. M3 puts numbers on both — `next_is_half_day` at
−0.685 log points (a halving) and `today_is_half_day` at **+0.297** (a rebound),
both significant far beyond the 1% level.

Fitted M3 effects for the rest, from `results/tables/m3_coefficients.csv`:

| Event | Coefficient | Effect on volume | p |
|---|---|---|---|
| `next_is_half_day` | −0.685 | −50% | <0.001 |
| `today_is_half_day` | +0.297 | +35% | <0.001 |
| `next_is_russell_recon` | +0.263 | +30% | <0.001 |
| `next_is_triple_witching` | +0.214 | +24% | <0.001 |
| `next_is_msci_review` | +0.142 | +15% | <0.001 |
| `next_is_before_holiday` | −0.085 | −8% | <0.001 |
| `next_is_opex` | +0.071 | +7% | <0.001 |
| `next_is_fomc` | +0.021 | +2% | 0.158 — not significant |
| `next_is_after_holiday` | +0.007 | +1% | 0.735 — not significant |

Note that `next_is_earnings_season` fires on 39% of rows. A flag that broad
carries little information by construction; it is retained because it is
cheap and the one-standard-error rule is free to ignore it.

---

## 8. Group 5 — Seasonality (23)

Calendar position rather than calendar events.

| Feature | Definition |
|---|---|
| `next_dow_0` … `next_dow_4` | one-hot weekday of the forecast session (Mon–Fri) |
| `next_month_1` … `next_month_12` | one-hot month of the forecast session |
| `next_is_month_end`, `next_is_month_start` | first/last *session* of a calendar month |
| `next_is_quarter_end`, `next_is_year_end` | last session of Mar/Jun/Sep/Dec, and of December |
| `next_days_to_month_end` | sessions remaining in the month, capped at 10 |
| `next_is_holiday_week` | December from the 24th |

The dummy sets are **complete, not reference-coded** — all five weekdays and all
twelve months are present. That is fine for trees, and M3 avoids the resulting
collinearity with its intercept by taking only `next_dow_1`…`next_dow_4` in
`DEFAULT_EXOG`, leaving Monday as the reference and the month dummies out
entirely.

The weekday effect is real but small: relative to the trailing 20-session mean,
Monday trades at 0.94 and Thursday at 1.04
(`results/tables/weekday_profile.csv`). M3 puts Tuesday, Wednesday and Thursday
at +0.12 to +0.13 log points against Monday, all significant; Friday at +0.017,
not significant.

---

## 9. What the models actually use

The current M4 is not a level model built from scratch: Ray Tune selected
`anchor=log_v`, so today's log volume supplies the starting forecast and the
trees learn the adjustment around it. Its split gain therefore concentrates on
deviations and known calendar effects rather than on the six highly correlated
level features described in §4.

Gain importance, averaged over the five-seed ensemble and aggregated by group:

| Group | Features | Share of total gain | Features ever split on |
|---|---|---|---|
| **volume** | 19 | **34.3%** | 19 / 19 |
| events | 14 | 28.0% | 13 / 14 |
| seasonality | 23 | 23.4% | 21 / 23 |
| price | 13 | 8.2% | 12 / 13 |
| implied_vol | 9 | 6.2% | 9 / 9 |

The top ten individual features by gain are:

| Feature | Gain share |
|---|---|
| `log_v_dev22` | 9.6% |
| `next_is_half_day` | 8.7% |
| `today_is_triple_witching` | 6.7% |
| `log_v_dev5` | 5.5% |
| `next_dow_1` | 4.8% |
| `log_v_dev66` | 3.8% |
| `next_dow_0` | 3.6% |
| `spike_ratio22` | 3.6% |
| `next_is_triple_witching` | 2.9% |
| `next_is_before_holiday` | 2.2% |

Gain says where a tree found useful splits, not how far those splits moved the
forecast. TreeSHAP gives the complementary view over the 502 test sessions:

| Group | Share of absolute SHAP contribution | Features used |
|---|---|---|
| **seasonality** | **28.5%** | 21 / 23 |
| volume | 27.5% | 19 / 19 |
| events | 22.0% | 13 / 14 |
| price | 12.0% | 12 / 13 |
| implied_vol | 10.0% | 9 / 9 |

The distinction matters. `next_dow_4` is only 18th by gain but second by mean
absolute SHAP contribution, while `log_v_dev22` ranks first by gain and sixth by
SHAP. Across the test set, the largest average adjustments come from the
66-session volume deviation, Friday, the 5-session volume deviation, the gap to
the next session, and Monday. Figures 10 and 12–15 show both views.

Four features are never split on at all:

| Dead feature | Why |
|---|---|
| `next_is_long_weekend` | `gap_days == 4` — nested inside `next_is_after_holiday` (`gap_days > 3`) and fully implied by `next_gap_days`. |
| `ret_sign` | `sign(ret)` when `ret` is already present. |
| `next_is_year_end`, `next_month_3` | Sparse or redundant calendar indicators the fitted trees found no use for. |

None is harmful — XGBoost simply ignores it — but the first two are structural
redundancies and could be dropped.

> **Provenance.** The values in this section come from the current
> `results/tables/m4_feature_importance.csv` and `m4_shap_*` tables. They
> describe the Ray-selected Tweedie fit with a `log_v` anchor. Exact shares and
> dead features can shift with the XGBoost build or a new tuning run, so the
> result tables, not these rounded summaries, remain the source of truth.

---

## 10. Leakage controls

Predicting `t+1` from a matrix indexed at `t` is exactly the setting where
look-ahead bias hides, so it is enforced in three places.

1. **Construction.** Every rolling, EWMA, `diff` and `shift` operation is
   backward-looking. The only forward shift in the module is `shift(-1)`, and it
   is applied solely to the *calendar* (known in advance), plus the three target
   columns.
2. **Splitting.** `train_test_split` and `expanding_folds` slice on
   `target_date`, not on the row index, so a fold boundary can never leave a row
   whose target lies inside the validation year in the fitting set.
3. **Testing.** `tests/test_features.py::TestNoLookAhead` perturbs the tail of
   the price series — multiplying volume and prices after a cutoff — rebuilds
   the matrix, and asserts that **every predictor before the cutoff is
   unchanged**, while confirming the target does move. That catches an
   accidental centred window or a forward fill that a code review would not.

---

## 11. Warm-up cost

`build_features` ends with `dropna()`, so any feature needing history costs
leading rows. 66 of 4,779 sessions are lost:

| | |
|---|---|
| 65 rows | warm-up — the binding constraint is the 66-session rolling mean (`log_v_mean66` / `log_v_dev66`) |
| 1 row | the final session, which has no `t+1` target |

`vix_pct252` uses `min_periods=66` and so binds at exactly the same point,
costing nothing extra — measured by rebuilding with and without the VIX block:
both give 4,713 rows starting 2000-04-05. The EWMAs (`adjust=False`) are
recursive and cost nothing. The VIX file deliberately starts 1999-12-01, a month
before the price data, so that `align_vix` always has a quote to forward-fill
from on the first session.

---

## 12. Configuration and hard dependencies

Everything tunable lives under `features:` in `config.yaml`:

```yaml
features:
  include_vix: true                 # drop the 9-feature VIX block
  include_fomc: true                # drop next_is_fomc / today_is_fomc
  volume_lags: [1, 2, 3, 4, 5, 10]
  rolling_windows: [5, 22, 66]
  ewma_halflives: [5, 20]
  realized_vol_windows: [5, 22]
```

**Two windows are not actually optional.** The code reaches for fixed column
names built from them:

| Requirement | Why | Symptom if removed |
|---|---|---|
| `22 ∈ rolling_windows` | `absret_x_dev22` multiplies `abs_ret` by `log_v_dev22` | `KeyError: 'log_v_dev22'` |
| `22 ∈ realized_vol_windows` | `vix_minus_rv22` compares implied volatility against `rv22` | `KeyError: 'rv22'` |

Both are covered by tests so the constraint cannot regress silently. Two further
couplings are worth knowing:

- `log_v_std22`, `spike_ratio22` and `drawdown22` hard-code a 22-session window
  regardless of `rolling_windows`.
- M1 reads `log_v_ewm{halflife}` directly, so any halflife in
  `models.m1_halflives` must also appear in `features.ewma_halflives`, or
  `SmootherBlend` raises a `KeyError` naming the missing column. The shipped
  config satisfies this (`[5, 20]` in both).

---

## 13. What is deliberately absent

| Not included | Reason |
|---|---|
| Intraday or order-book data | The assignment provides daily OHLCV only. |
| Index membership / rebalance flows | Not derivable from the supplied data; `next_is_msci_review` and `next_is_russell_recon` are calendar proxies for it. |
| Macro releases (CPI, payrolls) | Would need an external calendar. FOMC is included because its dates are short enough to embed. |
| Other assets' volume, futures volume | Out of scope for a single-series assignment. |
| Raw (non-log) volume as a predictor | Regime shifts make levels non-stationary; `v_today` is kept only as the persistence baseline. |
| Dropped-one dummy encoding | Kept complete for the trees; M3 reference-codes at the point of use instead. |

---

## Where to look next

| File | What it holds |
|---|---|
| `results/tables/feature_groups.csv` | every predictor and its group |
| `results/tables/feature_group_counts.csv` | the group totals |
| `results/tables/feature_matrix.csv` | matrix shape and the split boundaries |
| `results/tables/m4_feature_importance.csv` | full 78-row gain ranking |
| `results/tables/m4_shap_summary.csv` | test-period SHAP ranking and group labels |
| `results/tables/m4_shap_by_group.csv` | absolute SHAP contribution by feature group |
| `results/tables/m3_coefficients.csv` | fitted calendar effects with HAC intervals |
| `results/plots/03_calendar_effects.png` | event and weekday profiles |
| `results/plots/10_m4_feature_importance.png` | the top-15 importance chart |
| `results/plots/11_m3_coefficients.png` | the calendar coefficients as a forest plot |
| `results/plots/12_m4_shap_beeswarm.png` | direction and spread of per-session effects |
| `results/plots/13_m4_shap_by_group.png` | contribution shares by feature group |
