<div align="center">

# Quant Allocation Lab

**Asset allocation · Style rotation · Timing models for China markets**

8+ years of live buy-side development · PKU M.Eng. CS · Python/pandas

![Python](https://img.shields.io/badge/Python-3.11-blue) ![Models](https://img.shields.io/badge/Models-22-orange) ![License](https://img.shields.io/badge/License-MIT-green)

</div>

---

# Block 1 · Asset Allocation

Multi-asset rotation composite vs fixed weights on a 7-asset universe (CN dividend-low-vol 10 / 30Y CGB 50 / US 20Y Treasuries 10 / NASDAQ 100 10 / CU-Fe-soymeal basket 10 / CNY gold 10), total-return series, monthly rebalance.

**The composite (production weights since Nov 2026):**

| Leg | Weight | Signal | Behavior |
|---|---:|---|---|
| `momentum` | 0.45 | 6M Sharpe > 0 | Hold asset when risk-adjusted momentum positive |
| `dual_momentum` (self-built, net of costs) | 0.10 | 25-day regression momentum, top-2 | Concentrated two-asset book, cash fallback |
| `valuation` | 0.35 | Equity-bond spread Z-score | Risk-on/off gating at ±1.2σ |
| `carry` | 0.10 | Cross-asset carry (dividend yield / bond yield / futures curve) top-2 | Harvest the positive carry stream |

Same data layer (`allocation/common.py`) also carries `canary` (MSCI-EM + 30Y bond score), `econ_cycle` (6-stage mapping) and `us_rate_inflation` (US 10Y Z-score × CPI regime) as standalone legs; the four above form the live composite. Legs verified tick-for-tick against the single-file reference implementations.

### Rotation vs Fixed — Annual Returns

Backtest 2005-02 ~ 2026-10 (261 months):

| Year | Fixed-weight | Rotation | Year | Fixed-weight | Rotation |
|---:|---:|---:|---:|---:|---:|
| 2005 | +12.9% | **+13.3%** | 2016 | +10.1% | **+15.2%** |
| 2006 | +13.9% | **+18.6%** | 2017 | +3.1% | **+7.1%** |
| 2007 | +20.7% | **+35.6%** | 2018 | +6.4% | +3.4% |
| 2008 | −3.6% | **+2.2%** | 2019 | +14.3% | +14.0% |
| 2009 | +19.4% | **+29.5%** | 2020 | +14.6% | **+21.8%** |
| 2010 | +9.0% | +4.1% | 2021 | +8.5% | +7.4% |
| 2011 | +4.8% | **+8.2%** | 2022 | +0.3% | **+5.2%** |
| 2012 | +6.5% | +5.6% | 2023 | +15.4% | +14.7% |
| 2013 | −4.1% | **+4.0%** | 2024 | +17.0% | +12.8% |
| 2014 | +19.2% | **+22.3%** | 2025 | +7.0% | **+12.7%** |
| 2015 | +6.4% | **+11.7%** | 2026 YTD | +5.1% | **+8.7%** |
| | | | **CAGR 21.8y** | 9.3% | **12.5%** |
| | | | **Vol / Sharpe** | 5.4% / 1.71 | **6.3% / 1.99** |
| | | | **MaxDD** | −10.9% | **−6.7%** |

**Rotation wins 15 of 22 years, +3.2 pct/yr CAGR excess, Sharpe 1.99 vs 1.71, and the worst drawdown is 4.2 pct shallower (−6.7% vs −10.9%)** — higher return *and* lower tail risk, which is the evidence the rotation overlay is effective, not just a risk-trade.

### Cumulative NAV & Annual Bars

![Rotation vs Fixed NAV](results/rotation_vs_fixed_nav.png)

### Drawdown

![Rotation vs Fixed Drawdown](results/rotation_vs_fixed_drawdown.png)

---

# Block 2 · Smart Beta Style Rotation

Four smart-beta index legs — CN dividend-low-vol TR / Growth 100 / CSI Quality TR / Value 100R TR — rotated monthly across 4 style legs (equal-weight base 2005-2026 CAGR 17.95%). Signal family tested under a unified net-of-fees protocol (0.3% one-way):

| Model | Signal | Verdict (net excess vs equal-weight) |
|---|---|---|
| **`rotation_comb` (final)** | momentum + valuation + crowding | **+2.97%/yr, t=2.96** — the production model |
| `rotation_pair` | value-growth spread hard switch + crowding | +2.74%/yr — orthogonal 2-leg companion (corr −0.07) |
| `rotation_mom` | 12M excess momentum | +1.78%/yr — effective |
| `rotation_val` | PE 60M percentile | +0.74%/yr — marginal |
| `rotation_pring` | Pring 6-phase | negative net — demoted to cycle state label |
| `rotation_rate` | US 10Y 3-regime | negative net — demoted to defensive label |
| `rotation_alpha` / `rotation_crowd` | stock alpha score / spread | archived / monitors crowding |

### Rotation Comb vs Equal-Weight — Annual Returns

Comb = 12M excess-momentum z + PE 60M percentile (tilt 0.15); crowding score > 1.5 halves the leg weight. Net of 0.3% one-way monthly costs. Backtest 2014-02 ~ 2026-10 (153 months):

| Year | Equal-weight | Rotation comb | Year | Equal-weight | Rotation comb |
|---:|---:|---:|---:|---:|---:|
| 2014 | +41.7% | +39.4% | 2021 | +14.4% | **+20.4%** |
| 2015 | +28.1% | **+36.5%** | 2022 | −12.4% | −12.8% |
| 2016 | −1.0% | −2.5% | 2023 | −5.2% | **−2.4%** |
| 2017 | +26.2% | **+32.0%** | 2024 | +19.2% | +18.8% |
| 2018 | −14.6% | **−12.7%** | 2025 | +21.7% | **+28.8%** |
| 2019 | +31.8% | +30.5% | 2026 YTD | +2.6% | **+7.2%** |
| 2020 | +14.8% | **+17.9%** | **CAGR 12.8y** | 11.8% | **14.4%** |
| | | | **Vol / Sharpe** | 18.1% / 0.65 | **19.2% / 0.75** |
| | | | **MaxDD** | −31.1% | −32.2% |

Comb wins 8 of 13 years, **+2.6 pct/yr CAGR excess net of fees (t=2.50, 58% winning months)**. Biggest wins land where crowding gating bites: 2015 (growth bubble) and 2021 (Moutai-style cluster) — +8.3 and +6.0 pct excess. The 4-leg cross-section is small, so every surviving signal is a classic prior (12M momentum, valuation percentile), not a mined one; 23 candidate signals failed admission and are archived with failure modes.

### Cumulative NAV & Annual Bars

![Smart Beta Comb NAV](results/smartbeta_comb_nav.png)

### Drawdown

![Smart Beta Comb Drawdown](results/smartbeta_comb_drawdown.png)

---

# Block 3 · Timing Models

Supporting single-asset timing models, each self-contained with methodology, backtest, and failure modes in the docstring.

| Model | Idea | Key stat |
|---|---|---|
| **Annual-MA dividend rule** | Buy below 246-day MA, hold 242 days | **94.9%** 1Y win rate, avg +16.8% (514 samples) |
| **Dual momentum (asset)** | 25-day regression momentum, top-2, cash fallback | **18.6%** net CAGR, 0.82 Sharpe (2005-2026) |
| US 10Y rate Z-score | 3-regime style switch | +0.4%/yr excess; failure modes documented |
| Gold valuation | Price vs 5Y valuation band | Entry/exit discipline |
| LPPLS | Log-periodic bubble detection | Regime flagging |
| Bond futures timing | Trend filter on CGB futures | — |

### Timing model 1 · Annual-MA dividend rule

CSI dividend-low-vol total-return index, 2015-12 ~ 2026-11. Rule: close below the 246-day average triggers a buy at next close, held 242 trading days; triggers inside a hold are absorbed, blocks re-arm on expiry.

![Annual-MA timing](results/timing_annual_ma.png)

The bottom panel is the model's core evidence: **conditioned on below-MA entry, the forward 1Y win rate is 94.9% (avg +16.8%, n=514) vs 81.0% (avg +8.5%) for all days.** The honest trade-off on this index: total CAGR 6.1% vs 9.4% buy-and-hold (a secular bull with only 58% time-in-market), but the worst drawdown halves, −24% vs −42% — timing here is a drawdown-control device, not a return enhancer. Failure mode: shallow whipsaw dips re-arm blocks at poor prices; documented inline.

### Timing model 2 · Dual momentum (13-asset pool)

25-day log-price regression momentum × R², top-2 positive-score assets with cash fallback; T+1 close execution, 0.05% one-way costs, limit-up/down deferral. 2005-01 ~ 2026-11.

![Dual momentum](results/timing_dual_momentum.png)

Net CAGR **18.6%** over 21.8 years, Sharpe 0.82, MaxDD −35%. Costs eat 5.2pp/yr (gross 24.4%) — the full fee drag, turnover and limit-constraint statistics are documented in the model docstring, not hidden. Weakness: concentrated two-asset book carries full crash exposure (2008, 2015 mid-year); it is a return engine, the complement of the annual-MA rule's drawdown control.

<details>
<summary>Rate Z-score chart</summary>

![Rate](results/rate_rotation_nav.png)
</details>

<details>
<summary>Annual-MA statistics table</summary>

![AnnualMA](results/annual_ma_table.png)
</details>

---

> **Disclaimer:** Historical backtests on total-return indices; not a guarantee of future returns. Every model documents its own failure modes inline.

## Engineering Principles

1. **No look-ahead.** Rolling windows as-of; total-return indices where dividends matter.
2. **Honest attribution.** Fee drag, regime breaks, turnover costs documented, not hidden.
3. **Excel-lineage cross-checks** for spreadsheet-prototyped models.
4. **Institutional data hygiene.** Explicit index-code lineage per signal.

## Author

**About the author** — fund manager (index & multi-asset) at a Chinese public mutual fund company, 9 years buy-side. PKU M.Eng. CS + B.Sc. Physics.
