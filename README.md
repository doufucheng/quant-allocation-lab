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

Dividend / Growth / Quality / Value legs rotated by 12-month momentum, monthly. 20.5 years.

### Annual Returns

| Year | Equal-weight | Rotation | Year | Equal-weight | Rotation |
|---:|---:|---:|---:|---:|---:|
| 2006 | +88.9% | **+93.9%** | 2017 | +31.5% | **+39.0%** |
| 2007 | +185.1% | +164.3% | 2018 | −21.8% | **−18.5%** |
| 2008 | −59.1% | **−58.9%** | 2019 | +40.3% | +40.2% |
| 2009 | +95.8% | +82.2% | 2020 | +24.1% | **+41.4%** |
| 2010 | +2.4% | **+6.2%** | 2021 | +19.6% | **+24.2%** |
| 2011 | −21.9% | **−19.0%** | 2022 | −5.5% | −6.5% |
| 2012 | +10.7% | +9.9% | 2023 | +0.2% | **+8.4%** |
| 2013 | +11.1% | **+14.4%** | 2024 | +27.7% | +24.4% |
| 2014 | +54.7% | **+60.5%** | 2025 | +26.7% | **+36.1%** |
| 2015 | +21.4% | +13.8% | 2026 YTD | +9.8% | **+16.5%** |
| 2016 | +5.2% | +5.0% | **CAGR 20.5y** | 18.3% | **20.5%** |

Rotation wins 13 of 21 years; wins concentrate post-2016 (institutional era).

### Historical Drawdown

![Rotation Drawdown](results/rotation_drawdown.png)

### Cumulative NAV & Excess

![Rotation NAV](results/smartbeta_layer_nav.png)

---

# Block 3 · Timing Models

Supporting single-asset timing models, each self-contained with methodology, backtest, and failure modes in the docstring.

| Model | Idea | Key stat |
|---|---|---|
| Annual-MA dividend rule | Buy below 250-day MA | **94.9%** 1Y win rate, avg +16.8% (514 samples) |
| Dual momentum (asset) | Absolute + relative momentum, cash fallback | CAGR 22.7% gross / 16.5–18.9% net |
| US 10Y rate Z-score | 3-regime style switch | +0.4%/yr excess; failure modes documented |
| Gold valuation | Price vs 5Y valuation band | Entry/exit discipline |
| LPPLS | Log-periodic bubble detection | Regime flagging |
| Bond futures timing | Trend filter on CGB futures | — |

<details>
<summary>Rate Z-score chart</summary>

![Rate](results/rate_rotation_nav.png)
</details>

<details>
<summary>Annual-MA table</summary>

![AnnualMA](results/annual_ma_table.png)
</details>

<details>
<summary>Dual momentum NAV</summary>

![DualMomentum](results/dual_momentum_nav.png)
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
