# -*- coding: utf-8 -*-
"""子模型腿 · 美债利率+通胀轮动
利率z=-(美债10Y-18月均值)/18月σ(取负); 上月z>0.4→红利/TLT/QQQ x2, <-0.4→清仓,
债=0.6-红利; 黄金通胀腿三段(2011-12前常量0.1 / 2012-01起lag2>2→0.2 else 0 /
2025-07起>2→0.2 else 0.05)。
关键口径: 通胀/估值匹配边界=该月最后交易日(VLOOKUP语义), 非自然月末。
对应复现版: asset_allocation6_full.py::us_rate_infl_leg (仅完整版)
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from common import AllocData, RATE_Z_HI, RATE_Z_LO
import pandas as pd
import numpy as np

LEG_W = {"红利低波": 0.1, "30年国债总财富": 0.5, "美国20年国债": 0.1,
         "纳斯达克": 0.1, "铜铁矿豆粕": 0.1, "黄金人民币": 0.1}


def run(variant="full"):
    d = AllocData("full")
    mret = d.load_monthly_returns()
    val = d.load_valuation()
    zrate = val["r_cross_us"].dropna()
    infl_s = d.load_us_inflation()["avg"].dropna()

    cols6 = [a for a in mret.columns if a != "货币基金"]
    base = dict(LEG_W)
    mlt = d.month_last_td(mret)
    sig = pd.DataFrame(0.0, index=mret.index, columns=cols6)
    for t in mret.index:
        pm = (pd.Period(t, freq="M") - 1)
        prev_td = mlt.get(pm, pd.NaT)
        zr = np.nan
        if pd.notna(prev_td):
            zr_sub = zrate[zrate.index <= prev_td + pd.offsets.Day(3)]
            zr = zr_sub.iloc[-1] if len(zr_sub) else np.nan
        p2m = (pd.Period(t, freq="M") - 2)
        p2_td = mlt.get(p2m, pd.NaT)
        iv2 = np.nan
        if pd.notna(p2_td):
            sub = infl_s[infl_s.index <= p2_td]
            iv2 = sub.iloc[-1] if len(sub) else np.nan
        iv1 = np.nan
        if pd.notna(prev_td):
            sub1 = infl_s[infl_s.index <= prev_td]
            iv1 = sub1.iloc[-1] if len(sub1) else np.nan
        w = dict(base)
        if not pd.isna(zr):
            if zr > RATE_Z_HI:
                w["红利低波"] = base["红利低波"] * 2
                w["30年国债总财富"] = 0.6 - w["红利低波"]
                w["美国20年国债"] = base["美国20年国债"] * 2
                w["纳斯达克"] = base["纳斯达克"] * 2
            elif zr < RATE_Z_LO:
                w["红利低波"] = 0.0
                w["30年国债总财富"] = 0.6
                w["美国20年国债"] = 0.0
                w["纳斯达克"] = 0.0
        if t < pd.Timestamp("2012-01-01"):
            w["黄金人民币"] = base["黄金人民币"]
        elif t < pd.Timestamp("2025-07-01"):
            w["黄金人民币"] = base["黄金人民币"] * 2 if iv2 > 2 else 0.0
        else:
            w["黄金人民币"] = base["黄金人民币"] * 2 if iv1 > 2 else base["黄金人民币"] * 0.5
        for a in cols6:
            sig.loc[t, a] = w[a]
    port = d.lag_port(sig, mret, cols6)
    WARM_END = pd.Timestamp("2008-12-31")
    for t in mret.index:
        if t <= WARM_END:
            port.loc[t] = sum(base[a] * mret.loc[t, a] for a in cols6)
        else:
            break
    return port, sig


if __name__ == "__main__":
    port, _ = run()
    nav = (1 + port).cumprod()
    print(f"美债利率腿净值: {nav.iloc[-1]:.4f}  (基准=8.2295)")
