# -*- coding: utf-8 -*-
"""子模型腿 · 经济周期轮动(六周期stage映射持仓)
红利低波∈{1,2,3}, 30年债∈{4,5,6}, TLT/QQQ常开, 商品篮∈{2,3,4}, 黄金∈{1,5,6};
2007-04前(无stage)固定权重。
对应复现版: asset_allocation6_full.py::econ_cycle_leg (仅完整版)
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from common import AllocData
import pandas as pd
import numpy as np

LEG_W = {"红利低波": 0.1, "30年国债总财富": 0.5, "美国20年国债": 0.1,
         "纳斯达克": 0.1, "铜铁矿豆粕": 0.1, "黄金人民币": 0.1}


def run(variant="full"):
    d = AllocData("full")
    mret = d.load_monthly_returns()
    ec = d.load_econ_cycle()
    stage = ec["stage"]
    cols6 = [a for a in mret.columns if a != "货币基金"]
    sig = pd.DataFrame(np.nan, index=mret.index, columns=cols6)

    def _asof(t):
        sub = stage[stage.index <= t + pd.offsets.MonthEnd(0)]
        return sub.iloc[-1] if len(sub) else np.nan

    for t in mret.index:
        st = _asof(t)
        if pd.isna(st):
            continue
        st = int(st)
        sig.loc[t, "红利低波"] = 1.0 if st in (1, 2, 3) else 0.0
        sig.loc[t, "30年国债总财富"] = 0.0 if st in (1, 2, 3) else 1.0
        sig.loc[t, "美国20年国债"] = 1.0
        sig.loc[t, "纳斯达克"] = 1.0
        sig.loc[t, "铜铁矿豆粕"] = 1.0 if st in (2, 3, 4) else 0.0
        sig.loc[t, "黄金人民币"] = 1.0 if st in (1, 5, 6) else 0.0
    sigw = sig.copy()
    for a in cols6:
        sigw[a] = sig[a] * LEG_W[a]
    port = d.lag_port(sigw, mret, cols6)
    first_sig = sig["红利低波"].dropna().index[0]
    i_fs = port.index.get_loc(first_sig)
    for i in range(i_fs):
        t = port.index[i]
        port.iloc[i] = sum(LEG_W[a] * mret.loc[t, a] for a in cols6)
    port.loc[first_sig] = mret.loc[first_sig, "货币基金"]
    return port, sig


if __name__ == "__main__":
    port, _ = run()
    nav = (1 + port).cumprod()
    print(f"经济周期腿净值: {nav.iloc[-1]:.4f}  (基准=16.2088)")
