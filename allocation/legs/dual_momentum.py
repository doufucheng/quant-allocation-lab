# -*- coding: utf-8 -*-
"""子模型腿 · 双动量(6月sharpe前二且>0)
对应复现版: asset_allocation6_full.py::dual_mom_leg (仅完整版7资产)
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from common import AllocData, MOM_WINDOW
import pandas as pd
import numpy as np

LEG_W = {"红利低波": 0.1, "30年国债总财富": 0.5, "美国20年国债": 0.1,
         "纳斯达克": 0.1, "铜铁矿豆粕": 0.1, "黄金人民币": 0.1}


def run(variant="full"):
    d = AllocData("full")
    mret = d.load_monthly_returns()
    cols6 = [a for a in mret.columns if a != "货币基金"]
    sh = d.sharpe6(mret)
    rank = sh.rank(axis=1, ascending=True)
    sig = pd.DataFrame(0.0, index=mret.index, columns=cols6)
    for a in cols6:
        sig[a] = np.where((rank[a] >= 5) & (sh[a] > 0), LEG_W[a], 0.0)
    port = d.lag_port(sig, mret, cols6)
    for i in range(min(MOM_WINDOW, len(port))):
        t = port.index[i]
        port.iloc[i] = sum(LEG_W[a] * mret.loc[t, a] for a in cols6)
    return port, sig


if __name__ == "__main__":
    port, _ = run()
    nav = (1 + port).cumprod()
    print(f"双动量腿净值: {nav.iloc[-1]:.4f}  (基准=17.3234)")
