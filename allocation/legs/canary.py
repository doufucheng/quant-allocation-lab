# -*- coding: utf-8 -*-
"""子模型腿 · 金丝雀动量
金丝雀指标=近6月(MSCI新兴>0)+(30年债>0)记0/1/2; 债券类不受调制,
风险资产 O=2全额/O=1半仓/O=0清仓(且自身sharpe>0)。
对应复现版: asset_allocation6_full.py::canary_leg (仅完整版7资产)
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from common import AllocData, MOM_WINDOW
import pandas as pd
import numpy as np

LEG_W = {"红利低波": 0.1, "30年国债总财富": 0.5, "美国20年国债": 0.1,
         "纳斯达克": 0.1, "铜铁矿豆粕": 0.1, "黄金人民币": 0.1}


def canary_score(mret):
    seed = pd.read_parquet(AllocData("full").data_path / "month_ret_seed.pq")
    seed.index = pd.to_datetime(seed.index)
    em = seed["MSCI新兴市场指数|891800.MI"].reindex(mret.index)
    bond = mret["30年国债总财富"]
    return ((em.rolling(6).sum() > 0).astype(int)
            + (bond.rolling(6).sum() > 0).astype(int))


def run(variant="full"):
    d = AllocData("full")
    mret = d.load_monthly_returns()
    score = canary_score(mret)
    cols6 = [a for a in mret.columns if a != "货币基金"]
    sh = d.sharpe6(mret)
    sig = pd.DataFrame(0.0, index=mret.index, columns=cols6)
    for t in mret.index:
        s = score.loc[t]
        for a in cols6:
            hold = (sh.loc[t, a] > 0) if not pd.isna(sh.loc[t, a]) else False
            base = LEG_W[a]
            if a in ("30年国债总财富", "美国20年国债"):
                sig.loc[t, a] = base if hold else 0.0
            else:
                mult = 1.0 if pd.isna(s) else (1.0 if s == 2 else 0.5 if s == 1 else 0.0)
                sig.loc[t, a] = (base if hold else 0.0) * mult
    port = d.lag_port(sig, mret, cols6)
    for i in range(min(MOM_WINDOW, len(port))):
        t = port.index[i]
        port.iloc[i] = sum(LEG_W[a] * mret.loc[t, a] for a in cols6)
    return port, sig


if __name__ == "__main__":
    port, _ = run()
    nav = (1 + port).cumprod()
    print(f"金丝雀腿净值: {nav.iloc[-1]:.4f}  (基准=11.2555)")
