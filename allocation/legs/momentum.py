# -*- coding: utf-8 -*-
"""子模型腿 · 动量(6月sharpe>0持有)
对应复现版: asset_allocation6.py::momentum_model / asset_allocation6_full.py::momentum_leg
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from common import AllocData, MOM_WINDOW

import pandas as pd
import numpy as np

# 腿内配置权重(两版统一: 红利低波0.05(基础版)/0.1(完整版)差异见复现版)
LEG_W_8 = {"红利低波": 0.05, "国证成长100": 0.05, "30年国债总财富": 0.5,
           "美国20年国债": 0.1, "纳斯达克": 0.1, "中信期货商品指数20": 0.1,
           "黄金人民币": 0.1}
LEG_W_7 = {"红利低波": 0.1, "30年国债总财富": 0.5, "美国20年国债": 0.1,
           "纳斯达克": 0.1, "铜铁矿豆粕": 0.1, "黄金人民币": 0.1}


def run(variant="full"):
    """返回 (组合月收益, 信号DataFrame)
    base版: 清仓资产权重→货币基金(sig含货币列, SUMPRODUCT含现金) — Excel AO列口径
    full版: SUMPRODUCT/权重和归一(lag_port) — Excel AL列口径"""
    d = AllocData(variant)
    mret = d.load_monthly_returns()
    cols6 = [a for a in mret.columns if a != "货币基金"]
    leg_w = LEG_W_8 if variant == "base" else LEG_W_7
    sh = d.sharpe6(mret)
    sig = pd.DataFrame(0.0, index=mret.index, columns=cols6)
    for a in cols6:
        sig[a] = np.where((sh[a] > 0) & sh[a].notna(), leg_w[a], 0.0)
    if variant == "base":
        # 基础版: 空仓部分持货币(AO=SUMPRODUCT(U:AB含货币列))
        sig2 = sig.copy()
        sig2["货币基金"] = (1.0 - sig[cols6].sum(axis=1)).clip(lower=0)
        port = (sig2.shift(1) * mret[sig2.columns]).sum(axis=1)
    else:
        port = d.lag_port(sig, mret, cols6)
    for i in range(min(MOM_WINDOW, len(port))):
        t = port.index[i]
        port.iloc[i] = sum(leg_w[a] * mret.loc[t, a] for a in cols6)
    return port, sig


if __name__ == "__main__":
    for v in ["base", "full"]:
        port, _ = run(v)
        nav = (1 + port).cumprod()
        ref = 6.0309 if v == "base" else 11.9103
        print(f"[{v}] 动量腿净值: {nav.iloc[-1]:.4f}  (基准={ref})")
