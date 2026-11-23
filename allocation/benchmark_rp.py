# -*- coding: utf-8 -*-
"""基准2: 风险平价族配置(6类资产, 月度再平衡)

两个口径(2026-11-19拆分):
- 反波动率(IVOL): w_i = (1/σ_i)/Σ(1/σ_j)。原Excel作者口径, 不考虑相关性,
  保留作历史对照。weights()/run()默认仍是它(compare_vs_benchmark等下游兼容)。
- 标准风险平价(ERC): 等风险贡献, 考虑资产相关性与协方差矩阵——
  解优化 min Σ_i (RC_i - RC_j)^2 s.t. Σw=1, w≥0, RC_i = w_i(Σw)_i / σ_p。
  ERC权重在窗口内逐月用SLSQP求解; warm期(窗口不足)等权。

数据: 与IVOL同源(AllocData月收益), 窗口默认12月, 上月末权重×本月收益。
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from common import AllocData, stats

import pandas as pd
import numpy as np
from scipy.optimize import minimize

RP_WINDOW = 12   # 波动率/协方差估计窗口(月)


# ---------------- 反波动率(原口径, 保留) ----------------

def weights(mret, window=RP_WINDOW):
    """反波动率权重: w_i = (1/σ_i) / Σ(1/σ_j), 货币基金不参与(余额始终≈0)"""
    cols = [a for a in mret.columns if a != "货币基金"]
    vol = mret[cols].rolling(window).std(ddof=0)
    inv = 1.0 / vol.replace(0, np.nan)
    w = inv.div(inv.sum(axis=1), axis=0)
    w = w.fillna(1.0 / len(cols))     # warm期等权
    return w


def run(variant="full", window=RP_WINDOW):
    """反波动率组合(原Excel作者口径, 兼容旧下游)"""
    d = AllocData(variant)
    mret = d.load_monthly_returns()
    w = weights(mret, window)
    # 上月末权重×本月收益
    port = (w.shift(1) * mret[w.columns]).sum(axis=1)
    warm = window
    base_w = 1.0 / len(w.columns)
    for i in range(min(warm, len(port))):
        t = port.index[i]
        port.iloc[i] = sum(base_w * mret.loc[t, a] for a in w.columns)
    nav = (1 + port).cumprod()
    return port, nav, w


# ---------------- 标准风险平价(ERC, 考虑相关性) ----------------

def _erc_weights(cov):
    """单期ERC权重: 等风险贡献, SLSQP数值解。

    RC_i = w_i * (Σw)_i / σ_p, 目标 min Σ_ij (RC_i - RC_j)^2
    长期约束 Σw=1, w≥0; 解失败时回退反波动率。
    """
    n = cov.shape[0]
    if n == 0:
        return None
    sigma = np.sqrt(np.diag(cov))
    if np.any(sigma <= 0) or np.any(np.isnan(cov)):
        return None
    ivol_w = (1.0 / sigma) / (1.0 / sigma).sum()   # 初值=反波动率

    def risk_contrib(w):
        sp = np.sqrt(w @ cov @ w)
        return w * (cov @ w) / sp

    def obj(w):
        rc = risk_contrib(w)
        return ((rc[:, None] - rc[None, :]) ** 2).sum()

    res = minimize(obj, ivol_w, method="SLSQP",
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
                   bounds=[(0.0, 1.0)] * n,
                   options={"maxiter": 500, "ftol": 1e-16})
    if res.success:
        w = np.clip(res.x, 0, 1)
        return w / w.sum()
    return None


def erc_weights(mret, window=RP_WINDOW):
    """ERC权重面板: 滚动窗口协方差 -> 逐月等风险贡献权重"""
    cols = [a for a in mret.columns if a != "货币基金"]
    X = mret[cols]
    w = pd.DataFrame(np.nan, index=X.index, columns=cols)
    base = np.full(len(cols), 1.0 / len(cols))
    for i in range(len(X)):
        if i < window:
            w.iloc[i] = base
            continue
        cov = X.iloc[i - window:i].cov().values * 12   # 年化协方差
        sol = _erc_weights(cov)
        w.iloc[i] = sol if sol is not None else base
    return w


def run_erc(variant="full", window=RP_WINDOW):
    """标准风险平价(ERC)组合"""
    d = AllocData(variant)
    mret = d.load_monthly_returns()
    w = erc_weights(mret, window)
    port = (w.shift(1) * mret[w.columns]).sum(axis=1)
    for i in range(min(window, len(port))):
        t = port.index[i]
        port.iloc[i] = mret.loc[t, w.columns].mean()
    nav = (1 + port).cumprod()
    return port, nav, w


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    for v in ["base", "full"]:
        port, nav, _ = run(v)
        st = stats(port.to_frame("反波动率")).iloc[0]
        print(f"[{v}] 反波动率: 净值={nav.iloc[-1]:.3f} 年化={st['年化收益']:.3f} "
              f"回撤={st['最大回撤']:.3f} 夏普={st['夏普']:.2f}")
        port2, nav2, w2 = run_erc(v)
        st2 = stats(port2.to_frame("ERC")).iloc[0]
        print(f"[{v}] 标准ERC : 净值={nav2.iloc[-1]:.3f} 年化={st2['年化收益']:.3f} "
              f"回撤={st2['最大回撤']:.3f} 夏普={st2['夏普']:.2f}")
