# -*- coding: utf-8 -*-
"""子模型腿 · 股债估值(股债差z择时)
z_cn=红利股息率-中债10Y的滚动z, z_us=标普股息率-美债10Y的滚动z;
z>1.2超配(基础版x2 / 完整版2025-09起上月z+0.2), z<-1.2清仓;
完整版2025-08起TLT=0.1常量; 2025-09起AH同月口径。
对应复现版: asset_allocation6.py::valuation_model / asset_allocation6_full.py::valuation_leg
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from common import AllocData, VAL_Z_HI, VAL_Z_LO
import pandas as pd
import numpy as np

BASE_8 = {"红利低波": 0.1, "30年国债总财富": 0.5, "美国20年国债": 0.1,
          "纳斯达克": 0.1, "中信期货商品指数20": 0.1, "黄金人民币": 0.1}
BASE_7 = {"红利低波": 0.1, "30年国债总财富": 0.5, "美国20年国债": 0.1,
          "纳斯达克": 0.1, "铜铁矿豆粕": 0.1, "黄金人民币": 0.1}


def run(variant="full"):
    d = AllocData(variant)
    mret = d.load_monthly_returns()
    val = d.load_valuation()
    z_cn = val["z_csi_div"].dropna()
    z_us = val["z_spx"].dropna()
    cols6 = [a for a in mret.columns if a != "货币基金"]
    base = BASE_8 if variant == "base" else BASE_7
    Q_CONST_START = pd.Timestamp("2025-08-01")
    RULE2_START = pd.Timestamp("2025-09-01")

    mlt = d.month_last_td(mret)
    sig = pd.DataFrame(0.0, index=mret.index, columns=cols6)
    for t in mret.index:
        w = dict(base)
        # z边界口径: base版=自然月末(VLOOKUP月度asof); full版=交易日月末+3天
        if variant == "base":
            me = t + pd.offsets.MonthEnd(0)
        else:
            me = mlt.get(pd.Period(t, freq="M"), t) + pd.offsets.Day(3)
        sub_cn = z_cn[z_cn.index <= me]
        sub_us = z_us[z_us.index <= me]
        if len(sub_cn) and len(sub_us):
            zc, zu = sub_cn.iloc[-1], sub_us.iloc[-1]
            if variant == "full" and t >= RULE2_START:
                pm = mlt.get(pd.Period(t, freq="M") - 1, t) + pd.offsets.Day(3)
                pc = z_cn[z_cn.index <= pm]
                zc_prev = pc.iloc[-1] if len(pc) else zc
                if zc_prev > VAL_Z_HI:
                    w["红利低波"] = base["红利低波"] + 0.2
                    w["30年国债总财富"] = 0.6 - w["红利低波"]
                elif zc_prev < VAL_Z_LO:
                    w["红利低波"] = 0.0
                    w["30年国债总财富"] = 0.6
            else:
                # 两版共用: 2025-09起红利低波用上月z+0.2; 之前当月z x2
                if t >= RULE2_START:
                    pm2 = t - pd.offsets.MonthEnd(1) if variant == "base" else \
                          mlt.get(pd.Period(t, freq="M") - 1, t) + pd.offsets.Day(3)
                    pc = z_cn[z_cn.index <= pm2]
                    zc_prev = pc.iloc[-1] if len(pc) else zc
                    if zc_prev > VAL_Z_HI:
                        w["红利低波"] = base["红利低波"] + 0.2
                        w["30年国债总财富"] = 0.6 - w["红利低波"]
                    elif zc_prev < VAL_Z_LO:
                        w["红利低波"] = 0.0
                        w["30年国债总财富"] = 0.6
                elif zc > VAL_Z_HI:
                    w["红利低波"] = base["红利低波"] * 2
                    w["30年国债总财富"] = 0.6 - w["红利低波"]
                elif zc < VAL_Z_LO:
                    w["红利低波"] = 0.0
                    w["30年国债总财富"] = 0.6
        q_const = (t >= Q_CONST_START)   # 两版2025-08起TLT均改0.1常量
        us_key = "纳斯达克"
        if us_key in w and len(sub_us):    # 两版都有纳指腿
            if zu > VAL_Z_HI:
                w[us_key] = base[us_key] * 2
                w["美国20年国债"] = base["美国20年国债"] if q_const else 0.2 - w[us_key]
            elif zu < VAL_Z_LO:
                w[us_key] = 0.0
                w["美国20年国债"] = base["美国20年国债"] if q_const else 0.2
        for a in cols6:
            sig.loc[t, a] = w.get(a, 0.0)
    port = d.lag_port(sig, mret, cols6)
    # warm期与过渡月: 两版z首可用时点不同(VLOOKUP返回0的行 vs z列首值)
    # base版: 2006-06首信号月(消费空信号)→货币, 之前固定权重
    # full版: 同口径(2006-06货币, 之前固定)
    WARM_END = pd.Timestamp("2006-05-31")
    for t in mret.index:
        if t <= WARM_END:
            port.loc[t] = sum(base.get(a, 0.0) * mret.loc[t, a] for a in cols6)
        else:
            break
    t_trans = pd.Timestamp("2006-06-30")
    if t_trans in port.index:
        port.loc[t_trans] = mret.loc[t_trans, "货币基金"]
    # 两版2025-09起同月口径(作者AH公式改动)
    port_same = (sig[cols6] * mret[cols6]).sum(axis=1) / sig[cols6].sum(axis=1).replace(0, np.nan)
    port_same = port_same.fillna(mret["货币基金"])
    mask = port.index >= RULE2_START
    port[mask] = port_same[mask]
    return port, sig


if __name__ == "__main__":
    for v in ["base", "full"]:
        port, _ = run(v)
        nav = (1 + port).cumprod()
        ref = 6.9159 if v == "base" else 8.1945
        print(f"[{v}] 估值腿净值: {nav.iloc[-1]:.4f}  (基准={ref})")
