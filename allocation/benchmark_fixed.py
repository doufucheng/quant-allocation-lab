# -*- coding: utf-8 -*-
"""基准1: 固定比例配置(买入持有6类资产, 月度再平衡)
Fixed weights from the master allocation spreadsheet (8-asset base / 7-asset full variants).
"""
from common import AllocData, stats

import pandas as pd
import numpy as np

# 基础版8资产 / 完整版7资产(两版前6腿权重一致的口径见各复现版)
FIXED_W_8 = {"红利低波": 0.065, "国证成长100": 0.035, "30年国债总财富": 0.5,
             "美国20年国债": 0.1, "纳斯达克": 0.1, "中信期货商品指数20": 0.1,
             "黄金人民币": 0.1, "货币基金": 0.0}
FIXED_W_7 = {"红利低波": 0.1, "30年国债总财富": 0.5, "美国20年国债": 0.1,
             "纳斯达克": 0.1, "铜铁矿豆粕": 0.1, "黄金人民币": 0.1}


def run(variant="full"):
    d = AllocData(variant)
    mret = d.load_monthly_returns()
    w = pd.Series(FIXED_W_8 if variant == "base" else FIXED_W_7)
    port = (mret[w.index] * w).sum(axis=1)
    nav = (1 + port).cumprod()
    return port, nav


if __name__ == "__main__":
    for v in ["base", "full"]:
        port, nav = run(v)
        print(f"[{v}] 固定比例净值末值: {nav.iloc[-1]:.4f}  (基准: base=5.8433 full=6.7483)")
