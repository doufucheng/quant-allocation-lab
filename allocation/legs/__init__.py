# -*- coding: utf-8 -*-
"""资产配置6资产 · 子模型腿(每模型一文件)
benchmark_fixed/benchmark_rp 为两个基准; 本包为各择时子模型。
全部接口: run(variant) -> (组合月收益Series, 信号DataFrame)
variant: 'base'=基础版8资产 / 'full'=完整版7资产(金丝雀/双动量/经济周期/美债利率仅full)
"""
