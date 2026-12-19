# 中证500多因子研究：因子消融与差额调仓

基于300只静态样本构建反转、均线与低波动因子，合并两因子子组合和低波动子组合，重点研究**相同调仓日期下，跨期差额调仓相对全额开平仓的成本与收益差异**。当前版本已实现日频现金、持仓、交易费用及独立账本核验。

## 与简历对应的主要结果

历史开发期：2020Q2—2025Q3，共22季度；单边成本0.25%。下表两种执行方式使用同一目标信号和同一调仓日期，均跨季度持仓到下一次调仓。

| 方案 | 年化收益（季度跨度口径） | 年化双边交易额/净值 |
|---|---:|---:|
| 全额开平仓 `full_rebuild` | 17.32% | 7.94585倍 |
| **跨期差额调仓 `delta`** | **18.37%** | **4.37104倍** |

换手下降 **45.0%**，年化提高约1.06个百分点；差额组合日频夏普 **1.022**，日频最大回撤 **26.79%**。换手是买卖绝对成交额按交易前净值归一后的年化双边口径，不是简单持仓数量变化。

## 基准与历史复核同时展示

| 区间与指标 | 50/50组合，差额调仓 | 同口径股票池等权，差额调仓 |
|---|---:|---:|
| 2020Q2—2025Q3 年化 | 18.37% | 18.70% |
| 2025Q4—2026Q3 累计收益 | 6.97% | 2.12% |

**执行优化有效不等于因子组合始终跑赢等权。**开发期组合未超过同口径等权；后续区间仅4季度，且已被观察，不构成新的盲测或稳定Alpha证据。两个区间各自以现金1独立起算。

旧版15.36%年化、0.978季度夏普和15.12%季度采样回撤只属于旧模型。尤其不能把季度末回撤与当前日频回撤直接比较。[历史说明](README_legacy.md)保留供追溯。

## 规则、执行与边界

- 静态样本来自原中证500快照按代码排序截取300只；没有补齐历史成分股，存在存续偏差，不是历史时点全量中证500。
- 原反转（20日）、均线比率（5/20日）、低波动（60日）定义及截面处理不变。两因子评分前25%等权、低波动前25%等权，两个子组合各50%，重叠股票权重相加。
- 每季度首个交易日收盘信号，下一交易日开盘执行。差额调仓只卖超配、买不足；无行业约束，不使用杠杆，费用由现金承担。
- 成交条件使用正价格、正成交量/金额、非一字日K线等保守代理，包含事后日线信息，**不是精确的开盘涨跌停排队模拟**。受阻卖出保留持仓，受阻买入留现金，缺报价按此前报价估值。
- 年化收益主口径为`终值^(4/季度数)-1`；日频夏普按√252、无风险利率0；日频回撤包含初始净值1。另存252交易日年化，勿与简历18.37%混用。
- 不把季度边界持仓及不同成交价造成的收益变化全部归因于手续费；[修订归因表](results/daily_upgrade/change_attribution.csv)分开列示。期末尝试清仓，不能成交的持仓继续估值。

## 查看与核验公开结果

```bash
python project.py report
python project.py verify
```

仅需Python标准库，不联网或加载行情，重算公开组合日收益、日频风险指标、简历数字和45.0%换手改善；这是发布结果核验，不替代完整原始数据复现。

- [当前日收益](results/current/daily.csv) / [简历对应汇总](results/current/summary.csv)
- [全部方案和成本汇总](results/daily_upgrade/summary.csv) / [季度收益](results/daily_upgrade/quarterly_returns.csv)
- [零成本执行比较](results/daily_upgrade/zero_cost_execution_comparison.csv) / [40组历史账本核验记录](results/daily_upgrade/verification.json)
- [固定研究协议](research/protocol.json)

## 完整重跑

Python3.12，`pip install -r requirements.txt`；自行提供原静态300只样本的 `data/klines.pkl`，它是 `symbol -> pandas.DataFrame`，每个表包括升序且无重复的 `date, open, high, low, close, volume, amount` 等原始因子所需字段。只加载自己信任的数据。数据哈希见 `research/source_snapshot.json`；行情不随仓库公开。

```bash
python research/signals.py
python research/run_daily_upgrade.py
python research/verify_daily_upgrade.py
python research/test_daily_engine.py
```

生成目标、日频结果及完整交易账本后再执行全链路核验。`daily_nav.py`是当前日频引擎兼容入口，旧实现保留在`research/legacy_daily_nav.py.txt`；`run_experiments_dev.py`和`run_frozen_test.py`仅复现旧版，不能生成当前18.37%结果。新下载行情或新成分股快照不保证复现原数值。[数据与发布范围](docs/DATA_POLICY.md)。
