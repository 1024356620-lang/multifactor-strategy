# 动态研究复现说明

## 只核对报告数字

在根目录运行 `python -I research/verify_release.py`。标准库脚本读取 results/release/daily.csv 和 summary.csv，核对日期、期数、收益、夏普、回撤、年化双边成交额以及双因子相对同池等权的信息比率。daily.csv 每列为组合净收益，后缀 _trade 是当日买卖金额之和除以前日净值。核验不能证明个股价格或实际成交正确。

净值从 1 开始，逐日乘以 1 加当日净收益。复合年化为期末净值的 4/季度数 次方减 1。夏普按无风险利率为零，用日均净收益除以样本标准差再乘 √252。最大回撤取净值相对含初值的历史峰值的最深跌幅。信息比率对每日策略减等权的差值做同样的均值标准差计算。

## 有数据权限时重建

Python 3.12，依赖见 requirements.txt。在聚宽研究环境分别运行 research/jq_collect.py 和 research/jq_fund.py，使用独立空目录避免误用旧分块。把 PIT500_v2.zip、STYLE500.zip、PITFUND500.zip 放到本地 data 目录。前两份用于核心动态研究，第三份用于财报扩展。使用 results/daily_upgrade/schedule.csv 的固定日期表。重新获取的数据可能修订。原静态样本的缓存不再是动态研究的前置条件。

在本地项目副本执行，重算会更新生成文件。公开对照表保存在 results/release，只有显式传入 --export 才会重建它。

```bash
python research/dynamic_run.py
python research/extension.py liquidity
python research/paired_review.py liquidity
python -I research/turn_sector.py
python research/extension.py fundamental
python research/paired_review.py fundamental
python -I research/five_groups.py
python -I research/five_risk.py
python -I research/construction.py
python -I research/construction_check.py
python -I research/construction_open.py
python -I research/new_signals.py
python -I research/new_signal_test.py
python -I research/earnings_change.py
python -I research/earnings_audit.py
python -I research/roe_walk.py
python -I research/roe_walk_check.py
```

财报可见日设为信号日前一交易日，报告期按上一年同一期匹配。仅有历史成分股快照，新入选股票可能没有同比数据。滚动拟合至少六个已完成季度。原静态和截取 300 股的历史对照另需当时的静态名单和行情，以上命令不重建该部分。

## 发布范围

只发布研究脚本、说明与组合汇总。原始行情、个股信号、目标持仓、个股成交和财报快照留在本地。动态路径的现金与持仓由模拟引擎维护，日成交量、成交额和非一字日线过滤包含事后信息。将开盘条件改为正开盘价和未停牌标记后，六个组合构建方案开发期年化变化均不足一个基点。该敏感性检验仍未还原真实竞价撮合。
