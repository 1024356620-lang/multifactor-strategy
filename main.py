# main.py
import os
import pandas as pd
import numpy as np
from config import (
    MIN_STOCKS_PER_PERIOD, TRANSACTION_COST, FACTOR_COLS,
    FACTOR_WEIGHTS, PERIODS_PER_YEAR, TRAIN_START, TRAIN_END, VALID_START, VALID_END,
    LEDGER_DIR, RUN_BASELINE)
from data_loader import load_all_data
from factor_calc import build_cross_section
from preprocess import preprocess_factors
from ic_analysis import calc_ic, summarize_ic
from backtest import calc_period_return
from src.signal.combine import composite_score
from src.backtest.metrics import performance_summary
from src.evaluation.layered import layered_returns, single_factor_layered, check_monotonic
from fundamental import load_fundamentals
from valuation import calc_valuation_factors
from industry import load_industry, neutralize_by_industry
from ledger import Ledger
from anomaly import classify_symbol, summarize as anomaly_summary
from config import RUN_BASELINE, STATUS_FILLED

# ========== 实验开关 ==========
DIAG_MODE = False                # 是否开启单因子分层及极端值诊断
RUN_PHASE = 'all'                # 运行阶段：'train', 'valid', 'all'
USE_INDUSTRY_NEUTRAL = False     # 行业中性化（实测削弱 alpha，默认关闭）

os.makedirs('results', exist_ok=True)
ledger = Ledger()

def diagnose_g5(factor_processed, scored_df, future_rets):
    """诊断最高分位组（G5）表现异常的归因工具"""
    print("\n" + "-" * 50)
    print("G5 倒挂诊断")
    print("-" * 50)

    df = factor_processed.copy()
    df['score'] = composite_score(df)
    df['future_ret'] = df['symbol'].map(future_rets)
    df = df.dropna(subset=['future_ret'])
    
    if len(df) < 25:
        print("  样本不足，跳过")
        return

    df['group'] = pd.qcut(
        df['score'].rank(method='first'), 5,
        labels=[f'G{i+1}' for i in range(5)]
    )
    factor_mean = df.groupby('group')[FACTOR_COLS].mean()
    print("\n各分组因子均值：")
    print(factor_mean.to_string())

    g5 = df[df['group'] == 'G5']
    print(f"\nG5 收益分布（n={len(g5)}）：")
    print(f"  均值: {g5['future_ret'].mean():.4f}")
    print(f"  中位数: {g5['future_ret'].median():.4f}")
    print(f"  标准差: {g5['future_ret'].std():.4f}")

    worst = g5.nsmallest(5, 'future_ret')[['symbol', 'future_ret'] + FACTOR_COLS]
    print(f"\nG5 中收益最差的 5 只：")
    print(worst.to_string(index=False))


def main():
    # 1. 基础数据与依赖加载
    klines = load_all_data(force_refresh=False)
    print(f"股票数: {len(klines)}")

    industry_df = None
    if USE_INDUSTRY_NEUTRAL:
        print("\n加载行业分类...")
        try:
            industry_df = load_industry(force_refresh=False)
            print(f"行业数: {industry_df['industry'].nunique()}")
        except Exception as e:
            print(f"行业分类加载失败: {e}，跳过中性化")
    else:
        print("\n行业中性化已关闭（USE_INDUSTRY_NEUTRAL=False）")

    print("\n加载基本面数据...")
    try:
        fin_df = load_fundamentals(klines, force_refresh=False)
    except Exception as e:
        print(f"基本面加载失败: {e}，将只使用量价因子")
        fin_df = pd.DataFrame()

    if fin_df.empty:
        print("警告: 基本面数据为空")
    else:
        print(f"基本面数据行数: {len(fin_df)}")

    # 2. 生成统一交易日历和调仓区间
    all_dates = sorted(set().union(*[set(df['date']) for df in klines.values()]))
    all_dates = pd.to_datetime(all_dates)
    quarter_groups = pd.Series(all_dates).dt.to_period('Q')
    
    signal_dates = [
        all_dates[quarter_groups[quarter_groups == p].index[0]]
        for p in quarter_groups.drop_duplicates()
    ]
    signal_dates = [d for d in signal_dates if d < all_dates[-1]]

    # 构建持仓区间
    intervals = []
    for i, sig_date in enumerate(signal_dates):
        # 判断是不是最后一个信号日
        if i == len(signal_dates) - 1:
            # 最后一个信号日，退市日取数据里的最后一天
            next_sig_date = all_dates[-1]
        else:
            next_sig_date = signal_dates[i+1]
        
        future_dates = all_dates[all_dates > sig_date]
        if len(future_dates) == 0:
            continue
        entry_date = future_dates[0]
        
        # 用信号日来判断归属
        phase = 'all'
        if pd.to_datetime(TRAIN_START) <= sig_date <= pd.to_datetime(TRAIN_END):
            phase = 'train'
        elif pd.to_datetime(VALID_START) <= sig_date <= pd.to_datetime(VALID_END):
            phase = 'valid'
            
        intervals.append({
            'signal_date': sig_date,
            'entry_date': entry_date,
            'exit_date': next_sig_date,
            'phase': phase
        })

    if RUN_PHASE in ['train', 'valid']:
        intervals = [x for x in intervals if x['phase'] == RUN_PHASE]
        print(f"*** 当前处于：{RUN_PHASE.upper()} 阶段 ***")
    else:
        print(f"*** 当前处于：全样本期 ***")
        
    print(f"调仓次数: {len(intervals)}")

    # 3. 核心回测循环
    ic_records, ls_records, layer_records, single_factor_records = [], [], [], []
    nav_gross, nav_net = [1.0], [1.0]
    
    first_valid_done = False
    diag_done = False

    for interval in intervals:
        rb_date = interval['signal_date']
        entry_date = interval['entry_date']
        exit_date = interval['exit_date']

        factor_df = build_cross_section(klines, rb_date)
        if factor_df is None or len(factor_df) < MIN_STOCKS_PER_PERIOD:
            continue

        if not fin_df.empty:
            val_df = calc_valuation_factors(klines, fin_df, rb_date)
            if not val_df.empty:
                factor_df = factor_df.merge(val_df, on='symbol', how='left')
            else:
                factor_df['EP'] = 0.0
        else:
            factor_df['EP'] = 0.0

        if 'EP' not in factor_df.columns:
            factor_df['EP'] = 0.0
        factor_df['EP'] = factor_df['EP'].fillna(factor_df['EP'].median())

        factor_processed = preprocess_factors(factor_df)
        if factor_processed is None or factor_processed.empty:
            continue

        if USE_INDUSTRY_NEUTRAL and industry_df is not None:
            factor_processed = neutralize_by_industry(
                factor_processed, industry_df, FACTOR_COLS
            )

        future_rets = calc_period_return(klines, rb_date, entry_date, exit_date)

        scored = factor_processed.copy()
        scored['score'] = composite_score(scored)
        scored = scored.sort_values('score', ascending=False)
        n = max(1, int(len(scored) * 0.25))
        long_symbols = scored.head(n)['symbol'].tolist()
        short_symbols = scored.tail(n)['symbol'].tolist()

        # 账本打点
        weights = {}
        for s in long_symbols:  weights[s] = 1.0 / n
        for s in short_symbols: weights[s] = -1.0 / n
        prices_entry, prices_exit, status_map = {}, {}, {}
        for sym in long_symbols + short_symbols:
            df = klines.get(sym)
            if df is None:
                status_map[sym] = "data_error"; continue
            entry_row = df[df['date'] == entry_date]
            entry_row = entry_row.iloc[0] if not entry_row.empty else None
            exit_sub = df[(df['date'] >= entry_date) & (df['date'] <= exit_date)]
            valid_closes = exit_sub['close'].dropna()
            valid_closes = valid_closes[valid_closes > 0]
            prices_entry[sym] = entry_row['open'] if entry_row is not None else float('nan')
            prices_exit[sym] = valid_closes.iloc[-1] if len(valid_closes) else float('nan')
            status_map[sym] = classify_symbol(entry_row, valid_closes, future_rets.get(sym))
        ledger.record_period(rb_date, entry_date, exit_date,
                             long_symbols, short_symbols, weights,
                             prices_entry, prices_exit, future_rets, status_map)
        
        # IC 计算
        temp = factor_processed.copy()
        temp['future_ret'] = temp['symbol'].map(future_rets)
        valid = temp.dropna(subset=['future_ret'])
        
        if len(valid) >= MIN_STOCKS_PER_PERIOD:
            if not first_valid_done:
                first_valid_done = True
                print(f"\n第一期有效 @ 信号日 {rb_date.date()} / 入场日 {entry_date.date()}, 有效样本数 {len(valid)}")

            ic_dict = calc_ic(valid)
            ic_dict['date'] = rb_date
            ic_records.append(ic_dict)

        # 选股
        scored = factor_processed.copy()
        scored['score'] = composite_score(scored)
        scored = scored.sort_values('score', ascending=False)
        n = max(1, int(len(scored) * 0.25))
        
        long_symbols = scored.head(n)['symbol'].tolist()
        short_symbols = scored.tail(n)['symbol'].tolist()
        
        # 获取收益（不 dropna，区分 NaN 原因）
        long_rets = scored[scored['symbol'].isin(long_symbols)]['symbol'].map(future_rets)
        short_rets = scored[scored['symbol'].isin(short_symbols)]['symbol'].map(future_rets)
        
        # 如果某只股票在 entry_date 停牌（NaN），则该部分资金留作现金
        long_ret = long_rets.fillna(0).mean()
        short_ret = short_rets.fillna(0).mean()
            
        ls_gross = long_ret - short_ret
        ls_net = ls_gross - 2 * TRANSACTION_COST

        ls_records.append({
            'date': rb_date, 'long': long_ret, 'short': short_ret,
            'ls_gross': ls_gross, 'ls_net': ls_net
        })
        nav_gross.append(nav_gross[-1] * (1 + ls_gross))
        nav_net.append(nav_net[-1] * (1 + ls_net))

        # 分层评估
        layer = layered_returns(factor_processed, future_rets, n_groups=5)
        if layer is not None:
            layer_dict = layer.to_dict()
            layer_dict['date'] = rb_date
            layer_records.append(layer_dict)

        # 诊断模式
        if DIAG_MODE:
            sf = single_factor_layered(factor_processed, future_rets, n_groups=5)
            if not sf.empty:
                sf = sf.reset_index().rename(columns={'index': 'factor'})
                sf['date'] = rb_date
                single_factor_records.append(sf)

            if not diag_done and len(scored) >= 25:
                diag_done = True
                diagnose_g5(factor_processed, scored, future_rets)

        if (i + 1) % 10 == 0:
            print(f"  已完成 {i+1}/{len(intervals)} 期")

    # 4. 结果汇总与导出
    print("\n" + "=" * 50)
    print("因子 IC 汇总")
    print("=" * 50)
    ic_summary = summarize_ic(ic_records)
    if not ic_summary.empty:
        print(ic_summary.to_string(index=False))
        ic_summary.to_csv('results/ic_summary.csv', index=False)

    print("\n" + "=" * 50)
    print("分层回测（G1=打分最低，G5=打分最高）")
    print("=" * 50)
    if layer_records:
        layer_df = pd.DataFrame(layer_records).set_index('date')
        layer_mean = layer_df.mean()
        print(layer_mean.to_string())
        print(f"\n  G5 - G1: {layer_mean.get('G5', 0) - layer_mean.get('G1', 0):.4%}")
        g_cols = [f'G{i+1}' for i in range(5)]
        vals = [layer_mean.get(c, np.nan) for c in g_cols]
        if all(pd.notna(v) for v in vals):
            print(f"  单调性: {check_monotonic(layer_mean)}")
        layer_df.to_csv('results/layered_returns.csv')

    if DIAG_MODE and single_factor_records:
        print("\n" + "=" * 50)
        print("单因子分层回测（每个因子单独分组）")
        print("=" * 50)
        sf_df = pd.concat(single_factor_records, ignore_index=True)
        sf_mean = sf_df.groupby('factor')[[f'G{i+1}' for i in range(5)]].mean()
        print(sf_mean.to_string())

        print("\n各因子单调性：")
        for factor in sf_mean.index:
            mono = check_monotonic(sf_mean.loc[factor])
            spread = sf_mean.loc[factor, 'G5'] - sf_mean.loc[factor, 'G1']
            print(f"  {factor:12s}: {mono:6s}  G5-G1 = {spread:+.4f}")

        sf_df.to_csv('results/single_factor_layered.csv', index=False)

    print("\n" + "=" * 50)
    print("多空组合绩效")
    print("=" * 50)
    ledger.dump()
    print("\n异常统计：")
    print(anomaly_summary(f"{LEDGER_DIR}/holdings.csv").to_string(index=False))

    if RUN_BASELINE:
        from baseline import save_result, compare
        # 这里需要你把"跑一次回测"封装成函数；当前 main() 是脚本式，建议先手动跑
        print("基线实验需手动切换 FACTOR_WEIGHTS 后重跑 main.py")
    if ls_records:
        ls_df = pd.DataFrame(ls_records).set_index('date')
        print("\n【毛收益】")
        for k, v in performance_summary(nav_gross, ls_df['ls_gross']).items():
            print(f"  {k}: {v}")
        print("\n【净收益】")
        for k, v in performance_summary(nav_net, ls_df['ls_net']).items():
            print(f"  {k}: {v}")
        print(f"\n成本侵蚀: 毛 {nav_gross[-1]-1:.2%} → 净 {nav_net[-1]-1:.2%}")
        
        ls_df.to_csv('results/long_short.csv')
        pd.Series(nav_gross, name='nav_gross').to_csv('results/nav_gross.csv', index=False)
        pd.Series(nav_net, name='nav_net').to_csv('results/nav_net.csv', index=False)
        print("\n结果已保存到 results/")


if __name__ == '__main__':
    main()