"""Retrospective robustness checks for the published BTC/ETH rule.

Run with the original hourly research parquet files and Binance minute caches.
The rule is frozen from Milestone 2; this is a sensitivity study, not a new holdout.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

FEATURES = ['past_log_vr15', 'autocorr_1m', 'realized_vol_24h', 'trend_strength',
            'macd_norm', 'market_corr', 'relative_volume', 'taker_buy_share']
SYMBOLS = ['BTCUSDT', 'ETHUSDT']


def metrics(r):
    equity = np.exp(r.cumsum())
    return {'annual_return': np.expm1(r.mean()*8760),
            'return': equity.iloc[-1]-1, 'sharpe': r.mean()/r.std()*np.sqrt(8760),
            'drawdown': (equity/equity.cummax()-1).min()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hourly', type=Path, required=True)
    p.add_argument('--minute', type=Path, required=True)
    p.add_argument('--out', type=Path, default=Path('output/robustness'))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frames = {}
    for s in SYMBOLS:
        f = pd.read_parquet(args.hourly/f'{s}_hourly_research.parquet').sort_index()
        # Hourly aggregates are labeled at interval start. Lag them a full hour
        # so all predictor inputs are available before the target starts.
        f[FEATURES+['momentum_position']] = f[FEATURES+['momentum_position']].shift(1)
        price = np.log(pd.read_parquet(args.minute/f'{s}_1m_2024-01_2025-11.parquet')['close'])
        for delay in [0, 1]:
            start = f.index + pd.Timedelta(minutes=delay)
            end = start + pd.Timedelta(hours=1)
            f[f'ret{delay}'] = price.reindex(end).to_numpy()-price.reindex(start).to_numpy()
        frames[s] = f.dropna(subset=FEATURES+['momentum_position','target_log_vr_24h','ret0','ret1'])

    records = []
    for s, f in frames.items():
        for month in pd.date_range('2025-01-01','2025-11-01',freq='MS',tz='UTC'):
            start = max(month, pd.Timestamp('2025-01-02',tz='UTC'))
            end = min(month+pd.offsets.MonthBegin(), pd.Timestamp('2025-11-29',tz='UTC'))
            # Purge labels that would cross the evaluation boundary.
            train = f.loc[(f.index >= month-pd.DateOffset(months=12)) & (f.index+pd.Timedelta(hours=24)<start)]
            test = f.loc[(f.index>=start)&(f.index<end)]
            scaler = StandardScaler().fit(train[FEATURES])
            model = Ridge(alpha=10).fit(scaler.transform(train[FEATURES]),train['target_log_vr_24h'])
            pred = model.predict(scaler.transform(test[FEATURES]))
            train_pred = model.predict(scaler.transform(train[FEATURES]))
            lo, hi = np.quantile(train_pred,[.6,.7])
            records.append(test[['momentum_position','ret0','ret1','target_log_vr_24h']].assign(symbol=s,pred=pred,lo=lo,hi=hi))
    full = pd.concat(records).sort_index()
    parts = []
    for s, f in full.groupby('symbol'):
        active = False
        pos = []
        for row in f.itertuples():
            active = row.pred >= (row.lo if active else row.hi)
            pos.append(-row.momentum_position*active)
        f = f.assign(position=pos)
        f['turnover'] = f.position.diff().abs().fillna(f.position.abs())
        f['gross'] = f.position*f.ret0
        f['fees'] = f.gross-.0005*f.turnover
        f['spread'] = f.gross-.00055*f.turnover
        f['delay'] = f.position*f.ret1-.00055*f.turnover
        f['long'] = f.position.clip(lower=0)*f.ret1-.00055*f.position.clip(lower=0).diff().abs().fillna(f.position.clip(lower=0))
        f['short'] = f.position.clip(upper=0)*f.ret1-.00055*f.position.clip(upper=0).diff().abs().fillna(f.position.clip(upper=0).abs())
        f['hold'] = f.position.abs().mean()*f.ret1
        parts.append(f)
    full = pd.concat(parts).sort_index()
    portfolio = full.groupby(level=0)[['gross','fees','spread','delay','long','short','hold','ret1','turnover']].mean()
    result = pd.DataFrame({k:metrics(portfolio[k]) for k in ['gross','fees','spread','delay','long','short','hold']}).T
    result.to_csv(args.out/'execution.csv')
    monthly = portfolio.groupby(portfolio.index.strftime('%Y-%m')).apply(lambda f: pd.Series(metrics(f.delay)))
    monthly.to_csv(args.out/'monthly.csv')
    beta = {lag:portfolio.delay.cov(portfolio.ret1.shift(lag))/portfolio.ret1.shift(lag).var() for lag in [0,1,2,24]}
    daily = portfolio.delay.resample('D').sum()
    daily.to_csv(args.out/'daily.csv')
    print(result.round(4).to_string())
    print('Hourly records:',len(portfolio),'Nonoverlapping 24h blocks:',len(daily),'Annual turnover:',portfolio.turnover.mean()*8760)
    print('Lagged market betas:',beta)
    print('Prediction correlation:',full.groupby('symbol').apply(lambda f:f.pred.corr(f.target_log_vr_24h),include_groups=False).to_dict())
    print(monthly.round(4).to_string())


if __name__ == '__main__':
    main()
