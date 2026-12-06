"""Compare fixed, multinomial-logit and XGBoost three-state HMM transitions.

Requires xgboost plus the dependencies of hmm_three_state_logit.py.
Gaussian emissions, training windows, directional labels, latency and trading
policy are matched. The 2025 evaluation is retrospective.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from hmm_three_state_logit import (OBS, COV, K, COST, load, fit_hmm,
                                   fit_logit, dynamic, emissions, forward)


def fit_xgboost(z, xi):
    """Training-only posterior transition counts as fractional class weights."""
    X = np.repeat(z[:-1], K, axis=0)
    y = np.tile(np.arange(K), len(z)-1)
    models = []
    for i in range(K):
        model = XGBClassifier(objective='multi:softprob', num_class=K,
                              n_estimators=100, max_depth=3, learning_rate=.05,
                              min_child_weight=10, reg_lambda=5, random_state=890,
                              tree_method='hist', n_jobs=1, verbosity=0)
        model.fit(X, y, sample_weight=xi[:, i, :].reshape(-1)+1e-10)
        models.append(model)
    return models


def run(args):
    records, fitted = [], []
    for symbol in ['BTCUSDT', 'ETHUSDT']:
        f = load(args, symbol)
        for month in pd.date_range('2025-01-01', '2025-11-01', freq='MS', tz='UTC'):
            start = max(month, pd.Timestamp('2025-01-02', tz='UTC'))
            end = min(month+pd.offsets.MonthBegin(), pd.Timestamp('2025-11-29', tz='UTC'))
            train = f.loc[(f.index >= month-pd.DateOffset(months=12)) &
                          (f.index+pd.Timedelta(hours=24) < start)]
            test = f.loc[(f.index >= start) & (f.index < end)]
            gap = f.loc[(f.index > train.index[-1]) & (f.index < start)]
            obs = StandardScaler().fit(train[OBS]); cov = StandardScaler().fit(train[COV])
            x, z = obs.transform(train[OBS]), cov.transform(train[COV])
            mu, var, t, pi, xi = fit_hmm(x)
            logit, boosted = fit_logit(z, xi), fit_xgboost(z, xi)
            order = np.argsort(mu[:, 0]); raw = obs.inverse_transform(mu)[:, 0]
            fitted.append(dict(symbol=symbol, month=str(month.date()),
                               bear_mean=raw[order[0]], neutral_mean=raw[order[1]], bull_mean=raw[order[2]]))
            combined = pd.concat([train, gap, test]); xx, zz = obs.transform(combined[OBS]), cov.transform(combined[COV])
            e, shift = emissions(xx, mu, var)
            row = test[['ret', 'next_trend24', 'trend24']].copy(); row['symbol'] = symbol
            for name, tt in [('fixed', np.broadcast_to(t, (len(xx), K, K))),
                             ('logit', dynamic(logit, zz)), ('xgboost', dynamic(boosted, zz))]:
                assert np.allclose(tt.sum(2), 1, atol=1e-6)
                a, scale, _ = forward(e, tt, pi)
                p = np.einsum('ni,nij->nj', a, tt)[-len(test):, order]
                p /= p.sum(1, keepdims=True)
                for j, label in enumerate(['bear', 'neutral', 'bull']):
                    row[f'{name}_{label}'] = p[:, j]
                row[f'{name}_loglik'] = np.log(scale[-len(test):])+shift[-len(test):]-np.log(obs.scale_).sum()
                row[f'{name}_pos'] = np.where(p[:, 2]-p[:, 0] > .2, 1., np.where(p[:, 0]-p[:, 2] > .2, -1., 0.))
            records.append(row); print(symbol, month.date(), flush=True)
    r = pd.concat(records).sort_index()
    r.to_csv(args.out/'probabilities.csv'); pd.DataFrame(fitted).to_csv(args.out/'states.csv', index=False)
    rows, portfolios = [], {}
    for name in ['fixed', 'logit', 'xgboost', 'hold']:
        legs = []
        for _, f in r.groupby('symbol'):
            p = f[f'{name}_pos'] if name != 'hold' else pd.Series(1., index=f.index)
            t = p.diff().abs().fillna(p.abs()); legs.append(pd.DataFrame({'gross': p*f.ret, 'turnover': t}))
        q = pd.concat(legs).groupby(level=0).mean(); q['net'] = q.gross-COST*q.turnover
        portfolios[name] = q
        eq = np.exp(np.r_[0, q.net.cumsum()])
        rows.append(dict(model=name,total_return=eq[-1]-1,gross_return=np.expm1(q.gross.sum()),
                         sharpe=q.net.mean()/q.net.std()*np.sqrt(8760),drawdown=(eq/np.maximum.accumulate(eq)-1).min(),
                         annual_turnover=q.turnover.mean()*8760,
                         mean_log_density=r[f'{name}_loglik'].mean() if name!='hold' else np.nan))
    table = pd.DataFrame(rows); table.to_csv(args.out/'comparison.csv', index=False)
    actual = np.where(r.next_trend24 < -.01, 0, np.where(r.next_trend24 > .01, 2, 1))
    persistence = np.where(r.trend24 < -.01, 0, np.where(r.trend24 > .01, 2, 1))
    scores = []
    for name in ['fixed', 'logit', 'xgboost', 'persistence_proxy']:
        p = r[[f'{name}_{k}' for k in ['bear', 'neutral', 'bull']]].to_numpy() if name != 'persistence_proxy' else np.eye(K)[persistence]
        assert np.allclose(p.sum(1), 1)
        scores.append(dict(model=name, proxy_accuracy=(p.argmax(1)==actual).mean(),
                           proxy_brier=((p-np.eye(K)[actual])**2).sum(1).mean()))
    scores = pd.DataFrame(scores); scores.to_csv(args.out/'proxy_scores.csv', index=False)
    monthly = pd.DataFrame({n: np.expm1(q.net.resample('ME').sum()) for n,q in portfolios.items()})
    monthly.to_csv(args.out/'monthly_returns.csv')
    print(table.to_string(index=False)); print(scores.to_string(index=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hourly', type=Path, default=Path('output/milestone1_analysis'))
    p.add_argument('--minute', type=Path, default=Path('data/binance_public'))
    p.add_argument('--out', type=Path, default=Path('output/hmm_xgboost'))
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True); run(a)
