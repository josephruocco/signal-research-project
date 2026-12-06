"""Contract-level futures accounting for already frozen regime rules.

No refitting or rule selection. $100k initial equity, equal asset risk-budget
slots, integer-free base-unit quantities, marketable bid/ask fills one minute
after each signal, fee on traded notional. Positions persist across missing
quotes; skipped scheduled orders are not backfilled. Funding stress charges
absolute notional every 8h; these are scenarios, not observed funding rates.
"""
import argparse
import gzip
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from regime_holdout_study import positions, MODELS

SYMBOLS=['BTCUSDT','ETHUSDT']


def read_quotes(archive):
    parts={s:[] for s in SYMBOLS}
    with tarfile.open(archive,'r|*') as tar:
        for m in tar:
            if not m.isfile() or '/level1_1min/' not in m.name: continue
            s=m.name.rsplit('/',1)[-1].split('.')[0]
            if s not in parts: continue
            with gzip.GzipFile(fileobj=tar.extractfile(m)) as f:
                q=pd.read_csv(f,usecols=['ts_end','close_bid','close_ask'])
            q.index=pd.to_datetime(q.pop('ts_end'),unit='ms',utc=True)
            parts[s].append(q)
    out={}
    for s,seq in parts.items():
        q=pd.concat(seq).sort_index(); q=q[~q.index.duplicated(keep='last')]
        out[s]=q[(q.close_bid>0)&(q.close_ask>=q.close_bid)]
    return out


def simulate(prob,quotes,model,settings,fee_bps=5.,extra_bps=0.,funding_bps=0.):
    start=prob.index.min(); end=prob.index.max()+pd.Timedelta(hours=1)
    hours=pd.date_range(start,end,freq='h',tz='UTC')
    target={}; sigma={}
    for s,f in prob.groupby('symbol'):
        if model=='hold': target[s]=pd.Series(1.,index=f.index)
        elif model=='momentum': target[s]=np.sign(f.trend24)
        else: target[s]=positions(f,model,settings)
        sigma[s]=f.annual_vol
    bid=[]; ask=[]
    for s in SYMBOLS:
        q=quotes[s].reindex(hours+pd.Timedelta(minutes=1)); bid.append(q.close_bid.to_numpy()); ask.append(q.close_ask.to_numpy())
    bid,ask=np.array(bid).T,np.array(ask).T; mid=(bid+ask)/2
    qty=np.zeros(2); cash=100000.; prev_mid=np.full(2,np.nan); equity=[]; exposure=[]; traded=0.; fees=0.; spread=0.; funding=0.; skipped=0
    for i,t in enumerate(hours):
        valid=np.isfinite(mid[i]); mark=np.where(valid,mid[i],prev_mid)
        if np.any((qty!=0)&~np.isfinite(mark)): raise RuntimeError('Missing initial mark')
        delta=np.where(valid&np.isfinite(prev_mid),mid[i]-prev_mid,0.)
        cash+=np.dot(qty,delta); prev_mid=mark
        # Funding at fixed UTC intervals on the carried position. Stress only.
        if t.hour%8==0:
            charge=np.nansum(np.abs(qty*mark))*funding_bps/10000; cash-=charge; funding+=charge
        rebalance=(i==0 if model=='hold' else t.hour%(24 if model=='momentum' else settings[2])==0)
        if i==len(hours)-1: rebalance=True
        if rebalance:
            available=np.array([t in target[s].index for s in SYMBOLS])
            if i==len(hours)-1: available=np.ones(2,dtype=bool)
            if valid.all() and (available.all() or i==len(hours)-1):
                desired=np.zeros(2) if i==len(hours)-1 else np.array([target[s].loc[t] for s in SYMBOLS])*cash/2/mid[i]
                change=desired-qty; fill=np.where(change>0,ask[i],bid[i]); notional=np.abs(change*fill)
                crossing=np.sum(change*(fill-mid[i])); commission=notional.sum()*fee_bps/10000; penalty=notional.sum()*extra_bps/10000
                cash-=crossing+commission+penalty; qty=desired; fees+=commission+penalty; spread+=crossing; traded+=notional.sum()
            else: skipped+=1
        equity.append(cash); exposure.append(np.nansum(np.abs(qty*mark))/cash if cash>0 else np.inf)
        if cash<=0: raise RuntimeError('Equity exhausted')
    eq=pd.Series(equity,index=hours); daily_eq=eq.resample('D').last(); daily=daily_eq/daily_eq.shift(1,fill_value=100000.)-1
    dd=(eq/eq.cummax().clip(lower=100000.)-1).min(); sharpe=daily.mean()/daily.std()*np.sqrt(365)
    return dict(net_return=eq.iloc[-1]/100000-1,sharpe_daily=sharpe,max_drawdown=dd,turnover_initial_capital=traded/100000,
                fees_usd=fees,spread_usd=spread,funding_stress_usd=funding,max_gross_exposure=max(exposure),skipped_rebalances=skipped,terminal_open_contracts=int((qty!=0).sum())),eq


def main(args):
    r=pd.read_csv(args.study/'test_probabilities.csv',index_col=0,parse_dates=True).sort_index()
    frozen=json.loads((args.study/'frozen_settings.json').read_text()); q=read_quotes(args.archive)
    rows=[]; equities={}
    for model in MODELS+['momentum','hold']:
        for scenario,fee,impact,funding in [('observed_quotes',5,0,0),('conservative',5,5,1),('severe',5,10,3)]:
            m,eq=simulate(r,q,model,frozen.get(model,[0,0,24,1]),fee,impact,funding)
            rows.append(dict(model=model,scenario=scenario,**m)); equities[f'{model}_{scenario}']=eq
    args.out.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows).to_csv(args.out/'execution_audit.csv',index=False); pd.DataFrame(equities).to_csv(args.out/'equity.csv')
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--archive',type=Path,required=True); p.add_argument('--study',type=Path,default=Path('output/regime_futures_only')); p.add_argument('--out',type=Path,default=Path('output/regime_execution_audit')); main(p.parse_args())
