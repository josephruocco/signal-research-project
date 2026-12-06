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
                q=pd.read_csv(f,usecols=['ts_end','close_bid','close_ask','close_bid_size','close_ask_size'])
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
    bid=[]; ask=[]; bid_size=[]; ask_size=[]
    for s in SYMBOLS:
        q=quotes[s].reindex(hours+pd.Timedelta(minutes=1)); bid.append(q.close_bid.to_numpy()); ask.append(q.close_ask.to_numpy()); bid_size.append(q.close_bid_size.to_numpy()); ask_size.append(q.close_ask_size.to_numpy())
    bid,ask=np.array(bid).T,np.array(ask).T; bid_size,ask_size=np.array(bid_size).T,np.array(ask_size).T; mid=(bid+ask)/2
    qty=np.zeros(2); cash=100000.; prev_mid=np.full(2,np.nan); equity=[]; exposure=[]; traded=0.; fees=0.; spread=0.; funding=0.; skipped=0; order_count=0; depth_checked=0; depth_exceeded=0; depth_notional=0.; beyond_notional=0.; max_order=0.; long_pnl=0.; short_pnl=0.
    for i,t in enumerate(hours):
        valid=np.isfinite(mid[i]); mark=np.where(valid,mid[i],prev_mid)
        if np.any((qty!=0)&~np.isfinite(mark)): raise RuntimeError('Missing initial mark')
        delta=np.where(valid&np.isfinite(prev_mid),mid[i]-prev_mid,0.)
        pnl=qty*delta; long_pnl+=pnl[qty>0].sum(); short_pnl+=pnl[qty<0].sum(); cash+=pnl.sum(); prev_mid=mark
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
                # Diagnostic only: quote-side size tests the assumption that
                # the whole marketable order fills at the best quote.
                depth=np.where(change>0,ask_size[i],bid_size[i]); active=notional>1e-8
                known=active & np.isfinite(depth) & (depth>=0)
                order_count+=int(active.sum()); depth_checked+=int(known.sum()); depth_exceeded+=int((known & (np.abs(change)>depth)).sum())
                depth_notional+=notional[known].sum(); beyond_notional+=np.sum(np.maximum(np.abs(change[known])-depth[known],0)*fill[known]); max_order=max(max_order,float(notional.max()))
                crossing=np.sum(change*(fill-mid[i])); commission=notional.sum()*fee_bps/10000; penalty=notional.sum()*extra_bps/10000
                cash-=crossing+commission+penalty; qty=desired; fees+=commission+penalty; spread+=crossing; traded+=notional.sum()
            else: skipped+=1
        equity.append(cash); exposure.append(np.nansum(np.abs(qty*mark))/cash if cash>0 else np.inf)
        if cash<=0: raise RuntimeError('Equity exhausted')
    eq=pd.Series(equity,index=hours); daily_eq=eq.resample('D').last(); daily=daily_eq/daily_eq.shift(1,fill_value=100000.)-1
    dd=(eq/eq.cummax().clip(lower=100000.)-1).min(); sharpe=daily.mean()/daily.std()*np.sqrt(365)
    return dict(net_return=eq.iloc[-1]/100000-1,sharpe_daily=sharpe,max_drawdown=dd,turnover_initial_capital=traded/100000,
                fees_usd=fees,spread_usd=spread,funding_stress_usd=funding,gross_long_pnl=long_pnl,gross_short_pnl=short_pnl,max_gross_exposure=max(exposure),skipped_rebalances=skipped,terminal_open_contracts=int((qty!=0).sum()),order_count=order_count,depth_checked=depth_checked,depth_exceeded=depth_exceeded,share_orders_exceed_best_size=depth_exceeded/depth_checked if depth_checked else np.nan,share_checked_notional_beyond_best_size=beyond_notional/depth_notional if depth_notional else np.nan,max_order_usd=max_order),eq


def main(args):
    r=pd.read_csv(args.study/'test_probabilities.csv',index_col=0,parse_dates=True).sort_index()
    frozen=json.loads((args.study/'frozen_settings.json').read_text()); q=read_quotes(args.archive)
    rows=[]; equities={}
    for model in MODELS+['momentum','hold']:
        for scenario,fee,impact,funding in [('observed_quotes',5,0,0),('conservative',5,5,1),('severe',5,10,3)]:
            m,eq=simulate(r,q,model,frozen.get(model,[0,0,24,1]),fee,impact,funding)
            rows.append(dict(model=model,scenario=scenario,**m)); equities[f'{model}_{scenario}']=eq
    args.out.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows).to_csv(args.out/'execution_audit.csv',index=False); pd.DataFrame(equities).to_csv(args.out/'equity.csv')
    daily_equity=pd.DataFrame(equities).resample('D').last()
    daily_returns=daily_equity/daily_equity.shift(1,fill_value=100000.)-1
    logit=daily_returns.logit_conservative.to_numpy()
    rng=np.random.default_rng(890); k=7; n=len(logit)
    indices=(rng.integers(n,size=(3000,int(np.ceil(n/k)),1))+np.arange(k))%n
    sampled=logit[indices.reshape(3000,-1)[:,:n]]
    interval=np.quantile(np.prod(1+sampled,axis=1)-1,[.025,.975])
    benchmark=daily_returns.hold_observed_quotes
    beta={}
    for lag in range(3):
        pair=pd.concat([daily_returns.logit_conservative,benchmark.shift(lag)],axis=1).dropna()
        beta[str(lag)]=float(pair.iloc[:,0].cov(pair.iloc[:,1])/pair.iloc[:,1].var())
    diagnostics=dict(daily_observations=n,bootstrap_seed=890,bootstrap_block_days=k,bootstrap_replicates=3000,bootstrap_95pct_return_interval=interval.tolist(),daily_beta_by_benchmark_lag=beta)
    (args.out/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--archive',type=Path,required=True); p.add_argument('--study',type=Path,default=Path('output/regime_futures_only')); p.add_argument('--out',type=Path,default=Path('output/regime_execution_audit')); main(p.parse_args())
