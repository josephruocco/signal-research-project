"""Frozen 2025 validation / professor-futures holdout comparison.

Four state models share fitted Gaussian emissions. HSMM uses empirical
Viterbi-run duration hazards with geometric shrinkage (not full HSMM EM).
Run --stage validate first; --stage test reads the frozen validation choices.
Requires numpy, pandas, sklearn, pyarrow and xgboost.
"""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from regime_holdout_data import OBS, COV, PRIMARY
from hmm_three_state_logit import fit_hmm, fit_logit, dynamic, emissions, forward
from hmm_xgboost_comparison import fit_xgboost

MODELS=['fixed','logit','xgboost','hsmm']
K=3; D=336; COST=.00055; HOURS=8760


def durations(x,mu,var,t,pi):
    """Hard-EM-style training duration estimates from a Viterbi path."""
    e,_=emissions(x,mu,var); logt=np.log(t.clip(1e-300)); back=np.zeros((len(x),K),int)
    v=np.log(pi.clip(1e-300))+np.log(e[0]);
    for i in range(1,len(x)):
        q=v[:,None]+logt; back[i]=q.argmax(0); v=q.max(0)+np.log(e[i])
    path=np.empty(len(x),int); path[-1]=v.argmax()
    for i in range(len(x)-1,0,-1): path[i-1]=back[i,path[i]]
    cuts=np.r_[0,np.flatnonzero(np.diff(path))+1,len(path)]
    hazards=np.empty((K,D)); jump=t.copy(); np.fill_diagonal(jump,0); jump/=jump.sum(1,keepdims=True)
    for s in range(K):
        lengths=np.diff(cuts)[1:-1][path[cuts[1:-2]]==s]
        # Remove boundary-censored runs, shrink to geometric HMM hazard.
        prior=1-t[s,s]
        for d in range(1,D+1):
            at_risk=(lengths>=d).sum(); exits=(lengths==d).sum()
            hazards[s,d-1]=(exits+10*prior)/(at_risk+10)
        hazards[s,-1]=1.
    return hazards,jump


def hsmm_filter(e,h,jump,pi):
    """Expanded-state forward filter over (regime, elapsed hours)."""
    prior=np.zeros((K,D)); prior[:,0]=pi; next_prob=np.empty((len(e),K)); scales=np.empty(len(e))
    for i,obs in enumerate(e):
        weighted=prior*obs[:,None]; scales[i]=weighted.sum(); post=weighted/scales[i]
        leave=(post*h).sum(1); prior=np.zeros_like(post)
        prior[:,0]=leave@jump; prior[:,1:]=post[:,:-1]*(1-h[:,:-1]); next_prob[i]=prior.sum(1)
    return next_prob,scales


def predict(train, gap, test, reset=False):
    obs=StandardScaler().fit(train[OBS]); cov=StandardScaler().fit(train[COV]); x=obs.transform(train[OBS]); z=cov.transform(train[COV])
    mu,var,t,pi,xi=fit_hmm(x); logit=fit_logit(z,xi); xgb=fit_xgboost(z,xi); h,jump=durations(x,mu,var,t,pi)
    order=np.argsort(mu[:,0]); means=obs.inverse_transform(mu)[order,0]
    combined=test if reset else pd.concat([train,gap,test]); xx=obs.transform(combined[OBS]); zz=cov.transform(combined[COV]); e,shift=emissions(xx,mu,var)
    r=test[['ret','half_spread','annual_vol','trend24','next_trend24']].copy()
    for name,tt in [('fixed',np.broadcast_to(t,(len(xx),K,K))),('logit',dynamic(logit,zz)),('xgboost',dynamic(xgb,zz))]:
        a,scale,_=forward(e,tt,pi); p=np.einsum('ni,nij->nj',a,tt)[-len(test):,order]
        for j,k in enumerate(['bear','neutral','bull']): r[f'{name}_{k}']=p[:,j]
        r[f'{name}_loglik']=np.log(scale[-len(test):])+shift[-len(test):]-np.log(obs.scale_).sum()
    p,scale=hsmm_filter(e,h,jump,pi); p=p[-len(test):,order]
    for j,k in enumerate(['bear','neutral','bull']): r[f'hsmm_{k}']=p[:,j]
    r['hsmm_loglik']=np.log(scale[-len(test):])+shift[-len(test):]-np.log(obs.scale_).sum()
    for name in MODELS: assert np.allclose(r[[f'{name}_{k}' for k in ['bear','neutral','bull']]].sum(axis=1),1,atol=1e-5)
    return r, means


def data(args,tag,s): return pd.read_parquet(args.data/f'{tag}_{s}.parquet').sort_index()


def generate(args,stage):
    records=[]; state_rows=[]
    for s in PRIMARY:
        spot=data(args,args.development,s)
        if stage=='validate':
            windows=[]
            for m in pd.date_range('2025-01-01','2025-11-01',freq='MS',tz='UTC'):
                start=max(m,pd.Timestamp('2025-01-02',tz='UTC')); end=min(m+pd.offsets.MonthBegin(),pd.Timestamp('2025-11-29',tz='UTC'))
                train=spot.loc[(spot.index>=m-pd.DateOffset(months=args.lookback_months))&(spot.index<start-pd.Timedelta(hours=24))]
                gap=spot.loc[(spot.index>train.index[-1])&(spot.index<start)]; test=spot.loc[(spot.index>=start)&(spot.index<end)]
                windows.append((train,gap,test))
        else:
            future=data(args,'futures',s); cutoff=pd.Timestamp('2025-11-29',tz='UTC')
            train=spot.loc[(spot.index>=cutoff-pd.DateOffset(months=args.lookback_months))&(spot.index<cutoff-pd.Timedelta(hours=24))]
            # Reset the filter at the market boundary and reserve its first
            # available week for warm-up, without refitting model parameters.
            windows=[(train,spot.iloc[:0],future)]
        for train,gap,test in windows:
            r,means=predict(train,gap,test,reset=stage=='test'); r['symbol']=s
            state_rows.append(dict(symbol=s,start=str(test.index[0]),bear=means[0],neutral=means[1],bull=means[2]))
            if stage=='test': r=r.loc[r.index>=pd.Timestamp('2025-12-09',tz='UTC')]
            records.append(r); print(stage,s,test.index[0],flush=True)
    result=pd.concat(records).sort_index(); result.to_csv(args.out/f'{stage}_probabilities.csv')
    pd.DataFrame(state_rows).to_csv(args.out/f'{stage}_states.csv',index=False)
    return result


def positions(f,model,settings):
    threshold,exit_threshold,interval,target_vol=settings
    score=(f[f'{model}_bull']-f[f'{model}_bear']).to_numpy(); vol=f.annual_vol.to_numpy()
    out=np.zeros(len(f)); direction=0; weight=0.
    for i,(v,sigma) in enumerate(zip(score,vol)):
        # Rebalance only at fixed UTC hours, with a hysteresis band.
        if f.index[i].hour%interval==0:
            if v>=threshold: direction=1
            elif v<=-threshold: direction=-1
            elif abs(v)<exit_threshold or direction*v<0: direction=0
            weight=direction*min(1.,target_vol/max(sigma,.05)) if target_vol<1. else float(direction)
        out[i]=weight
    return pd.Series(out,index=f.index)


def compute(records,model,settings,actual_spread=False):
    legs=[]
    for _,f in records.groupby('symbol'):
        pos=positions(f,model,settings) if model!='hold' else pd.Series(1.,index=f.index)
        turnover=pos.diff().abs().fillna(pos.abs()); cost=.0005+f.half_spread if actual_spread else COST
        legs.append(pd.DataFrame({'gross':pos*f.ret,'net':pos*f.ret-cost*turnover,'turnover':turnover,'exposure':pos.abs()}))
    q=pd.concat(legs).groupby(level=0).mean()
    equity=np.exp(np.r_[0,q.net.cumsum()]); dd=equity/np.maximum.accumulate(equity)-1
    return dict(net_return=equity[-1]-1,gross_return=np.expm1(q.gross.sum()),sharpe=q.net.mean()/q.net.std()*np.sqrt(HOURS) if q.net.std()>0 else -np.inf,
                max_drawdown=dd.min(),annual_turnover=q.turnover.mean()*HOURS,mean_exposure=q.exposure.mean()),q


def main(args):
    args.out.mkdir(parents=True,exist_ok=True)
    frozen=args.out/'frozen_settings.json'
    if args.stage=='validate':
        r=generate(args,'validate'); grid=[]; selected={}
        for name in MODELS:
            for threshold,interval,target in product([.15,.3,.45,.6],[1,4,12,24],[.15,.25,.4,1.]):
                settings=(threshold,threshold/2,interval,target); m,_=compute(r,name,settings)
                grid.append(dict(model=name,threshold=threshold,exit_threshold=threshold/2,interval=interval,target_vol=target,**m))
            g=pd.DataFrame([x for x in grid if x['model']==name]); eligible=g[(g.max_drawdown>=-.25)&(g.mean_exposure>=.05)&np.isfinite(g.sharpe)]
            if eligible.empty: raise RuntimeError(f'No feasible configuration for {name}')
            best=eligible.sort_values(['sharpe','net_return'],ascending=False).iloc[0]
            selected[name]=[float(best.threshold),float(best.exit_threshold),int(best.interval),float(best.target_vol)]
        pd.DataFrame(grid).to_csv(args.out/'validation_grid.csv',index=False)
        frozen.write_text(json.dumps(selected,indent=2)); (args.out/'design.json').write_text(json.dumps({'development':args.development,'lookback_months':args.lookback_months,'validation_cost_bps':COST*10000,'holdout_reanalysis':args.development=='futures_dev'},indent=2)); print('FROZEN',json.dumps(selected),flush=True)
    else:
        if not frozen.exists(): raise RuntimeError('Run validation before the holdout')
        design=json.loads((args.out/'design.json').read_text())
        if design['development']!=args.development or design['lookback_months']!=args.lookback_months: raise RuntimeError('Test design differs from frozen validation design')
        selected=json.loads(frozen.read_text()); r=generate(args,'test')
    rows=[]; daily={}; sensitivity=[]
    for name in MODELS+['hold']:
        variants=[('optimized',selected[name]),('default',[.2,.2,1,1.])] if name!='hold' else [('benchmark',[0,0,1,1.])]
        for label,settings in variants:
            for spread in ([False,True] if args.stage=='test' else [False]):
                m,q=compute(r,name,settings,spread); rows.append(dict(model=name,rule=label,cost='observed_spread' if spread else 'fixed_5.5bps',**m))
                if not spread: daily[f'{name}_{label}']=q.net.resample('D').sum()
                if not spread and label=='optimized':
                    for bps in [0.,5.5,10.,15.]:
                        net=q.gross-bps/10000*q.turnover
                        eq=np.exp(np.r_[0,net.cumsum()])
                        sensitivity.append(dict(model=name,cost_bps=bps,net_return=eq[-1]-1,sharpe=net.mean()/net.std()*np.sqrt(HOURS),max_drawdown=(eq/np.maximum.accumulate(eq)-1).min()))
    table=pd.DataFrame(rows); table.to_csv(args.out/f'{args.stage}_comparison.csv',index=False); pd.DataFrame(daily).to_csv(args.out/f'{args.stage}_daily.csv')
    pd.DataFrame(sensitivity).to_csv(args.out/f'{args.stage}_cost_sensitivity.csv',index=False)
    actual=np.where(r.next_trend24<-.01,0,np.where(r.next_trend24>.01,2,1)); score=[]
    for name in MODELS:
        p=r[[f'{name}_{k}' for k in ['bear','neutral','bull']]].to_numpy()
        score.append(dict(model=name,log_density=r[f'{name}_loglik'].mean(),proxy_brier=((p-np.eye(3)[actual])**2).sum(1).mean(),proxy_accuracy=(p.argmax(1)==actual).mean()))
    pd.DataFrame(score).to_csv(args.out/f'{args.stage}_forecast.csv',index=False)
    print(table.to_string(index=False)); print(pd.DataFrame(score).to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--stage',choices=['validate','test'],required=True); p.add_argument('--data',type=Path,default=Path('output/regime_holdout_data')); p.add_argument('--out',type=Path,default=Path('output/regime_holdout')); p.add_argument('--development',choices=['spot','futures_dev'],default='spot'); p.add_argument('--lookback-months',type=int,default=12); main(p.parse_args())
