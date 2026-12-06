"""Three directional Gaussian regimes, fixed vs covariate-dependent transitions.

Uses public Binance hourly features from milestone 1 and raw minute closes.
The logit model estimates P(S[t+1] | S[t], X[t]) from training-only soft
transition counts. Live inference uses forward filtering; no future smoothing.
The 2025 window is retrospective, not a fresh holdout.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

FEATURES = ['past_log_vr15', 'autocorr_1m', 'realized_vol_24h', 'trend_strength',
            'macd_norm', 'market_corr', 'relative_volume', 'taker_buy_share']
OBS = ['trend24', 'hour_ret', 'log_vol', 'past_log_vr15', 'autocorr_1m', 'market_corr']
COV = ['trend24', 'hour_ret', 'log_vol', 'past_log_vr15', 'autocorr_1m', 'market_corr',
       'macd_norm', 'relative_volume', 'taker_buy_share']
K = 3
COST = .00055


def emissions(x, mu, var):
    lp = -.5*(np.log(2*np.pi*var)[None]+(x[:,None,:]-mu[None])**2/var[None]).sum(2)
    shift=lp.max(1)
    return np.exp(lp-shift[:,None]).clip(1e-300), shift


def forward(e, trans, prior):
    a=np.empty_like(e); scale=np.empty(len(e)); p=prior.copy()
    for i in range(len(e)):
        q=p*e[i]; scale[i]=q.sum(); a[i]=q/scale[i]
        p=a[i]@trans[i]
    return a,scale,p


def smooth(e, trans, a, scale):
    b=np.ones_like(a)
    for i in range(len(e)-2,-1,-1):
        b[i]=trans[i]@(e[i+1]*b[i+1])/scale[i+1]
    g=a*b; g/=g.sum(1,keepdims=True)
    xi=a[:-1,:,None]*trans[:-1]*((e[1:]*b[1:]/scale[1:,None])[:,None,:])
    xi/=xi.sum((1,2),keepdims=True)
    return g,xi


def fit_hmm(x, max_iter=35):
    labels=KMeans(n_clusters=K,n_init=5,random_state=890).fit_predict(x)
    mu=np.stack([x[labels==k].mean(0) for k in range(K)])
    var=np.stack([x[labels==k].var(0) for k in range(K)]).clip(.01)
    t=np.full((K,K),.025); np.fill_diagonal(t,.95)
    pi=np.full(K,1/K); prev=-np.inf
    for _ in range(max_iter):
        e,shift=emissions(x,mu,var); tt=np.broadcast_to(t,(len(x),K,K))
        a,c,_=forward(e,tt,pi); g,xi=smooth(e,tt,a,c)
        w=g.sum(0); mu=g.T@x/w[:,None]; var=(g.T@(x*x)/w[:,None]-mu**2).clip(.01)
        t=xi.sum(0)+1e-6; t/=t.sum(1,keepdims=True)
        pi=g[0].clip(1e-6); pi/=pi.sum()
        ll=(np.log(c)+shift).sum()
        if abs(ll-prev)<1e-4*len(x): break
        prev=ll
    e,_=emissions(x,mu,var); tt=np.broadcast_to(t,(len(x),K,K)); a,c,_=forward(e,tt,pi)
    _,xi=smooth(e,tt,a,c)
    return mu,var,t,pi,xi


def fit_logit(z,xi):
    # One multinomial regression per previous state, with fractional weights.
    models=[]; X=np.repeat(z[:-1],K,axis=0); y=np.tile(np.arange(K),len(z)-1)
    for i in range(K):
        m=LogisticRegression(C=.1,max_iter=300)
        m.fit(X,y,sample_weight=xi[:,i,:].reshape(-1)+1e-10); models.append(m)
    return models


def dynamic(models,z):
    return np.stack([m.predict_proba(z) for m in models],axis=1)


def load(args,s):
    f=pd.read_parquet(args.hourly/f'{s}_hourly_research.parquet').sort_index()
    f[FEATURES]=f[FEATURES].shift(1)
    px=np.log(pd.read_parquet(args.minute/f'{s}_1m_2024-01_2025-11.parquet')['close'])
    ix=f.index
    # Minute bar stamped t closes at t+1 minute. All directional observations
    # below use the bar stamped t-1, closed by the decision at t.
    close=px.reindex(ix-pd.Timedelta(minutes=1)).to_numpy()
    f['trend24']=close-px.reindex(ix-pd.Timedelta(hours=24,minutes=1)).to_numpy()
    f['hour_ret']=close-px.reindex(ix-pd.Timedelta(hours=1,minutes=1)).to_numpy()
    f['log_vol']=np.log(f.realized_vol_24h.clip(1e-8))
    start=ix+pd.Timedelta(minutes=1)
    f['ret']=px.reindex(start+pd.Timedelta(hours=1)).to_numpy()-px.reindex(start).to_numpy()
    f['next_trend24']=px.reindex(ix+pd.Timedelta(minutes=59)).to_numpy()-px.reindex(ix-pd.Timedelta(hours=23,minutes=1)).to_numpy()
    return f.replace([np.inf,-np.inf],np.nan).dropna(subset=list(set(OBS+COV+['ret','next_trend24'])))


def main(args):
    records=[]; fit_rows=[]
    for s in ['BTCUSDT','ETHUSDT']:
        f=load(args,s)
        for m in pd.date_range('2025-01-01','2025-11-01',freq='MS',tz='UTC'):
            start=max(m,pd.Timestamp('2025-01-02',tz='UTC')); end=min(m+pd.offsets.MonthBegin(),pd.Timestamp('2025-11-29',tz='UTC'))
            train=f.loc[(f.index>=m-pd.DateOffset(months=12))&(f.index+pd.Timedelta(hours=24)<start)]
            test=f.loc[(f.index>=start)&(f.index<end)]
            gap=f.loc[(f.index>train.index[-1])&(f.index<start)]
            o=StandardScaler().fit(train[OBS]); c=StandardScaler().fit(train[COV])
            x=o.transform(train[OBS]); z=c.transform(train[COV]); mu,var,t,pi,xi=fit_hmm(x)
            models=fit_logit(z,xi)
            # Order by fitted signed 24h-return emission mean. Middle is neutral
            # in a relative sense; do not imply an exactly zero return mean.
            order=np.argsort(mu[:,0]); raw=o.inverse_transform(mu)[:,0]
            fit_rows.append(dict(symbol=s,month=str(m.date()),bear_mean=raw[order[0]],neutral_mean=raw[order[1]],bull_mean=raw[order[2]],
                                 bear_stay=t[order[0],order[0]],neutral_stay=t[order[1],order[1]],bull_stay=t[order[2],order[2]]))
            combined=pd.concat([train,gap,test]); xx=o.transform(combined[OBS]); zz=c.transform(combined[COV]); e,shift=emissions(xx,mu,var)
            row=test[['ret','next_trend24']].copy(); row['symbol']=s
            for name,tt in [('fixed',np.broadcast_to(t,(len(xx),K,K))),('logit',dynamic(models,zz))]:
                a,scale,_=forward(e,tt,pi); nextp=np.einsum('ni,nij->nj',a,tt)[-len(test):,order]
                current=a[-len(test):,order]
                for j,label in enumerate(['bear','neutral','bull']):
                    row[f'{name}_{label}']=nextp[:,j]
                    row[f'{name}_filtered_{label}']=current[:,j]
                row[f'{name}_loglik']=np.log(scale[-len(test):])+shift[-len(test):]-np.log(o.scale_).sum()
                # Common prespecified directional policy, no test-set tuning.
                row[f'{name}_pos']=np.where(nextp[:,2]-nextp[:,0]>.2,1.,np.where(nextp[:,0]-nextp[:,2]>.2,-1.,0.))
            records.append(row); print(s,m.date(),flush=True)
    r=pd.concat(records).sort_index(); r.to_csv(args.out/'probabilities.csv'); pd.DataFrame(fit_rows).to_csv(args.out/'states.csv',index=False)
    rows=[]
    for name in ['fixed','logit','hold']:
        legs=[]
        for _,f in r.groupby('symbol'):
            p=f[f'{name}_pos'] if name!='hold' else pd.Series(1.,index=f.index)
            turnover=p.diff().abs().fillna(p.abs()); legs.append(pd.DataFrame({'net':p*f.ret-COST*turnover,'turnover':turnover}))
        q=pd.concat(legs).groupby(level=0).mean(); eq=np.exp(np.r_[0,q.net.cumsum()]);
        rows.append(dict(model=name,total_return=eq[-1]-1,sharpe=q.net.mean()/q.net.std()*np.sqrt(8760),drawdown=(eq/np.maximum.accumulate(eq)-1).min(),annual_turnover=q.turnover.mean()*8760,
                         mean_log_density=r[f'{name}_loglik'].mean() if name!='hold' else np.nan))
    table=pd.DataFrame(rows); table.to_csv(args.out/'comparison.csv',index=False); print(table.to_string(index=False))
    # Directional classification against observable next-hour 24h trend proxy,
    # neutral = within +/- 1%; this is not ground truth of latent states.
    actual=np.where(r.next_trend24<-.01,0,np.where(r.next_trend24>.01,2,1)); score=[]
    for name in ['fixed','logit']:
        p=r[[f'{name}_{k}' for k in ['bear','neutral','bull']]].to_numpy()
        assert np.allclose(p.sum(1),1)
        score.append(dict(model=name,proxy_accuracy=(p.argmax(1)==actual).mean(),proxy_brier=((p-np.eye(K)[actual])**2).sum(1).mean()))
    print(pd.DataFrame(score).to_string(index=False)); pd.DataFrame(score).to_csv(args.out/'proxy_scores.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--hourly',type=Path,default=Path('output/milestone1_analysis')); p.add_argument('--minute',type=Path,default=Path('data/binance_public')); p.add_argument('--out',type=Path,default=Path('output/hmm_three_state')); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True); main(a)
