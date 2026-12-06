"""Two-state Gaussian HMM versus Ridge on public Binance hourly records.

Run after signal_research_milestone1.py. All test probabilities are filtered,
never smoothed; monthly fits use only labels matured before the test month.
Dependencies: numpy, pandas, scipy, scikit-learn, pyarrow.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

FEATURES = ['past_log_vr15', 'autocorr_1m', 'realized_vol_24h', 'trend_strength',
            'macd_norm', 'market_corr', 'relative_volume', 'taker_buy_share']
SYMBOLS = ['BTCUSDT', 'ETHUSDT']
COST = .00055


class GaussianHMM:
    """Diagonal Gaussian emissions; scaled Baum-Welch, two hidden states."""

    def emission(self, x):
        logp = -.5 * (np.log(2*np.pi*self.var)[None] +
                       (x[:, None, :]-self.mu[None])**2/self.var[None]).sum(axis=2)
        shift = logp.max(axis=1)
        return np.exp(logp-shift[:, None]).clip(1e-300), shift

    def forward(self, e, prior=None):
        a = np.empty_like(e)
        scales = np.empty(len(e))
        p = self.pi if prior is None else prior
        t = self.trans
        for i, (u, v) in enumerate(e):
            q0, q1 = p[0]*u, p[1]*v
            z = q0+q1
            a[i] = q0/z, q1/z
            scales[i] = z
            p = (a[i, 0]*t[0, 0]+a[i, 1]*t[1, 0],
                 a[i, 0]*t[0, 1]+a[i, 1]*t[1, 1])
        return a, scales, np.asarray(p)

    def fit(self, x, iterations=35):
        labels = KMeans(n_clusters=2, random_state=890, n_init=5).fit_predict(x)
        self.mu = np.array([x[labels == k].mean(axis=0) for k in range(2)])
        self.var = np.array([x[labels == k].var(axis=0) for k in range(2)]).clip(.01)
        self.trans = np.array([[.95,.05],[.05,.95]])
        self.pi = np.array([.5,.5])
        prev = -np.inf
        for _ in range(iterations):
            e, shift = self.emission(x)
            a, scales, _ = self.forward(e)
            b = np.ones_like(a)
            t = self.trans
            for i in range(len(x)-2, -1, -1):
                u, v = e[i+1]*b[i+1]/scales[i+1]
                b[i] = t[0,0]*u+t[0,1]*v, t[1,0]*u+t[1,1]*v
            g = a*b
            g /= g.sum(axis=1, keepdims=True)
            xi = np.einsum('ni,nj->ij', a[:-1], e[1:]*b[1:]/scales[1:,None])*t
            self.trans = (xi+1e-6)/(xi+1e-6).sum(axis=1,keepdims=True)
            self.pi = np.maximum(g[0],1e-6); self.pi /= self.pi.sum()
            w = g.sum(axis=0)
            self.mu = g.T@x/w[:,None]
            self.var = (g.T@(x*x)/w[:,None]-self.mu**2).clip(.01)
            ll = np.log(scales).sum()+shift.sum()
            if abs(ll-prev) < 1e-4*len(x):
                break
            prev = ll
        return self

    def filter(self, x, prior=None):
        return self.forward(self.emission(x)[0], prior)


def metrics(ret, turnover):
    eq = np.exp(np.r_[0,ret.cumsum().to_numpy()])
    return dict(total_return=eq[-1]-1, gross_return=np.expm1((ret+COST*turnover).sum()),
                sharpe=ret.mean()/ret.std()*np.sqrt(8760),
                max_drawdown=np.min(eq/np.maximum.accumulate(eq)-1),
                annual_turnover=turnover.mean()*8760)


def run(args):
    results, transitions = [], []
    for symbol in SYMBOLS:
        f = pd.read_parquet(args.hourly/f'{symbol}_hourly_research.parquet').sort_index()
        f[FEATURES+['momentum_position']] = f[FEATURES+['momentum_position']].shift(1)
        price = np.log(pd.read_parquet(args.minute/f'{symbol}_1m_2024-01_2025-11.parquet')['close'])
        start = f.index+pd.Timedelta(minutes=1)
        f['ret'] = price.reindex(start+pd.Timedelta(hours=1)).to_numpy()-price.reindex(start).to_numpy()
        f = f.replace([np.inf,-np.inf],np.nan).dropna(subset=FEATURES+['ret','momentum_position','target_log_vr_24h'])
        blocks = []
        for month in pd.date_range('2025-01-01','2025-11-01',freq='MS',tz='UTC'):
            start = max(month,pd.Timestamp('2025-01-02',tz='UTC'))
            end = min(month+pd.offsets.MonthBegin(),pd.Timestamp('2025-11-29',tz='UTC'))
            train = f.loc[(f.index>=month-pd.DateOffset(months=12)) & (f.index+pd.Timedelta(hours=24)<start)]
            test = f.loc[(f.index>=start)&(f.index<end)]
            scaler = StandardScaler().fit(train[FEATURES])
            x = scaler.transform(train[FEATURES]); xt = scaler.transform(test[FEATURES])
            y = train.target_log_vr_24h.to_numpy()
            hmm = GaussianHMM().fit(x)
            a, _, prior = hmm.filter(x)
            cutoff = train.index[-1]
            gap = f.loc[(f.index>cutoff)&(f.index<start),FEATURES]
            if len(gap):
                _, _, prior = hmm.filter(scaler.transform(gap), prior)
            post, _, _ = hmm.filter(xt,prior)
            # Map filtered state probabilities to future VR using training labels only.
            state_target = a.T@y/a.sum(axis=0)
            high = int(np.argmax(state_target)); low = 1-high
            # One-step transition probabilities are intrinsic to the HMM.
            pred = post@state_target; dev = a@state_target
            ridge = Ridge(alpha=10).fit(x,y)
            rp, rd = ridge.predict(xt), ridge.predict(x)
            h_lo,h_hi = np.quantile(dev,[.6,.7]); r_lo,r_hi = np.quantile(rd,[.6,.7])
            blocks.append(test[['ret','momentum_position','target_log_vr_24h']].assign(
                symbol=symbol,hmm=pred,ridge=rp,h_lo=h_lo,h_hi=h_hi,r_lo=r_lo,r_hi=r_hi,
                p_high=post[:,high],p_high_next=(post@hmm.trans)[:,high],
                p_switch=post[:,0]*hmm.trans[0,1]+post[:,1]*hmm.trans[1,0]))
            transitions.append(dict(symbol=symbol,month=str(month.date()),low_target=state_target[low],
                high_target=state_target[high],low_to_high=hmm.trans[low,high],high_to_low=hmm.trans[high,low],
                low_expected_hours=1/hmm.trans[low,high],high_expected_hours=1/hmm.trans[high,low]))
            print(symbol,month.date(),'done',flush=True)
        z = pd.concat(blocks).sort_index()
        for name,prefix in [('hmm','h'),('ridge','r')]:
            active=False; pos=[]
            for v,lo,hi,m in zip(z[name],z[f'{prefix}_lo'],z[f'{prefix}_hi'],z.momentum_position):
                active = v >= (lo if active else hi)
                pos.append(-m*active)
            z[f'{name}_pos']=pos
        z['reversal_pos']=-z.momentum_position
        z['hold_pos']=1.
        results.append(z)
    records=pd.concat(results).sort_index()
    records.to_csv(args.out/'hourly_predictions.csv')
    pd.DataFrame(transitions).to_csv(args.out/'transitions.csv',index=False)
    rows=[]
    for name in ['hmm','ridge','reversal','hold']:
        legs=[]
        for _,z in records.groupby('symbol'):
            p=z[f'{name}_pos']; t=p.diff().abs().fillna(p.abs())
            legs.append(pd.DataFrame({'net':p*z.ret-COST*t,'turnover':t}))
        portfolio=pd.concat(legs).groupby(level=0).mean()
        rows.append(dict(strategy=name,**metrics(portfolio.net,portfolio.turnover)))
    table=pd.DataFrame(rows)
    table.to_csv(args.out/'comparison.csv',index=False)
    corr=records.groupby('symbol').apply(lambda z:pd.Series({n:z[n].corr(z.target_log_vr_24h) for n in ['hmm','ridge']}),include_groups=False)
    corr.to_csv(args.out/'forecast_correlations.csv')
    print(table.to_string(index=False)); print(corr.to_string())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hourly',type=Path,default=Path('output/milestone1_analysis'))
    p.add_argument('--minute',type=Path,default=Path('data/binance_public'))
    p.add_argument('--out',type=Path,default=Path('output/hmm'))
    args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=True); run(args)
