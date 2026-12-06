"""Build compatible spot-development and professor futures-holdout features.

All indices are completed bar timestamps. No raw professor data are committed.
Archive parsing uses only trade closes and level-1 bid/ask for execution.
"""
import argparse
import tarfile
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

SYMBOLS = ['BTCUSDT','ETHUSDT','SOLUSDT','XRPUSDT','DOGEUSDT']
PRIMARY = SYMBOLS[:2]
OBS = ['trend24','hour_ret','log_vol','past_log_vr15','autocorr_1m','market_corr']
COV = OBS + ['macd_norm','trend_strength']


def read_spot(path):
    prices = {}
    for s in SYMBOLS:
        freq = '1m' if s in PRIMARY else '5m'
        f = pd.read_parquet(path/f'{s}_{freq}_2024-01_2025-11.parquet',columns=['close'])
        prices[s] = f.close.rename(s).set_axis(f.index+pd.Timedelta(minutes=1 if freq=='1m' else 5))
    return prices


def read_futures(archive):
    trades={s:[] for s in SYMBOLS}; quotes={s:[] for s in PRIMARY}
    with tarfile.open(archive,'r|*') as tar:
        for member in tar:
            name=member.name; base=name.rsplit('/',1)[-1]; s=base.split('.')[0]
            if not member.isfile() or s not in SYMBOLS: continue
            trade='/trade_1min/' in name; quote='/level1_1min/' in name and s in PRIMARY
            if not (trade or quote): continue
            cols=['ts_end','close_price'] if trade else ['ts_end','close_bid','close_ask']
            with gzip.GzipFile(fileobj=tar.extractfile(member)) as stream:
                f=pd.read_csv(stream,usecols=cols)
            f.index=pd.to_datetime(f.pop('ts_end'),unit='ms',utc=True)
            if trade: trades[s].append(f.close_price.rename(s))
            else: quotes[s].append(f)
    def merge(parts):
        f=pd.concat(parts).sort_index(); return f[~f.index.duplicated(keep='last')]
    return {s:merge(v) for s,v in trades.items()},{s:merge(v) for s,v in quotes.items()}


def read_futures_directory(root):
    """Read the original course archive already extracted to disk."""
    trades={}; quotes={}
    for s in SYMBOLS:
        parts=[]
        for path in sorted((root/'trade_1min').glob(f'*/{s}.*.csv.gz')):
            f=pd.read_csv(path,usecols=['ts_end','close_price'])
            f.index=pd.to_datetime(f.pop('ts_end'),unit='ms',utc=True)
            parts.append(f.close_price.rename(s))
        v=pd.concat(parts).sort_index(); trades[s]=v[~v.index.duplicated(keep='last')]
        if s in PRIMARY:
            parts=[]
            for path in sorted((root/'level1_1min').glob(f'*/{s}.*.csv.gz')):
                f=pd.read_csv(path,usecols=['ts_end','close_bid','close_ask'])
                f.index=pd.to_datetime(f.pop('ts_end'),unit='ms',utc=True); parts.append(f)
            v=pd.concat(parts).sort_index(); quotes[s]=v[~v.index.duplicated(keep='last')]
    return trades,quotes


def features(prices, quotes=None):
    # Hourly decision timestamps. Five-minute aggregation is right-labeled.
    five=pd.DataFrame({s:np.log(v.resample('5min',label='right',closed='right').last()).diff() for s,v in prices.items()})
    cors=[five[a].rolling(288,min_periods=260).corr(five[b]) for i,a in enumerate(SYMBOLS) for b in SYMBOLS[i+1:]]
    market=pd.concat(cors,axis=1).mean(axis=1).resample('1h',label='right',closed='right').last()
    result={}
    for s in PRIMARY:
        px=np.log(prices[s]).asfreq('1min'); r=px.diff()
        h=px.resample('1h',label='right',closed='right').last(); ix=h.index
        f=pd.DataFrame(index=ix)
        f['trend24']=px.reindex(ix).to_numpy()-px.reindex(ix-pd.Timedelta(hours=24)).to_numpy()
        f['hour_ret']=px.reindex(ix).to_numpy()-px.reindex(ix-pd.Timedelta(hours=1)).to_numpy()
        vol=np.sqrt(r.pow(2).rolling(1440,min_periods=1400).sum())*np.sqrt(365)
        f['annual_vol']=vol.reindex(ix); f['log_vol']=np.log(f.annual_vol.clip(1e-8))
        # Nonoverlapping 15-minute returns, divided by 15 times minute variance.
        vr=px.resample('15min',label='right',closed='right').last().diff().rolling(96,min_periods=90).var()
        f['past_log_vr15']=np.log(vr.reindex(ix)/(15*r.rolling(1440,min_periods=1400).var().reindex(ix))).replace([np.inf,-np.inf],np.nan)
        f['autocorr_1m']=r.rolling(1440,min_periods=1400).corr(r.shift(1)).reindex(ix)
        f['market_corr']=market.reindex(ix)
        f['macd_norm']=(h.ewm(span=12,adjust=False).mean()-h.ewm(span=26,adjust=False).mean())/h.diff().rolling(24).std().clip(1e-4)
        f['trend_strength']=f.trend24.abs()/(f.annual_vol/np.sqrt(365)+1e-12)
        # One-minute execution latency, return at the same delayed time next hour.
        start=ix+pd.Timedelta(minutes=1); end=start+pd.Timedelta(hours=1)
        if quotes is None:
            f['ret']=px.reindex(end).to_numpy()-px.reindex(start).to_numpy()
            f['half_spread']=.00005
        else:
            q=quotes[s]; mid=(q.close_bid+q.close_ask)/2
            f['ret']=np.log(mid.reindex(end).to_numpy()/mid.reindex(start).to_numpy())
            f['half_spread']=((q.close_ask-q.close_bid)/(2*mid)).reindex(start).to_numpy()
        f['next_trend24']=px.reindex(ix+pd.Timedelta(hours=1)).to_numpy()-px.reindex(ix-pd.Timedelta(hours=23)).to_numpy()
        f=f.replace([np.inf,-np.inf],np.nan).dropna(subset=COV+['ret','half_spread','annual_vol','next_trend24'])
        assert f.index.is_monotonic_increasing and not f.index.has_duplicates
        result[s]=f
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--spot',type=Path,default=Path('data/binance_public')); p.add_argument('--archive',type=Path); p.add_argument('--futures-directory',type=Path); p.add_argument('--out',type=Path,default=Path('output/regime_holdout_data')); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    if a.futures_directory:
        prices,quotes=read_futures_directory(a.futures_directory); frames=features(prices,quotes); tag='futures_dev'
    elif a.archive:
        prices,quotes=read_futures(a.archive); frames=features(prices,quotes); tag='futures'
    else:
        frames=features(read_spot(a.spot)); tag='spot'
    for s,f in frames.items():
        f.to_parquet(a.out/f'{tag}_{s}.parquet')
        print(tag,s,len(f),f.index[0],f.index[-1],flush=True)


if __name__=='__main__': main()
