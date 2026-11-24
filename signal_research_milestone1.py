from __future__ import annotations

import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import kurtosis, skew
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data" / "binance_public"
OUT = ROOT / "output" / "milestone1_analysis"
CACHE.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "XRPUSDT"]
PRIMARY = ["BTCUSDT", "ETHUSDT"]
MONTHS = pd.period_range("2024-01", "2025-11", freq="M")
KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
]
FEATURES = [
    "past_log_vr15",
    "autocorr_1m",
    "realized_vol_24h",
    "trend_strength",
    "macd_norm",
    "market_corr",
    "relative_volume",
    "taker_buy_share",
]
ITERATIONS = {
    "1. Past variance ratio": ["past_log_vr15"],
    "2. Price regime block": ["past_log_vr15", "autocorr_1m", "realized_vol_24h", "trend_strength", "macd_norm"],
    "3. Add market correlation": ["past_log_vr15", "autocorr_1m", "realized_vol_24h", "trend_strength", "macd_norm", "market_corr"],
    "4. Add trade flow": FEATURES,
}

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 220})


def download_month(symbol: str, interval: str, month: pd.Period) -> Path:
    filename = f"{symbol}-{interval}-{month}.zip"
    path = CACHE / filename
    if path.exists():
        return path
    url = f"https://data.binance.vision/data/spot/monthly/klines/{symbol}/{interval}/{filename}"
    request = urllib.request.Request(url, headers={"User-Agent": "signal-research/1.0"})
    temporary = path.with_suffix(".tmp")
    with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as stream:
        shutil.copyfileobj(response, stream)
    temporary.replace(path)
    return path


def load_base(symbol: str) -> pd.DataFrame:
    interval = "1m" if symbol in PRIMARY else "5m"
    parsed = CACHE / f"{symbol}_{interval}_2024-01_2025-11.parquet"
    if parsed.exists():
        return pd.read_parquet(parsed).sort_index()

    monthly = []
    for month in MONTHS:
        archive = download_month(symbol, interval, month)
        with zipfile.ZipFile(archive) as zipped:
            member = zipped.namelist()[0]
            with zipped.open(member) as stream:
                block = pd.read_csv(stream, header=None, names=KLINE_COLUMNS)
        timestamp_unit = "us" if block["open_time"].max() > 10**14 else "ms"
        block.index = pd.to_datetime(block["open_time"], unit=timestamp_unit, utc=True)
        monthly.append(block)

    frame = pd.concat(monthly)
    numeric = ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base", "taker_buy_quote"]
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="coerce")
    frame = frame[["close", "quote_volume", "taker_buy_quote"]].dropna().sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    frame.to_parquet(parsed)
    return frame


def log_vr_from_returns(values: np.ndarray, block: int = 15) -> float:
    count = len(values) // block
    if count < 4:
        return np.nan
    minute = values[: count * block]
    block_returns = minute.reshape(count, block).sum(axis=1)
    minute_var = np.var(minute, ddof=1)
    block_var = np.var(block_returns, ddof=1)
    if minute_var <= 0 or block_var <= 0:
        return np.nan
    return float(np.log(block_var / (block * minute_var)))


def minute_metrics(log_price: np.ndarray, positions: np.ndarray, horizons=(6, 12, 24)) -> dict[str, np.ndarray]:
    returns = np.diff(log_price, prepend=np.nan)
    past_vr = np.full(len(positions), np.nan)
    autocorr = np.full(len(positions), np.nan)
    realized_vol = np.full(len(positions), np.nan)
    trend = np.full(len(positions), np.nan)
    targets = {h: np.full(len(positions), np.nan) for h in horizons}

    for j, pos in enumerate(positions):
        past = returns[pos - 1439 : pos + 1]
        past_vr[j] = log_vr_from_returns(past)
        if np.std(past[:-1]) > 0 and np.std(past[1:]) > 0:
            autocorr[j] = np.corrcoef(past[:-1], past[1:])[0, 1]
        realized_vol[j] = np.sqrt(np.sum(past**2)) * np.sqrt(365.0)
        trend[j] = abs(log_price[pos] - log_price[pos - 1440]) / (np.sqrt(np.sum(past**2)) + 1e-12)
        for horizon in horizons:
            end = pos + horizon * 60
            if end >= len(log_price):
                continue
            forward = np.diff(log_price[pos : end + 1])
            targets[horizon][j] = log_vr_from_returns(forward)

    return {
        "past_log_vr15": past_vr,
        "autocorr_1m": autocorr,
        "realized_vol_24h": realized_vol,
        "trend_strength": trend,
        **{f"target_log_vr_{h}h": values for h, values in targets.items()},
    }


def build_symbol_hourly(symbol: str, market_corr: pd.Series) -> pd.DataFrame:
    base = load_base(symbol)
    log_price = np.log(base["close"].astype(float).to_numpy())
    positions = np.arange(1440, len(base) - 1441, 60)
    index = base.index[positions]
    metrics = minute_metrics(log_price, positions)
    hourly = pd.DataFrame(metrics, index=index)

    hourly_close = base["close"].resample("1h").last().reindex(index)
    hourly_log = np.log(hourly_close)
    ema_fast = hourly_log.ewm(span=12, adjust=False).mean()
    ema_slow = hourly_log.ewm(span=26, adjust=False).mean()
    hourly_ret = hourly_log.diff()
    macd_scale = hourly_ret.rolling(24).std().clip(lower=1e-4)
    hourly["macd_norm"] = (ema_fast - ema_slow) / macd_scale

    volume_usdt = base["quote_volume"].resample("1h").sum().reindex(index)
    hourly["relative_volume"] = volume_usdt / (volume_usdt.rolling(24).mean() + 1e-12)
    taker_buy = base["taker_buy_quote"].resample("1h").sum().reindex(index)
    hourly["taker_buy_share"] = taker_buy / (volume_usdt + 1e-12)
    hourly["market_corr"] = market_corr.reindex(index).to_numpy()
    hourly["past_return_24h"] = hourly_log - hourly_log.shift(24)
    hourly["future_return_1h"] = hourly_log.shift(-1) - hourly_log
    hourly["momentum_position"] = np.sign(hourly["past_return_24h"]).replace(0, np.nan).ffill().fillna(0)
    return hourly


def build_market_correlation(bases: dict[str, pd.DataFrame]) -> pd.Series:
    five_minute = pd.DataFrame(
        {
            symbol: np.log(frame["close"].resample("5min").last()).diff()
            for symbol, frame in bases.items()
        }
    ).dropna()
    values = five_minute.to_numpy()
    hourly_positions = np.arange(287, len(five_minute), 12)
    result = np.full(len(hourly_positions), np.nan)
    upper = np.triu_indices(len(SYMBOLS), k=1)
    for j, pos in enumerate(hourly_positions):
        window = values[pos - 287 : pos + 1]
        result[j] = np.nanmean(np.corrcoef(window, rowvar=False)[upper])
    return pd.Series(result, index=five_minute.index[hourly_positions], name="market_corr")


def annualized_sharpe(returns: pd.Series) -> float:
    clean = returns.dropna()
    if len(clean) < 10 or clean.std(ddof=1) == 0:
        return np.nan
    return float(clean.mean() / clean.std(ddof=1) * np.sqrt(24 * 365))


def max_drawdown(returns: pd.Series) -> float:
    equity = np.exp(returns.fillna(0).cumsum())
    return float((equity / equity.cummax() - 1).min())


def net_strategy(frame: pd.DataFrame, prediction: pd.Series | None, quantile: float | None, cost=0.0005) -> pd.Series:
    if prediction is None:
        gate = pd.Series(1.0, index=frame.index)
    else:
        threshold = prediction.attrs["threshold"] if quantile is None else prediction.quantile(quantile)
        raw_gate = (prediction > threshold).astype(float)
        gate = raw_gate.rolling(2, min_periods=2).min().fillna(0.0)
    position = frame["momentum_position"] * gate
    turnover = position.diff().abs().fillna(position.abs())
    return position * frame["future_return_1h"] - cost * turnover


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, features: list[str], alpha: float) -> tuple[pd.Series, Ridge, StandardScaler]:
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[features])
    model = Ridge(alpha=alpha)
    model.fit(x_train, train["target_log_vr_24h"])
    prediction = pd.Series(model.predict(scaler.transform(test[features])), index=test.index)
    return prediction, model, scaler


def aligned_sample(frame: pd.DataFrame, features: list[str], start: str, end: str) -> pd.DataFrame:
    columns = features + ["target_log_vr_24h", "future_return_1h", "momentum_position"]
    return frame.loc[start:end, columns].replace([np.inf, -np.inf], np.nan).dropna()


def tune_feature_set(frames: dict[str, pd.DataFrame], features: list[str]) -> dict:
    train = {s: aligned_sample(frames[s], features, "2024-02-01", "2024-08-31 23:59") for s in PRIMARY}
    validation = {s: aligned_sample(frames[s], features, "2024-09-01", "2024-12-31 23:59") for s in PRIMARY}
    best = None
    for alpha in [0.01, 0.1, 1.0, 10.0]:
        predictions = {}
        for symbol in PRIMARY:
            predictions[symbol], _, _ = fit_predict(train[symbol], validation[symbol], features, alpha)
        for quantile in [0.30, 0.40, 0.50, 0.60, 0.70]:
            returns = []
            corrs = []
            for symbol in PRIMARY:
                pred = predictions[symbol]
                pred.attrs["threshold"] = float(pred.quantile(quantile))
                returns.append(net_strategy(validation[symbol], pred, None))
                corrs.append(pred.corr(validation[symbol]["target_log_vr_24h"]))
            portfolio = pd.concat(returns, axis=1).mean(axis=1)
            score = annualized_sharpe(portfolio)
            candidate = {
                "alpha": alpha,
                "quantile": quantile,
                "validation_sharpe": score,
                "validation_corr": float(np.nanmean(corrs)),
            }
            if best is None or candidate["validation_sharpe"] > best["validation_sharpe"]:
                best = candidate
    return best


def evaluate_feature_set(frames: dict[str, pd.DataFrame], features: list[str], tuning: dict) -> dict:
    predictions = {}
    returns = []
    correlations = []
    for symbol in PRIMARY:
        development = aligned_sample(frames[symbol], features, "2024-02-01", "2024-12-31 23:59")
        test = aligned_sample(frames[symbol], features, "2025-01-02", "2025-11-28 23:59")
        pred, model, scaler = fit_predict(development, test, features, tuning["alpha"])
        development_prediction = pd.Series(model.predict(scaler.transform(development[features])), index=development.index)
        pred.attrs["threshold"] = float(development_prediction.quantile(tuning["quantile"]))
        predictions[symbol] = pred
        returns.append(net_strategy(test, pred, None))
        correlations.append(pred.corr(test["target_log_vr_24h"]))
    portfolio = pd.concat(returns, axis=1, keys=PRIMARY).mean(axis=1)
    return {
        "prediction_corr": float(np.nanmean(correlations)),
        "sharpe": annualized_sharpe(portfolio),
        "total_return": float(np.exp(portfolio.sum()) - 1),
        "max_drawdown": max_drawdown(portfolio),
        "returns": portfolio,
        "predictions": predictions,
        **tuning,
    }


def baseline_returns(frames: dict[str, pd.DataFrame]) -> pd.Series:
    results = []
    for symbol in PRIMARY:
        test = aligned_sample(frames[symbol], ["past_log_vr15"], "2025-01-02", "2025-11-28 23:59")
        results.append(net_strategy(test, None, None))
    return pd.concat(results, axis=1).mean(axis=1)


def save_figure(name: str):
    plt.tight_layout()
    plt.savefig(OUT / name, bbox_inches="tight")
    plt.close()


print("Loading five-symbol public market data")
bases = {symbol: load_base(symbol) for symbol in SYMBOLS}
market_corr = build_market_correlation(bases)
frames = {symbol: build_symbol_hourly(symbol, market_corr) for symbol in PRIMARY}
for symbol, frame in frames.items():
    frame.to_parquet(OUT / f"{symbol}_hourly_research.parquet")

print("Building feature survey")
survey_sample = pd.concat(
    [frames[symbol].loc["2024", FEATURES].assign(symbol=symbol) for symbol in PRIMARY]
).replace([np.inf, -np.inf], np.nan).dropna()
stats_rows = []
for symbol in PRIMARY:
    for feature in FEATURES:
        values = frames[symbol].loc["2024", feature].replace([np.inf, -np.inf], np.nan).dropna()
        stats_rows.append(
            {
                "symbol": symbol,
                "feature": feature,
                "mean": values.mean(),
                "std": values.std(),
                "skew": skew(values, bias=False),
                "kurtosis": kurtosis(values, fisher=True, bias=False),
                "observations": len(values),
            }
        )
feature_stats = pd.DataFrame(stats_rows)
feature_stats.to_csv(OUT / "feature_summary_statistics.csv", index=False)

btc_2024 = frames["BTCUSDT"].loc["2024", FEATURES].replace([np.inf, -np.inf], np.nan).dropna()
btc_corr = btc_2024.corr()
btc_corr.to_csv(OUT / "btc_feature_correlation.csv")

target_corr_rows = []
for symbol in PRIMARY:
    for feature in FEATURES:
        for horizon in [6, 12, 24]:
            sample = frames[symbol].loc["2024", [feature, f"target_log_vr_{horizon}h"]].dropna()
            target_corr_rows.append(
                {
                    "symbol": symbol,
                    "feature": feature,
                    "horizon_hours": horizon,
                    "correlation": sample.corr().iloc[0, 1],
                }
            )
target_corr = pd.DataFrame(target_corr_rows)
target_corr.to_csv(OUT / "feature_target_correlations.csv", index=False)

cross_asset = pd.Series(
    {
        feature: frames["BTCUSDT"].loc["2024", feature].corr(frames["ETHUSDT"].loc["2024", feature])
        for feature in FEATURES
    },
    name="BTC_ETH_correlation",
)
cross_asset.to_csv(OUT / "btc_eth_feature_correlations.csv")

print("Running improvement loop")
iteration_results = {}
for label, feature_set in ITERATIONS.items():
    tuning = tune_feature_set(frames, feature_set)
    iteration_results[label] = evaluate_feature_set(frames, feature_set, tuning)
    print(label, {k: v for k, v in iteration_results[label].items() if k not in {"returns", "predictions"}})

print("Selecting best standalone feature")
standalone_candidates = {}
for feature in FEATURES:
    tuning = tune_feature_set(frames, [feature])
    standalone_candidates[feature] = evaluate_feature_set(frames, [feature], tuning)
best_standalone_name = max(standalone_candidates, key=lambda key: standalone_candidates[key]["validation_sharpe"])
best_standalone = standalone_candidates[best_standalone_name]

best_iteration_name = "4. Add trade flow"
best_iteration = iteration_results[best_iteration_name]
baseline = baseline_returns(frames)

metrics_rows = []
for label, result in iteration_results.items():
    metrics_rows.append(
        {
            "iteration": label,
            "feature_count": len(ITERATIONS[label]),
            "alpha": result["alpha"],
            "gate_quantile": result["quantile"],
            "validation_sharpe": result["validation_sharpe"],
            "oos_prediction_corr": result["prediction_corr"],
            "oos_sharpe": result["sharpe"],
            "oos_total_return": result["total_return"],
            "oos_max_drawdown": result["max_drawdown"],
        }
    )
iteration_metrics = pd.DataFrame(metrics_rows)
iteration_metrics.to_csv(OUT / "improvement_loop_metrics.csv", index=False)

baseline_metrics = {
    "sharpe": annualized_sharpe(baseline),
    "total_return": float(np.exp(baseline.sum()) - 1),
    "max_drawdown": max_drawdown(baseline),
}

print("Creating figures")
fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
for ax, feature in zip(axes.flat, FEATURES):
    for symbol, color in zip(PRIMARY, ["#17365D", "#C0504D"]):
        values = frames[symbol].loc["2024", feature].replace([np.inf, -np.inf], np.nan).dropna()
        low, high = values.quantile([0.01, 0.99])
        ax.hist(values.clip(low, high), bins=60, density=True, histtype="step", linewidth=1.4, label=symbol, color=color)
    ax.set_title(feature.replace("_", " ").title(), fontsize=11)
    ax.tick_params(labelsize=8)
axes[0, 0].legend(fontsize=8)
fig.suptitle("BTC and ETH Feature Distributions, 2024", fontsize=16)
save_figure("feature_distributions.png")

plt.figure(figsize=(9, 7))
sns.heatmap(btc_corr, cmap="vlag", center=0, annot=True, fmt=".2f", annot_kws={"size": 8})
plt.title("BTCUSDT Feature Correlation Matrix, 2024")
save_figure("feature_correlation_heatmap.png")

plot_corr = target_corr.pivot_table(index=["symbol", "feature"], columns="horizon_hours", values="correlation")
fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for ax, symbol in zip(axes, PRIMARY):
    block = plot_corr.loc[symbol]
    block.plot(kind="bar", ax=ax)
    ax.set_title(symbol)
    ax.set_xlabel("")
    ax.set_ylabel("Correlation with future log VR")
    ax.tick_params(axis="x", labelrotation=45, labelsize=8)
    ax.legend(title="Horizon", labels=["6h", "12h", "24h"], fontsize=8)
fig.suptitle("Feature Correlation with Future Variance-Ratio Targets, 2024")
save_figure("feature_target_correlations.png")

plt.figure(figsize=(10, 4.8))
cross_asset.sort_values().plot(kind="barh", color="#4472C4")
plt.axvline(0, color="black", linewidth=0.8)
plt.xlabel("BTC-ETH feature correlation")
plt.title("Corresponding BTC and ETH Feature Correlations, 2024")
save_figure("btc_eth_feature_correlations.png")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
iteration_metrics.plot(x="iteration", y="oos_prediction_corr", marker="o", ax=axes[0], legend=False, color="#17365D")
axes[0].axhline(best_standalone["prediction_corr"], color="#C0504D", linestyle="--", label="Best standalone")
axes[0].set_ylabel("2025 prediction correlation")
axes[0].tick_params(axis="x", labelrotation=30, labelsize=8)
axes[0].legend(fontsize=8)
iteration_metrics.plot(x="iteration", y="oos_sharpe", marker="o", ax=axes[1], legend=False, color="#548235")
axes[1].axhline(best_standalone["sharpe"], color="#C0504D", linestyle="--", label="Best standalone")
axes[1].axhline(baseline_metrics["sharpe"], color="#7F7F7F", linestyle=":", label="Always-on momentum")
axes[1].set_ylabel("2025 net Sharpe")
axes[1].tick_params(axis="x", labelrotation=30, labelsize=8)
axes[1].legend(fontsize=8)
fig.suptitle("Improvement Loop on the Clean 2025 Sample")
save_figure("improvement_loop.png")

comparison = pd.concat(
    [
        baseline.rename("Always-on momentum"),
        best_standalone["returns"].rename(f"Best standalone: {best_standalone_name}"),
        best_iteration["returns"].rename(f"Combined: {best_iteration_name}"),
    ],
    axis=1,
).dropna()
equity = np.exp(comparison.cumsum()) - 1
plt.figure(figsize=(12, 5.5))
for column, width in zip(equity.columns, [1.6, 1.8, 2.5]):
    plt.plot(equity.index, 100 * equity[column], label=column, linewidth=width)
plt.axhline(0, color="black", linewidth=0.8)
plt.ylabel("Cumulative net return (%)")
plt.title("BTC-ETH Momentum Portfolio with Regime Gates, Clean 2025 Test")
plt.legend(fontsize=9)
save_figure("final_oos_equity.png")

summary = {
    "data": {
        "start": str(frames["BTCUSDT"].index.min()),
        "end": str(frames["BTCUSDT"].index.max()),
        "symbols": SYMBOLS,
        "primary_symbols": PRIMARY,
        "sampling": "one-minute BTC/ETH data, five-minute cross-asset data, hourly decisions",
        "source": "Binance Public Data monthly spot klines",
    },
    "best_standalone": {
        "feature": best_standalone_name,
        **{k: v for k, v in best_standalone.items() if k not in {"returns", "predictions"}},
    },
    "best_iteration": {
        "name": best_iteration_name,
        "features": ITERATIONS[best_iteration_name],
        **{k: v for k, v in best_iteration.items() if k not in {"returns", "predictions"}},
    },
    "baseline": baseline_metrics,
    "feature_correlations": cross_asset.to_dict(),
}
with open(OUT / "summary.json", "w", encoding="utf-8") as handle:
    json.dump(summary, handle, indent=2)

print(json.dumps(summary, indent=2))
