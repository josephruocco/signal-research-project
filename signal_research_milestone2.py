from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
M1 = ROOT / "output" / "milestone1_analysis"
OUT = ROOT / "output" / "milestone2_analysis"
OUT.mkdir(parents=True, exist_ok=True)

SYMBOLS = ["BTCUSDT", "ETHUSDT"]
FEATURE_SETS = {
    "price_regime": [
        "past_log_vr15",
        "autocorr_1m",
        "realized_vol_24h",
        "trend_strength",
        "macd_norm",
    ],
    "full": [
        "past_log_vr15",
        "autocorr_1m",
        "realized_vol_24h",
        "trend_strength",
        "macd_norm",
        "market_corr",
        "relative_volume",
        "taker_buy_share",
    ],
}
ALL_FEATURES = FEATURE_SETS["full"]
PERIODS_PER_YEAR = 24 * 365
BASE_COST = 0.0005

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 220})


def annualized_sharpe(returns: pd.Series) -> float:
    clean = returns.dropna()
    if len(clean) < 10 or clean.std(ddof=1) == 0:
        return np.nan
    return float(clean.mean() / clean.std(ddof=1) * np.sqrt(PERIODS_PER_YEAR))


def max_drawdown(returns: pd.Series) -> float:
    equity = np.exp(returns.fillna(0).cumsum())
    return float((equity / equity.cummax() - 1).min())


def performance(returns: pd.Series, turnover: pd.Series | None = None) -> dict[str, float]:
    result = {
        "sharpe": annualized_sharpe(returns),
        "total_return": float(np.exp(returns.sum()) - 1),
        "max_drawdown": max_drawdown(returns),
        "annualized_volatility": float(returns.std(ddof=1) * np.sqrt(PERIODS_PER_YEAR)),
    }
    if turnover is not None:
        result["annualized_turnover"] = float(turnover.sum() / (len(turnover) / PERIODS_PER_YEAR))
    return result


def aligned(frame: pd.DataFrame, features: list[str], start: str, end: str) -> pd.DataFrame:
    columns = features + ["target_log_vr_24h", "future_return_1h", "momentum_position"]
    return frame.loc[start:end, columns].replace([np.inf, -np.inf], np.nan).dropna()


def fit_predictions(
    train: dict[str, pd.DataFrame],
    evaluation: dict[str, pd.DataFrame],
    features: list[str],
    alpha: float,
) -> tuple[dict[str, pd.Series], dict[str, pd.Series], dict[str, np.ndarray]]:
    evaluation_predictions: dict[str, pd.Series] = {}
    training_predictions: dict[str, pd.Series] = {}
    coefficients: dict[str, np.ndarray] = {}
    for symbol in SYMBOLS:
        scaler = StandardScaler()
        x_train = scaler.fit_transform(train[symbol][features])
        model = Ridge(alpha=alpha).fit(x_train, train[symbol]["target_log_vr_24h"])
        training_predictions[symbol] = pd.Series(model.predict(x_train), index=train[symbol].index)
        evaluation_predictions[symbol] = pd.Series(
            model.predict(scaler.transform(evaluation[symbol][features])),
            index=evaluation[symbol].index,
        )
        coefficients[symbol] = model.coef_
    return evaluation_predictions, training_predictions, coefficients


def stateful_gate(
    prediction: pd.Series,
    entry_threshold: float,
    exit_threshold: float,
    confirmation: int,
    minimum_hold: int,
) -> pd.Series:
    values = prediction.to_numpy()
    state = np.zeros(len(values), dtype=float)
    active = False
    entry_streak = 0
    held = 0
    for i, value in enumerate(values):
        if active:
            held += 1
            if held >= minimum_hold and value < exit_threshold:
                active = False
                held = 0
                entry_streak = 0
        else:
            entry_streak = entry_streak + 1 if value >= entry_threshold else 0
            if entry_streak >= confirmation:
                active = True
                held = 0
        state[i] = float(active)
    return pd.Series(state, index=prediction.index)


def strategy_returns(
    frame: pd.DataFrame,
    prediction: pd.Series,
    training_prediction: pd.Series,
    entry_quantile: float,
    exit_quantile: float,
    confirmation: int,
    minimum_hold: int,
    direction: int,
    cost: float = BASE_COST,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    entry_threshold = float(training_prediction.quantile(entry_quantile))
    exit_threshold = float(training_prediction.quantile(exit_quantile))
    gate = stateful_gate(prediction, entry_threshold, exit_threshold, confirmation, minimum_hold)
    position = direction * frame["momentum_position"].reindex(prediction.index) * gate
    turnover = position.diff().abs().fillna(position.abs())
    gross = position * frame["future_return_1h"].reindex(prediction.index)
    return gross - cost * turnover, turnover, position


def combine(series: dict[str, pd.Series]) -> pd.Series:
    return pd.concat(series, axis=1).mean(axis=1)


frames = {
    symbol: pd.read_parquet(M1 / f"{symbol}_hourly_research.parquet").sort_index()
    for symbol in SYMBOLS
}

train = {symbol: aligned(frames[symbol], ALL_FEATURES, "2024-02-01", "2024-08-31 23:59") for symbol in SYMBOLS}
validation = {symbol: aligned(frames[symbol], ALL_FEATURES, "2024-09-01", "2024-12-31 23:59") for symbol in SYMBOLS}
development = {symbol: aligned(frames[symbol], ALL_FEATURES, "2024-02-01", "2024-12-31 23:59") for symbol in SYMBOLS}
test = {symbol: aligned(frames[symbol], ALL_FEATURES, "2025-01-02", "2025-11-28 23:59") for symbol in SYMBOLS}

print("Selecting Milestone 2 rule on the 2024 validation period")
candidate_rows: list[dict] = []
prediction_cache: dict[tuple[str, float], tuple[dict[str, pd.Series], dict[str, pd.Series]]] = {}
for feature_name, features in FEATURE_SETS.items():
    for alpha in [0.01, 0.1, 1.0, 10.0]:
        train_subset = {symbol: train[symbol][features + ["target_log_vr_24h", "future_return_1h", "momentum_position"]] for symbol in SYMBOLS}
        validation_subset = {symbol: validation[symbol][features + ["target_log_vr_24h", "future_return_1h", "momentum_position"]] for symbol in SYMBOLS}
        preds, train_preds, _ = fit_predictions(train_subset, validation_subset, features, alpha)
        prediction_cache[(feature_name, alpha)] = (preds, train_preds)
        for entry_q, gap, confirmation, minimum_hold, direction in product(
            [0.50, 0.60, 0.70, 0.80],
            [0.10, 0.20],
            [1, 2, 4],
            [0, 6, 12, 24],
            [1, -1],
        ):
            exit_q = max(0.10, entry_q - gap)
            net_by_symbol = {}
            turnover_by_symbol = {}
            for symbol in SYMBOLS:
                net, turnover, _ = strategy_returns(
                    validation_subset[symbol], preds[symbol], train_preds[symbol],
                    entry_q, exit_q, confirmation, minimum_hold, direction,
                )
                net_by_symbol[symbol] = net
                turnover_by_symbol[symbol] = turnover
            portfolio = combine(net_by_symbol)
            turnover = combine(turnover_by_symbol)
            metrics = performance(portfolio, turnover)
            candidate_rows.append(
                {
                    "feature_set": feature_name,
                    "alpha": alpha,
                    "entry_quantile": entry_q,
                    "exit_quantile": exit_q,
                    "confirmation_hours": confirmation,
                    "minimum_hold_hours": minimum_hold,
                    "direction": "momentum" if direction == 1 else "reversal",
                    **metrics,
                }
            )

candidates = pd.DataFrame(candidate_rows).sort_values("sharpe", ascending=False).reset_index(drop=True)
candidates.to_csv(OUT / "validation_parameter_sweep.csv", index=False)
best = candidates.iloc[0].to_dict()
best_direction = 1 if best["direction"] == "momentum" else -1
best_features = FEATURE_SETS[str(best["feature_set"])]

development_subset = {symbol: development[symbol][best_features + ["target_log_vr_24h", "future_return_1h", "momentum_position"]] for symbol in SYMBOLS}
test_subset = {symbol: test[symbol][best_features + ["target_log_vr_24h", "future_return_1h", "momentum_position"]] for symbol in SYMBOLS}
test_predictions, development_predictions, coefficients = fit_predictions(
    development_subset, test_subset, best_features, float(best["alpha"])
)

gross_by_symbol: dict[str, pd.Series] = {}
turnover_by_symbol: dict[str, pd.Series] = {}
position_by_symbol: dict[str, pd.Series] = {}
net_by_symbol: dict[str, pd.Series] = {}
prediction_correlations = {}
for symbol in SYMBOLS:
    net, turnover, position = strategy_returns(
        test_subset[symbol], test_predictions[symbol], development_predictions[symbol],
        float(best["entry_quantile"]), float(best["exit_quantile"]),
        int(best["confirmation_hours"]), int(best["minimum_hold_hours"]),
        best_direction,
    )
    gross_by_symbol[symbol] = net + BASE_COST * turnover
    turnover_by_symbol[symbol] = turnover
    position_by_symbol[symbol] = position
    net_by_symbol[symbol] = net
    prediction_correlations[symbol] = float(test_predictions[symbol].corr(test_subset[symbol]["target_log_vr_24h"]))

m2_net = combine(net_by_symbol)
m2_gross = combine(gross_by_symbol)
m2_turnover = combine(turnover_by_symbol)
m2_position = pd.concat(position_by_symbol, axis=1)
m2_metrics = performance(m2_net, m2_turnover)
m2_metrics["prediction_correlation"] = float(np.mean(list(prediction_correlations.values())))
m2_metrics["active_fraction"] = float((m2_position.abs().mean(axis=1) > 0).mean())

print("Building benchmark rules")
always_on = combine(
    {
        symbol: test_subset[symbol]["momentum_position"] * test_subset[symbol]["future_return_1h"]
        - BASE_COST * test_subset[symbol]["momentum_position"].diff().abs().fillna(1)
        for symbol in SYMBOLS
    }
)
always_on_metrics = performance(always_on)

m1_predictions, m1_development_predictions, _ = fit_predictions(
    {symbol: development[symbol][ALL_FEATURES + ["target_log_vr_24h", "future_return_1h", "momentum_position"]] for symbol in SYMBOLS},
    {symbol: test[symbol][ALL_FEATURES + ["target_log_vr_24h", "future_return_1h", "momentum_position"]] for symbol in SYMBOLS},
    ALL_FEATURES,
    0.01,
)
m1_returns = {}
for symbol in SYMBOLS:
    pred = m1_predictions[symbol]
    threshold = float(m1_development_predictions[symbol].quantile(0.70))
    gate = (pred >= threshold).astype(float).rolling(2, min_periods=2).min().fillna(0)
    position = test[symbol]["momentum_position"].reindex(pred.index) * gate
    turnover = position.diff().abs().fillna(position.abs())
    m1_returns[symbol] = position * test[symbol]["future_return_1h"].reindex(pred.index) - BASE_COST * turnover
m1_net = combine(m1_returns)
m1_metrics = performance(m1_net)

cost_rows = []
for bps in [0, 2.5, 5, 7.5, 10, 15]:
    cost = bps / 10000
    net = m2_gross - cost * m2_turnover
    cost_rows.append({"cost_bps": bps, **performance(net, m2_turnover)})
cost_sensitivity = pd.DataFrame(cost_rows)
cost_sensitivity.to_csv(OUT / "cost_sensitivity.csv", index=False)

monthly = pd.DataFrame(
    {
        "Milestone 2": m2_net.resample("ME").sum().pipe(np.exp).sub(1),
        "Milestone 1": m1_net.resample("ME").sum().pipe(np.exp).sub(1),
        "Always-on momentum": always_on.resample("ME").sum().pipe(np.exp).sub(1),
    }
)
monthly.to_csv(OUT / "monthly_returns.csv")

coefficient_rows = []
for symbol in SYMBOLS:
    for feature, coefficient in zip(best_features, coefficients[symbol]):
        coefficient_rows.append({"symbol": symbol, "feature": feature, "standardized_coefficient": coefficient})
pd.DataFrame(coefficient_rows).to_csv(OUT / "model_coefficients.csv", index=False)

print("Running daily block bootstrap")
daily = m2_net.resample("D").sum().dropna()
rng = np.random.default_rng(890)
bootstrap_rows = []
for _ in range(3000):
    sample = pd.Series(rng.choice(daily.to_numpy(), size=len(daily), replace=True))
    bootstrap_rows.append(
        {
            "total_return": np.exp(sample.sum()) - 1,
            "sharpe": sample.mean() / sample.std(ddof=1) * np.sqrt(365) if sample.std(ddof=1) > 0 else np.nan,
        }
    )
bootstrap = pd.DataFrame(bootstrap_rows)
bootstrap.to_csv(OUT / "bootstrap_distribution.csv", index=False)
confidence = {
    metric: [float(bootstrap[metric].quantile(0.025)), float(bootstrap[metric].quantile(0.975))]
    for metric in ["total_return", "sharpe"]
}

benchmark_rows = [
    {"strategy": "Always-on momentum", **always_on_metrics},
    {"strategy": "Milestone 1 gate", **m1_metrics},
    {"strategy": "Milestone 2 selected rule", **m2_metrics},
]
benchmark_table = pd.DataFrame(benchmark_rows)
benchmark_table.to_csv(OUT / "strategy_comparison.csv", index=False)

print("Creating Milestone 2 figures")
comparison = pd.concat(
    {
        "Always-on momentum": always_on,
        "Milestone 1 gate": m1_net,
        "Milestone 2 selected rule": m2_net,
    },
    axis=1,
).dropna()
equity = 100 * (np.exp(comparison.cumsum()) - 1)
plt.figure(figsize=(12, 5.5))
for column, width in zip(equity.columns, [1.5, 1.7, 2.6]):
    plt.plot(equity.index, equity[column], label=column, linewidth=width)
plt.axhline(0, color="black", linewidth=0.8)
plt.ylabel("Cumulative net return (%)")
plt.title("Public Binance BTC-ETH Portfolio, 2025 Evaluation")
plt.legend(fontsize=9)
plt.tight_layout()
plt.savefig(OUT / "oos_equity_comparison.png", bbox_inches="tight")
plt.close()

top = candidates.head(30).sort_values("sharpe")
labels = [
    f"{row.direction[:3]} | q{row.entry_quantile:.1f}/{row.exit_quantile:.1f} | c{int(row.confirmation_hours)} h{int(row.minimum_hold_hours)}"
    for row in top.itertuples()
]
plt.figure(figsize=(10, 8))
colors = ["#4472C4" if value == "momentum" else "#C0504D" for value in top["direction"]]
plt.barh(labels, top["sharpe"], color=colors)
plt.xlabel("2024 validation net Sharpe")
plt.title("Top Validation Rules")
plt.tick_params(axis="y", labelsize=7)
plt.tight_layout()
plt.savefig(OUT / "validation_top_rules.png", bbox_inches="tight")
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
axes[0].plot(cost_sensitivity["cost_bps"], cost_sensitivity["sharpe"], marker="o", color="#17365D")
axes[0].axhline(0, color="black", linewidth=0.8)
axes[0].set_xlabel("One-way cost (basis points)")
axes[0].set_ylabel("2025 net Sharpe")
axes[0].set_title("Trading-cost sensitivity")
axes[1].plot(cost_sensitivity["cost_bps"], 100 * cost_sensitivity["total_return"], marker="o", color="#548235")
axes[1].axhline(0, color="black", linewidth=0.8)
axes[1].set_xlabel("One-way cost (basis points)")
axes[1].set_ylabel("2025 total return (%)")
axes[1].set_title("Net-return sensitivity")
fig.tight_layout()
fig.savefig(OUT / "cost_sensitivity.png", bbox_inches="tight")
plt.close(fig)

monthly_plot = 100 * monthly
ax = monthly_plot.plot(kind="bar", figsize=(12, 5.5), color=["#17365D", "#C0504D", "#A5A5A5"])
ax.axhline(0, color="black", linewidth=0.8)
ax.set_ylabel("Monthly net return (%)")
ax.set_xlabel("")
ax.set_title("Monthly Evaluation Results")
ax.set_xticklabels([index.strftime("%b") for index in monthly.index], rotation=0)
plt.tight_layout()
plt.savefig(OUT / "monthly_returns.png", bbox_inches="tight")
plt.close()

summary = {
    "data": {
        "source": "Binance Public Data monthly spot klines from data.binance.vision",
        "symbols": SYMBOLS,
        "source_frequency": "one minute",
        "decision_frequency": "hourly",
        "development_period": "2024-02-01 through 2024-12-31",
        "validation_period": "2024-09-01 through 2024-12-31",
        "evaluation_period": "2025-01-02 through 2025-11-28",
    },
    "selected_rule": best,
    "evaluation": m2_metrics,
    "prediction_correlations": prediction_correlations,
    "bootstrap_95_percent_intervals": confidence,
    "benchmarks": {
        "always_on_momentum": always_on_metrics,
        "milestone_1_gate": m1_metrics,
    },
}
with open(OUT / "summary.json", "w", encoding="utf-8") as handle:
    json.dump(summary, handle, indent=2)

print(json.dumps(summary, indent=2))
