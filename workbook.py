"""Teaching examples for factors, trading rules and time-ordered model evaluation."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def demo():
    rng = np.random.default_rng(502)
    dates = pd.bdate_range("2023-01-02", periods=520, name="Date")
    shocks = rng.normal(0, 0.009, (len(dates), 1))
    specific = rng.normal(0.00015, 0.012, (len(dates), 5))
    return pd.DataFrame(
        100 * np.exp(np.cumsum(np.column_stack((specific + shocks, shocks)), axis=0)),
        columns=["A", "B", "C", "D", "E", "fbmklci"],
        index=dates,
    )


def read_csv(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, format="mixed")
    df = df.set_index("date").sort_index().apply(pd.to_numeric)
    if (
        len(df) < 180
        or "fbmklci" not in df
        or df.shape[1] < 3
        or df.index.has_duplicates
        or df.index.hasnans
        or not np.isfinite(df.values).all()
        or (df <= 0).any().any()
    ):
        raise ValueError(
            "Use at least 180 complete, distinct dates, two assets and fbmklci."
        )
    return df


def factors(panel):
    """Illustrate how a risk tilt changes the same universe of momentum ranks."""
    stocks = panel.drop(columns="fbmklci")
    momentum = stocks.pct_change(63, fill_method=None).iloc[-1]
    volatility = stocks.pct_change(fill_method=None).tail(63).std()
    table = pd.DataFrame({"momentum": momentum, "volatility": volatility})
    for label, m in [("growth_tilt", 0.7), ("defensive_tilt", 0.3)]:
        score = m * momentum.rank() + (1 - m) * (-volatility).rank()
        table[label] = score / score.sum()
    return table


def features(price):
    """Use only information known by the close of the feature date."""
    r = price.pct_change(fill_method=None)
    f = pd.DataFrame(
        {
            "ret1": r,
            "ret5": price.pct_change(5, fill_method=None),
            "vol20": r.rolling(20).std(),
            "gap": price / price.rolling(20).mean() - 1,
        }
    )
    # Features at t, orders at t+1 close, position return from t+1 to t+2.
    f["future"] = r.shift(-2)
    return f.dropna()


def compare(price):
    table = features(price)
    n = int(0.7 * len(table))
    # Purge both boundary rows so no training label consumes a holdout price.
    train, test = table.iloc[: n - 2], table.iloc[n:]
    x = train.drop(columns="future")
    y = train.future.gt(0).astype(int)
    if y.nunique() != 2:
        raise ValueError("The training sample must contain moves in both directions.")
    models = {
        "Logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random forest": RandomForestClassifier(
            n_estimators=100, max_depth=5, random_state=42
        ),
    }
    predictions = {"Base rate": np.repeat(y.mean(), len(test))}
    for label, model in models.items():
        model.fit(x, y)
        predictions[label] = model.predict_proba(test[x.columns])[:, 1]
    metrics = {
        k: brier_score_loss(test.future.gt(0).astype(int), v, labels=[0, 1])
        for k, v in predictions.items()
    }
    # Test every rule on the same return dates, including a one-way switching cost.
    trend = price.rolling(5).mean() > price.rolling(20).mean()
    dist = (price - price.rolling(20).mean()) / price.rolling(20).std()
    revert = (
        pd.Series(
            np.where(dist < -2, 1.0, np.where(dist >= 0, 0.0, np.nan)),
            index=price.index,
        )
        .ffill()
        .fillna(0.0)
    )
    position = pd.DataFrame(
        {
            "Hold": 1.0,
            "Trend": trend.loc[test.index].astype(float),
            "Reversion": revert.loc[test.index],
        }
    )
    for key in models:
        position[key] = (predictions[key] > 0.55).astype(float)
    changes = position.sub(position.shift(1, fill_value=0)).abs()
    changes.iloc[-1] += position.iloc[-1]
    net = position.mul(test.future, axis=0) - changes * 0.001
    wealth = (1 + net).cumprod()
    wealth.index = price.index[price.index.get_indexer(wealth.index) + 2]
    wealth.loc[price.index[price.index.get_loc(wealth.index[0]) - 1]] = 1.0
    return pd.Series(metrics, name="brier"), wealth.sort_index()


def draw(wealth, dest, demo_mode):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    fig.subplots_adjust(top=0.71, left=0.09, bottom=0.11, right=0.97)
    fig.text(
        0.08,
        0.90,
        "From signals to delayed execution",
        fontsize=18,
        weight="bold",
        color="#17334c",
    )
    fig.text(
        0.08,
        0.83,
        ("SIMULATION   /   Artificial prices" if demo_mode else "LOCAL PRICES")
        + "   ·   Holdout wealth after switching costs   ·   Initial value = 100",
        color="#475b6d",
        fontsize=10,
    )
    for name, color in zip(
        wealth, ["#657988", "#b34f28", "#32237f", "#1a76ac", "#008773"]
    ):
        ax.plot(100 * wealth[name], color=color, lw=1.6, label=name)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=9, pad=6, colors="#455d6b")
    ax.legend(
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.16),
        frameon=False,
        fontsize=9,
    )
    ax.grid(axis="y", lw=0.5, color="#d1dce5")
    fig.savefig(dest / "signals.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--stock", help="Column to study. Defaults to the first asset.")
    args = parser.parse_args()
    panel = read_csv(args.csv) if args.csv else demo()
    name = args.stock or panel.drop(columns="fbmklci").columns[0]
    dest = ROOT / "local" / ("example" if not args.csv else "panel")
    dest.mkdir(exist_ok=True, parents=True)
    metrics, wealth = compare(panel[name])
    metrics.to_csv(dest / "brier.csv", index_label="classifier")
    wealth.to_csv(dest / "wealth.csv", index_label="Date")
    factors(panel).to_csv(dest / "factors.csv", index_label="asset")
    draw(wealth, dest, args.csv is None)
    print("Simulated data" if not args.csv else "Local prices")
    print(metrics.to_string())
