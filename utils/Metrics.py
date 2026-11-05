"""Metryki prognoz zwrotów i prosta strategia long/short do oceny użyteczności."""
import numpy as np
import pandas as pd

# kolumny z predykcjami w ramce wyników: model + benchmarki
BASELINES = {
    "naive_zero": "Błądzenie losowe: jutro cena = dziś (zwrot 0)",
    "naive_mean": "Średni zwrot z okresu treningowego (dryf)",
    "naive_last": "Jutrzejszy zwrot = dzisiejszy zwrot",
}


def add_baselines(df):
    df = df.copy()
    df["naive_zero"] = 0.0
    df["naive_mean"] = df["train_mean"]
    df["naive_last"] = df["last_ret"]
    return df


def strategy_returns(df, pred_col, cost_bps=5.0):
    """Dzienny zwrot portfela równoważonego: pozycja = znak prognozy (+1/-1/0), z kosztami."""
    d = df.sort_values(["ticker", "target_date"]).copy()
    pos = np.sign(d[pred_col])
    simple = np.expm1(d["y_true"])
    turnover = pos.groupby(d["ticker"]).diff().abs().fillna(pos.abs())
    d["pnl"] = pos * simple - turnover * cost_bps / 1e4
    d["bh"] = simple
    return d.groupby("target_date")[["pnl", "bh"]].mean()


def _sharpe(r):
    s = r.std()
    return float(r.mean() / s * np.sqrt(252)) if s > 0 else float("nan")


def evaluate(df, pred_col, cost_bps=5.0):
    y = df["y_true"].to_numpy()
    p = df[pred_col].to_numpy()
    err = y - p
    nz = (y != 0) & (p != 0)
    port = strategy_returns(df, pred_col, cost_bps)
    price_true = df["close_t"] * np.exp(y)
    price_pred = df["close_t"] * np.exp(p)
    price_rmse = np.sqrt(np.mean((price_true - price_pred) ** 2))
    price_rmse_naive = np.sqrt(np.mean((price_true - df["close_t"]) ** 2))
    return {
        "n": len(df),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        # R² out-of-sample względem prognozy zerowej (Campbell-Thompson); > 0 = lepiej niż błądzenie losowe
        "r2_oos": float(1 - np.sum(err ** 2) / np.sum(y ** 2)),
        "dir_acc": float(np.mean(np.sign(y[nz]) == np.sign(p[nz]))) if nz.any() else float("nan"),
        "price_rmse_vs_naive": float(price_rmse / price_rmse_naive),  # < 1 = lepiej niż "cena jak wczoraj"
        "sharpe": _sharpe(port["pnl"]),
        "cum_ret": float(np.prod(1 + port["pnl"]) - 1),
        "sharpe_bh": _sharpe(port["bh"]),
        "cum_ret_bh": float(np.prod(1 + port["bh"]) - 1),
    }


def metrics_table(df, pred_cols, cost_bps=5.0, by_ticker=False):
    rows = []
    groups = df.groupby("ticker") if by_ticker else [("ALL", df)]
    for ticker, g in groups:
        for col in pred_cols:
            rows.append({"ticker": ticker, "model": col, **evaluate(g, col, cost_bps)})
    return pd.DataFrame(rows)
