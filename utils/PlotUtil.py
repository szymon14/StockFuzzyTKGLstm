import matplotlib.pyplot as plt
import numpy as np

from utils.Features import safe_name
from utils.Metrics import strategy_returns


def _finish(fig, path, show):
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=120)
    if show:
        plt.show(block=True)
    plt.close(fig)


def plot_price_predictions(df, ticker, path=None, show=False):
    """Cena rzeczywista vs predykcja jednodniowa (cena_t * exp(prognozowany zwrot))."""
    d = df[df["ticker"] == ticker].sort_values("target_date")
    actual = d["close_t"] * np.exp(d["y_true"])
    pred = d["close_t"] * np.exp(d["pred"])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    ax1.plot(d["target_date"], actual, label=f"Rzeczywista ({ticker})", color="#1f77b4", linewidth=1.5)
    ax1.plot(d["target_date"], pred, label="Predykcja (1 dzień naprzód)", color="#d62728", linestyle="--", alpha=0.8)
    ax1.set_title(f"Kurs {ticker}: okresy testowe walk-forward", fontsize=14, fontweight="bold")
    ax1.set_ylabel("Cena")
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2.bar(d["target_date"], d["y_true"], color="#999999", alpha=0.6, label="Rzeczywisty log-zwrot")
    ax2.plot(d["target_date"], d["pred"], color="#d62728", linewidth=1.0, label="Prognoza log-zwrotu")
    ax2.set_ylabel("Log-zwrot")
    ax2.set_xlabel("Data")
    ax2.legend(loc="upper left")
    ax2.grid(True, linestyle=":", alpha=0.6)
    _finish(fig, path, show)


def plot_equity(df, cost_bps, path=None, show=False):
    """Skumulowany wynik strategii long/short wg znaku prognozy vs kup i trzymaj."""
    fig, ax = plt.subplots(figsize=(12, 5))
    for col, style in [("pred", "-"), ("naive_last", ":")]:
        port = strategy_returns(df, col, cost_bps)
        ax.plot(port.index, np.cumprod(1 + port["pnl"]), linestyle=style, label=f"Strategia: {col}")
    ax.plot(port.index, np.cumprod(1 + port["bh"]), color="black", alpha=0.6, label="Kup i trzymaj")
    ax.set_title(f"Wartość portfela (koszt {cost_bps} bp na zmianę pozycji)", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    _finish(fig, path, show)


def plot_attention(weights, path=None, show=False):
    """Średnia waga attention dla każdego dnia okna (0 = dzień najstarszy)."""
    if weights is None:
        return
    lags = np.arange(-len(weights) + 1, 1)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(lags, weights, color="#2ca02c")
    ax.set_title("Na które dni okna patrzy model (średnie wagi attention)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Dzień względem ostatniego dnia okna")
    ax.set_ylabel("Waga")
    ax.grid(True, linestyle=":", alpha=0.6)
    _finish(fig, path, show)


def save_all_plots(df, attention, outdir, cost_bps, show=False):
    outdir.mkdir(parents=True, exist_ok=True)
    for t in df["ticker"].unique():
        plot_price_predictions(df, t, outdir / f"price_{safe_name(t)}.png", show)
    plot_equity(df, cost_bps, outdir / "equity.png", show)
    plot_attention(attention, outdir / "attention.png", show)
