"""Główny skrypt: walidacja walk-forward modelu dla klasy aktywów, benchmarki, wykresy
i (opcjonalnie) prognoza na kolejny dzień.

Przykłady:
    python StockPrediction.py --asset-class stocks
    python StockPrediction.py --asset-class metals --pooling attention --bidirectional
    python StockPrediction.py --tickers AAPL MSFT --context ^GSPC ^VIX --forecast
    python StockPrediction.py --synthetic --quick          # test bez internetu
"""
import argparse
from pathlib import Path

import matplotlib
import pandas as pd

from config import Config, ASSET_CLASSES

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="StockFuzzyTKGLstm: prognoza log-zwrotów")
    p.add_argument("--asset-class", default="stocks", choices=list(ASSET_CLASSES))
    p.add_argument("--tickers", nargs="+", help="własna lista instrumentów (nadpisuje klasę)")
    p.add_argument("--context", nargs="*", help="własne instrumenty kontekstowe")
    p.add_argument("--period", default="10y")
    p.add_argument("--pooling", default="self_attention", choices=["last", "attention", "self_attention"])
    p.add_argument("--bidirectional", action="store_true")
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--n-fuzzy", type=int, default=5)
    p.add_argument("--n-rules", type=int, default=16)
    p.add_argument("--seq-length", type=int, default=60)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--folds", type=int, default=4)
    p.add_argument("--test-days", type=int, default=126)
    p.add_argument("--cost-bps", type=float, default=5.0)
    p.add_argument("--sentiment", action="store_true", help="dodaj cechy sentymentu (najpierw BuildSentiment.py)")
    p.add_argument("--synthetic", action="store_true", help="dane syntetyczne zamiast Yahoo")
    p.add_argument("--offline", action="store_true", help="tylko dane z cache")
    p.add_argument("--forecast", action="store_true", help="po walidacji: model na wszystkich danych + prognoza")
    p.add_argument("--no-eval", action="store_true", help="pomiń walk-forward (np. tylko --forecast)")
    p.add_argument("--quick", action="store_true", help="mały model i mało epok (test)")
    p.add_argument("--show", action="store_true", help="pokaż wykresy w oknie")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def config_from_args(a):
    cfg = Config(
        asset_class=a.asset_class, tickers=a.tickers, context=a.context, period=a.period,
        use_sentiment=a.sentiment, synthetic=a.synthetic, offline=a.offline,
        seq_length=a.seq_length, hidden_dim=a.hidden_dim, num_layers=a.num_layers,
        n_fuzzy=a.n_fuzzy, n_rules=a.n_rules, bidirectional=a.bidirectional, pooling=a.pooling,
        epochs=a.epochs, lr=a.lr, patience=a.patience, n_folds=a.folds, test_days=a.test_days,
        cost_bps=a.cost_bps, device=a.device, seed=a.seed,
    )
    if a.quick:
        cfg.hidden_dim, cfg.num_layers, cfg.epochs, cfg.patience = 32, 1, 5, 3
        cfg.seq_length, cfg.n_folds, cfg.test_days = 30, 2, 63
    return cfg


def run_name(cfg):
    name = cfg.asset_class if not cfg.tickers else "custom"
    return f"{name}_{cfg.pooling}{'_bi' if cfg.bidirectional else ''}{'_sent' if cfg.use_sentiment else ''}"


def main(argv=None):
    a = parse_args(argv)
    if not a.show:
        matplotlib.use("Agg")
    from utils.DataUtil import load_instruments
    from utils.Metrics import metrics_table, BASELINES
    from utils.Pipeline import run_walk_forward, forecast_next
    from utils.PlotUtil import save_all_plots
    from utils.Training import get_device

    cfg = config_from_args(a)
    print(f"Urządzenie: {get_device(cfg).type}, model: pooling={cfg.pooling}, bidirectional={cfg.bidirectional}")
    instruments, feature_names = load_instruments(cfg)
    outdir = OUTPUT_DIR / run_name(cfg)
    outdir.mkdir(parents=True, exist_ok=True)

    if not a.no_eval:
        df, attention = run_walk_forward(cfg, instruments, feature_names)
        cols = ["pred"] + list(BASELINES)
        overall = metrics_table(df, cols, cfg.cost_bps)
        per_ticker = metrics_table(df, ["pred", "naive_zero"], cfg.cost_bps, by_ticker=True)
        pd.set_option("display.width", 200)
        pd.set_option("display.max_columns", 20)
        print("\n=== Wyniki out-of-sample (wszystkie foldy, wszystkie instrumenty) ===")
        print(overall.round(4).to_string(index=False))
        print("\n=== Per instrument ===")
        print(per_ticker.round(4).to_string(index=False))
        print("\nr2_oos > 0 i price_rmse_vs_naive < 1 oznaczają, że model jest lepszy od błądzenia losowego.")

        df.to_csv(outdir / "predictions.csv", index=False)
        overall.to_csv(outdir / "metrics.csv", index=False)
        per_ticker.to_csv(outdir / "metrics_per_ticker.csv", index=False)
        save_all_plots(df, attention, outdir, cfg.cost_bps, show=a.show)
        print(f"\nWyniki i wykresy zapisane w {outdir}")

    if a.forecast:
        CHECKPOINT_DIR.mkdir(exist_ok=True)
        ckpt = CHECKPOINT_DIR / f"{run_name(cfg)}.pt"
        print("\nTrening modelu końcowego na wszystkich danych...")
        fc = forecast_next(cfg, instruments, feature_names, save_path=ckpt)
        print("\n=== Prognoza na następną sesję ===")
        print(fc.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        fc.to_csv(outdir / "forecast.csv", index=False)
        print(f"Model zapisany: {ckpt}")


if __name__ == "__main__":
    main()
