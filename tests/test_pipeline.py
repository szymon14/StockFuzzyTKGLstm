import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Config  # noqa: E402
from StockFuzzyTKGLstm import StockFuzzyTKGLstm  # noqa: E402
from utils.DataUtil import synthetic_ohlcv, build_fold, gather_windows, load_instruments  # noqa: E402
from utils.Features import build_instrument_frame, context_features  # noqa: E402
from utils.Pipeline import make_folds, run_walk_forward  # noqa: E402
from sentiment.SentimentFeatures import align_to_trading_days, sentiment_features  # noqa: E402


@pytest.mark.parametrize("pooling", ["last", "attention", "self_attention"])
@pytest.mark.parametrize("bidirectional", [False, True])
def test_model_shapes(pooling, bidirectional):
    m = StockFuzzyTKGLstm(input_dim=7, hidden_dim=16, num_layers=2, n_fuzzy=3, n_rules=4,
                          bidirectional=bidirectional, pooling=pooling, n_heads=4, n_instruments=3, emb_dim=4)
    x = torch.randn(5, 20, 7)
    pred, det = m(x, torch.tensor([0, 1, 2, 0, 1]), return_details=True)
    assert pred.shape == (5,)
    assert torch.allclose(det["rule_strength"].sum(-1), torch.ones(5))
    if pooling != "last":
        assert det["time_attention"].shape == (5, 20)
    pred.sum().backward()
    assert (m.sigma > 0).all()


def test_tsk_first_order_can_extrapolate():
    # wyjście TSK 1. rzędu nie jest ograniczone do wypukłej kombinacji stałych
    m = StockFuzzyTKGLstm(input_dim=1, hidden_dim=8, num_layers=1, n_fuzzy=3, n_rules=2, pooling="last", emb_dim=0)
    with torch.no_grad():
        m.consequent_weights.fill_(1.0)
        m.consequent_bias.zero_()
    x = torch.full((1, 5, 1), 100.0)
    assert m(x).item() == pytest.approx(100.0, rel=1e-4)


def test_features_are_causal():
    raw = synthetic_ohlcv(["A", "CTX"], n_days=600, seed=1)
    ctx = context_features({"CTX": raw["CTX"]})
    full = build_instrument_frame(raw["A"], ctx)
    cut = 450
    truncated = build_instrument_frame(raw["A"].iloc[:cut], context_features({"CTX": raw["CTX"].iloc[:cut]}))
    cols = [c for c in full.columns if c != "target"]
    common = truncated.index[:-1]
    # zmiana przyszłych danych nie może zmienić przeszłych cech
    pd.testing.assert_frame_equal(full.loc[common, cols], truncated.loc[common, cols])
    # target = log-zwrot następnego dnia
    np.testing.assert_allclose(full["target"].iloc[:-1].to_numpy(), full["log_ret"].iloc[1:].to_numpy())


def test_fold_split_has_no_overlap_and_scaler_uses_train_only():
    cfg = Config(tickers=["A", "B"], context=["CTX"], synthetic=True, seq_length=20, n_folds=2, test_days=50, val_days=50)
    instruments, feats = load_instruments(cfg, verbose=False)
    folds = make_folds(instruments, cfg)
    f = folds[0]
    fold = build_fold(instruments, feats, cfg.seq_length, f["val_start"], f["test_start"], f["test_end"])
    assert not set(fold.train_pos) & set(fold.val_pos)
    assert not set(fold.val_pos) & set(fold.test_pos)
    td = fold.meta.loc[fold.test_pos, "target_date"]
    assert td.min() >= f["test_start"] and td.max() <= f["test_end"]
    # skaler: średnia z okresu treningowego, nie z całości
    df = instruments[0].frame
    train_mean = df.loc[df.index < f["val_start"], feats].mean().to_numpy()
    np.testing.assert_allclose(fold.scalers[0][0], train_mean)
    # okna nie przekraczają granicy instrumentów
    w = gather_windows(fold.X, fold.test_pos[:3], cfg.seq_length)
    assert w.shape == (3, cfg.seq_length, len(feats))
    assert folds[1]["test_start"] > folds[0]["test_end"]


def test_sentiment_alignment():
    sessions = pd.bdate_range("2024-01-01", "2024-01-31")
    news = pd.DataFrame({
        "seendate": pd.to_datetime([
            "2024-01-03 14:00Z",   # 9:00 NY -> ta sama sesja (3.01)
            "2024-01-03 22:00Z",   # 17:00 NY, po zamknięciu -> 4.01
            "2024-01-06 12:00Z",   # sobota -> poniedziałek 8.01
        ], utc=True),
        "score": [0.5, -0.5, 1.0],
    })
    aligned = align_to_trading_days(news["seendate"], sessions)
    assert list(aligned.dt.strftime("%Y-%m-%d")) == ["2024-01-03", "2024-01-04", "2024-01-08"]
    f = sentiment_features(news, sessions)
    assert f.loc["2024-01-03", "sent_mean"] == 0.5
    assert f.loc["2024-01-05", "sent_mean"] == 0.0
    assert sentiment_features(None, sessions).abs().sum().sum() == 0


def test_walk_forward_end_to_end():
    cfg = Config(tickers=["A", "B"], context=["CTX"], synthetic=True, seq_length=20, hidden_dim=16,
                 num_layers=1, epochs=2, patience=2, n_folds=2, test_days=40, val_days=60, n_heads=2)
    instruments, feats = load_instruments(cfg, verbose=False)
    df, attention = run_walk_forward(cfg, instruments, feats, verbose=False)
    assert len(df) == 2 * 2 * 40
    assert df["pred"].notna().all()
    assert attention.shape == (20,) and attention.sum() == pytest.approx(1.0, rel=1e-4)
