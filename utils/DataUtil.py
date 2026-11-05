"""Pobieranie danych (yfinance + cache), dane syntetyczne i budowa zbiorów dla foldów."""
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from utils.Features import safe_name, context_features, build_instrument_frame

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"


# --------------------------------------------------------------------------- pobieranie

def _price_cache_path(ticker):
    return CACHE_DIR / "prices" / f"{safe_name(ticker)}.csv"


def download_ohlcv(ticker, period="10y", offline=False, max_age_hours=12):
    """OHLCV (skorygowane o dywidendy/splity) z cache albo z Yahoo Finance."""
    path = _price_cache_path(ticker)
    fresh = path.exists() and (time.time() - path.stat().st_mtime) < max_age_hours * 3600
    if path.exists() and (offline or fresh):
        return pd.read_csv(path, index_col=0, parse_dates=True)
    if offline:
        raise FileNotFoundError(f"Brak danych w cache dla {ticker}: {path}")

    import yfinance as yf
    df = yf.Ticker(ticker).history(period=period, auto_adjust=True)
    if df.empty:
        if path.exists():
            warnings.warn(f"Nie udało się pobrać {ticker}, używam starego cache")
            return pd.read_csv(path, index_col=0, parse_dates=True)
        raise RuntimeError(f"Nie udało się pobrać danych dla {ticker}")
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    df = df[~df.index.duplicated(keep="last")]
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    return df


def synthetic_ohlcv(tickers, n_days=2520, seed=0):
    """Syntetyczne OHLCV: reżimy zmienności + słaba autokorelacja + wspólny czynnik rynkowy.
    Służy do testów bez internetu; w zwrotach jest odrobina przewidywalności."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end="2026-10-30", periods=n_days)
    market = rng.normal(0, 0.008, n_days)
    out = {}
    for i, t in enumerate(tickers):
        regime = np.zeros(n_days, dtype=int)
        for d in range(1, n_days):
            regime[d] = regime[d - 1] if rng.random() > 0.01 else 1 - regime[d - 1]
        vol = np.where(regime == 1, 0.025, 0.01)
        eps = rng.normal(0, 1, n_days) * vol
        r = np.zeros(n_days)
        for d in range(1, n_days):
            r[d] = 0.0002 + 0.08 * r[d - 1] + 0.6 * market[d] + eps[d]
        close = 50 * (1 + i) * np.exp(np.cumsum(r))
        open_ = close * np.exp(rng.normal(0, 0.003, n_days))
        high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.006, n_days)))
        low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.006, n_days)))
        volume = rng.lognormal(15, 0.3, n_days) * (1 + regime)
        out[t] = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
                              index=dates)
    return out


def load_sentiment_scores(ticker):
    """Ocenione nagłówki (z BuildSentiment.py) albo None."""
    path = CACHE_DIR / "sentiment" / f"{safe_name(ticker)}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


# --------------------------------------------------------------------------- instrumenty

@dataclass
class Instrument:
    ticker: str
    frame: pd.DataFrame        # cechy + 'close' + 'target'


def load_instruments(cfg, verbose=True):
    tickers = cfg.resolved_tickers()
    context = cfg.resolved_context()

    if cfg.synthetic:
        raw = synthetic_ohlcv(tickers + context, seed=cfg.seed)
    else:
        raw = {}
        for t in tickers + context:
            try:
                raw[t] = download_ohlcv(t, cfg.period, offline=cfg.offline)
            except Exception as e:  # pojedynczy brakujący ticker nie przerywa całości
                warnings.warn(f"Pomijam {t}: {e}")

    ctx_feats = context_features({t: raw[t] for t in context if t in raw})

    instruments = []
    for t in tickers:
        if t not in raw:
            continue
        sent = None
        if cfg.use_sentiment:
            from sentiment.SentimentFeatures import sentiment_features
            scores = load_sentiment_scores(t)
            if scores is None:
                warnings.warn(f"Brak sentymentu dla {t} (uruchom BuildSentiment.py) - zera")
            sent = sentiment_features(scores, raw[t].index)
        frame = build_instrument_frame(raw[t], ctx_feats, sent)
        instruments.append(Instrument(t, frame))

    if not instruments:
        raise RuntimeError("Brak danych dla jakiegokolwiek instrumentu")

    # wspólny zestaw cech (kolumny mogą się różnić, jeśli brakowało kontekstu)
    feature_names = [c for c in instruments[0].frame.columns if c not in ("close", "target")]
    for inst in instruments[1:]:
        feature_names = [c for c in feature_names if c in inst.frame.columns]
    if verbose:
        print(f"Instrumenty: {[i.ticker for i in instruments]}, cech: {len(feature_names)}")
    return instruments, feature_names


# --------------------------------------------------------------------------- foldy

@dataclass
class FoldData:
    X: torch.Tensor            # [N, F] standaryzowane cechy wszystkich instrumentów, sklejone
    inst: torch.Tensor         # [N] id instrumentu dla każdego wiersza
    y: torch.Tensor            # [N] target / std (per instrument)
    train_pos: np.ndarray      # pozycje KOŃCA okna dla próbek treningowych
    val_pos: np.ndarray
    test_pos: np.ndarray
    forecast_pos: np.ndarray   # ostatni wiersz każdego instrumentu (target nieznany)
    meta: pd.DataFrame         # info o pozycjach test/forecast (data, ticker, close...)
    y_std: np.ndarray          # skala targetu per instrument
    scalers: list              # (mean, std) cech per instrument


def build_fold(instruments, feature_names, seq_length, val_start, test_start=None, test_end=None, clip=5.0):
    """Buduje dane jednego foldu.

    Podział jest po dacie TARGETU (dzień t+1):
      train: target < val_start
      val:   val_start <= target < test_start
      test:  test_start <= target <= test_end
    Skaler cech i skala targetu są liczone wyłącznie na okresie treningowym.
    """
    val_start = pd.Timestamp(val_start)
    test_start = pd.Timestamp(test_start) if test_start is not None else None
    test_end = pd.Timestamp(test_end) if test_end is not None else None

    Xs, insts, ys = [], [], []
    tr, va, te, fc = [], [], [], []
    meta = []
    y_std = np.ones(len(instruments))
    scalers = []
    offset = 0
    for i, inst in enumerate(instruments):
        df = inst.frame
        n = len(df)
        dates = df.index
        feats = df[feature_names].to_numpy(dtype=np.float64)
        target = df["target"].to_numpy(dtype=np.float64)
        target_date = pd.DatetimeIndex(list(dates[1:]) + [pd.NaT])

        fit_rows = dates < val_start
        if fit_rows.sum() < seq_length + 20:
            raise ValueError(f"{inst.ticker}: za mało danych treningowych przed {val_start.date()}")
        mean = feats[fit_rows].mean(axis=0)
        std = feats[fit_rows].std(axis=0)
        std[std < 1e-8] = 1.0
        scalers.append((mean, std))
        Xs.append(np.clip((feats - mean) / std, -clip, clip))

        has_t = ~np.isnan(target)
        train_t = has_t & (target_date < val_start)
        y_std[i] = target[train_t].std()
        train_mean = target[train_t].mean()
        ys.append(np.nan_to_num(target / y_std[i]))
        insts.append(np.full(n, i))

        t_idx = np.arange(seq_length - 1, n)
        td = target_date[t_idx]
        valid = has_t[t_idx]
        is_train = valid & (td < val_start)
        if test_start is not None:
            is_val = valid & (td >= val_start) & (td < test_start)
            is_test = valid & (td >= test_start) & (td <= test_end)
        else:
            is_val = valid & (td >= val_start)
            is_test = np.zeros_like(valid)
        tr.append(offset + t_idx[is_train])
        va.append(offset + t_idx[is_val])
        te.append(offset + t_idx[is_test])
        fc.append(np.array([offset + n - 1]))

        log_ret = df["log_ret"].to_numpy()
        close = df["close"].to_numpy()
        for t in list(t_idx[is_test]) + [n - 1]:
            meta.append({
                "pos": offset + t, "ticker": inst.ticker, "inst": i,
                "date": dates[t], "target_date": target_date[t],
                "close_t": close[t], "y_true": target[t],
                "last_ret": log_ret[t], "train_mean": train_mean,
            })
        offset += n

    return FoldData(
        X=torch.tensor(np.concatenate(Xs), dtype=torch.float32),
        inst=torch.tensor(np.concatenate(insts), dtype=torch.long),
        y=torch.tensor(np.concatenate(ys), dtype=torch.float32),
        train_pos=np.concatenate(tr), val_pos=np.concatenate(va),
        test_pos=np.concatenate(te), forecast_pos=np.concatenate(fc),
        meta=pd.DataFrame(meta).set_index("pos"), y_std=y_std, scalers=scalers,
    )


def gather_windows(X, pos, seq_length):
    """Okna [B, L, F] kończące się na pozycjach pos (wektorowo, bez kopiowania całych sekwencji)."""
    pos = torch.as_tensor(pos, dtype=torch.long)
    idx = pos.unsqueeze(1) + torch.arange(-seq_length + 1, 1)
    return X[idx]
