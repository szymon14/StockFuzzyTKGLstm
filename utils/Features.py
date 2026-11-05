"""Cechy wejściowe. Wszystkie liczone PRZYCZYNOWO: wartość w dniu t zależy
tylko od danych do dnia t włącznie (brak podglądania przyszłości)."""
import re

import numpy as np
import pandas as pd


def safe_name(ticker):
    return re.sub(r"[^A-Za-z0-9]+", "_", ticker).strip("_").lower()


def rsi(close, n=14):
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / down.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50.0)


def instrument_features(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Cechy techniczne jednego instrumentu z OHLCV."""
    c, h, l, o = ohlcv["Close"], ohlcv["High"], ohlcv["Low"], ohlcv["Open"]
    v = ohlcv["Volume"] if "Volume" in ohlcv else pd.Series(0.0, index=ohlcv.index)
    log_c = np.log(c)

    f = pd.DataFrame(index=ohlcv.index)
    f["log_ret"] = log_c.diff()                                   # log-zwrot (stacjonarny)
    f["hl_range"] = np.log(h / l)                                 # zakres dzienny
    f["oc_ret"] = np.log(c / o)                                   # zmiana w trakcie sesji
    f["gap"] = np.log(o / c.shift(1))                             # luka otwarcia
    f["rsi14"] = rsi(c) / 100.0 - 0.5

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c

    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    f["atr14"] = tr.ewm(alpha=1 / 14, adjust=False).mean() / c

    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    f["bb_pctb"] = (c - (sma20 - 2 * std20)) / (4 * std20) - 0.5

    rv20 = f["log_ret"].rolling(20).std()
    f["rv20"] = rv20                                              # zmienność zrealizowana
    f["rv_ratio"] = np.log(f["log_ret"].rolling(5).std() / rv20)  # krótka vs długa zmienność
    f["mom20"] = log_c - log_c.shift(20)
    f["mom60"] = log_c - log_c.shift(60)
    f["sma50_dist"] = c / c.rolling(50).mean() - 1
    f["sma200_dist"] = c / c.rolling(200).mean() - 1

    if v.fillna(0).sum() > 0:
        lv = np.log1p(v.astype(float))
        f["vol_z"] = (lv - lv.rolling(20).mean()) / lv.rolling(20).std()
    else:
        f["vol_z"] = 0.0

    # cechy kalendarzowe
    dow = ohlcv.index.day_of_week.to_numpy()
    month = ohlcv.index.month.to_numpy()
    f["dow_sin"] = np.sin(2 * np.pi * dow / 5)
    f["dow_cos"] = np.cos(2 * np.pi * dow / 5)
    f["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    f["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
    return f.replace([np.inf, -np.inf], np.nan)


# instrumenty, które są poziomem (rentowność, zmienność implikowana), a nie ceną
LEVEL_TICKERS = {"^VIX", "^TNX", "^IRX", "^TYX", "^FVX"}


def context_features(context: dict) -> pd.DataFrame:
    """Cechy z instrumentów kontekstowych (indeks, VIX, dolar, rentowności...)."""
    cols = {}
    for ticker, df in context.items():
        name = safe_name(ticker)
        c = df["Close"]
        if ticker in LEVEL_TICKERS:
            cols[f"ctx_{name}_chg"] = c.diff()
            cols[f"ctx_{name}_lvl"] = (c - c.rolling(252, min_periods=60).mean()) / c.rolling(252, min_periods=60).std()
        else:
            cols[f"ctx_{name}_ret"] = np.log(c).diff()
            cols[f"ctx_{name}_mom20"] = np.log(c) - np.log(c.shift(20))
    if not cols:
        return pd.DataFrame()
    return pd.DataFrame(cols).replace([np.inf, -np.inf], np.nan)


def build_instrument_frame(ohlcv, ctx_feats=None, sent_feats=None, max_ffill=5):
    """Ramka cech instrumentu + 'close' + 'target' (log-zwrot NASTĘPNEGO dnia)."""
    f = instrument_features(ohlcv)
    if ctx_feats is not None and not ctx_feats.empty:
        # różne kalendarze (np. futures vs akcje) -> dociągamy ostatnią znaną wartość
        aligned = ctx_feats.reindex(ctx_feats.index.union(f.index)).ffill(limit=max_ffill).reindex(f.index)
        f = f.join(aligned)
    if sent_feats is not None and not sent_feats.empty:
        f = f.join(sent_feats.reindex(f.index).fillna(0.0))
    f["close"] = ohlcv["Close"]
    f["target"] = f["log_ret"].shift(-1)
    feature_cols = [c for c in f.columns if c not in ("close", "target")]
    # usuwamy rozbieg wskaźników (NaN w cechach); ostatni wiersz ma target=NaN i zostaje (do prognozy)
    f = f.dropna(subset=feature_cols)
    return f
