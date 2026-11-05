"""Agregacja ocenionych nagłówków do cech dziennych bez podglądania przyszłości.

Kluczowa zasada: wiersz cech dnia D opisuje stan wiedzy na ZAMKNIĘCIE sesji D.
Wiadomość opublikowana po zamknięciu (16:00 czasu nowojorskiego) albo w weekend
trafia do NASTĘPNEJ sesji. Inaczej model "widzi" wiadomość, która wpłynęła już
na kurs, który ma przewidzieć.
"""
import numpy as np
import pandas as pd

SENTIMENT_COLUMNS = ["sent_mean", "sent_log_count", "sent_ewm5", "sent_surprise"]


def align_to_trading_days(timestamps_utc, trading_dates, tz="America/New_York", close_hour=16):
    """Dla każdego znacznika czasu: sesja, na której zamknięciu wiadomość jest już znana."""
    ts = pd.DatetimeIndex(pd.to_datetime(timestamps_utc, utc=True)).tz_convert(tz)
    day = ts.normalize().tz_localize(None)
    after_close = ts.hour >= close_hour
    day = day.where(~after_close, day + pd.Timedelta(days=1))
    trading_dates = pd.DatetimeIndex(trading_dates).normalize()
    idx = trading_dates.searchsorted(day, side="left")
    out = pd.Series(pd.NaT, index=range(len(day)), dtype="datetime64[ns]")
    ok = idx < len(trading_dates)
    out[ok] = trading_dates[idx[ok]]
    return out


def daily_sentiment(scored, trading_dates, **kw):
    """scored: DataFrame(seendate, score) -> DataFrame[sent_mean, sent_count] indeksowany sesjami."""
    d = scored.copy()
    d["session"] = align_to_trading_days(d["seendate"], trading_dates, **kw).to_numpy()
    d = d.dropna(subset=["session"])
    agg = d.groupby("session")["score"].agg(["mean", "count"])
    agg.columns = ["sent_mean", "sent_count"]
    return agg


def sentiment_features(scored, trading_dates, **kw):
    """Cechy sentymentu dla każdej sesji. Brak wiadomości -> 0 (neutralnie)."""
    index = pd.DatetimeIndex(trading_dates)
    if scored is None or len(scored) == 0:
        return pd.DataFrame(0.0, index=index, columns=SENTIMENT_COLUMNS)
    daily = daily_sentiment(scored, index, **kw).reindex(index)
    count = daily["sent_count"].fillna(0)
    mean = daily["sent_mean"].fillna(0.0)
    f = pd.DataFrame(index=index)
    f["sent_mean"] = mean
    f["sent_log_count"] = np.log1p(count)
    # średnia wykładnicza ważona liczbą wiadomości (dni bez newsów nie zerują nastroju)
    num = (mean * count).ewm(halflife=5).mean()
    den = count.ewm(halflife=5).mean()
    f["sent_ewm5"] = (num / den.replace(0, np.nan)).fillna(0.0)
    # "zaskoczenie": bieżący nastrój względem typowego z ostatnich 60 sesji
    f["sent_surprise"] = f["sent_ewm5"] - f["sent_ewm5"].rolling(60, min_periods=10).mean().fillna(0.0)
    return f
