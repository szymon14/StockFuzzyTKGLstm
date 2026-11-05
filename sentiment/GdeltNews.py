"""Historyczne nagłówki z GDELT DOC 2.0 API (darmowe, dane od ~2017 r.).

GDELT zwraca maks. 250 artykułów na zapytanie, więc historię pobieramy oknami
czasowymi. API prosi o nie więcej niż 1 zapytanie na ~5 sekund.
"""
import time

import pandas as pd
import requests

GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"


def _fmt(ts):
    return pd.Timestamp(ts).strftime("%Y%m%d%H%M%S")


def fetch_window(query, start, end, language="english", max_records=250, timeout=30, retries=3):
    params = {
        "query": f"({query}) sourcelang:{language}" if language else query,
        "mode": "artlist",
        "format": "json",
        "maxrecords": max_records,
        "startdatetime": _fmt(start),
        "enddatetime": _fmt(end),
        "sort": "datedesc",
    }
    for attempt in range(retries):
        try:
            r = requests.get(GDELT_URL, params=params, timeout=timeout)
            if r.status_code == 429:
                time.sleep(10 * (attempt + 1))
                continue
            r.raise_for_status()
            if not r.text.strip().startswith("{"):
                # GDELT zwraca tekstowy komunikat przy błędnym zapytaniu
                raise ValueError(r.text[:200])
            return r.json().get("articles", [])
        except (requests.RequestException, ValueError):
            if attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))
    return []


def fetch_headlines(query, start, end, window_days=7, sleep=5.0, language="english", verbose=True):
    """Nagłówki z przedziału [start, end] -> DataFrame(seendate[UTC], title, url, domain)."""
    rows = []
    cur = pd.Timestamp(start)
    end = pd.Timestamp(end)
    while cur < end:
        nxt = min(cur + pd.Timedelta(days=window_days), end)
        try:
            arts = fetch_window(query, cur, nxt, language=language)
        except Exception as e:
            print(f"  GDELT błąd {cur.date()}-{nxt.date()}: {e}")
            arts = []
        for a in arts:
            rows.append({"seendate": a.get("seendate"), "title": a.get("title"),
                         "url": a.get("url"), "domain": a.get("domain")})
        if verbose:
            print(f"  {cur.date()} - {nxt.date()}: {len(arts)} artykułów")
        if len(arts) >= 250 and verbose:
            print("  uwaga: limit 250 osiągnięty, rozważ mniejsze window_days")
        cur = nxt
        time.sleep(sleep)
    df = pd.DataFrame(rows, columns=["seendate", "title", "url", "domain"])
    if df.empty:
        return df
    df["seendate"] = pd.to_datetime(df["seendate"], format="%Y%m%dT%H%M%SZ", utc=True, errors="coerce")
    df = df.dropna(subset=["seendate", "title"]).drop_duplicates(subset=["title"])
    return df.sort_values("seendate").reset_index(drop=True)
