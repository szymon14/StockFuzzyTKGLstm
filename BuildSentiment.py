"""Buduje cache sentymentu: GDELT (nagłówki) -> FinBERT (ocena) -> cache/sentiment/<ticker>.csv

    pip install transformers
    python BuildSentiment.py --asset-class stocks --start 2019-01-01
    python StockPrediction.py --asset-class stocks --sentiment

Pobieranie wielu lat trwa długo (limit GDELT ~1 zapytanie / 5 s), dlatego surowe
nagłówki są zapisywane w cache/news/ i dociągane przyrostowo.
"""
import argparse

import pandas as pd

from config import ASSET_CLASSES, NEWS_QUERIES
from utils.DataUtil import CACHE_DIR
from utils.Features import safe_name


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--asset-class", default="stocks", choices=list(ASSET_CLASSES))
    p.add_argument("--tickers", nargs="+")
    p.add_argument("--start", default="2019-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--window-days", type=int, default=7)
    a = p.parse_args(argv)

    from sentiment.GdeltNews import fetch_headlines
    from sentiment.FinbertScorer import FinbertScorer

    tickers = a.tickers or ASSET_CLASSES[a.asset_class]["tickers"]
    end = pd.Timestamp(a.end) if a.end else pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    news_dir, sent_dir = CACHE_DIR / "news", CACHE_DIR / "sentiment"
    news_dir.mkdir(parents=True, exist_ok=True)
    sent_dir.mkdir(parents=True, exist_ok=True)
    scorer = FinbertScorer()

    for t in tickers:
        query = NEWS_QUERIES.get(t, t)
        news_path = news_dir / f"{safe_name(t)}.csv"
        old = pd.read_csv(news_path, parse_dates=["seendate"]) if news_path.exists() else pd.DataFrame()
        start = pd.Timestamp(a.start)
        if not old.empty:
            start = max(start, old["seendate"].max().tz_localize(None))
        print(f"{t}: zapytanie {query!r}, od {start.date()} do {end.date()}")
        new = fetch_headlines(query, start, end, window_days=a.window_days)
        news = pd.concat([old, new], ignore_index=True).drop_duplicates(subset=["title"])
        news.to_csv(news_path, index=False)
        if news.empty:
            print(f"  brak wiadomości dla {t}")
            continue

        sent_path = sent_dir / f"{safe_name(t)}.csv"
        scored_old = pd.read_csv(sent_path) if sent_path.exists() else pd.DataFrame(columns=["title", "score"])
        known = dict(zip(scored_old["title"], scored_old["score"]))
        todo = news[~news["title"].isin(known)]
        if len(todo):
            print(f"  FinBERT: {len(todo)} nowych nagłówków")
            known.update(zip(todo["title"], scorer.score(todo["title"].tolist())))
        news["score"] = news["title"].map(known)
        news[["seendate", "title", "score"]].to_csv(sent_path, index=False)
        print(f"  zapisano {len(news)} ocenionych nagłówków -> {sent_path}")


if __name__ == "__main__":
    main()
