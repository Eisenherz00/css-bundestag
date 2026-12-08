"""Confirm the RQ4 events by public attention on German Wikipedia (DESIGN.md §5).

Rule: an event counts as major if, on the event
day or one of the 7 days after it, an article about it is among the 100 most-viewed articles of
German Wikipedia (Wikimedia pageviews API, daily top list, all access, user agents only).
Ranks are used rather than raw views because total Wikipedia traffic changes over the years.

Input:  Wikimedia API (no key needed); raw responses kept in data/raw/wikimedia_top/de_<date>.json
Output: results/event_check.csv   per event: best rank of a matching article, its title, the day

Days missing in the API (HTTP 404) are skipped and printed.
Articles about an event are found by keywords in the title (below); every match is printed so it
can be checked by hand that it is about the event.

Usage: python scripts/07_confirm_events.py
"""

import json
import re
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "wikimedia_top"
API = "https://wikimedia.org/api/rest_v1/metrics/pageviews/top/de.wikipedia.org/all-access/{y}/{m}/{d}"
HEADERS = {"User-Agent": "css-bundestag term paper (LMU CSS course) python-requests"}
DAYS = 7
TOP = 100
PAUSE = 2  # seconds between requests

# Same events as scripts/04_evaluate.py; keywords for article titles about the event.
EVENTS = [
    ("Chemnitz", "2018-08-26", r"chemnitz"),
    ("Halle", "2019-10-09", r"halle|anschlag"),
    ("Hanau", "2020-02-19", r"hanau|anschlag"),
    ("Hamas attack", "2023-10-07", r"hamas|israel|gaza|nahost"),
    ("Corona", "2020-03-11", r"corona|covid|sars-cov|pandemie"),
    ("Ukraine invasion", "2022-02-24", r"ukrain|russ|putin|selenskyj"),
]
# Pages that are not articles (main page, special pages, other namespaces).
NOT_ARTICLE = re.compile(r"^(Wikipedia|Spezial|Special|Datei|Benutzer|Hilfe|Portal|Kategorie|Vorlage|Diskussion):|^Hauptseite$")


def top_list(day):
    f = RAW / f"de_{day.date()}.json"
    if not f.exists():
        url = API.format(y=day.year, m=f"{day.month:02d}", d=f"{day.day:02d}")
        for attempt in range(3):
            r = requests.get(url, headers=HEADERS, timeout=30)
            time.sleep(PAUSE)
            if r.status_code != 429:  # 429 = rate limited: wait, then try again (at most 3 times)
                break
            time.sleep(30)
        if r.status_code == 404:  # a few days are missing in the Wikimedia top lists
            print(f"  {day.date()}  no top list")
            return []
        r.raise_for_status()
        f.write_text(json.dumps(r.json(), ensure_ascii=False))
    arts = json.loads(f.read_text())["items"][0]["articles"]
    arts = [a for a in arts if not NOT_ARTICLE.search(a["article"])]
    return [(i + 1, a["article"], a["views"]) for i, a in enumerate(arts)]  # rank among articles


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, date, kw in EVENTS:
        best = None
        print(f"== {name} ({date})")
        for k in range(DAYS + 1):
            day = pd.Timestamp(date) + pd.Timedelta(days=k)
            for rank, title, views in top_list(day):
                if rank <= TOP and re.search(kw, title, re.I):
                    print(f"  {day.date()}  rank {rank:3d}  {views:7d}  {title}")
                    if best is None or rank < best[0]:
                        best = (rank, title, str(day.date()), views)
        rows.append({"event": name, "date": date, "confirmed": best is not None,
                     "best_rank": best[0] if best else None, "article": best[1] if best else None,
                     "day": best[2] if best else None, "views": best[3] if best else None})
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(ROOT / "results" / "event_check.csv", index=False)


if __name__ == "__main__":
    main()
