"""Download Bundestag plenary protocols and their procedures from the DIP API.

Raw data is never overwritten. Each run writes a new snapshot folder
data/raw/<snapshot>/ with the same layout as data/raw/dip/:

    protocol_index.json          metadata of all BT plenary protocols in the date range
    protocols/<id>.xml           protocol XML (skipped if any older snapshot already has it)
    vorgangsposition/<id>.json   procedure positions linked to the protocol
    vorgang/<id>.json            procedures linked to the protocol

Procedure files are (re)fetched for protocols missing in older snapshots and for
protocols whose older procedure files were fetched before the sitting took place.

Usage:
    python scripts/01_fetch_dip.py --start 2017-10-24 --end 2026-11-30 --snapshot dip_2026-12-07

The API key is read from the environment variable DIP_API_KEY (see .env, not in git).
"""

import argparse
import json
import os
import time
from pathlib import Path

import requests

API = "https://search.dip.bundestag.de/api/v1"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
PAUSE = 0.5  # seconds between requests


def load_key():
    key = os.environ.get("DIP_API_KEY")
    env = RAW.parents[1] / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("DIP_API_KEY="):
                key = line.split("=", 1)[1].strip()
    if not key:
        raise SystemExit("Set DIP_API_KEY (e.g. in .env).")
    return key


def get_all(session, endpoint, params):
    """Fetch all documents of a paged DIP endpoint (cursor pagination)."""
    docs, cursor = [], None
    while True:
        p = dict(params)
        if cursor:
            p["cursor"] = cursor
        r = session.get(f"{API}/{endpoint}", params=p, timeout=60)
        r.raise_for_status()
        d = r.json()
        docs.extend(d.get("documents", []))
        time.sleep(PAUSE)
        if d.get("cursor") in (None, cursor) or len(docs) >= d.get("numFound", 0):
            return docs
        cursor = d["cursor"]


def older_snapshots(current):
    return [p for p in sorted(RAW.glob("dip*")) if p.is_dir() and p.name != current]


def fetched_after_sitting(path, datum):
    """True if an older procedure file exists and was fetched after the sitting date."""
    if not path.exists():
        return False
    docs = json.loads(path.read_text())
    if not docs:
        return False
    newest = max(d.get("aktualisiert", "")[:10] for d in docs)
    return newest >= datum


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--snapshot", required=True, help="new folder name under data/raw/")
    a = ap.parse_args()

    out = RAW / a.snapshot
    if out.exists():
        raise SystemExit(f"{out} exists; raw data is not overwritten. Choose a new snapshot name.")
    s = requests.Session()
    s.headers["Authorization"] = f"ApiKey {load_key()}"
    s.headers["User-Agent"] = "css-bundestag term paper (LMU CSS course)"

    index = get_all(s, "plenarprotokoll", {"f.datum.start": a.start, "f.datum.end": a.end, "f.zuordnung": "BT"})
    index.sort(key=lambda d: (d["datum"], d["dokumentnummer"]))
    for sub in ("protocols", "vorgangsposition", "vorgang"):
        (out / sub).mkdir(parents=True)
    (out / "protocol_index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1))

    olds = older_snapshots(a.snapshot)
    n_xml = n_proc = 0
    for doc in index:
        pid, datum = doc["id"], doc["datum"]
        xml_url = (doc.get("fundstelle") or {}).get("xml_url")
        if xml_url and not any((o / "protocols" / f"{pid}.xml").exists() for o in olds):
            r = s.get(xml_url, timeout=120)
            r.raise_for_status()
            (out / "protocols" / f"{pid}.xml").write_bytes(r.content)
            n_xml += 1
            time.sleep(PAUSE)
        complete = any(fetched_after_sitting(o / "vorgangsposition" / f"{pid}.json", datum) for o in olds)
        if not complete:
            for ep in ("vorgangsposition", "vorgang"):
                docs = get_all(s, ep, {"f.plenarprotokoll": pid})
                (out / ep / f"{pid}.json").write_text(json.dumps(docs, ensure_ascii=False, indent=1))
            n_proc += 1
    print(f"{len(index)} protocols in index; {n_xml} new XML files; procedures fetched for {n_proc} protocols -> {out}")


if __name__ == "__main__":
    main()
