"""Build the speech and debate tables from the raw DIP snapshots.

Input:  data/raw/dip*/  (protocol XML, procedure positions, procedures; later snapshots win)
Output: data/processed/speeches.csv   one row per speech (<rede>) in the plenary protocols
        data/processed/debates.csv    one row per debate (agenda item of one sitting)

Rules (see DESIGN.md §3):
- Speech: one <rede> element. Its speaker is the first <redner> in it.
- Own words: paragraphs said by that speaker. Chair lines (<name>), interposed questions
  by other speakers, the speaker line itself and comments (<kommentar>) are left out.
  Comment counts are taken over the comments during the speaker's own parts.
- Debate: the <tagesordnungspunkt> the speech is in; id "<term>-<sitting>_<top-id>".
- Procedures of a debate: every procedure position whose listed activities name a speech
  of the debate (same page and quadrant, speaker's surname in the activity title).
  Topic labels (Sachgebiete), initiators and procedure types are the union over all of them.
- Party: the speaker's parliamentary group, spelling unified. Unclear strings are replaced by
  the speaker's most common group in the same term.
- Position: government/opposition by party and date (coalitions below); missing for ministers,
  chairs, state representatives and members without a group.
- in_sample: member speech with a position, >= 100 own words, in a debate with at least one
  such speech from each side (the main analysis sample).
"""

import json
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
START, END = "2017-10-24", "2026-11-30"
MIN_WORDS = 100

# Government parties by period (start date inclusive). Sources: DESIGN.md §3.
GOVERNMENTS = [
    ("2017-10-24", {"CDU/CSU", "SPD"}),                                   # Merkel III/IV
    ("2021-12-08", {"SPD", "BÜNDNIS 90/DIE GRÜNEN", "FDP"}),             # Scholz elected
    ("2024-11-07", {"SPD", "BÜNDNIS 90/DIE GRÜNEN"}),                    # FDP ministers out
    ("2025-05-06", {"CDU/CSU", "SPD"}),                                   # Merz elected
]
PARTIES = {"CDU/CSU", "SPD", "AfD", "BÜNDNIS 90/DIE GRÜNEN", "FDP", "DIE LINKE", "BSW"}


def snapshots():
    return sorted(p for p in RAW.glob("dip*") if p.is_dir())


def latest_files(sub, suffix):
    """Map protocol id -> file, later snapshots overriding earlier ones."""
    files = {}
    for snap in snapshots():
        for f in (snap / sub).glob(f"*{suffix}"):
            files[f.stem] = f
    return files


def norm_party(s):
    if s is None:
        return None
    k = re.sub(r"\s+", "", s).upper()
    if k in {"CDU/CSU"}:
        return "CDU/CSU"
    if k == "SPD":
        return "SPD"
    if k == "AFD":
        return "AfD"
    if k == "FDP":
        return "FDP"
    if k == "BSW":
        return "BSW"
    if k in {"DIELINKE", "DIELINKE."}:
        return "DIE LINKE"
    if k.startswith("BÜNDNIS90/DIEGRÜNE"):
        return "BÜNDNIS 90/DIE GRÜNEN"
    if k == "FRAKTIONSLOS":
        return "fraktionslos"
    return "?"  # unclear string, resolved later


def speaker_type(rolle_lang, rolle_kurz):
    if rolle_lang is None and rolle_kurz is None:
        return "member"
    r = f"{rolle_lang or ''} {rolle_kurz or ''}"
    if re.search(r"präsident", r, re.I) and not re.search(r"ministerpräsident", r, re.I):
        return "chair"
    if re.search(r"\((?!.*Bundes)[^)]*\)|Ministerpräsident|Bürgermeister|Senator", r):
        return "state"  # representative of a federal state (Bundesrat)
    if "Wehrbeauftragt" in r:
        return "other"
    return "government_member"


def position(party, date):
    if party not in PARTIES:
        return None
    gov = [g for start, g in GOVERNMENTS if date >= start][-1]
    return "government" if party in gov else "opposition"


def undouble(s):
    """Some 21st-term XML repeats speaker fields ("SvenjaSvenja", "SPDSPD", id "11005217 999990074")."""
    if s and len(s) % 2 == 0 and s[:len(s) // 2] == s[len(s) // 2:]:
        return s[:len(s) // 2]
    return s


def clean_id(x):
    return x.split()[0] if x and x.strip() else None


def text_of(el):
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def parse_protocol(path):
    root = ET.parse(path).getroot()
    wp = int(root.get("wahlperiode"))
    nr = int(root.get("sitzung-nr"))
    d, m, y = root.get("sitzung-datum").split(".")
    date = f"{y}-{m}-{d}"
    pages = {}  # rede id -> "13037C"
    for x in root.iter("xref"):
        if x.get("ref-type") == "rede" and x.get("rid"):
            pages[x.get("rid")] = f"{x.get('pnr')}{x.get('div')}"
    rows = []
    for top in root.iter("tagesordnungspunkt"):
        top_id = re.sub(r"\s+", " ", top.get("top-id", "")).strip()
        for rede in top.findall("rede"):
            rows.append(parse_rede(rede, wp, nr, date, top_id, pages.get(rede.get("id"))))
    return rows


def parse_rede(rede, wp, nr, date, top_id, page):
    main = rede.find(".//redner")
    name = main.find("name")
    fix = undouble if len((main.get("id") or "").split()) > 1 else (lambda s: s)  # doubled record
    get = lambda tag: fix(re.sub(r"\s+", " ", name.findtext(tag) or "").strip()) or None
    sid = clean_id(main.get("id"))
    speaker = " ".join(x for x in (get("titel"), get("vorname"), get("namenszusatz"), get("nachname")) if x)
    rolle_lang, rolle_kurz = get("rolle/rolle_lang"), get("rolle/rolle_kurz")
    raw_party = fix(name.findtext("fraktion"))
    owner, own, comments = sid, [], []
    for child in rede:
        if child.tag == "name":
            owner = "chair"
        elif child.tag == "p" and child.get("klasse") == "redner":
            r = child.find("redner")
            owner = clean_id(r.get("id")) if r is not None else owner
        elif child.tag == "p" and owner == sid:
            own.append(text_of(child))
        elif child.tag == "kommentar" and owner == sid:
            comments.append(text_of(child))
    text = " ".join(t for t in own if t)
    return {
        "speech_id": rede.get("id"),
        "debate_id": f"{wp}-{nr}_{top_id}",
        "date": date,
        "wahlperiode": wp,
        "sitzung": nr,
        "page": page,
        "speaker_id": sid,
        "speaker": speaker,
        "nachname": get("nachname"),
        "raw_party": raw_party,
        "party": None if rolle_lang or rolle_kurz else norm_party(raw_party),
        "speaker_type": speaker_type(rolle_lang, rolle_kurz),
        "speaker_role": rolle_lang,
        "n_words": len(text.split()),
        "n_kommentar": len(comments),
        "n_beifall": sum("Beifall" in c for c in comments),
        "n_zuruf": sum(c.count("Zuruf") for c in comments),
        "n_lachen": sum("Lachen" in c for c in comments),
        "text": text,
    }


def link_procedures(speeches):
    """Debate -> set of procedure ids, via procedure-position activities (page + surname)."""
    vp_files = latest_files("vorgangsposition", ".json")
    vg_files = latest_files("vorgang", ".json")
    procedures = {}
    for f in vg_files.values():
        for v in json.loads(f.read_text()):
            procedures[v["id"]] = v
    by_page = defaultdict(list)  # (protocol date, page) -> [(surname, debate_id)]
    for r in speeches.itertuples():
        if isinstance(r.page, str) and isinstance(r.nachname, str):
            by_page[(r.date, r.page)].append((r.nachname, r.debate_id))
    links = defaultdict(set)
    for f in vp_files.values():
        for p in json.loads(f.read_text()):
            date = (p.get("fundstelle") or {}).get("datum")
            for a in p.get("aktivitaet_anzeige", []):
                for surname, debate in by_page.get((date, a.get("seite")), []):
                    if surname in a.get("titel", ""):
                        links[debate].add(p["vorgang_id"])
    return links, procedures


def join(values):
    vals = sorted({v for v in values if v})
    return "; ".join(vals) if vals else None


def main():
    xml_files = latest_files("protocols", ".xml")
    rows = []
    for f in sorted(xml_files.values(), key=lambda p: int(p.stem)):
        rows.extend(parse_protocol(f))
    df = pd.DataFrame(rows)
    df = df[(df.date >= START) & (df.date <= END) & (df.n_words > 0)].reset_index(drop=True)  # drop speeches without own text

    # Unclear party strings: speaker's most common group in the same term.
    clear = df[df.party.notna() & (df.party != "?")]
    modal = clear.groupby(["speaker_id", "wahlperiode"]).party.agg(lambda s: Counter(s).most_common(1)[0][0])
    unclear = df.party == "?"
    df.loc[unclear, "party"] = [modal.get((s, w)) for s, w in zip(df.speaker_id[unclear], df.wahlperiode[unclear])]
    df.loc[df.speaker_type != "member", "party"] = None
    df["position"] = [position(p, d) if t == "member" else None
                      for p, d, t in zip(df.party, df.date, df.speaker_type)]

    links, procedures = link_procedures(df)
    deb = df.groupby("debate_id").agg(date=("date", "first"), wahlperiode=("wahlperiode", "first"),
                                      n_speeches=("speech_id", "size")).reset_index()
    proc_ids = [sorted(links.get(d, set())) for d in deb.debate_id]
    deb["vorgang_ids"] = [join(ids) for ids in proc_ids]
    deb["n_vorgaenge"] = [len(ids) for ids in proc_ids]
    deb["sachgebiet"] = [join(s for i in ids for s in procedures.get(i, {}).get("sachgebiet", [])) for ids in proc_ids]
    deb["vorgangstyp"] = [join(procedures.get(i, {}).get("vorgangstyp") for i in ids) for ids in proc_ids]
    deb["initiative"] = [join(s for i in ids for s in procedures.get(i, {}).get("initiative", [])) for ids in proc_ids]

    ok = (df.speaker_type == "member") & df.position.notna() & (df.n_words >= MIN_WORDS)
    sides = df[ok].groupby("debate_id").position.agg(lambda s: {"government", "opposition"} <= set(s))
    deb["both_sides"] = deb.debate_id.map(sides).fillna(False).astype(bool)
    df = df.merge(deb[["debate_id", "sachgebiet", "vorgang_ids", "vorgangstyp", "initiative", "both_sides"]],
                  on="debate_id", how="left")
    df["in_sample"] = ok & df.both_sides
    df = df.drop(columns=["nachname", "raw_party", "both_sides"])

    cols = ["speech_id", "debate_id", "date", "wahlperiode", "sitzung", "page", "speaker_id", "speaker",
            "party", "position", "speaker_type", "speaker_role", "sachgebiet", "vorgang_ids", "vorgangstyp",
            "initiative", "n_words", "n_kommentar", "n_beifall", "n_zuruf", "n_lachen", "in_sample", "text"]
    OUT.mkdir(parents=True, exist_ok=True)
    df[cols].to_csv(OUT / "speeches.csv", index=False)
    deb.to_csv(OUT / "debates.csv", index=False)
    print(f"{len(df)} speeches, {len(deb)} debates, {df.date.min()} to {df.date.max()}")
    print(f"in_sample: {df.in_sample.sum()} speeches in {df[df.in_sample].debate_id.nunique()} debates")
    print(f"debates with no linked procedure: {(deb.n_vorgaenge == 0).sum()}")


if __name__ == "__main__":
    main()
