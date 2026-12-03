"""Check every DOI in chakra_refs.py against Crossref (needs internet).

    python chakra/test/verify_refs.py            # all DOIs in the bibliography
    python chakra/test/verify_refs.py 10.1/x ... # ad-hoc DOIs

Prints the registry's title / first author / year / journal next to what the bibliography says, and flags any
mismatch (title words, year). Exit code 1 if any lookup fails or mismatches.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

UA = {"User-Agent": "chakra-mcp-reference-check/1.0 (mailto:none@example.com)"}


def fetch(doi: str) -> dict:
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="/")
    delay = 3.0
    for attempt in range(6):  # Crossref answers 429 when polled quickly: back off and retry
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as resp:
                return json.load(resp)["message"]
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 503) or attempt == 5:
                raise
            time.sleep(delay)
            delay *= 2
    raise RuntimeError("unreachable")


def words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 3}


def describe(msg: dict) -> tuple[str, str, int | None, str]:
    title = (msg.get("title") or ["?"])[0]
    fams = [a.get("family") for a in (msg.get("author") or []) if a.get("family")]
    first = fams[0] if fams else "?"
    if len(fams) > 1:
        first = "|".join(fams)  # some registries leave the first author blank; accept a match on any listed author
    year = (msg.get("issued", {}).get("date-parts") or [[None]])[0][0]
    journal = (msg.get("container-title") or ["?"])[0]
    return title, first, year, journal


def main(argv: list[str]) -> int:
    bad = 0
    if argv:
        for doi in argv:
            try:
                t, a, y, j = describe(fetch(doi))
                print(f"{doi}\n    {a} ({y}). {t}. {j}")
            except Exception as exc:  # report and keep going
                print(f"{doi}\n    LOOKUP FAILED: {exc!r}")
                bad += 1
            time.sleep(0.8)
        return 1 if bad else 0

    from chakra_refs import REFERENCES

    for key, ref in REFERENCES.items():
        doi = ref.get("doi")
        if not doi:
            continue
        try:
            t, a, y, j = describe(fetch(doi))
        except Exception as exc:
            print(f"FAIL  {key}: lookup failed for {doi}: {exc!r}")
            bad += 1
            continue
        overlap = len(words(ref["title"]) & words(t)) / max(1, len(words(ref["title"])))
        year_ok = y in (ref["year"], ref.get("year_alt"))
        want = ref["authors"].split(",")[0].split()[0].lower().strip(".;")
        author_ok = any(want in x.lower() or x.lower() in ref["authors"].lower() for x in a.split("|"))
        ok = overlap >= 0.6 and year_ok and author_ok
        print(("ok    " if ok else "FAIL  ") + f"{key}: {a} ({y}) '{t[:70]}' [{j[:40]}] overlap={overlap:.2f}")
        if not ok:
            bad += 1
        time.sleep(0.8)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
