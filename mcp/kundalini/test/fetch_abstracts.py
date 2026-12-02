"""Print PubMed abstracts for DOIs (used to check research summaries against the source; needs internet).

    python mcp/kundalini/test/fetch_abstracts.py 10.1016/j.explore.2020.07.005
"""

import json
import re
import sys
import time
import urllib.parse
import urllib.request

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"


def get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "kundalini-mcp-reference-check/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8", "replace")


if __name__ == "__main__":
    for doi in sys.argv[1:]:
        try:
            term = urllib.parse.quote(f"{doi}[AID]")
            ids = json.loads(get(f"{BASE}esearch.fcgi?db=pubmed&retmode=json&term={term}"))["esearchresult"]["idlist"]
            time.sleep(0.4)
            if len(ids) != 1:
                print(f"== {doi}: not found in PubMed ({len(ids)} hits)")
                continue
            text = get(f"{BASE}efetch.fcgi?db=pubmed&rettype=abstract&retmode=text&id={ids[0]}")
            print(f"== {doi} PMID {ids[0]}\n{re.sub(r'Author information:.*?\n\n', '', text, flags=re.S).strip()}\n")
        except Exception as exc:
            print(f"== {doi}: LOOKUP FAILED {exc!r}")
        time.sleep(0.4)
