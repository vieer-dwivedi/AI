"""Print what the Crossref and PubMed registries say about a list of DOIs / PMIDs (needs internet).

    python mcp/kundalini/test/lookup_refs.py 10.3389/fpsyg.2021.720579 32805013
"""

import json
import sys
import time
import urllib.parse
import urllib.request

UA = {"User-Agent": "kundalini-mcp-reference-check/1.0"}


def fetch(url: str) -> dict:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as resp:
        return json.load(resp)


def crossref(doi: str) -> str:
    msg = fetch("https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="/"))["message"]
    authors = ", ".join(a.get("family", a.get("name", "?")) for a in msg.get("author", []))
    year = msg.get("issued", {}).get("date-parts", [[None]])[0][0]
    return (f"{authors} ({year}). {msg.get('title', ['?'])[0]}. {(msg.get('container-title') or ['?'])[0]} "
            f"{msg.get('volume', '')}({msg.get('issue', '')}):{msg.get('page', '')}")


def pubmed(pmid: str) -> str:
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&retmode=json&id={pmid}"
    doc = fetch(url)["result"][pmid]
    authors = ", ".join(a["name"] for a in doc.get("authors", []))
    doi = next((i["value"] for i in doc.get("articleids", []) if i["idtype"] == "doi"), "")
    return f"{authors} ({doc.get('pubdate')}). {doc.get('title')} {doc.get('source')} doi={doi}"


if __name__ == "__main__":
    for ref in sys.argv[1:]:
        try:
            line = pubmed(ref) if ref.isdigit() else crossref(ref)
        except Exception as exc:  # report every failure, keep going
            line = f"LOOKUP FAILED: {exc!r}"
        print(f"{ref}\n    {line}")
        time.sleep(0.4)
