"""Entry schema helpers for the knowledge base.

Every knowledge entry is a plain dict:
  id          unique slug
  cat         category (see CATEGORIES)
  title       main name (IAST where useful)
  aliases     alternative names / spellings
  summary     1-3 sentence definition
  facts       ordered dict of label -> text or list of text
  tags        free keywords
  related     ids of other entries
  sources     keys into tdata.sources.SOURCES
  confidence  'established' | 'traditional' | 'variant' | 'uncertain'
  notes       optional caution / variant remark
"""

from __future__ import annotations

CATEGORIES = {
    "tradition": "Schools, lineages and currents of Tantra (Shaiva, Shakta, Vaishnava, Buddhist, Jain, Nath, folk...)",
    "text": "Scriptures and treatises (Agamas, Tantras, Yamalas, commentaries, manuals)",
    "philosophy": "Doctrines and metaphysics (tattvas, shaktis, upayas, spanda, kula...)",
    "deity": "Deities, Mahavidyas, Yoginis, Bhairavas, Matrikas, Buddhist tantric deities",
    "mantra": "Mantras and mantra-vidyas (public published forms with source and usage notes)",
    "bija": "Seed syllables (bijaksharas) and their traditional associations",
    "mantra-theory": "Mantra Shastra theory: vak, matrika, nyasa, samskaras, japa, siddhi, dosha, classification",
    "yantra": "Yantras, mandalas and their geometry",
    "chakra": "Subtle body: chakras, nadis, granthis, vayus, kundalini",
    "ritual": "Rites and practices: diksha, puja, homa, nyasa, purascharana, vows",
    "mudra": "Hand gestures and seals used in worship and meditation",
    "person": "Teachers, authors and historical figures",
    "glossary": "Technical terms",
    "calendar": "Sacred time: tithis, nights, festivals, muhurta",
    "ethics": "Cautions, misconceptions, guidelines for responsible study",
}

CONFIDENCE = ("established", "traditional", "variant", "uncertain")


def make(cat: str):
    """Return a constructor bound to a category."""

    def E(id: str, title: str, summary: str, facts: dict | None = None, aliases=(), tags=(), related=(),
          sources=(), confidence: str = "established", notes: str | None = None, **extra) -> dict:
        d = {
            "id": id, "cat": cat, "title": title, "aliases": list(aliases), "summary": summary,
            "facts": facts or {}, "tags": list(tags), "related": list(related), "sources": list(sources),
            "confidence": confidence, "notes": notes,
        }
        d.update(extra)
        return d

    return E
