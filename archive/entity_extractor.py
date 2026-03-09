"""
Entity Extractor — Feature #2: Smart Entity Extraction
NER to auto-tag companies, compounds, targets, trial phases,
and indications across all watchlist sources.

Approach (no GPU, no API key needed):
  - Rule-based patterns for phases, compound formats, gene targets
  - scispaCy (en_core_sci_sm) for biomedical NER if available
  - spaCy (en_core_web_sm) as fallback for org/company extraction
  - Curated seed lists for well-known pharma companies + oncology targets

Install:
    pip install spacy scispacy
    pip install https://s3-us-west-2.amazonaws.com/ai2-s3-scispacy/releases/v0.5.4/en_core_sci_sm-0.5.4.tar.gz
    python -m spacy download en_core_web_sm
"""

import re
from dataclasses import dataclass, field
from typing import Optional

# ─────────────────────────────────────────────
# Entity data model
# ─────────────────────────────────────────────

@dataclass
class Entities:
    companies:   list[str] = field(default_factory=list)
    compounds:   list[str] = field(default_factory=list)
    targets:     list[str] = field(default_factory=list)
    phases:      list[str] = field(default_factory=list)
    indications: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "companies":   sorted(set(self.companies)),
            "compounds":   sorted(set(self.compounds)),
            "targets":     sorted(set(self.targets)),
            "phases":      sorted(set(self.phases)),
            "indications": sorted(set(self.indications)),
        }

    def any(self) -> bool:
        return any([self.companies, self.compounds, self.targets,
                    self.phases, self.indications])

    def __str__(self):
        d = self.to_dict()
        lines = []
        labels = {
            "companies":   "🏢 Companies",
            "compounds":   "💊 Compounds",
            "targets":     "🎯 Targets",
            "phases":      "🔬 Phases",
            "indications": "🩺 Indications",
        }
        for key, label in labels.items():
            vals = d[key]
            if vals:
                lines.append(f"  {label}: {', '.join(vals)}")
        return "\n".join(lines) if lines else "  (no entities found)"


# ─────────────────────────────────────────────
# Seed lists
# ─────────────────────────────────────────────

PHARMA_COMPANIES = {
    # Big pharma
    "amgen", "astrazeneca", "bayer", "biogen", "boehringer ingelheim",
    "bristol myers squibb", "bms", "eli lilly", "lilly", "genentech",
    "gileead", "gilead", "glaxosmithkline", "gsk", "hoffmann-la roche",
    "roche", "janssen", "johnson & johnson", "j&j", "merck", "msd",
    "novartis", "pfizer", "regeneron", "sanofi", "takeda", "abbvie",
    # Oncology-focused biotechs
    "mirati", "blueprint medicines", "revolution medicines", "agenus",
    "relay therapeutics", "kymera", "c4 therapeutics", "nurix",
    "arvinas", "vividion", "scorpion therapeutics", "wellspring biosciences",
    "adagene", "zymeworks", "syndax", "g1 therapeutics", "turning point",
    # CROs / diagnostics
    "illumina", "foundation medicine", "guardant", "tempus", "qiagen",
    "daiichi sankyo", "eisai", "ono pharmaceutical", "iqvia",
    "sun yat-sen", "memorial sloan kettering", "msk",
}

KNOWN_TARGETS = {
    # RAS pathway
    "kras", "nras", "hras", "braf", "raf", "mek", "erk",
    "sos1", "shp2", "ras", "mapk",
    # Receptors
    "egfr", "her2", "her3", "vegfr", "fgfr", "met", "ret", "alk", "ros1",
    "pdgfr", "igf1r", "erbb2", "erbb3",
    # Cell cycle
    "cdk4", "cdk6", "cdk2", "rb1", "tp53", "p53", "mdm2",
    # PI3K pathway
    "pi3k", "akt", "mtor", "pten", "pik3ca",
    # Immune
    "pd-1", "pd-l1", "ctla-4", "lag-3", "tim-3", "tigit",
    # Other oncogenes
    "myc", "bcl-2", "bcl2", "brca1", "brca2", "atr", "atm", "parp",
    "idh1", "idh2", "flt3", "jak1", "jak2", "stat3",
}

KNOWN_INDICATIONS = {
    # Cancer types
    "non-small cell lung cancer", "nsclc", "small cell lung cancer", "sclc",
    "lung cancer", "colorectal cancer", "crc", "pancreatic cancer", "pdac",
    "pancreatic ductal adenocarcinoma", "breast cancer", "ovarian cancer",
    "prostate cancer", "melanoma", "glioblastoma", "gbm", "leukemia",
    "lymphoma", "multiple myeloma", "myeloma", "hepatocellular carcinoma",
    "hcc", "cholangiocarcinoma", "bladder cancer", "renal cell carcinoma",
    "rcc", "head and neck cancer", "hnscc", "gastric cancer",
    "endometrial cancer", "cervical cancer", "thyroid cancer",
    "solid tumor", "solid tumors", "advanced cancer", "metastatic cancer",
    # Non-oncology
    "alzheimer", "parkinson", "multiple sclerosis", "ms",
    "rheumatoid arthritis", "crohn", "ulcerative colitis", "ibd",
    "psoriasis", "atopic dermatitis", "asthma", "copd",
    "type 2 diabetes", "heart failure", "hypertension",
}


# ─────────────────────────────────────────────
# Rule-based extractors
# ─────────────────────────────────────────────

# Phase patterns: "Phase 1", "Phase I/II", "phase 1b", etc.
_PHASE_RE = re.compile(
    r'\bphase\s*(?:I{1,3}|IV|[1-4])(?:[ab]|/(?:I{1,3}|IV|[1-4]))?\b',
    re.IGNORECASE,
)

# Drug compound patterns:
#   - Generic INN suffixes: -mab, -nib, -lib, -zumab, -tinib, etc.
#   - Alphanumeric codes: AMG-510, MK-1084, BBI-1701, etc.
#   - Well-known named drugs starting with capital
_COMPOUND_INN_RE = re.compile(
    r'\b[a-z]+(?:mab|nib|lib|cib|zib|tinib|rafenib|sidenib|'
    r'lucent|parin|statin|vir|ciclovir|navir|mivir|asib|'
    r'rasib|parib|larib|ciclib|lisib|metinib|fanib|'
    r'lutamide|tamide|setron|dipine|sartan|pril|olol)\b',
    re.IGNORECASE,
)
_COMPOUND_CODE_RE = re.compile(
    r'\b(?:[A-Z]{1,5}[-–][0-9]{3,6}[A-Z]?|[A-Z]{2,5}[0-9]{3,6})\b'
)

# Gene/protein target patterns: KRAS G12C, TP53, EGFR, PIK3CA, etc.
_GENE_RE = re.compile(
    r'\b(?:'
    r'[A-Z]{2,6}[0-9]*(?:\s+[A-Z][0-9]+[A-Z])?' # e.g. KRAS G12C, TP53
    r'|[A-Z]{1,4}-[0-9]+(?:\s+[A-Z][0-9]+[A-Z])?' # e.g. PD-1, CDK-4
    r')\b'
)


def _extract_phases(text: str) -> list[str]:
    return [m.group(0).title() for m in _PHASE_RE.finditer(text)]


def _extract_compounds_rules(text: str) -> list[str]:
    found = []
    for m in _COMPOUND_INN_RE.finditer(text):
        found.append(m.group(0).lower())
    for m in _COMPOUND_CODE_RE.finditer(text):
        word = m.group(0)
        # Filter out obvious non-drugs (journal abbreviations etc.)
        if len(word) >= 5:
            found.append(word)
    return found


def _extract_targets_rules(text: str) -> list[str]:
    found = []
    text_lower = text.lower()
    for target in KNOWN_TARGETS:
        # whole-word match
        pattern = r'\b' + re.escape(target) + r'\b'
        if re.search(pattern, text_lower):
            found.append(target.upper())
    # Also catch gene patterns not in seed list
    for m in _GENE_RE.finditer(text):
        word = m.group(0)
        if 3 <= len(word) <= 15 and word not in {"AND", "FOR", "THE", "WITH"}:
            found.append(word)
    return found


def _extract_companies_rules(text: str) -> list[str]:
    found = []
    text_lower = text.lower()
    for company in PHARMA_COMPANIES:
        if company in text_lower:
            found.append(company.title())
    return found


def _extract_indications_rules(text: str) -> list[str]:
    found = []
    text_lower = text.lower()
    for indication in KNOWN_INDICATIONS:
        if indication in text_lower:
            # Prefer the longer/canonical form
            found.append(indication.title())
    return found


# ─────────────────────────────────────────────
# Optional: scispaCy / spaCy NER
# ─────────────────────────────────────────────

_nlp_sci = None
_nlp_web = None

def _load_nlp():
    global _nlp_sci, _nlp_web
    if _nlp_sci is not None or _nlp_web is not None:
        return

    try:
        import spacy
        try:
            _nlp_sci = spacy.load("en_core_sci_sm")
        except OSError:
            pass
        try:
            _nlp_web = spacy.load("en_core_web_sm")
        except OSError:
            pass
    except ImportError:
        pass


def _extract_with_spacy(text: str) -> dict:
    """Return {chemicals, diseases, orgs} from spaCy/scispaCy if available."""
    _load_nlp()
    chemicals, diseases, orgs = [], [], []

    if _nlp_sci:
        doc = _nlp_sci(text[:10000])  # cap for speed
        for ent in doc.ents:
            label = ent.label_
            val = ent.text.strip()
            if label in ("CHEMICAL",):
                chemicals.append(val)
            elif label in ("DISEASE", "CONDITION"):
                diseases.append(val)

    if _nlp_web:
        doc = _nlp_web(text[:10000])
        for ent in doc.ents:
            if ent.label_ == "ORG":
                orgs.append(ent.text.strip())

    return {"chemicals": chemicals, "diseases": diseases, "orgs": orgs}


# ─────────────────────────────────────────────
# Main extraction function
# ─────────────────────────────────────────────

def extract_entities(title: str, abstract: str = "", extra: dict = None) -> Entities:
    """
    Extract structured entities from a single result's text fields.
    Combines rule-based + optional scispaCy NER.
    """
    extra = extra or {}
    text = f"{title} {abstract} {' '.join(str(v) for v in extra.values())}"

    entities = Entities()

    # --- Phases (rules only, very reliable) ---
    entities.phases = _extract_phases(text)

    # --- Compounds ---
    entities.compounds = _extract_compounds_rules(text)

    # --- Targets ---
    entities.targets = list(set(_extract_targets_rules(text)))

    # --- Companies ---
    entities.companies = list(set(_extract_companies_rules(text)))
    # Also grab from extra["sponsor"] / extra["assignee"] directly
    for key in ("sponsor", "assignee"):
        val = extra.get(key, "")
        if val and isinstance(val, str):
            entities.companies.append(val.strip())

    # --- Indications ---
    entities.indications = list(set(_extract_indications_rules(text)))

    # --- Augment with spaCy if available ---
    spacy_results = _extract_with_spacy(text)
    entities.compounds += spacy_results.get("chemicals", [])
    entities.indications += spacy_results.get("diseases", [])
    entities.companies += spacy_results.get("orgs", [])

    # Deduplicate and clean
    entities.companies   = _dedupe(entities.companies)
    entities.compounds   = _dedupe(entities.compounds)
    entities.targets     = _dedupe(entities.targets)
    entities.phases      = _dedupe(entities.phases)
    entities.indications = _dedupe(entities.indications)

    return entities


def _dedupe(items: list[str]) -> list[str]:
    seen, out = set(), []
    for item in items:
        key = item.lower().strip()
        if key and key not in seen:
            seen.add(key)
            out.append(item)
    return out


def extract_entities_from_result(result) -> Entities:
    """Convenience wrapper that takes a WatchlistResult directly."""
    return extract_entities(
        title=result.title or "",
        abstract=result.abstract or "",
        extra=result.extra or {},
    )


# ─────────────────────────────────────────────
# Annotate a full watchlist run
# ─────────────────────────────────────────────

def annotate_results(
    results: dict,  # source → list[WatchlistResult]
    verbose: bool = True,
) -> dict:
    """
    Add entities to each WatchlistResult (stored in result.extra["entities"]).
    Returns an aggregate summary across all results.
    """
    aggregate = Entities()

    for source, items in results.items():
        for item in items:
            ents = extract_entities_from_result(item)
            item.extra["entities"] = ents.to_dict()

            # Roll up into aggregate
            aggregate.companies   += ents.companies
            aggregate.compounds   += ents.compounds
            aggregate.targets     += ents.targets
            aggregate.phases      += ents.phases
            aggregate.indications += ents.indications

    # Deduplicate aggregate
    aggregate.companies   = _dedupe(aggregate.companies)
    aggregate.compounds   = _dedupe(aggregate.compounds)
    aggregate.targets     = _dedupe(aggregate.targets)
    aggregate.phases      = list(set(aggregate.phases))
    aggregate.indications = _dedupe(aggregate.indications)

    if verbose:
        total = sum(len(v) for v in results.values())
        print(f"\n{'═'*60}")
        print(f"  ENTITY SUMMARY  ({total} results analyzed)")
        print(f"{'═'*60}")
        print(aggregate)

    return aggregate.to_dict()


# ─────────────────────────────────────────────
# CLI — run standalone or as part of pipeline
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from watchlist import run_watchlist

    import argparse
    parser = argparse.ArgumentParser(description="Extract entities from watchlist results")
    parser.add_argument("query", help='e.g. "KRAS G12C"')
    parser.add_argument("--max", type=int, default=5)
    parser.add_argument("--days", type=int, default=90)
    args = parser.parse_args()

    print(f"\nRunning watchlist for: '{args.query}'")
    results = run_watchlist(args.query, max_per_source=args.max, days_back=args.days)

    print("\nExtracting entities...")
    aggregate = annotate_results(results, verbose=True)

    print(f"\n{'─'*60}")
    print("PER-RESULT ENTITY TAGS")
    print(f"{'─'*60}")
    for source, items in results.items():
        print(f"\n── {source.upper()} ──")
        for item in items:
            print(f"\n  {item.title[:80]}{'...' if len(item.title) > 80 else ''}")
            ents = item.extra.get("entities", {})
            for label, vals in ents.items():
                if vals:
                    print(f"    {label:12}: {', '.join(vals[:5])}")
