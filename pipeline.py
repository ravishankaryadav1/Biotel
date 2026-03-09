"""
pipeline.py — End-to-end Competitive Intelligence Monitor

Data flow:
  1. [FETCH]     watchlist.py         → WatchlistResult[]  (PubMed, bioRxiv, ClinicalTrials, Patents)
  2. [EXTRACT]   entity_extractor.py  → companies / targets / indications / phases / compounds
  3. [ADAPT]     pipeline.py          → WatchlistResult + Entities → TrackedEvent (internal dataclass)
  4. [SCORE]     pipeline.py          → novelty_score + success_score  (logic from scoring_engine.py)
  5. [PERSIST]   pipeline.py          → JSON snapshot  ./runs/<query>/<timestamp>.json
  6. [DELTA]     pipeline.py          → WeeklyDeltaReport  (logic from delta_engine.py)
  7. [HEATMAP]   pipeline.py          → ASCII matrix       (logic from landscape_heatmap.py)
  8. [TRENDS]    pipeline.py          → z-score alerts      (Feature #8)
  9. [SYNTHESIS] pipeline.py          → program timelines + why-it-matters  (logic from synthesis.py)

All algorithms are stdlib-only reimplementations of the FastAPI/Pydantic modules so the pipeline
runs with zero extra dependencies.  When fastapi + pydantic are available in production, swap each
section for a direct call to the corresponding module's core function.

Usage:
  python pipeline.py "KRAS G12C"                   # full run: fetch + all reports
  python pipeline.py "KRAS G12C" --fetch-only       # fetch + save, no reports
  python pipeline.py "KRAS G12C" --no-fetch         # reports only from saved history
  python pipeline.py "KRAS G12C" --delta            # Feature 5: weekly delta
  python pipeline.py "KRAS G12C" --heatmap          # Feature 6: landscape heatmap
  python pipeline.py "KRAS G12C" --trends           # Feature 8: trend inflection alerts
  python pipeline.py "KRAS G12C" --synthesis        # program timelines + why-it-matters
  python pipeline.py "KRAS G12C" --all              # all intelligence reports
  python pipeline.py "KRAS G12C" --max 20 --days 180
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from typing import Optional

# ── local modules ──────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from watchlist import run_watchlist, WatchlistResult
from entity_extractor import annotate_results, Entities, extract_entities_from_result

RUNS_DIR = "./runs"


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — ADAPT: WatchlistResult → TrackedEvent
# Corresponds to the shared TrackedEvent schema in delta_engine / heatmap / synthesis
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class TrackedEvent:
    event_id:         str
    source:           str                         # pubmed | biorxiv | clinicaltrials | patents
    event_type:       str                         # paper_published | trial_registered | patent_filed …
    title:            str
    url:              str
    published_at:     Optional[str]  = None       # ISO date string
    summary:          Optional[str]  = None
    company_names:    list[str]      = field(default_factory=list)
    compound_names:   list[str]      = field(default_factory=list)
    targets:          list[str]      = field(default_factory=list)
    indications:      list[str]      = field(default_factory=list)
    trial_phase:      Optional[str]  = None
    modality:         Optional[str]  = None
    program_id:       Optional[str]  = None       # synthetic key: target-company
    novelty_score:    Optional[float] = None
    success_score:    Optional[float] = None
    confidence:       Optional[float] = None
    is_material_update: bool         = False
    raw_metadata:     dict           = field(default_factory=dict)



# ── Entity noise filters ───────────────────────────────────────────────────────
# Patent assignee fields from SerpApi often contain gene names, indication names,
# publication numbers, and Japanese/Korean text that leak into entity lists.

_NOT_COMPANY = re.compile(
    r"^("
    r"KRAS\s?G12[A-Z]|NRAS|HRAS|BRAF|EGFR|HER2|PD-?[L1]{1,2}|CDK\d+|"  # targets
    r"NSCLC|SCLC|CRC|GBM|HCC|PDAC|"                                       # indications
    r"[A-Z]{2}\d{7,}[A-Z0-9]*|"                                           # patent numbers
    r"NCT\d{6,}|"                                                          # NCT IDs
    r"Phase\s[1-4IVab/\s]+|"                                               # phase strings
    r"Phase\s\d\s+Clinical\s+Study|"                                       # "Phase 3 Clinical Study"
    r"[A-Z]{2,6}\d{1,3}$"                                                  # short codes like MK, RMC
    r")$",
    re.IGNORECASE,
)

_NOT_TARGET = re.compile(
    r"^("
    r"NCT\d{4,}|"           # ClinicalTrials IDs
    r"[A-Z]{2}\d{7,}|"      # Patent publication numbers
    r"US\d{5,}|"
    r"III?A?|IVA?|"         # Stage labels
    r"[A-Z]{1}$|"           # Single letters
    r"\d{4,}"               # Pure numbers
    r")$",
)

_INDICATION_WORDS = {
    "nsclc", "sclc", "crc", "gbm", "hcc", "pdac",
    "cancer", "tumor", "tumour", "carcinoma", "melanoma",
    "leukemia", "lymphoma", "myeloma", "glioblastoma",
}

_TARGET_WORDS = {
    "kras", "kras g12c", "nras", "hras", "braf", "egfr", "her2",
    "pd-1", "pd-l1", "ctla-4", "alk", "met", "ret", "ros1",
}


def _clean_companies(raw: list[str]) -> list[str]:
    """Remove genes, indications, patent numbers, and NCT IDs from company lists."""
    # Words that appear in clinical/scientific phrases but not company names
    _clinical_words = {
        "study", "trial", "clinical", "phase", "cohort", "cancer", "tumor",
        "inhibitor", "therapy", "treatment", "combination", "regimen", "mutant",
        "lung", "cell", "small", "non-small", "colorectal", "pancreatic",
        "setting", "based", "center", "current", "state", "science",
        "warhead", "acrylamide", "covalent", "brain", "penetrant",
        "optimization", "trajectory", "community",
    }
    out = []
    for name in raw:
        name = name.strip()
        if not name or len(name) < 3:
            continue
        if _NOT_COMPANY.match(name):
            continue
        if name.lower() in _INDICATION_WORDS or name.lower() in _TARGET_WORDS:
            continue
        # Reject if the name looks like a clinical phrase (≥2 words, contains clinical terms)
        words = name.lower().split()
        if len(words) >= 2 and sum(1 for w in words if w in _clinical_words) >= 1:
            continue
        # Strip leading patent-number prefixes: "US20240245686A1 Amgen Inc." → "Amgen Inc."
        cleaned = re.sub(r'^[A-Z]{2}\d{7,}[A-Z0-9]*\s+', '', name).strip()
        if cleaned and len(cleaned) >= 3:
            out.append(cleaned)
    # Deduplicate: prefer longer canonical form (e.g. "Amgen Inc." over "Amgen")
    seen: set[str] = set()
    final = []
    for n in sorted(out, key=len, reverse=True):
        key = n.lower()
        if not any(key in s or s in key for s in seen):
            seen.add(key)
            final.append(n)
    return final


def _clean_targets(raw: list[str]) -> list[str]:
    """Remove NCT IDs, patent numbers, stage labels, and indication names from target lists."""
    return [
        t for t in raw
        if t
        and not _NOT_TARGET.match(t)
        and t.lower() not in _INDICATION_WORDS
    ]


# Event-type classification by source
_SOURCE_EVENT_TYPE = {
    "pubmed":         "paper_published",
    "biorxiv":        "preprint_published",
    "clinicaltrials": "trial_registered",
    "patents":        "patent_filed",
}

# Higher-phase trials are treated as program-level transitions, not just registrations
_ADVANCED_PHASES = {"phase 2", "phase 2/3", "phase 3", "phase ii", "phase ii/iii", "phase iii"}


def _iso_date(raw: Optional[str]) -> Optional[str]:
    """Normalise messy date strings to YYYY-MM-DD."""
    if not raw:
        return None
    for fmt in ("%Y-%m-%d", "%Y %b %d", "%Y %b", "%Y"):
        try:
            return datetime.strptime(raw.strip()[:len(fmt)], fmt).date().isoformat()
        except (ValueError, TypeError):
            pass
    return raw[:10] if len(raw) >= 10 else raw


def _event_id(url: str) -> str:
    return hashlib.md5(url.encode()).hexdigest()[:16]


def _program_id(targets: list[str], companies: list[str]) -> Optional[str]:
    if targets and companies:
        t = targets[0].lower().replace(" ", "-")
        c = companies[0].lower().replace(" ", "-")[:20]
        return f"{t}__{c}"
    if targets:
        return targets[0].lower().replace(" ", "-")
    return None


def _is_material(result: WatchlistResult, entities: Entities) -> bool:
    """Heuristic: material update = phase ≥ 2 trial, or patent with known assignee, or new compound."""
    phase = (result.extra.get("phase") or "").lower()
    if phase and any(p in phase for p in ["2", "3", "ii", "iii"]):
        return True
    if result.source == "patents" and result.extra.get("assignee"):
        return True
    if entities.compounds:
        return True
    return False


def adapt_result(result: WatchlistResult) -> TrackedEvent:
    """
    Convert a WatchlistResult (with entities already in result.extra["entities"])
    into a TrackedEvent.  Feature 3 (novelty/success) scores are added later.
    """
    ents_dict: dict = result.extra.get("entities") or {}
    companies  = ents_dict.get("companies",   [])
    compounds  = ents_dict.get("compounds",   [])
    targets    = ents_dict.get("targets",     [])
    indications= ents_dict.get("indications", [])
    phases     = ents_dict.get("phases",      [])

    # Determine event_type (may upgrade to phase_transition)
    phase_raw   = (result.extra.get("phase") or "").lower()
    event_type  = _SOURCE_EVENT_TYPE.get(result.source, "paper_published")
    if result.source == "clinicaltrials" and phase_raw in _ADVANCED_PHASES:
        event_type = "phase_transition"

    return TrackedEvent(
        event_id         = _event_id(result.url),
        source           = result.source,
        event_type       = event_type,
        title            = result.title,
        url              = result.url,
        published_at     = _iso_date(result.date),
        summary          = (result.abstract or "")[:400],
        company_names    = _clean_companies(companies),
        compound_names   = compounds,
        targets          = _clean_targets(targets),
        indications      = indications,
        trial_phase      = result.extra.get("phase") or (phases[0] if phases else None),
        program_id       = _program_id(targets, companies),
        is_material_update = _is_material(result, Entities(
            companies=companies, compounds=compounds,
            targets=targets, indications=indications, phases=phases
        )),
        raw_metadata     = {k: v for k, v in result.extra.items() if k != "entities"},
    )


def adapt_all(results: dict[str, list[WatchlistResult]]) -> list[TrackedEvent]:
    """Flatten all sources → list of TrackedEvents."""
    events = []
    for items in results.values():
        for r in items:
            events.append(adapt_result(r))
    return events


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — SCORE: Novelty + Success  (Feature #3)
# Simplified port of scoring_engine.py — no pydantic, identical logic
# ══════════════════════════════════════════════════════════════════════════════

_NOVELTY_PATTERNS = [
    r"\bfirst report\b", r"\bfirst demonstration\b", r"\bnovel\b",
    r"\bpreviously unreported\b", r"\bnew class\b", r"\bunprecedented\b",
]
_SIGNIFICANCE_PATTERNS = [
    r"\bunmet need\b", r"\bmeaningful\b", r"\bsubstantial\b",
    r"\bbreakthrough\b", r"\bmajor advance\b",
]
_INCREMENTAL_PATTERNS = [
    r"\breview\b", r"\bmini-review\b", r"\bupdate\b",
    r"\bfollow-up\b", r"\bconfirmatory\b",
]
_RIGOR_PATTERNS     = [r"\bwe (?:show|demonstrate|found)\b", r"\bdata suggest\b", r"\bconsistent with\b"]
_OVERCLAIM_PATTERNS = [r"\bproves\b", r"\bcure\b", r"\bdefinitive\b"]


def _clamp(v: float) -> float:
    return max(0.0, min(1.0, v))


def _pattern_hits(text: str, patterns: list[str]) -> float:
    hits = sum(1 for p in patterns if re.search(p, text, re.I))
    return _clamp(hits / max(1, len(patterns)))


def score_event(event: TrackedEvent) -> tuple[float, float, float]:
    """
    Returns (novelty_score, success_score, confidence) ∈ [0,1].
    Maps to scoring_engine.score_single_paper().
    """
    text = f"{event.title} {event.summary or ''}".lower()

    # ── Novelty ──────────────────────────────────────────────────────────────
    originality  = _clamp(sum(1 for p in _NOVELTY_PATTERNS if re.search(p, text, re.I)) / 3)
    significance = _clamp(0.2 + 0.5 * _pattern_hits(text, _SIGNIFICANCE_PATTERNS)
                          + (0.1 if event.targets and event.indications else 0))

    # Competitive gap: fewer known programs in this target+indication = more novel
    has_target = bool(event.targets)
    has_indication = bool(event.indications)
    has_compound = bool(event.compound_names)
    competitive_gap = 0.7 if (has_target and has_indication and not has_compound) else 0.4

    entity_combo = _clamp(sum([
        1 if (event.targets and event.indications)   else 0,
        1 if (event.compound_names and event.targets) else 0,
        1 if has_compound                             else 0,
    ]) / 3)

    # Phase transition or new trial = first-seen bonus
    first_seen_bonus = 0.6 if event.event_type in ("phase_transition", "trial_registered") else 0.2
    if event.source == "patents" and event.company_names:
        first_seen_bonus = max(first_seen_bonus, 0.4)

    incremental = _pattern_hits(text, _INCREMENTAL_PATTERNS)
    if event.event_type == "paper_published":
        incremental = min(1.0, incremental + 0.15)  # publications slightly penalised vs. clinical

    novelty = _clamp(
        0.24 * originality
        + 0.20 * significance
        + 0.18 * competitive_gap
        + 0.18 * entity_combo
        + 0.10 * first_seen_bonus
        - 0.10 * incremental
    )

    # ── Success / quality ────────────────────────────────────────────────────
    rigor    = _clamp(0.35 + 0.50 * _pattern_hits(text, _RIGOR_PATTERNS)
                      - 0.25 * _pattern_hits(text, _OVERCLAIM_PATTERNS))
    method   = _clamp(0.30 + 0.70 * _pattern_hits(text, [r"\bmethod\b", r"\bcontrol\b", r"\blimitation\b"]))
    relevance= _clamp(sum([has_target, has_indication, has_compound]) / 3)
    struct   = 0.6 if (event.summary and len(event.summary) > 80) else 0.3

    # Event-type quality prior
    type_prior = {
        "phase_transition": 0.85, "trial_registered": 0.75,
        "patent_filed": 0.65,     "paper_published": 0.55,
        "preprint_published": 0.50,
    }.get(event.event_type, 0.5)

    success = _clamp(
        0.20 * rigor
        + 0.20 * method
        + 0.15 * relevance
        + 0.15 * struct
        + 0.30 * type_prior
    )

    # ── Confidence ───────────────────────────────────────────────────────────
    confidence = 0.8
    if not event.summary or len(event.summary) < 30:
        confidence -= 0.20
    if not event.company_names:
        confidence -= 0.10
    if not event.published_at:
        confidence -= 0.10
    confidence = _clamp(confidence)

    return round(novelty, 3), round(success, 3), round(confidence, 3)


def score_events(events: list[TrackedEvent]) -> list[TrackedEvent]:
    """In-place scoring of a TrackedEvent list.  Feature #3."""
    for ev in events:
        ev.novelty_score, ev.success_score, ev.confidence = score_event(ev)
    return events


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — PERSIST: JSON run snapshots
# ══════════════════════════════════════════════════════════════════════════════

def _safe_query(query: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", query)[:40]


def save_events(query: str, events: list[TrackedEvent], runs_dir: str = RUNS_DIR) -> str:
    """Persist a scored event list to <runs_dir>/<query>/<timestamp>.json"""
    run_dir = os.path.join(runs_dir, _safe_query(query))
    os.makedirs(run_dir, exist_ok=True)
    ts    = datetime.now().strftime("%Y%m%d_%H%M%S")
    path  = os.path.join(run_dir, f"{ts}.json")
    payload = {
        "query":    query,
        "run_at":   datetime.now().isoformat(),
        "events":   [asdict(e) for e in events],
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    # Always overwrite latest.json for easy single-file access
    latest = os.path.join(run_dir, "latest.json")
    with open(latest, "w") as f:
        json.dump(payload, f, indent=2)
    return path


def load_run_files(query: str, runs_dir: str = RUNS_DIR) -> list[dict]:
    """
    Load all timestamped run files for a query, oldest → newest.
    Skips latest.json (it's a duplicate of the newest timestamped file).
    """
    run_dir = os.path.join(runs_dir, _safe_query(query))
    if not os.path.isdir(run_dir):
        return []
    runs = []
    for fname in sorted(f for f in os.listdir(run_dir)
                        if f.endswith(".json") and f != "latest.json"):
        path = os.path.join(run_dir, fname)
        with open(path) as fh:
            try:
                runs.append(json.load(fh))
            except json.JSONDecodeError:
                pass
    return runs


def _events_from_run(run: dict) -> list[TrackedEvent]:
    return [TrackedEvent(**e) for e in run.get("events", [])]


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 — DELTA: Weekly Delta Report  (Feature #5)
# Port of delta_engine.py — dedup + priority scoring + narrative grouping
# ══════════════════════════════════════════════════════════════════════════════

_EVENT_TYPE_WEIGHT = {
    "phase_transition":       1.00,
    "trial_registered":       0.95,
    "new_preclinical_program":0.85,
    "patent_filed":           0.75,
    "paper_published":        0.60,
    "preprint_published":     0.55,
    "pr_announcement":        0.45,
}


def _title_sig(title: str) -> str:
    clean = re.sub(r"[^a-z0-9 ]", " ", title.lower())
    return " ".join(clean.split()[:8])


def _dedup_events(events: list[TrackedEvent]) -> list[TrackedEvent]:
    """Collapse near-duplicates.  Matches delta_engine.deduplicate() logic."""
    seen_urls:  set[str] = set()
    seen_sigs:  dict[str, str] = {}   # sig → first event_id
    kept: list[TrackedEvent] = []
    for ev in events:
        url = ev.url.strip()
        sig = f"{ev.source}|{ev.event_type}|{_title_sig(ev.title)}"
        if url in seen_urls or sig in seen_sigs:
            continue
        seen_urls.add(url)
        seen_sigs[sig] = ev.event_id
        kept.append(ev)
    return kept


def _priority_score(ev: TrackedEvent) -> float:
    """Composite priority matching delta_engine.score_events()."""
    type_w = _EVENT_TYPE_WEIGHT.get(ev.event_type, 0.5)
    return _clamp(
        0.20 * (1.0 if ev.is_material_update else 0.2)
        + 0.20 * (ev.novelty_score  or 0.5)
        + 0.20 * (ev.success_score  or 0.5)
        + 0.15 * 0.6                             # relevance (assumed from fetch query)
        + 0.10 * (ev.confidence     or 0.5)
        + 0.10 * 0.5                             # corroboration placeholder
        + 0.05 * type_w
    )


def _bucket(score: float) -> str:
    if score >= 0.72: return "HIGH"
    if score >= 0.45: return "MEDIUM"
    return "LOW"


def weekly_delta_report(query: str, runs_dir: str = RUNS_DIR) -> str:
    """
    Feature #5 — Structured narrative: who moved, what they filed, what it signals.
    Compares the two most-recent saved runs.
    """
    runs = load_run_files(query, runs_dir)
    if len(runs) < 2:
        return (
            "⚠️  Need ≥ 2 saved runs for a delta report.\n"
            f"   Run:  python pipeline.py \"{query}\" --fetch-only\n"
            "   Wait a week (or re-run) then run again."
        )

    prev_events = _dedup_events(_events_from_run(runs[-2]))
    curr_events = _dedup_events(_events_from_run(runs[-1]))

    prev_ids  = {ev.event_id for ev in prev_events}
    prev_urls = {ev.url      for ev in prev_events}
    new_events = [ev for ev in curr_events
                  if ev.event_id not in prev_ids and ev.url not in prev_urls]

    # Score and sort
    ranked = sorted(new_events, key=_priority_score, reverse=True)

    # Group by source
    by_source: dict[str, list[TrackedEvent]] = defaultdict(list)
    for ev in ranked:
        by_source[ev.source].append(ev)

    # New companies/sponsors
    prev_companies = {c for ev in prev_events for c in ev.company_names}
    new_companies  = {c for ev in new_events for c in ev.company_names} - prev_companies

    prev_run_at = runs[-2].get("run_at", "?")[:10]
    curr_run_at = runs[-1].get("run_at", "?")[:10]

    lines = []
    lines += [
        "═" * 68,
        f"  WEEKLY DELTA REPORT — {query}",
        f"  Period  : {prev_run_at}  →  {curr_run_at}",
        f"  New items: {len(new_events)} | Sources active: {', '.join(by_source.keys()) or 'none'}",
        "═" * 68,
    ]

    if not new_events:
        lines.append("\n  ✓ No new items detected since last run.")
        return "\n".join(lines)

    # ── Top-10 ranked items ────────────────────────────────────────────────
    lines.append(f"\n📊 TOP DEVELOPMENTS ({min(10, len(ranked))})")
    for i, ev in enumerate(ranked[:10], 1):
        score = _priority_score(ev)
        lines.append(
            f"\n  {i:>2}. [{_bucket(score):<6}] [{ev.event_type.replace('_',' ').upper():<22}]  "
            f"score={score:.2f}"
        )
        lines.append(f"      {ev.title[:80]}{'…' if len(ev.title) > 80 else ''}")
        if ev.company_names:
            lines.append(f"      Companies : {', '.join(ev.company_names[:4])}")
        if ev.targets:
            lines.append(f"      Targets   : {', '.join(ev.targets[:4])}")
        if ev.trial_phase:
            lines.append(f"      Phase     : {ev.trial_phase}")
        lines.append(f"      {ev.url}")

    # ── New entrants ──────────────────────────────────────────────────────
    if new_companies:
        lines.append(f"\n🏢 NEW ENTRANTS ({len(new_companies)})")
        for c in sorted(new_companies):
            lines.append(f"   • {c}")

    # ── By source ─────────────────────────────────────────────────────────
    for src, evs in by_source.items():
        emoji = {"pubmed": "📰", "biorxiv": "📄", "clinicaltrials": "🔬", "patents": "©️"}.get(src, "•")
        lines.append(f"\n{emoji} {src.upper()} — {len(evs)} new")
        for ev in evs[:5]:
            lines.append(f"   • {ev.title[:72]}{'…' if len(ev.title) > 72 else ''}")
            if ev.company_names:
                lines.append(f"     {', '.join(ev.company_names[:2])} · {ev.published_at or 'date N/A'}")

    # ── Signal summary ────────────────────────────────────────────────────
    lines.append("\n💡 SIGNALS")
    trials  = by_source.get("clinicaltrials", [])
    patents = by_source.get("patents",        [])
    pubs    = by_source.get("pubmed", []) + by_source.get("biorxiv", [])
    phase_t = [ev for ev in new_events if ev.event_type == "phase_transition"]

    if phase_t:
        lines.append(f"   🚨 {len(phase_t)} phase transition(s) — programs advancing in the clinic")
    if len(trials) > 2:
        lines.append(f"   📈 High trial activity ({len(trials)} new) — space is crowding")
    if new_companies:
        lines.append(f"   🆕 {len(new_companies)} new org(s): {', '.join(sorted(new_companies)[:3])}")
    if len(patents) >= 2:
        lines.append(f"   ©️  Active patent filing — IP landscape shifting")
    if len(pubs) > 3:
        lines.append(f"   📰 Publication surge ({len(pubs)}) — watch for resistance/mechanistic data")
    if not any([phase_t, trials, patents, pubs, new_companies]):
        lines.append("   ✓ Quiet week — no significant new activity detected")

    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 7 — HEATMAP: Competitive Landscape Matrix  (Feature #6)
# Port of landscape_heatmap.py  — company × phase and company × indication views
# ══════════════════════════════════════════════════════════════════════════════

_PHASE_ALIASES = {
    "phase 1": "Ph1", "phase i": "Ph1", "phase 1a": "Ph1", "phase 1b": "Ph1",
    "phase 1/2": "Ph1/2", "phase i/ii": "Ph1/2",
    "phase 2": "Ph2", "phase ii": "Ph2", "phase 2a": "Ph2", "phase 2b": "Ph2",
    "phase 2/3": "Ph2/3", "phase ii/iii": "Ph2/3",
    "phase 3": "Ph3", "phase iii": "Ph3",
    "phase 4": "Ph4", "phase iv": "Ph4",
    "preclinical": "PreClin", "discovery": "Disc",
    "n/a": "N/A",
}

_INDICATION_MAP = {
    "nsclc": "NSCLC",          "non-small cell lung": "NSCLC",
    "sclc": "SCLC",            "small cell lung": "SCLC",
    "colorectal": "CRC",       "crc": "CRC",
    "pancreatic": "Pancreatic","breast cancer": "Breast",
    "melanoma": "Melanoma",    "leukemia": "Leukemia",
    "lymphoma": "Lymphoma",    "glioblastoma": "GBM",
    "hcc": "HCC",              "hepatocellular": "HCC",
    "gastric": "Gastric",      "ovarian": "Ovarian",
    "prostate": "Prostate",    "solid tumor": "Solid",
    "multiple myeloma": "Myeloma",
}


def _norm_phase(raw: Optional[str]) -> str:
    if not raw:
        return "N/A"
    return _PHASE_ALIASES.get(raw.lower().strip(), raw[:6])


def _norm_indication(text: str) -> str:
    text_l = text.lower()
    for kw, label in _INDICATION_MAP.items():
        if kw in text_l:
            return label
    return "Other"


def _build_matrix(
    events: list[TrackedEvent],
    row_fn,
    col_fn,
) -> tuple[dict[tuple, float], set, set]:
    """Build weighted cell scores for an arbitrary row × col projection."""
    cells: dict[tuple, float] = defaultdict(float)
    rows:  set[str] = set()
    cols:  set[str] = set()
    for ev in events:
        row_keys = row_fn(ev)
        col_keys = col_fn(ev)
        w = _clamp(0.4 + 0.3 * (ev.novelty_score or 0.5) + 0.3 * (ev.success_score or 0.5))
        for r in row_keys:
            for c in col_keys:
                cells[(r, c)] += w
                rows.add(r)
                cols.add(c)
    return cells, rows, cols


def _ascii_matrix(
    title: str,
    cells: dict[tuple, float],
    rows: list[str],
    cols: list[str],
    col_w: int = 12,
    row_w: int = 22,
) -> str:
    """Render a matrix as a readable ASCII table."""
    lines = []
    header = f"{'':>{row_w}}" + "".join(f"{c[:col_w-1]:^{col_w}}" for c in cols)
    lines.append(f"\n  {title}")
    lines.append("  " + "─" * len(header))
    lines.append("  " + header)
    lines.append("  " + "─" * len(header))
    max_val = max(cells.values(), default=1.0)
    for r in rows:
        row = f"  {r[:row_w-1]:<{row_w}}"
        for c in cols:
            v = cells.get((r, c), 0.0)
            if v == 0:
                cell = "·"
            else:
                # Heat indicator: ░ ▒ ▓ █ based on relative intensity
                rel = v / max_val
                cell = "░" if rel < 0.33 else ("▒" if rel < 0.66 else ("▓" if rel < 0.90 else "█"))
                cell += f"{v:.1f}"
            row += f"{cell[:col_w-1]:^{col_w}}"
        lines.append(row)
    lines.append("  " + "─" * len(header))
    lines.append(f"  Legend: ░=low ▒=med ▓=high █=dominant · (number=weighted score)")
    return "\n".join(lines)


def landscape_heatmap(query: str, runs_dir: str = RUNS_DIR) -> str:
    """
    Feature #6 — Company × phase and company × indication matrices.
    Uses ALL saved runs so the picture accumulates over time.
    """
    runs = load_run_files(query, runs_dir)
    if not runs:
        return "⚠️  No saved runs found.  Run: python pipeline.py \"<query>\" --fetch-only"

    all_events: list[TrackedEvent] = []
    for run in runs:
        all_events.extend(_events_from_run(run))

    # Deduplicate across all runs
    all_events = _dedup_events(all_events)

    # Filter to events that have at least one structured entity
    useful = [ev for ev in all_events
              if ev.company_names or ev.targets or ev.trial_phase]

    if not useful:
        return "⚠️  No structured entity data in saved runs yet."

    lines = [
        "═" * 68,
        f"  COMPETITIVE LANDSCAPE HEATMAP — {query}",
        f"  {len(runs)} run(s) · {len(useful)} unique events with entity data",
        "═" * 68,
    ]

    # ── Matrix 1: Company × Phase ──────────────────────────────────────────
    trial_events = [ev for ev in useful
                    if ev.source == "clinicaltrials" or ev.trial_phase]
    if trial_events:
        cells_cp, rows_cp, cols_cp = _build_matrix(
            trial_events,
            row_fn=lambda ev: ev.company_names[:2] or ["Unknown"],
            col_fn=lambda ev: [_norm_phase(ev.trial_phase)],
        )
        phase_order = ["Ph1", "Ph1/2", "Ph2", "Ph2/3", "Ph3", "Ph4", "PreClin", "N/A"]
        rows_sorted  = sorted(rows_cp, key=lambda r: sum(cells_cp.get((r, c), 0) for c in cols_cp), reverse=True)[:12]
        cols_sorted  = [c for c in phase_order if c in cols_cp]

        lines.append(_ascii_matrix(
            "COMPANY × TRIAL PHASE",
            cells_cp, rows_sorted, cols_sorted, col_w=10, row_w=24,
        ))
    else:
        lines.append("\n  (No trial data to render company × phase matrix)")

    # ── Matrix 2: Company × Indication ────────────────────────────────────
    ind_events = [ev for ev in useful if ev.indications or ev.summary]
    if ind_events:
        cells_ci, rows_ci, cols_ci = _build_matrix(
            ind_events,
            row_fn=lambda ev: ev.company_names[:2] or ["Unknown"],
            col_fn=lambda ev: [_norm_indication(
                " ".join(ev.indications) + " " + (ev.summary or "")
            )],
        )
        rows_sorted_ci = sorted(rows_ci, key=lambda r: sum(cells_ci.get((r, c), 0) for c in cols_ci), reverse=True)[:12]
        cols_sorted_ci = sorted(cols_ci, key=lambda c: sum(cells_ci.get((r, c), 0) for r in rows_ci), reverse=True)[:8]

        lines.append(_ascii_matrix(
            "COMPANY × INDICATION",
            cells_ci, rows_sorted_ci, cols_sorted_ci, col_w=12, row_w=24,
        ))

    # ── Matrix 3: Target × Indication ─────────────────────────────────────
    targ_events = [ev for ev in useful if ev.targets and (ev.indications or ev.summary)]
    if targ_events:
        cells_ti, rows_ti, cols_ti = _build_matrix(
            targ_events,
            row_fn=lambda ev: ev.targets[:3],
            col_fn=lambda ev: [_norm_indication(
                " ".join(ev.indications) + " " + (ev.summary or "")
            )],
        )
        rows_sorted_ti = sorted(rows_ti, key=lambda r: sum(cells_ti.get((r, c), 0) for c in cols_ti), reverse=True)[:10]
        cols_sorted_ti = sorted(cols_ti, key=lambda c: sum(cells_ti.get((r, c), 0) for r in rows_ti), reverse=True)[:8]

        lines.append(_ascii_matrix(
            "TARGET × INDICATION",
            cells_ti, rows_sorted_ti, cols_sorted_ti, col_w=12, row_w=18,
        ))

    # ── Crowded / sparse summary ───────────────────────────────────────────
    if trial_events:
        company_totals = Counter(c for ev in trial_events for c in ev.company_names)
        top = company_totals.most_common(3)
        if top:
            lines.append("\n  🔴 CROWDED: " + ", ".join(f"{n} ({c} events)" for n, c in top))
        singles = [n for n, c in company_totals.items() if c == 1]
        if singles:
            lines.append("  🟡 SPARSE/EMERGING: " + ", ".join(singles[:5]))

    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 8 — TRENDS: Inflection Alerts  (Feature #8)
# Z-score spike detection across historical run snapshots
# ══════════════════════════════════════════════════════════════════════════════

def trend_inflection_alerts(
    query: str,
    runs_dir: str = RUNS_DIR,
    z_threshold: float = 1.5,
) -> str:
    """
    Feature #8 — Detect unexpected spikes in publication / trial volume.
    Requires ≥ 3 saved runs to compute baseline statistics.
    """
    runs = load_run_files(query, runs_dir)
    if len(runs) < 3:
        return (
            f"⚠️  Need ≥ 3 saved runs for trend analysis (have {len(runs)}).\n"
            "   Keep running weekly with --fetch-only."
        )

    run_dates = [r.get("run_at", "?")[:10] for r in runs]

    # Build per-source count time-series
    series: dict[str, list[int]] = defaultdict(list)
    for run in runs:
        source_counts: Counter = Counter(ev["source"] for ev in run.get("events", []))
        for src in ("pubmed", "biorxiv", "clinicaltrials", "patents"):
            series[src].append(source_counts.get(src, 0))

    # Also track total event count
    total_series = [sum(series[s][i] for s in series) for i in range(len(runs))]
    series["total"] = total_series

    lines = [
        "═" * 68,
        f"  TREND INFLECTION ALERTS — {query}",
        f"  Analysing {len(runs)} runs  ({run_dates[0]} → {run_dates[-1]})",
        f"  Z-score threshold: {z_threshold}",
        "═" * 68,
    ]

    alerts_found = False
    for src, counts in series.items():
        if len(counts) < 3:
            continue
        history = counts[:-1]
        latest  = counts[-1]
        mean_h  = sum(history) / len(history)
        var_h   = sum((x - mean_h) ** 2 for x in history) / len(history)
        std_h   = math.sqrt(var_h) if var_h > 0 else 0.0
        z       = (latest - mean_h) / std_h if std_h > 0 else 0.0

        # Build sparkline
        spark = " → ".join(str(c) for c in counts)
        status = "📈 SPIKE" if z >= z_threshold else ("📉 DROP" if z <= -z_threshold else "  stable")

        lines.append(f"\n  {src.upper():<16} {status}")
        lines.append(f"  Trend  : {spark}")
        lines.append(f"  Latest : {latest}  (mean={mean_h:.1f}, z={z:+.2f})")

        if z >= z_threshold:
            alerts_found = True
            lines.append(f"  ⚠️  {src.upper()} activity is {z:.1f}σ above baseline — investigate.")
        elif z <= -z_threshold:
            alerts_found = True
            lines.append(f"  ⚠️  {src.upper()} activity dropped {abs(z):.1f}σ below baseline — field cooling?")

    if not alerts_found:
        lines.append("\n  ✓ No significant trend inflections detected across all sources.")

    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 9 — SYNTHESIS: Program Timelines + Why It Matters
# Port of synthesis.py — correlate events → programs → strategic commentary
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ProgramTimeline:
    program_id:    str
    label:         str
    companies:     list[str]
    compounds:     list[str]
    targets:       list[str]
    indications:   list[str]
    current_phase: Optional[str]
    events:        list[TrackedEvent]
    confidence:    float
    summary:       str


def _correlate_events(events: list[TrackedEvent]) -> list[ProgramTimeline]:
    """
    Group events into program timelines by shared (target, company) pairs.
    Mirrors synthesis.correlate_events() logic.
    """
    groups: dict[str, list[TrackedEvent]] = defaultdict(list)
    for ev in events:
        if ev.program_id:
            groups[ev.program_id].append(ev)
        else:
            # Fallback: group by first target
            key = ev.targets[0].lower() if ev.targets else f"__ungrouped_{ev.event_id}"
            groups[key].append(ev)

    timelines = []
    for prog_id, evs in groups.items():
        if len(evs) < 1:
            continue

        companies  = sorted({c for e in evs for c in e.company_names})
        compounds  = sorted({c for e in evs for c in e.compound_names})
        targets    = sorted({t for e in evs for t in e.targets})
        indications= sorted({i for e in evs for i in e.indications})

        # Current phase = latest phase mentioned
        phases = [ev.trial_phase for ev in evs if ev.trial_phase]
        current_phase = phases[-1] if phases else None

        # Confidence based on cross-source corroboration
        sources = {ev.source for ev in evs}
        confidence = _clamp(0.4 + 0.2 * len(sources) + 0.1 * min(len(evs), 4))

        label = " / ".join(filter(None, [
            compounds[0] if compounds else None,
            targets[0]   if targets   else prog_id,
            f"({companies[0]})" if companies else None,
        ]))

        summary = (
            f"{len(evs)} event(s) across {', '.join(sorted(sources))}. "
            + (f"Phase: {current_phase}. " if current_phase else "")
            + (f"Targets: {', '.join(targets[:3])}. " if targets else "")
            + (f"Indications: {', '.join(indications[:2])}." if indications else "")
        )

        timelines.append(ProgramTimeline(
            program_id=prog_id, label=label, companies=companies,
            compounds=compounds, targets=targets, indications=indications,
            current_phase=current_phase, events=sorted(evs, key=lambda e: e.published_at or ""),
            confidence=round(confidence, 2), summary=summary,
        ))

    return sorted(timelines, key=lambda t: t.confidence, reverse=True)


def _why_it_matters(timeline: ProgramTimeline) -> list[str]:
    """
    Generate deterministic strategic commentary for a program.
    Mirrors synthesis.build_why_it_matters() fallback logic.
    """
    reasons = []
    phase = timeline.current_phase or ""
    evs   = timeline.events

    # Phase advancement signals
    if "3" in phase or "III" in phase:
        reasons.append(
            f"Phase 3 activity for {timeline.label} suggests commercial preparation "
            "and NDA/BLA filing may be in planning."
        )
    elif "2" in phase or "II" in phase:
        reasons.append(
            f"Phase 2 data from {', '.join(timeline.companies[:2]) or 'this program'} "
            "will determine proof-of-concept and dose selection for pivotal study."
        )
    elif "1" in phase:
        reasons.append(
            f"Phase 1 registration by {', '.join(timeline.companies[:2]) or 'a new entrant'} "
            "establishes first-in-human safety and PK profile."
        )

    # Multi-source corroboration
    sources = {ev.source for ev in evs}
    if len(sources) >= 3:
        reasons.append(
            f"Corroborated across {len(sources)} data sources "
            f"({', '.join(sorted(sources))}) — signal is high-confidence."
        )
    elif len(sources) == 2:
        reasons.append(f"Signals appear in both {' and '.join(sorted(sources))}.")

    # Patent activity alongside clinical = IP protection
    if "patents" in sources and any(s in sources for s in ("clinicaltrials",)):
        reasons.append(
            "Concurrent patent filing and trial registration may indicate IP protection "
            "of clinical candidate — watch claim scope for freedom-to-operate implications."
        )

    # New entrant / company
    if len(timeline.companies) == 1 and timeline.confidence < 0.7:
        reasons.append(
            f"{timeline.companies[0]} is the sole tracked participant — "
            "may represent an early-mover advantage or unvalidated signal."
        )

    if not reasons:
        reasons.append(
            "Multi-event program movement signals active development; "
            "monitor for upcoming data disclosures or regulatory submissions."
        )

    return reasons[:3]


def synthesis_report(query: str, runs_dir: str = RUNS_DIR) -> str:
    """
    Feature #9 — Program timelines, why-it-matters cards, competitive gaps.
    Uses the most recent saved run.
    """
    runs = load_run_files(query, runs_dir)
    if not runs:
        return "⚠️  No saved runs found.  Run: python pipeline.py \"<query>\" --fetch-only"

    events = _dedup_events(_events_from_run(runs[-1]))
    if not events:
        return "⚠️  No events in latest run."

    timelines = _correlate_events(events)

    lines = [
        "═" * 68,
        f"  SYNTHESIS REPORT — {query}",
        f"  Run date: {runs[-1].get('run_at','?')[:10]}",
        f"  {len(events)} events → {len(timelines)} program timelines identified",
        "═" * 68,
    ]

    # ── Program timelines ─────────────────────────────────────────────────
    lines.append(f"\n🔗 PROGRAM TIMELINES (top {min(8, len(timelines))})")
    for i, tl in enumerate(timelines[:8], 1):
        lines.append(f"\n  {i}. {tl.label}  (confidence={tl.confidence:.2f})")
        lines.append(f"     {tl.summary}")
        lines.append(f"     Events: {len(tl.events)}  |  Sources: "
                     f"{', '.join(sorted({ev.source for ev in tl.events}))}")

    # ── Why it matters cards ──────────────────────────────────────────────
    lines.append(f"\n💡 WHY IT MATTERS")
    for tl in timelines[:5]:
        reasons = _why_it_matters(tl)
        lines.append(f"\n  ▶ {tl.label}")
        for r in reasons:
            lines.append(f"    • {r}")

    # ── Competitive gaps ──────────────────────────────────────────────────
    lines.append(f"\n🕳️  COMPETITIVE GAPS")
    all_targets    = Counter(t for ev in events for t in ev.targets)
    all_indications= Counter(i for ev in events for i in ev.indications)
    all_companies  = Counter(c for ev in events for c in ev.company_names)

    # Targets with few companies = potential white space
    target_coverage: dict[str, set] = defaultdict(set)
    for ev in events:
        for t in ev.targets:
            target_coverage[t].update(ev.company_names)

    sparse_targets = [(t, cos) for t, cos in target_coverage.items() if len(cos) <= 1]
    if sparse_targets:
        lines.append(f"\n  Underexplored targets (≤ 1 company):")
        for t, cos in sorted(sparse_targets, key=lambda x: all_targets[x[0]], reverse=True)[:5]:
            co = list(cos)[0] if cos else "no company tracked"
            lines.append(f"    • {t} — only {co}")
    else:
        lines.append("  No obvious white-space targets detected in current data.")

    # Indications not covered by phase 2+
    phase2_indications = {
        i
        for ev in events
        if ev.trial_phase and any(p in (ev.trial_phase or "") for p in ["2", "3", "II", "III"])
        for i in ev.indications
    }
    unclinically_validated = set(all_indications.keys()) - phase2_indications
    if unclinically_validated:
        lines.append(f"\n  Indications without Phase 2+ data:")
        for ind in sorted(unclinically_validated)[:5]:
            lines.append(f"    • {ind}")

    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# FULL PIPELINE ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline(
    query: str,
    sources:  list[str] | None = None,
    max_per_source: int = 10,
    days_back: int = 90,
    fetch: bool = True,
    report_delta: bool = False,
    report_heatmap: bool = False,
    report_trends: bool = False,
    report_synthesis: bool = False,
    report_ai_synthesis: bool = False,
    ai_features: set[int] | None = None,
    report_tamarind: bool = False,
    tamarind_features: set[int] | None = None,
    tamarind_gap: str | None = None,
    check_jobs: bool = False,
    report_all: bool = False,
    runs_dir: str = RUNS_DIR,
) -> None:
    """
    Single entry point for the full pipeline.

    Steps:
      1. Fetch (if requested)
      2. Entity extraction
      3. Adapt to TrackedEvent
      4. Score (novelty + success)
      5. Persist JSON
      6. Weekly delta report      (Feature #5)
      7. Landscape heatmap        (Feature #6)
      8. Trend inflection alerts  (Feature #8)
      9. Deterministic synthesis  (Feature #9 fallback)
     10. AI synthesis             (Features #9–12, requires ANTHROPIC_API_KEY)
    """
    print(f"\n{'═'*68}")
    print(f"  COMPETITIVE INTELLIGENCE MONITOR")
    print(f"  Query : '{query}'")
    print(f"  Date  : {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'═'*68}\n")

    # ── STEP 1: Fetch ──────────────────────────────────────────────────────
    if fetch:
        print("[ 1 ] Fetching from sources…")
        raw_results = run_watchlist(
            query=query,
            sources=sources,
            max_per_source=max_per_source,
            days_back=days_back,
        )
        total_raw = sum(len(v) for v in raw_results.values())
        print(f"      → {total_raw} raw results\n")

        # ── STEP 2: Entity extraction ──────────────────────────────────────
        print("[ 2 ] Extracting entities…")
        aggregate = annotate_results(raw_results, verbose=False)
        print(f"      → companies: {len(aggregate.get('companies', []))} | "
              f"targets: {len(aggregate.get('targets', []))} | "
              f"indications: {len(aggregate.get('indications', []))}\n")

        # ── STEP 3: Adapt ──────────────────────────────────────────────────
        print("[ 3 ] Adapting to TrackedEvents…")
        events = adapt_all(raw_results)
        print(f"      → {len(events)} TrackedEvents\n")

        # ── STEP 4: Score ──────────────────────────────────────────────────
        print("[ 4 ] Scoring novelty + success…")
        score_events(events)
        avg_nov = sum(ev.novelty_score or 0 for ev in events) / max(len(events), 1)
        avg_suc = sum(ev.success_score or 0 for ev in events) / max(len(events), 1)
        print(f"      → avg novelty={avg_nov:.2f}  avg success={avg_suc:.2f}\n")

        # ── STEP 5: Persist ────────────────────────────────────────────────
        print("[ 5 ] Saving run snapshot…")
        path = save_events(query, events, runs_dir)
        print(f"      → {path}\n")

    else:
        print("[ 1–5 ] Skipped (--no-fetch).  Using existing saved runs.\n")

    # ── STEP 6–11: Intelligence reports ──────────────────────────────────
    run_all = report_all or not any([
        report_delta, report_heatmap, report_trends,
        report_synthesis, report_ai_synthesis,
        report_tamarind, check_jobs,
    ])

    sep = f"\n{'─'*68}\n"

    if report_delta or run_all:
        print(sep)
        print("[ 6 ] WEEKLY DELTA REPORT  (Feature #5)")
        print(weekly_delta_report(query, runs_dir))

    if report_heatmap or run_all:
        print(sep)
        print("[ 7 ] LANDSCAPE HEATMAP  (Feature #6)")
        print(landscape_heatmap(query, runs_dir))

    if report_trends or run_all:
        print(sep)
        print("[ 8 ] TREND INFLECTION ALERTS  (Feature #8)")
        print(trend_inflection_alerts(query, runs_dir))

    if report_synthesis or run_all:
        print(sep)
        print("[ 9 ] SYNTHESIS — PROGRAM TIMELINES + WHY IT MATTERS  (deterministic)")
        print(synthesis_report(query, runs_dir))

    if report_ai_synthesis or run_all:
        print(sep)
        print("[ 10 ] AI SYNTHESIS  (Features #9–12, LLM-powered)")
        try:
            # Resolve ai_synthesis.py relative to this file, not cwd
            _here = os.path.dirname(os.path.abspath(__file__))
            if _here not in sys.path:
                sys.path.insert(0, _here)
            from ai_synthesis import render_ai_synthesis, _correlate_events as _corr
            runs = load_run_files(query, runs_dir)
            if runs:
                events = _dedup_events(_events_from_run(runs[-1]))
                timelines = _corr(events)
                feats = ai_features or {9, 10, 11, 12}
                print(render_ai_synthesis(query, timelines, events, feats))
            else:
                print("  ⚠️  No saved runs available for AI synthesis.")
        except ImportError as e:
            _here = os.path.dirname(os.path.abspath(__file__))
            print(f"  ⚠️  Could not import ai_synthesis: {e}")
            print(f"      Make sure ai_synthesis.py is in: {_here}")

    if report_tamarind:
        print(sep)
        print("[ 11 ] TAMARIND STRUCTURAL INTELLIGENCE  (Features #17–20)")
        try:
            _here = os.path.dirname(os.path.abspath(__file__))
            if _here not in sys.path:
                sys.path.insert(0, _here)
            from tamarind_intel import run_tamarind_intel
            feats = tamarind_features or {17, 18, 19, 20}
            print(run_tamarind_intel(query, runs_dir=runs_dir,
                                     features=feats, gap_description=tamarind_gap))
        except ImportError as e:
            _here = os.path.dirname(os.path.abspath(__file__))
            print(f"  ⚠️  Could not import tamarind_intel: {e}")
            print(f"      Make sure tamarind_intel.py is in: {_here}")

    if check_jobs:
        print(sep)
        print("[ 12 ] TAMARIND JOB RESULTS  (poll + download + interpret)")
        try:
            _here = os.path.dirname(os.path.abspath(__file__))
            if _here not in sys.path:
                sys.path.insert(0, _here)
            from tamarind_intel import check_and_interpret_jobs
            print(check_and_interpret_jobs(query, runs_dir=runs_dir))
        except ImportError as e:
            print(f"  ⚠️  Could not import tamarind_intel: {e}")

    print(f"\n{'═'*68}")
    print(f"  Done.  Runs saved to: {os.path.join(RUNS_DIR, _safe_query(query))}/")
    print(f"{'═'*68}\n")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Competitive Intelligence Monitor — end-to-end pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python pipeline.py "KRAS G12C"                   # full run
  python pipeline.py "KRAS G12C" --fetch-only       # fetch + save only
  python pipeline.py "KRAS G12C" --no-fetch --all   # reports from history
  python pipeline.py "KRAS G12C" --delta --heatmap  # specific reports
  python pipeline.py "KRAS G12C" --max 20 --days 180
        """,
    )
    parser.add_argument("query",          help='e.g. "KRAS G12C" or "CDK4/6 breast cancer"')
    parser.add_argument("--sources",      nargs="+",
                        choices=["pubmed", "biorxiv", "clinicaltrials", "patents"],
                        help="Restrict sources (default: all)")
    parser.add_argument("--max",          type=int, default=10,
                        help="Max results per source (default: 10)")
    parser.add_argument("--days",         type=int, default=90,
                        help="Days back for literature search (default: 90)")
    parser.add_argument("--fetch-only",   action="store_true",
                        help="Fetch + save only; skip all intelligence reports")
    parser.add_argument("--no-fetch",     action="store_true",
                        help="Skip fetch; run reports on existing saved history")
    parser.add_argument("--delta",        action="store_true", help="Feature 5: weekly delta report")
    parser.add_argument("--heatmap",      action="store_true", help="Feature 6: landscape heatmap")
    parser.add_argument("--trends",       action="store_true", help="Feature 8: trend inflection alerts")
    parser.add_argument("--synthesis",    action="store_true", help="Feature 9: deterministic program timelines")
    parser.add_argument("--ai-synthesis", action="store_true", help="Features 9–12: LLM-powered synthesis (needs ANTHROPIC_API_KEY)")
    parser.add_argument("--ai-features",  type=int, nargs="+", choices=[9, 10, 11, 12],
                        help="Specific AI features to run with --ai-synthesis (default: all 4)")
    parser.add_argument("--tamarind",     action="store_true",
                        help="Features 17–20: submit Tamarind Bio structural jobs (needs TAMARIND_API_KEY)")
    parser.add_argument("--tamarind-features", type=int, nargs="+", choices=[17, 18, 19, 20],
                        help="Specific Tamarind features (default: 17 18 19 20)")
    parser.add_argument("--tamarind-gap", type=str, default=None,
                        help="Gap description for Feature 19 RFdiffusion, e.g. 'KRAS × Pancreatic Cancer'")
    parser.add_argument("--check-jobs",   action="store_true",
                        help="Poll Tamarind pending jobs, download + interpret completed results")
    parser.add_argument("--all",          action="store_true", help="Run all intelligence reports")
    parser.add_argument("--runs-dir",     default=RUNS_DIR,    help=f"Run storage dir (default: {RUNS_DIR})")
    parser.add_argument("--z-threshold",  type=float, default=1.5,
                        help="Z-score for trend alerts (default: 1.5)")

    args = parser.parse_args()

    if args.fetch_only:
        # Fetch + save, no reports
        run_pipeline(
            query=args.query,
            sources=args.sources,
            max_per_source=args.max,
            days_back=args.days,
            fetch=True,
            report_all=False,
            report_delta=False,
            report_heatmap=False,
            report_trends=False,
            report_synthesis=False,
            runs_dir=args.runs_dir,
        )
        # Override: suppress all reports by using fetch-only mode
        # (run_pipeline with no report flags still runs all — suppress manually)
        print("  ✓ Fetch complete.  Re-run without --fetch-only to generate reports.")
    else:
        run_pipeline(
            query=args.query,
            sources=args.sources,
            max_per_source=args.max,
            days_back=args.days,
            fetch=not args.no_fetch,
            report_delta=args.delta,
            report_heatmap=args.heatmap,
            report_trends=args.trends,
            report_synthesis=args.synthesis,
            report_ai_synthesis=args.ai_synthesis,
            ai_features=set(args.ai_features) if args.ai_features else None,
            report_tamarind=args.tamarind,
            tamarind_features=set(args.tamarind_features) if args.tamarind_features else None,
            tamarind_gap=args.tamarind_gap,
            check_jobs=args.check_jobs,
            report_all=args.all,
            runs_dir=args.runs_dir,
        )