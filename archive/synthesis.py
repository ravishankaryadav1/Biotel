"""
Bio x AI Competitive Intelligence Synthesis Engine (single-file MVP)

What this file does:
- Defines request/response schemas for synthesis workflows.
- Correlates multi-source events into program timelines deterministically.
- Generates grounded "why it matters" cards and cautious hypotheses.
- Detects competitive gaps from current event/landscape density.
- Optionally enriches text using OpenAI (if key is provided).
- Optionally pulls Google Patent signals via SerpAPI (if key is provided).
- Exposes FastAPI endpoints for run/correlate/why/hypotheses/gaps/health.

Design notes:
- Deterministic logic first; LLM is only a wording/enrichment layer.
- API key constants are intentionally blank; env vars override if set.
- This file is heavily commented for hackathon readability.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
import os
from typing import Any, Literal
from uuid import uuid4

from fastapi import FastAPI
from pydantic import BaseModel, Field
import requests


# -----------------------------
# Optional external integrations
# -----------------------------
# Left blank by default per request. Users can set env vars instead.
OPENAI_API_KEY = ""
SERPAPI_KEY = ""
OPENAI_MODEL = "gpt-4.1-mini"


# -----------------------------
# Request / response models
# -----------------------------

class TrackedEvent(BaseModel):
    # Normalized event from upstream ingest/extraction pipeline.
    event_id: str
    document_id: str | None = None
    program_id: str | None = None
    source: str
    event_type: str
    title: str
    summary: str | None = None
    published_at: str | None = None
    company_names: list[str] = Field(default_factory=list)
    compound_names: list[str] = Field(default_factory=list)
    targets: list[str] = Field(default_factory=list)
    indications: list[str] = Field(default_factory=list)
    moas: list[str] = Field(default_factory=list)
    modality: str | None = None
    trial_phase: str | None = None
    novelty_score: float | None = None
    success_score: float | None = None
    confidence: float | None = None
    is_duplicate: bool = False
    duplicate_of: str | None = None
    is_material_update: bool | None = None
    source_snippets: list[str] | None = None
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class WatchlistContext(BaseModel):
    # User watchlist definition and focus scope.
    watchlist_id: str
    name: str
    description: str | None = None
    topic_keywords: list[str] = Field(default_factory=list)
    targets: list[str] = Field(default_factory=list)
    indications: list[str] = Field(default_factory=list)
    companies: list[str] = Field(default_factory=list)
    modalities: list[str] = Field(default_factory=list)


class LandscapeSnapshot(BaseModel):
    # Optional aggregate landscape context from upstream analytics.
    watchlist_id: str
    top_companies: list[dict[str, Any]] = Field(default_factory=list)
    top_targets: list[dict[str, Any]] = Field(default_factory=list)
    top_indications: list[dict[str, Any]] = Field(default_factory=list)
    matrix_summaries: dict[str, Any] | None = None
    crowded_areas: list[str] | None = None
    sparse_areas: list[str] | None = None
    emerging_areas: list[str] | None = None


class SynthesisRequest(BaseModel):
    # Main synthesis payload.
    watchlist: WatchlistContext
    events: list[TrackedEvent]
    window_start: str | None = None
    window_end: str | None = None
    landscape: LandscapeSnapshot | None = None
    top_k_events: int | None = 10
    enable_hypotheses: bool = True
    enable_gap_analysis: bool = True
    enable_program_linking: bool = True


class CorrelatedProgramTimeline(BaseModel):
    timeline_id: str
    program_label: str
    company_names: list[str]
    compound_names: list[str]
    targets: list[str]
    indications: list[str]
    modality: str | None = None
    current_phase: str | None = None
    event_ids: list[str]
    timeline_summary: str
    confidence: float
    link_reasons: list[str]


class WhyItMattersItem(BaseModel):
    item_id: str
    event_id: str | None = None
    timeline_id: str | None = None
    headline: str
    commentary: str
    confidence: float
    supporting_event_ids: list[str]
    supporting_snippets: list[str]
    reason_codes: list[str]


class HypothesisItem(BaseModel):
    hypothesis_id: str
    timeline_id: str
    headline: str
    hypothesis: str
    confidence: float
    supporting_event_ids: list[str]
    evidence_summary: list[str]
    reason_codes: list[str]
    disclaimer: str


class CompetitiveGapItem(BaseModel):
    gap_id: str
    gap_label: str
    gap_type: Literal["target_indication_gap", "modality_gap", "phase_gap", "company_gap"]
    description: str
    why_notable: str
    confidence: float
    supporting_evidence: list[str]
    related_targets: list[str]
    related_indications: list[str]
    related_modalities: list[str]


class FrontendSynthesisView(BaseModel):
    # Compact cards for frontend home/dashboard views.
    top_linked_timelines: list[CorrelatedProgramTimeline]
    top_why_it_matters: list[WhyItMattersItem]
    top_hypotheses: list[HypothesisItem]
    top_gaps: list[CompetitiveGapItem]


class SynthesisResponse(BaseModel):
    watchlist_id: str
    program_timelines: list[CorrelatedProgramTimeline]
    why_it_matters_items: list[WhyItMattersItem]
    hypotheses: list[HypothesisItem]
    competitive_gaps: list[CompetitiveGapItem]
    frontend_view: FrontendSynthesisView
    warnings: list[str] = Field(default_factory=list)


# -----------------------------
# Tunable deterministic weights
# -----------------------------

CORRELATION_WEIGHTS = {
    "company_match": 0.35,
    "compound_match": 0.25,
    "target_match": 0.15,
    "indication_match": 0.10,
    "modality_match": 0.05,
    "time_order_consistency": 0.05,
    "explicit_id_match": 0.15,
    "same_source_redundancy_penalty": -0.05,
    "strong_link_threshold": 0.55,
}

RANKING_WEIGHTS = {
    "material_update": 0.2,
    "novelty_score": 0.2,
    "success_score": 0.2,
    "confidence": 0.15,
    "source_diversity": 0.15,
    "timeline_completeness": 0.1,
}


# -----------------------------
# Utility helpers
# -----------------------------

def _safe(v: float | None) -> float:
    """Convert optional score into a bounded value for robust ranking math."""
    return max(0.0, min(1.0, v if v is not None else 0.5))


def _norm_set(values: list[str]) -> set[str]:
    """Normalize strings for overlap checks across sources."""
    return {v.strip().lower() for v in values if v and v.strip()}


def _phase_rank(phase: str | None) -> int:
    """Map phase label into an ordinal rank for timeline phase roll-up."""
    if not phase:
        return 0
    return {"phase 1": 1, "phase 2": 2, "phase 3": 3, "phase 4": 4}.get(phase.lower(), 0)


def _parse_date(value: str | None) -> datetime | None:
    """Parse multiple date granularities safely."""
    if not value:
        return None
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y-%m", "%Y"):
        try:
            return datetime.strptime(value[: len(fmt)], fmt)
        except ValueError:
            continue
    return None


def _explicit_ids(event: TrackedEvent) -> set[str]:
    """Extract explicit linking IDs from metadata when available."""
    keys = ["trial_id", "nct_id", "patent_family_id", "program_code", "asset_code"]
    ids = set()
    for key in keys:
        val = event.raw_metadata.get(key)
        if isinstance(val, str) and val:
            ids.add(val.lower())
    return ids


def _load_spacy_entities(text: str) -> list[str]:
    """Optional spaCy enrichment for patent snippets (best-effort only)."""
    try:
        import spacy

        nlp = spacy.load("en_core_web_sm")
        doc = nlp(text)
        return sorted({ent.text for ent in doc.ents[:10]})
    except Exception:
        return []


def _openai_generate(prompt: str) -> str | None:
    """Best-effort OpenAI generation; returns None if key or client is unavailable."""
    api_key = os.getenv("OPENAI_API_KEY", OPENAI_API_KEY)
    if not api_key:
        return None
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        result = client.responses.create(model=OPENAI_MODEL, input=prompt, temperature=0.2)
        return result.output_text.strip()
    except Exception:
        return None


# -----------------------------
# External data: SerpAPI patents
# -----------------------------

def fetch_patent_signals_serp(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """Fetch Google Patent signals through SerpAPI; empty return if key is missing/unavailable."""
    api_key = os.getenv("SERPAPI_KEY", SERPAPI_KEY)
    if not api_key:
        return []

    try:
        response = requests.get(
            "https://serpapi.com/search.json",
            params={
                "engine": "google_patents",
                "q": query,
                "api_key": api_key,
                "num": max(10, max_results),
                "no_cache": "true",
            },
            timeout=20,
        )
        response.raise_for_status()
    except Exception:
        return []

    signals: list[dict[str, str]] = []
    for item in response.json().get("organic_results", [])[:max_results]:
        title = item.get("title", "")
        snippet = item.get("snippet", "")
        signals.append(
            {
                "title": title,
                "snippet": snippet,
                "link": item.get("patent_link", ""),
                "publication_number": item.get("publication_number", ""),
                "assignee": item.get("assignee", ""),
                "entities": ", ".join(_load_spacy_entities(f"{title}. {snippet}")),
            }
        )
    return signals


# -----------------------------
# Ranking and correlation engine
# -----------------------------

def rank_events(events: list[TrackedEvent]) -> list[TrackedEvent]:
    """Rank events so downstream synthesis focuses on the most meaningful signals."""
    if not events:
        return []

    source_counts = Counter(e.source for e in events)

    def score(event: TrackedEvent) -> float:
        return (
            RANKING_WEIGHTS["material_update"] * (1.0 if event.is_material_update else 0.0)
            + RANKING_WEIGHTS["novelty_score"] * _safe(event.novelty_score)
            + RANKING_WEIGHTS["success_score"] * _safe(event.success_score)
            + RANKING_WEIGHTS["confidence"] * _safe(event.confidence)
            + RANKING_WEIGHTS["source_diversity"] * (1 / max(1, source_counts[event.source]))
        )

    return sorted(events, key=score, reverse=True)


def _correlation_features(event: TrackedEvent, group: list[TrackedEvent]) -> dict[str, float]:
    """Compute pair/group matching features used for deterministic timeline linking."""
    g_companies = _norm_set([c for g in group for c in g.company_names])
    g_compounds = _norm_set([c for g in group for c in g.compound_names])
    g_targets = _norm_set([t for g in group for t in g.targets])
    g_inds = _norm_set([i for g in group for i in g.indications])
    g_modalities = _norm_set([g.modality or "" for g in group])

    event_ids = _explicit_ids(event)
    group_ids = {x for g in group for x in _explicit_ids(g)}

    event_dt = _parse_date(event.published_at)
    group_dates = sorted(d for d in (_parse_date(g.published_at) for g in group) if d)

    # Time consistency gives soft support even when dates are missing.
    if event_dt and group_dates:
        time_consistency = 1.0 if event_dt >= group_dates[0] else 0.4
    else:
        time_consistency = 0.6

    return {
        "company_match": 1.0 if _norm_set(event.company_names) & g_companies else 0.0,
        "compound_match": 1.0 if _norm_set(event.compound_names) & g_compounds else 0.0,
        "target_match": 1.0 if _norm_set(event.targets) & g_targets else 0.0,
        "indication_match": 1.0 if _norm_set(event.indications) & g_inds else 0.0,
        "modality_match": 1.0 if (event.modality and event.modality.lower() in g_modalities) else 0.0,
        "explicit_id_match": 1.0 if event_ids & group_ids else 0.0,
        "same_source_redundancy_penalty": 1.0 if all(g.source == event.source for g in group) else 0.0,
        "time_order_consistency": time_consistency,
    }


def _correlation_score(features: dict[str, float]) -> float:
    """Turn correlation features into bounded score using configurable weights."""
    score = 0.0
    for key, weight in CORRELATION_WEIGHTS.items():
        if key == "strong_link_threshold":
            continue
        score += weight * features.get(key, 0.0)
    return max(0.0, min(1.0, score))


def correlate_events(events: list[TrackedEvent]) -> list[CorrelatedProgramTimeline]:
    """Link events into program timelines while keeping ambiguous items separate."""
    non_dupes = [e for e in events if not e.is_duplicate]
    non_dupes.sort(key=lambda e: e.published_at or "")

    grouped: dict[str, list[TrackedEvent]] = defaultdict(list)

    # Seed groups from upstream program IDs when available.
    for event in non_dupes:
        if event.program_id:
            grouped[event.program_id].append(event)

    # Link remaining events by best correlation score.
    for event in non_dupes:
        if event.program_id:
            continue

        best_timeline_id, best_score, best_features = None, -1.0, None
        for timeline_id, timeline_events in grouped.items():
            existing_companies = _norm_set([c for e in timeline_events for c in e.company_names])
            event_companies = _norm_set(event.company_names)

            # Guardrail: do not merge different companies unless explicit ID match exists.
            if existing_companies and event_companies and not (existing_companies & event_companies):
                if not (_explicit_ids(event) & {x for e in timeline_events for x in _explicit_ids(e)}):
                    continue

            features = _correlation_features(event, timeline_events)
            score = _correlation_score(features)

            if score > best_score:
                best_timeline_id, best_score, best_features = timeline_id, score, features

        threshold = CORRELATION_WEIGHTS["strong_link_threshold"]

        # Extra conservatism when neither compound nor explicit IDs match.
        if best_features and best_features["compound_match"] == 0 and best_features["explicit_id_match"] == 0:
            threshold += 0.1

        if best_timeline_id and best_score >= threshold:
            grouped[best_timeline_id].append(event)
        else:
            grouped[f"tl-{uuid4().hex[:8]}"] = [event]

    # Build timeline objects.
    timelines: list[CorrelatedProgramTimeline] = []
    for timeline_id, timeline_events in grouped.items():
        timeline_events.sort(key=lambda e: e.published_at or "")

        companies = sorted(_norm_set([c for e in timeline_events for c in e.company_names]))
        compounds = sorted(_norm_set([c for e in timeline_events for c in e.compound_names]))
        targets = sorted(_norm_set([t for e in timeline_events for t in e.targets]))
        indications = sorted(_norm_set([i for e in timeline_events for i in e.indications]))
        modalities = [e.modality for e in timeline_events if e.modality]

        # Explainability: include high-signal feature reasons for links.
        reasons: list[str] = []
        if len(timeline_events) > 1:
            base = timeline_events[0]
            for event in timeline_events[1:]:
                for k, v in _correlation_features(event, [base]).items():
                    if k == "same_source_redundancy_penalty":
                        continue
                    if v >= 1.0 or (k == "time_order_consistency" and v >= 0.6):
                        reasons.append(k)

        highest_phase = max([_phase_rank(e.trial_phase) for e in timeline_events] or [0])
        current_phase = f"Phase {highest_phase}" if highest_phase else None
        source_count = len({e.source for e in timeline_events})

        confidence = min(1.0, 0.35 + 0.1 * len(set(reasons)) + 0.08 * source_count)

        label = (
            f"{', '.join(companies[:1]) or 'unknown company'} - "
            f"{', '.join(compounds[:1]) or ', '.join(targets[:1]) or 'program'}"
        )

        summary = (
            f"This timeline links {label} across {source_count} source types"
            f"{f' and appears to be at {current_phase}' if current_phase else ''}."
        )

        timelines.append(
            CorrelatedProgramTimeline(
                timeline_id=timeline_id,
                program_label=label,
                company_names=companies,
                compound_names=compounds,
                targets=targets,
                indications=indications,
                modality=modalities[0] if modalities else None,
                current_phase=current_phase,
                event_ids=[e.event_id for e in timeline_events],
                timeline_summary=summary,
                confidence=round(confidence, 3),
                link_reasons=sorted(set(reasons)),
            )
        )

    # Rank timelines by aggregate signal quality.
    events_by_id = {e.event_id: e for e in events}

    def timeline_score(timeline: CorrelatedProgramTimeline) -> float:
        related = [events_by_id[eid] for eid in timeline.event_ids if eid in events_by_id]
        if not related:
            return 0.0
        avg_nov = sum(_safe(e.novelty_score) for e in related) / len(related)
        avg_suc = sum(_safe(e.success_score) for e in related) / len(related)
        avg_conf = sum(_safe(e.confidence) for e in related) / len(related)
        material = 1.0 if any(e.is_material_update for e in related) else 0.0
        src_div = len({e.source for e in related}) / 5
        completeness = min(1.0, len(related) / 5)
        return (
            RANKING_WEIGHTS["material_update"] * material
            + RANKING_WEIGHTS["novelty_score"] * avg_nov
            + RANKING_WEIGHTS["success_score"] * avg_suc
            + RANKING_WEIGHTS["confidence"] * avg_conf
            + RANKING_WEIGHTS["source_diversity"] * src_div
            + RANKING_WEIGHTS["timeline_completeness"] * completeness
        )

    return sorted(timelines, key=timeline_score, reverse=True)


# -----------------------------
# Why-it-matters synthesis
# -----------------------------

def build_why_it_matters(
    timelines: list[CorrelatedProgramTimeline],
    events_by_id: dict[str, TrackedEvent],
    top_k: int,
    patent_signals: list[dict[str, str]],
) -> list[WhyItMattersItem]:
    """Generate grounded why-it-matters cards from structured timeline evidence."""
    items: list[WhyItMattersItem] = []

    for timeline in timelines[:top_k]:
        related = [events_by_id[eid] for eid in timeline.event_ids if eid in events_by_id]
        if not related:
            continue

        reasons: list[str] = []
        source_diversity = len({e.source for e in related})

        if source_diversity > 1:
            reasons.append("multi_source_corroboration")
        if any((e.novelty_score or 0) >= 0.7 for e in related):
            reasons.append("high_novelty_signal")
        if any((e.success_score or 0) >= 0.7 for e in related):
            reasons.append("high_success_signal")
        if any(e.is_material_update for e in related):
            reasons.append("material_update")
        if timeline.current_phase:
            reasons.append("program_progression")

        snippets = [snippet for e in related for snippet in (e.source_snippets or [])][:3]
        patent_titles = "; ".join([p.get("title", "") for p in patent_signals[:2]])

        headline = f"{timeline.program_label} shows strategically meaningful movement"
        fallback_commentary = (
            f"{headline} is notable because it aligns with {', '.join(reasons[:2]) if reasons else 'multiple structured signals'}. "
            f"Evidence appears across {source_diversity} source types, which may indicate this is more than a one-off update."
        )

        # LLM prompt includes structured timeline evidence + optional patent context.
        prompt = (
            "Write 2-3 grounded sentences with cautious language (suggests/may indicate/could reflect). "
            "Do not claim certainty.\n"
            f"Timeline: {timeline.model_dump()}\n"
            f"Reason codes: {reasons}\n"
            f"Evidence snippets: {snippets}\n"
            f"SerpAPI patent titles: {patent_titles}"
        )

        commentary = _openai_generate(prompt) or fallback_commentary

        confidence = min(1.0, 0.3 + 0.1 * len(reasons) + 0.15 * (sum(_safe(e.confidence) for e in related) / len(related)))

        items.append(
            WhyItMattersItem(
                item_id=f"witm-{uuid4().hex[:8]}",
                event_id=related[-1].event_id,
                timeline_id=timeline.timeline_id,
                headline=headline,
                commentary=commentary,
                confidence=round(confidence, 3),
                supporting_event_ids=[e.event_id for e in related],
                supporting_snippets=snippets,
                reason_codes=reasons,
            )
        )

    return items


# -----------------------------
# Hypothesis generation
# -----------------------------

def generate_hypotheses(
    timelines: list[CorrelatedProgramTimeline],
    events_by_id: dict[str, TrackedEvent],
    top_k: int,
) -> list[HypothesisItem]:
    """Generate cautious next-move hypotheses from timeline progression patterns."""
    hypotheses: list[HypothesisItem] = []
    disclaimer = "Hypothesis only: inferred from public signals and may not reflect company intent."

    for timeline in timelines[:top_k]:
        events = [events_by_id[eid] for eid in timeline.event_ids if eid in events_by_id]
        sources = {e.source for e in events}
        event_types = {e.event_type for e in events}

        reason_codes: list[str] = []
        pattern = "continued validation work"

        if "patent" in sources and "clinicaltrials" in sources:
            reason_codes.append("patent_plus_trial_sequence")
            pattern = "follow-on IP broadening and early execution updates"
        if len(sources) >= 3:
            reason_codes.append("multi_source_progression")
        if any("phase_transition" in t for t in event_types):
            reason_codes.append("repeated_phase_progression")

        indications = sorted({i for e in events for i in e.indications})
        if len(indications) == 1 and events:
            reason_codes.append("adjacent_indication_pattern")
            pattern = f"adjacent indication expansion beyond {indications[0]}"

        if not reason_codes:
            continue

        fallback_text = (
            f"This pattern suggests a possible next step of {pattern}. "
            "This is a hypothesis based on observed progression and should not be interpreted as a confirmed plan."
        )

        prompt = (
            "Write a cautious 2-sentence next-move hypothesis. Avoid certainty claims.\n"
            f"Timeline: {timeline.model_dump()}\n"
            f"Reason codes: {reason_codes}\n"
            f"Evidence: {[f'{e.source}:{e.event_type}' for e in events]}"
        )

        hypothesis_text = _openai_generate(prompt) or fallback_text
        confidence = min(0.85, 0.4 + 0.08 * len(reason_codes) + 0.05 * len(sources))

        hypotheses.append(
            HypothesisItem(
                hypothesis_id=f"hyp-{uuid4().hex[:8]}",
                timeline_id=timeline.timeline_id,
                headline=f"Possible next move for {timeline.program_label}",
                hypothesis=hypothesis_text,
                confidence=round(confidence, 3),
                supporting_event_ids=[e.event_id for e in events],
                evidence_summary=[f"{e.source}:{e.event_type}" for e in events][:4],
                reason_codes=reason_codes,
                disclaimer=disclaimer,
            )
        )

    return hypotheses


# -----------------------------
# Competitive gap analysis
# -----------------------------

def analyze_gaps(request: SynthesisRequest, top_k: int) -> list[CompetitiveGapItem]:
    """Identify sparse/crowded whitespace patterns conservatively."""
    gaps: list[CompetitiveGapItem] = []

    target_indication = Counter()
    modality_count = Counter()
    phase_by_target_indication = defaultdict(set)

    for event in request.events:
        for target in event.targets or ["unknown_target"]:
            for indication in event.indications or ["unknown_indication"]:
                key = (target.lower(), indication.lower())
                target_indication[key] += 1
                if event.trial_phase:
                    phase_by_target_indication[key].add(event.trial_phase.lower())
        if event.modality:
            modality_count[event.modality.lower()] += 1

    # Gap type: target-indication sparse area near dense area.
    if target_indication:
        dense = target_indication.most_common(1)[0]
        sparse_candidates = [k for k, v in target_indication.items() if v == 1 and k[0] == dense[0][0]]
        if sparse_candidates:
            target, indication = sparse_candidates[0]
            label = f"Sparse {target} x {indication} activity"

            fallback_why = (
                f"{label} is notable because activity appears concentrated in {dense[0][0]} x {dense[0][1]} while this segment remains sparse. "
                "The signal may represent whitespace, but additional validation is needed before inferring opportunity."
            )
            why = _openai_generate(
                f"Explain cautiously why this gap may be notable (not guaranteed opportunity): {label}; dense={dense}; sparse={sparse_candidates[0]}"
            ) or fallback_why

            gaps.append(
                CompetitiveGapItem(
                    gap_id=f"gap-{uuid4().hex[:8]}",
                    gap_label=label,
                    gap_type="target_indication_gap",
                    description=f"Only limited visible events for target {target} in indication {indication}.",
                    why_notable=why,
                    confidence=0.6,
                    supporting_evidence=[f"event_count={target_indication[(target, indication)]}"],
                    related_targets=[target],
                    related_indications=[indication],
                    related_modalities=[],
                )
            )

    # Gap type: modality imbalance.
    if modality_count and len(modality_count) > 1:
        ranked = modality_count.most_common()
        if ranked[0][1] >= 3 * max(1, ranked[-1][1]):
            dominant, sparse = ranked[0][0], ranked[-1][0]
            label = f"Modality imbalance: {dominant} vs {sparse}"
            gaps.append(
                CompetitiveGapItem(
                    gap_id=f"gap-{uuid4().hex[:8]}",
                    gap_label=label,
                    gap_type="modality_gap",
                    description=f"Activity is concentrated in {dominant}, with limited visible work in {sparse}.",
                    why_notable=f"{label} is notable because concentration in {dominant} may leave whitespace in {sparse} strategies.",
                    confidence=0.64,
                    supporting_evidence=[f"{dominant}={ranked[0][1]}", f"{sparse}={ranked[-1][1]}"],
                    related_targets=[],
                    related_indications=[],
                    related_modalities=[dominant, sparse],
                )
            )

    # Gap type: phase gap (no Phase 2+ signal).
    for (target, indication), phases in phase_by_target_indication.items():
        if phases and not any("phase 2" in p or "phase 3" in p for p in phases):
            label = f"No Phase 2+ signals for {target} in {indication}"
            gaps.append(
                CompetitiveGapItem(
                    gap_id=f"gap-{uuid4().hex[:8]}",
                    gap_label=label,
                    gap_type="phase_gap",
                    description=f"Visible progression appears preclinical or early clinical for {target}/{indication}.",
                    why_notable=f"{label} is notable because visible activity appears concentrated in early-stage development.",
                    confidence=0.58,
                    supporting_evidence=[f"phases={sorted(phases)}"],
                    related_targets=[target],
                    related_indications=[indication],
                    related_modalities=[],
                )
            )
            break

    # Gap type: company gap from landscape summary (if available).
    if request.landscape and request.landscape.crowded_areas and request.landscape.sparse_areas:
        crowded = request.landscape.crowded_areas[0]
        sparse = request.landscape.sparse_areas[0]
        gaps.append(
            CompetitiveGapItem(
                gap_id=f"gap-{uuid4().hex[:8]}",
                gap_label=f"Company whitespace near {sparse}",
                gap_type="company_gap",
                description=f"Company activity clusters in {crowded} while {sparse} remains lightly represented.",
                why_notable=f"This gap is notable because company activity appears clustered in {crowded} while adjacent space {sparse} has less visible movement.",
                confidence=0.62,
                supporting_evidence=[f"crowded={crowded}", f"sparse={sparse}"],
                related_targets=[],
                related_indications=[],
                related_modalities=[],
            )
        )

    return gaps[:top_k]


# -----------------------------
# Main synthesis orchestrator
# -----------------------------

def run_synthesis(request: SynthesisRequest) -> SynthesisResponse:
    """Main synthesis pipeline combining correlation + explanation + hypotheses + gaps."""
    ranked_events = rank_events(request.events)
    top_k = request.top_k_events or 5

    timelines = correlate_events(ranked_events) if request.enable_program_linking else []
    events_by_id = {e.event_id: e for e in ranked_events}

    # Pull optional patent context from SerpAPI for stronger grounding.
    query_terms = request.watchlist.topic_keywords or request.watchlist.targets or [request.watchlist.name]
    patent_signals = fetch_patent_signals_serp(" ".join(query_terms), max_results=5)

    why_items = build_why_it_matters(timelines, events_by_id, top_k=top_k, patent_signals=patent_signals)
    hypotheses = generate_hypotheses(timelines, events_by_id, top_k=top_k) if request.enable_hypotheses else []
    gaps = analyze_gaps(request, top_k=top_k) if request.enable_gap_analysis else []

    warnings: list[str] = []
    if not os.getenv("OPENAI_API_KEY", OPENAI_API_KEY):
        warnings.append("OpenAI key not configured; deterministic fallback wording used.")
    if not os.getenv("SERPAPI_KEY", SERPAPI_KEY):
        warnings.append("SerpAPI key not configured; live Google Patent scraping disabled.")

    return SynthesisResponse(
        watchlist_id=request.watchlist.watchlist_id,
        program_timelines=timelines,
        why_it_matters_items=why_items,
        hypotheses=hypotheses,
        competitive_gaps=gaps,
        frontend_view=FrontendSynthesisView(
            top_linked_timelines=timelines[:3],
            top_why_it_matters=why_items[:3],
            top_hypotheses=hypotheses[:3],
            top_gaps=gaps[:3],
        ),
        warnings=warnings,
    )


# -----------------------------
# FastAPI surface (single-file)
# -----------------------------

app = FastAPI(title="Bio x AI Competitive Intelligence Synthesis API")


@app.get("/synthesis/health")
def health() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok"}


@app.post("/synthesis/run", response_model=SynthesisResponse)
def run_endpoint(request: SynthesisRequest) -> SynthesisResponse:
    """Run full synthesis flow."""
    return run_synthesis(request)


@app.post("/synthesis/why-it-matters", response_model=list[WhyItMattersItem])
def why_it_matters_endpoint(request: SynthesisRequest) -> list[WhyItMattersItem]:
    """Return only why-it-matters cards."""
    return run_synthesis(request).why_it_matters_items


@app.post("/synthesis/hypotheses", response_model=list[HypothesisItem])
def hypotheses_endpoint(request: SynthesisRequest) -> list[HypothesisItem]:
    """Return only next-move hypotheses."""
    timelines = correlate_events(request.events)
    events_by_id = {e.event_id: e for e in request.events}
    return generate_hypotheses(timelines, events_by_id, top_k=request.top_k_events or 5)


@app.post("/synthesis/correlate", response_model=list[CorrelatedProgramTimeline])
def correlate_endpoint(request: SynthesisRequest) -> list[CorrelatedProgramTimeline]:
    """Return only correlated program timelines."""
    return correlate_events(request.events)


@app.post("/synthesis/gaps", response_model=list[CompetitiveGapItem])
def gaps_endpoint(request: SynthesisRequest) -> list[CompetitiveGapItem]:
    """Return only competitive gap items."""
    return analyze_gaps(request, top_k=request.top_k_events or 5)
