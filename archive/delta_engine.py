"""
Weekly Delta Reporting API (single-file MVP).

What this file does:
- Defines the watchlist/event/report schemas.
- Deduplicates and filters weekly events.
- Scores event priority (materiality + novelty + success + relevance + confidence + corroboration).
- Groups outputs into top developments, company updates, program updates, and emerging patterns.
- Generates deterministic summaries (no external LLM requirement).
- Exposes FastAPI endpoints:
  - GET  /reports/health
  - POST /reports/weekly-delta
  - POST /reports/weekly-delta/preview
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
import re
from typing import Any, Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field


# -----------------------------
# Configurable scoring settings
# -----------------------------
REPORT_PRIORITY_WEIGHTS = {
    "material_update": 0.20,
    "novelty": 0.20,
    "success": 0.20,
    "relevance": 0.15,
    "confidence": 0.10,
    "corroboration": 0.10,
    "event_type": 0.05,
}

EVENT_TYPE_IMPORTANCE = {
    "phase_transition": 1.0,
    "trial_registered": 0.95,
    "new_preclinical_program": 0.85,
    "patent_filed": 0.75,
    "patent_family_update": 0.65,
    "paper_published": 0.6,
    "preprint_published": 0.6,
    "pr_announcement": 0.45,
    "weak_duplicate_update": 0.1,
}


# -----------------------------
# API/data models
# -----------------------------
class WatchlistContext(BaseModel):
    watchlist_id: str
    name: str
    description: str | None = None
    topic_keywords: list[str] = Field(default_factory=list)
    targets: list[str] = Field(default_factory=list)
    indications: list[str] = Field(default_factory=list)
    companies: list[str] = Field(default_factory=list)
    modalities: list[str] = Field(default_factory=list)
    created_at: str | None = None


class TrackedEvent(BaseModel):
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
    why_it_matters_hint: list[str] | None = None
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class ProgramTimelineSummary(BaseModel):
    program_id: str
    program_label: str
    companies: list[str] = Field(default_factory=list)
    compounds: list[str] = Field(default_factory=list)
    targets: list[str] = Field(default_factory=list)
    indications: list[str] = Field(default_factory=list)
    modality: str | None = None
    events: list[TrackedEvent] = Field(default_factory=list)


class WeeklyDeltaInput(BaseModel):
    watchlist: WatchlistContext
    window_start: str
    window_end: str
    events: list[TrackedEvent]
    prior_window_events: list[TrackedEvent] | None = None
    program_timelines: list[ProgramTimelineSummary] | None = None


Priority = Literal["high", "medium", "low"]


class DeltaReportItem(BaseModel):
    item_id: str
    headline: str
    category: str
    priority: Priority
    companies: list[str] = Field(default_factory=list)
    program_ids: list[str] = Field(default_factory=list)
    event_ids: list[str] = Field(default_factory=list)
    summary: str
    why_it_matters: list[str] = Field(default_factory=list)
    supporting_signals: list[str] = Field(default_factory=list)
    novelty_score: float | None = None
    success_score: float | None = None
    confidence: float | None = None


class DeltaReportStats(BaseModel):
    num_events_total: int
    num_events_after_dedup: int
    num_material_updates: int
    num_new_program_signals: int
    num_trial_events: int
    num_patent_events: int
    num_publication_events: int
    num_pr_events: int
    top_moving_companies: list[dict[str, Any]]
    top_targets: list[dict[str, Any]]
    top_indications: list[dict[str, Any]]


class CompactReportOutput(BaseModel):
    ranked_headlines: list[dict[str, Any]]
    counts_by_source: dict[str, int]
    counts_by_company: dict[str, int]
    counts_by_event_type: dict[str, int]


class WeeklyDeltaReport(BaseModel):
    watchlist_id: str
    title: str
    window_start: str
    window_end: str
    executive_summary: str
    top_developments: list[DeltaReportItem]
    emerging_patterns: list[DeltaReportItem]
    company_updates: list[DeltaReportItem]
    program_updates: list[DeltaReportItem]
    stats: DeltaReportStats
    warnings: list[str] = Field(default_factory=list)
    compact: CompactReportOutput


class WeeklyDeltaPreview(BaseModel):
    watchlist_id: str
    title: str
    executive_summary: str
    top_5_developments: list[DeltaReportItem]
    stats: DeltaReportStats


# -----------------------------
# Utility helpers
# -----------------------------
def parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def safe_score(value: float | None) -> float:
    # Missing scores are handled as neutral, not zero.
    if value is None:
        return 0.5
    return max(0.0, min(1.0, value))


def norm_set(values: list[str]) -> set[str]:
    return {v.strip().lower() for v in values if v and v.strip()}


def avg(values: list[float]) -> float | None:
    return (sum(values) / len(values)) if values else None


# -----------------------------
# Dedup + relevance + priority
# -----------------------------
def title_signature(title: str) -> str:
    cleaned = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", title.lower())).strip()
    return " ".join([t for t in cleaned.split(" ") if t][:10])


def metadata_key(event: TrackedEvent) -> str | None:
    # Prefer stable identifiers if upstream has them.
    for key in ("trial_id", "nct_id", "patent_family_id"):
        val = event.raw_metadata.get(key)
        if val:
            return f"{key}:{str(val).lower()}"
    return None


def in_window(events: list[TrackedEvent], start: str, end: str) -> list[TrackedEvent]:
    start_dt, end_dt = parse_dt(start), parse_dt(end)
    if not start_dt or not end_dt:
        return events

    filtered: list[TrackedEvent] = []
    for event in events:
        dt = parse_dt(event.published_at)
        # Keep undated events but flag via warning later.
        if dt is None or start_dt <= dt <= end_dt:
            filtered.append(event)
    return filtered


def deduplicate(events: list[TrackedEvent]) -> tuple[list[TrackedEvent], dict[str, str]]:
    # First pass: explicit duplicates from upstream.
    explicit = {e.event_id: e.duplicate_of for e in events if e.is_duplicate and e.duplicate_of}
    kept = [e for e in events if e.event_id not in explicit]
    dupe_map = {event_id: dup_of or "" for event_id, dup_of in explicit.items()}

    # Second pass: deterministic near-duplicate grouping.
    grouped: dict[str, list[TrackedEvent]] = defaultdict(list)
    for e in kept:
        md_key = metadata_key(e)
        if md_key:
            key = f"{e.source}|{e.event_type}|{md_key}"
        else:
            key = f"{e.source}|{e.event_type}|{title_signature(e.title)}|{e.program_id or ''}"
        grouped[key].append(e)

    collapsed: list[TrackedEvent] = []
    for cluster in grouped.values():
        cluster = sorted(cluster, key=lambda x: (parse_dt(x.published_at) is None, parse_dt(x.published_at)))
        canonical = cluster[0]
        collapsed.append(canonical)

        canonical_dt = parse_dt(canonical.published_at)
        canonical_entities = set(canonical.company_names + canonical.targets + canonical.indications)

        for other in cluster[1:]:
            other_dt = parse_dt(other.published_at)
            close_date = canonical_dt is None or other_dt is None or abs((other_dt - canonical_dt).days) <= 2
            overlap = len(canonical_entities.intersection(other.company_names + other.targets + other.indications)) >= 1
            if close_date and overlap:
                dupe_map[other.event_id] = canonical.event_id
            else:
                collapsed.append(other)

    return collapsed, dupe_map


def watchlist_relevance(event: TrackedEvent, watchlist: WatchlistContext) -> float:
    # Weighted relevance matching across structured fields + keyword hints.
    score = 0.0
    max_score = 5.0

    if norm_set(event.targets).intersection(norm_set(watchlist.targets)):
        score += 1.5
    if norm_set(event.indications).intersection(norm_set(watchlist.indications)):
        score += 1.5
    if norm_set(event.company_names).intersection(norm_set(watchlist.companies)):
        score += 1.0
    if event.modality and event.modality.lower() in norm_set(watchlist.modalities):
        score += 0.5

    text = f"{event.title} {event.summary or ''}".lower()
    keyword_hits = sum(1 for kw in watchlist.topic_keywords if kw.lower() in text)
    score += min(0.5, keyword_hits * 0.1)

    return min(1.0, score / max_score)


def score_events(events: list[TrackedEvent], watchlist: WatchlistContext) -> dict[str, float]:
    source_counts = Counter(e.source for e in events)
    result: dict[str, float] = {}

    for event in events:
        material = 1.0 if event.is_material_update else 0.2
        corroboration = 1.0 if source_counts[event.source] > 1 else 0.2
        event_type_importance = EVENT_TYPE_IMPORTANCE.get(event.event_type, 0.5)
        relevance = watchlist_relevance(event, watchlist)

        score = (
            REPORT_PRIORITY_WEIGHTS["material_update"] * material
            + REPORT_PRIORITY_WEIGHTS["novelty"] * safe_score(event.novelty_score)
            + REPORT_PRIORITY_WEIGHTS["success"] * safe_score(event.success_score)
            + REPORT_PRIORITY_WEIGHTS["relevance"] * relevance
            + REPORT_PRIORITY_WEIGHTS["confidence"] * safe_score(event.confidence)
            + REPORT_PRIORITY_WEIGHTS["corroboration"] * corroboration
            + REPORT_PRIORITY_WEIGHTS["event_type"] * event_type_importance
        )

        # Simple noise penalties.
        if event.event_type == "pr_announcement" and not event.is_material_update:
            score -= 0.1
        if (event.confidence or 0.0) < 0.3:
            score -= 0.1

        result[event.event_id] = max(0.0, min(1.0, score))

    return result


def priority_bucket(score: float) -> Priority:
    if score >= 0.72:
        return "high"
    if score >= 0.45:
        return "medium"
    return "low"


# -----------------------------
# Grouping + pattern detection
# -----------------------------
def make_item(
    item_id: str,
    headline: str,
    category: str,
    events: list[TrackedEvent],
    scores: dict[str, float],
    summary: str,
    why: list[str],
    signals: list[str],
) -> DeltaReportItem:
    event_nov = [e.novelty_score for e in events if e.novelty_score is not None]
    event_succ = [e.success_score for e in events if e.success_score is not None]
    event_conf = [e.confidence for e in events if e.confidence is not None]
    base_score = avg([scores[e.event_id] for e in events]) or 0.0

    return DeltaReportItem(
        item_id=item_id,
        headline=headline,
        category=category,
        priority=priority_bucket(base_score),
        companies=sorted({c for e in events for c in e.company_names}),
        program_ids=sorted({e.program_id for e in events if e.program_id}),
        event_ids=[e.event_id for e in events],
        summary=summary,
        why_it_matters=why[:3],
        supporting_signals=signals,
        novelty_score=avg(event_nov),
        success_score=avg(event_succ),
        confidence=avg(event_conf),
    )


def group_company_updates(events: list[TrackedEvent], scores: dict[str, float]) -> list[DeltaReportItem]:
    grouped: dict[str, list[TrackedEvent]] = defaultdict(list)
    for event in events:
        for company in event.company_names:
            grouped[company].append(event)

    items: list[DeltaReportItem] = []
    for company, company_events in grouped.items():
        ranked = sorted(company_events, key=lambda e: scores[e.event_id], reverse=True)
        items.append(
            make_item(
                item_id=f"company-{company.lower().replace(' ', '-')}",
                headline=f"{company} had {len(company_events)} notable updates",
                category="company_move",
                events=ranked,
                scores=scores,
                summary=f"{company} appeared in {len(company_events)} events across {len(set(e.event_type for e in company_events))} event types.",
                why=["Concentrated weekly movement can indicate active execution or external signaling."],
                signals=[f"Top event: {ranked[0].title}", f"Average priority: {avg([scores[e.event_id] for e in ranked]) or 0.0:.2f}"],
            )
        )

    return sorted(items, key=lambda x: (x.priority, len(x.event_ids)), reverse=True)


def group_program_updates(events: list[TrackedEvent], scores: dict[str, float]) -> list[DeltaReportItem]:
    grouped: dict[str, list[TrackedEvent]] = defaultdict(list)
    for event in events:
        if event.program_id:
            grouped[event.program_id].append(event)

    items: list[DeltaReportItem] = []
    for program_id, program_events in grouped.items():
        ranked = sorted(program_events, key=lambda e: scores[e.event_id], reverse=True)
        items.append(
            make_item(
                item_id=f"program-{program_id}",
                headline=f"Program {program_id} moved across {len(program_events)} events",
                category="program_update",
                events=ranked,
                scores=scores,
                summary=f"Program {program_id} moved across {', '.join(sorted(set(e.source for e in program_events)))}.",
                why=["Program-level multi-event movement can indicate progression beyond a single document."],
                signals=[f"Highest ranked event type: {ranked[0].event_type}"],
            )
        )

    return sorted(items, key=lambda x: len(x.event_ids), reverse=True)


def detect_patterns(
    events: list[TrackedEvent],
    prior_events: list[TrackedEvent] | None,
    scores: dict[str, float],
) -> list[DeltaReportItem]:
    items: list[DeltaReportItem] = []
    prior_events = prior_events or []

    # Pattern 1: repeated/spiking target activity.
    current_target = Counter(t for e in events for t in e.targets)
    prior_target = Counter(t for e in prior_events for t in e.targets)
    for target, count in current_target.items():
        if count >= 3:
            prior_count = prior_target.get(target, 0)
            if prior_count == 0 or count >= prior_count + 2:
                related = [e for e in events if target in e.targets]
                items.append(
                    make_item(
                        item_id=f"pattern-target-{target.lower().replace(' ', '-')}",
                        headline=f"Rising activity around target {target}",
                        category="emerging_pattern",
                        events=related,
                        scores=scores,
                        summary=f"{count} events referenced {target} this week across multiple companies/sources.",
                        why=["Repeated target-level movement can indicate validation and/or crowding risk."],
                        signals=[f"Prior count: {prior_count}", f"Current count: {count}"],
                    )
                )

    # Pattern 2: company has multiple event types in one week.
    event_types_by_company: dict[str, set[str]] = defaultdict(set)
    for event in events:
        for company in event.company_names:
            event_types_by_company[company].add(event.event_type)

    crowded = [c for c, types in event_types_by_company.items() if len(types) >= 3]
    if crowded:
        refs = [e for e in events if set(e.company_names).intersection(crowded)]
        items.append(
            make_item(
                item_id="pattern-company-cross-type",
                headline="Several companies showed multi-type movement",
                category="emerging_pattern",
                events=refs,
                scores=scores,
                summary="Multiple companies appeared across publications, clinical, patents, and/or PR in one week.",
                why=["Cross-type movement can reflect coordinated program advancement or signaling."],
                signals=[f"Companies with >=3 event types: {', '.join(sorted(crowded))}"],
            )
        )

    return items


# -----------------------------
# Summarization + report builder
# -----------------------------
def deterministic_item_text(item: DeltaReportItem) -> tuple[str, str, list[str]]:
    # Minimal deterministic fallback for hackathon reliability.
    headline = item.headline or f"{(item.companies[0] if item.companies else 'Program')} update"
    summary = item.summary or f"{len(item.event_ids)} events were grouped for this item."
    why = item.why_it_matters or ["This item ranked above background based on event quality and relevance."]
    return headline, summary, why[:3]


def deterministic_exec_summary(
    title: str,
    weekly_input: WeeklyDeltaInput,
    top_items: list[DeltaReportItem],
    warnings: list[str],
) -> str:
    if not top_items:
        return f"{title}: limited meaningful movement in this window; no high-priority developments identified."

    leaders = ", ".join(i.headline for i in top_items[:2])
    companies = sorted({c for item in top_items[:5] for c in item.companies})[:4]
    company_text = ", ".join(companies) if companies else "multiple participants"
    caveat = f" Caveat: {warnings[0]}." if warnings else ""
    return (
        f"{title} identified {len(top_items)} ranked developments between {weekly_input.window_start} and {weekly_input.window_end}. "
        f"Top movement centered on {leaders}. Activity concentrated in {company_text}. "
        f"Signals are ranked for relevance, novelty, success, and confidence.{caveat}"
    )


def build_stats(total: list[TrackedEvent], deduped: list[TrackedEvent]) -> DeltaReportStats:
    event_types = Counter(e.event_type for e in deduped)
    companies = Counter(c for e in deduped for c in e.company_names)
    targets = Counter(t for e in deduped for t in e.targets)
    indications = Counter(i for e in deduped for i in e.indications)

    return DeltaReportStats(
        num_events_total=len(total),
        num_events_after_dedup=len(deduped),
        num_material_updates=sum(1 for e in deduped if e.is_material_update),
        num_new_program_signals=sum(1 for e in deduped if e.program_id),
        num_trial_events=sum(v for k, v in event_types.items() if "trial" in k or "phase" in k),
        num_patent_events=sum(v for k, v in event_types.items() if "patent" in k),
        num_publication_events=sum(v for k, v in event_types.items() if k in {"paper_published", "preprint_published"}),
        num_pr_events=sum(v for k, v in event_types.items() if "pr" in k),
        top_moving_companies=[{"name": k, "count": v} for k, v in companies.most_common(5)],
        top_targets=[{"name": k, "count": v} for k, v in targets.most_common(5)],
        top_indications=[{"name": k, "count": v} for k, v in indications.most_common(5)],
    )


def build_compact(top_items: list[DeltaReportItem], events: list[TrackedEvent]) -> CompactReportOutput:
    return CompactReportOutput(
        ranked_headlines=[
            {
                "headline": item.headline,
                "priority": item.priority,
                "category": item.category,
                "event_ids": item.event_ids,
            }
            for item in top_items[:10]
        ],
        counts_by_source=dict(Counter(e.source for e in events)),
        counts_by_company=dict(Counter(c for e in events for c in e.company_names)),
        counts_by_event_type=dict(Counter(e.event_type for e in events)),
    )


def build_weekly_delta_report(payload: WeeklyDeltaInput) -> WeeklyDeltaReport:
    warnings: list[str] = []

    events = in_window(payload.events, payload.window_start, payload.window_end)
    deduped, dupes = deduplicate(events)
    if dupes:
        warnings.append(f"Collapsed {len(dupes)} duplicate or near-duplicate events")
    if any(parse_dt(e.published_at) is None for e in deduped):
        warnings.append("Some events had missing/invalid dates and were included without strict window validation")

    scores = score_events(deduped, payload.watchlist)
    ranked_events = sorted(deduped, key=lambda e: scores[e.event_id], reverse=True)

    top_developments = [
        make_item(
            item_id=f"event-{e.event_id}",
            headline=f"{e.event_type.replace('_', ' ').title()}: {e.title}",
            category=e.event_type,
            events=[e],
            scores=scores,
            summary=e.summary or f"{e.source} update involving {', '.join(e.company_names or ['unattributed entities'])}.",
            why=[
                f"Priority score {scores[e.event_id]:.2f} reflects relevance, materiality, novelty, success, and confidence.",
                "This signal ranked above lower-confidence and lower-materiality updates this week.",
            ],
            signals=[f"source={e.source}", f"novelty={e.novelty_score}", f"success={e.success_score}"],
        )
        for e in ranked_events[:10]
    ]

    company_updates = group_company_updates(deduped, scores)
    program_updates = group_program_updates(deduped, scores)
    emerging_patterns = detect_patterns(deduped, payload.prior_window_events, scores)

    # Deterministic post-processing so every item has concise text.
    for section in (top_developments, company_updates, program_updates, emerging_patterns):
        for item in section:
            item.headline, item.summary, item.why_it_matters = deterministic_item_text(item)

    title = f"Weekly Delta Report: {payload.watchlist.name}"
    executive_summary = deterministic_exec_summary(title, payload, top_developments, warnings)

    return WeeklyDeltaReport(
        watchlist_id=payload.watchlist.watchlist_id,
        title=title,
        window_start=payload.window_start,
        window_end=payload.window_end,
        executive_summary=executive_summary,
        top_developments=top_developments,
        emerging_patterns=emerging_patterns,
        company_updates=company_updates,
        program_updates=program_updates,
        stats=build_stats(payload.events, deduped),
        warnings=warnings,
        compact=build_compact(top_developments, deduped),
    )


def build_weekly_delta_preview(payload: WeeklyDeltaInput) -> WeeklyDeltaPreview:
    report = build_weekly_delta_report(payload)
    return WeeklyDeltaPreview(
        watchlist_id=report.watchlist_id,
        title=report.title,
        executive_summary=report.executive_summary,
        top_5_developments=report.top_developments[:5],
        stats=report.stats,
    )


# -----------------------------
# FastAPI app/endpoints
# -----------------------------
app = FastAPI(title="Bio x AI Competitive Intelligence")


@app.get("/reports/health")
def reports_health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/reports/weekly-delta", response_model=WeeklyDeltaReport)
def weekly_delta(payload: WeeklyDeltaInput) -> WeeklyDeltaReport:
    return build_weekly_delta_report(payload)


@app.post("/reports/weekly-delta/preview", response_model=WeeklyDeltaPreview)
def weekly_delta_preview(payload: WeeklyDeltaInput) -> WeeklyDeltaPreview:
    return build_weekly_delta_preview(payload)
