"""
Competitive Landscape Heatmap MVP (single-file implementation).

What this file does:
- Defines request/response models for a biotech competitive landscape heatmap.
- Normalizes noisy event fields (phase/stage, modality, entities).
- Filters events by time-window and watchlist relevance.
- Handles duplicate and near-duplicate suppression.
- Builds multiple matrix views (company x phase, company x indication, target x indication,
  company x modality, company x event_type).
- Supports count modes: raw, deduped, weighted presence, weighted signal.
- Trims rows/columns to top-N and groups tail values into "Other".
- Produces crowded/sparse/emerging area cluster hints.
- Returns full matrix and compact frontend preview from FastAPI endpoints.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import Any, Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field


# ---------- Config ----------
PHASE_ALIASES = {
    "discovery": "Discovery",
    "lead optimization": "Discovery",
    "preclinical": "Preclinical",
    "ind": "Preclinical",
    "phase 1": "Phase 1",
    "phase i": "Phase 1",
    "phase 1/2": "Phase 1",
    "phase 2": "Phase 2",
    "phase ii": "Phase 2",
    "phase 2/3": "Phase 2",
    "phase 3": "Phase 3",
    "phase iii": "Phase 3",
    "approved": "Approved",
    "marketed": "Approved",
}
PHASE_ORDER = ["Discovery", "Preclinical", "Phase 1", "Phase 2", "Phase 3", "Approved", "Unknown"]

WEIGHTS = {
    "novelty": 0.30,
    "success": 0.30,
    "confidence": 0.20,
    "material": 0.10,
    "corroboration": 0.10,
}


# ---------- Models ----------
MatrixType = Literal[
    "company_phase",
    "company_indication",
    "target_indication",
    "company_modality",
    "company_event_type",
]
CountMode = Literal["raw_event_count", "deduped_event_count", "weighted_presence", "weighted_signal"]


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
    raw_metadata: dict[str, Any] = Field(default_factory=dict)

    def published_datetime(self) -> datetime | None:
        if not self.published_at:
            return None
        try:
            return datetime.fromisoformat(self.published_at.replace("Z", "+00:00"))
        except ValueError:
            return None


class ProgramTimelineSummary(BaseModel):
    program_id: str
    program_label: str
    companies: list[str] = Field(default_factory=list)
    compounds: list[str] = Field(default_factory=list)
    targets: list[str] = Field(default_factory=list)
    indications: list[str] = Field(default_factory=list)
    modality: str | None = None
    current_phase: str | None = None
    events: list[TrackedEvent] = Field(default_factory=list)


class HeatmapRequest(BaseModel):
    watchlist: WatchlistContext
    window_start: str | None = None
    window_end: str | None = None
    events: list[TrackedEvent]
    program_timelines: list[ProgramTimelineSummary] | None = None
    matrix_type: MatrixType
    top_n_rows: int | None = None
    top_n_cols: int | None = None
    min_cell_score: float | None = None
    count_mode: CountMode | None = "weighted_presence"


class HeatmapCell(BaseModel):
    row_key: str
    col_key: str
    value: float
    raw_count: int
    weighted_count: float
    program_count: int | None = None
    event_count: int | None = None
    avg_novelty_score: float | None = None
    avg_success_score: float | None = None
    avg_confidence: float | None = None
    top_compounds: list[str] | None = None
    top_targets: list[str] | None = None
    top_indications: list[str] | None = None
    supporting_event_ids: list[str] = Field(default_factory=list)


class HeatmapMatrix(BaseModel):
    matrix_type: str
    row_label: str
    col_label: str
    rows: list[str]
    cols: list[str]
    cells: list[HeatmapCell]
    row_totals: dict[str, float]
    col_totals: dict[str, float]
    global_max: float
    global_min: float
    normalization_mode: str
    count_mode: str
    legend: dict[str, Any]


class LandscapeCluster(BaseModel):
    cluster_id: str
    label: str
    cluster_type: Literal["crowded_area", "sparse_area", "emerging_area"]
    summary: str
    row_keys: list[str]
    col_keys: list[str]
    supporting_program_ids: list[str] = Field(default_factory=list)
    supporting_event_ids: list[str] = Field(default_factory=list)


class HeatmapSummary(BaseModel):
    headline: str
    key_observations: list[str] = Field(default_factory=list)
    crowded_areas: list[str] = Field(default_factory=list)
    sparse_areas: list[str] = Field(default_factory=list)
    emerging_areas: list[str] = Field(default_factory=list)
    top_companies: list[dict[str, Any]] = Field(default_factory=list)
    top_targets: list[dict[str, Any]] = Field(default_factory=list)
    top_indications: list[dict[str, Any]] = Field(default_factory=list)


class HeatmapPreview(BaseModel):
    rows: list[str]
    cols: list[str]
    grid: list[list[float]]
    tooltip_map: dict[str, dict[str, Any]]
    ranking_summaries: dict[str, list[dict[str, Any]]]
    summary: HeatmapSummary


class HeatmapResponse(BaseModel):
    watchlist_id: str
    matrix: HeatmapMatrix
    summary: HeatmapSummary
    clusters: list[LandscapeCluster]
    warnings: list[str] = Field(default_factory=list)
    preview: HeatmapPreview


# ---------- Helpers ----------
def _clean_text(value: str | None, fallback: str = "Unknown") -> str:
    if not value:
        return fallback
    cleaned = " ".join(value.strip().split())
    return cleaned if cleaned else fallback


def normalize_phase(raw_phase: str | None, event_type: str | None) -> str:
    phase = _clean_text(raw_phase, "").lower()
    if phase in PHASE_ALIASES:
        return PHASE_ALIASES[phase]
    if "phase" in phase:
        if "1" in phase or "i" in phase:
            return "Phase 1"
        if "2" in phase or "ii" in phase:
            return "Phase 2"
        if "3" in phase or "iii" in phase:
            return "Phase 3"
    if event_type == "patent_filed":
        return "Discovery"
    if event_type == "patent_family_update":
        return "Preclinical"
    return "Unknown"


def normalize_event(event: TrackedEvent) -> TrackedEvent:
    # Normalize fields so aggregation is stable and deterministic.
    event.trial_phase = normalize_phase(event.trial_phase, event.event_type)
    event.modality = _clean_text(event.modality)
    event.company_names = [_clean_text(x) for x in event.company_names if x]
    event.targets = [_clean_text(x) for x in event.targets if x]
    event.indications = [_clean_text(x) for x in event.indications if x]
    return event


def _overlap_score(values: list[str], anchors: list[str]) -> float:
    if not values or not anchors:
        return 0.0
    a = {x.lower() for x in values}
    b = {x.lower() for x in anchors}
    return len(a & b) / max(1, len(b))


def relevance_score(event: TrackedEvent, watchlist: WatchlistContext) -> float:
    text = f"{event.title} {event.summary or ''}".lower()
    keyword_hits = sum(1 for kw in watchlist.topic_keywords if kw.lower() in text)
    keyword_score = (keyword_hits / len(watchlist.topic_keywords)) if watchlist.topic_keywords else 0.0
    score = 0.0
    score += 0.35 * _overlap_score(event.targets, watchlist.targets)
    score += 0.25 * _overlap_score(event.indications, watchlist.indications)
    score += 0.20 * _overlap_score(event.company_names, watchlist.companies)
    score += 0.10 * _overlap_score([event.modality] if event.modality else [], watchlist.modalities)
    score += 0.10 * keyword_score
    return min(1.0, max(0.0, score))


def _normalize_title(value: str) -> str:
    return re.sub(r"\W+", " ", value.lower()).strip()


def _month_bucket(value: str | None) -> str:
    if not value:
        return "unknown"
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).strftime("%Y-%m")
    except ValueError:
        return "unknown"


def event_fingerprint(event: TrackedEvent) -> str:
    # Deterministic near-dup key from semantic fields + coarse date bucket.
    material = "|".join(
        [
            _normalize_title(event.title),
            event.source,
            _month_bucket(event.published_at),
            "|".join(sorted(c.lower() for c in event.company_names)),
            "|".join(sorted(t.lower() for t in event.targets)),
            "|".join(sorted(i.lower() for i in event.indications)),
            event.program_id or event.document_id or "",
        ]
    )
    return hashlib.md5(material.encode("utf-8")).hexdigest()


def dedupe_events(events: list[TrackedEvent]) -> tuple[list[TrackedEvent], dict[str, str]]:
    seen: dict[str, str] = {}
    kept: list[TrackedEvent] = []
    duplicate_map: dict[str, str] = {}
    for event in events:
        if event.is_duplicate and event.duplicate_of:
            duplicate_map[event.event_id] = event.duplicate_of
            continue
        fp = event_fingerprint(event)
        if fp in seen:
            duplicate_map[event.event_id] = seen[fp]
            continue
        seen[fp] = event.event_id
        kept.append(event)
    return kept, duplicate_map


MATRIX_META = {
    "company_phase": ("Company", "Phase"),
    "company_indication": ("Company", "Indication"),
    "target_indication": ("Target", "Indication"),
    "company_modality": ("Company", "Modality"),
    "company_event_type": ("Company", "Event Type"),
}


def project_keys(event: TrackedEvent, matrix_type: str) -> list[tuple[str, str]]:
    # Matrix projector: convert one event into row/column pairs.
    companies = event.company_names or ["Unknown"]
    if matrix_type == "company_phase":
        return [(c, normalize_phase(event.trial_phase, event.event_type)) for c in companies]
    if matrix_type == "company_indication":
        return [(c, i) for c in companies for i in (event.indications or ["Unknown"])]
    if matrix_type == "target_indication":
        return [(t, i) for t in (event.targets or ["Unknown"]) for i in (event.indications or ["Unknown"])]
    if matrix_type == "company_modality":
        return [(c, event.modality or "Unknown") for c in companies]
    return [(c, event.event_type) for c in companies]


def _event_weight(event: TrackedEvent, corroboration: float, duplicate_penalty: float) -> float:
    novelty = event.novelty_score if event.novelty_score is not None else 0.5
    success = event.success_score if event.success_score is not None else 0.5
    confidence = event.confidence if event.confidence is not None else 0.5
    material = 1.0 if event.is_material_update else 0.0
    weight = (
        WEIGHTS["novelty"] * novelty
        + WEIGHTS["success"] * success
        + WEIGHTS["confidence"] * confidence
        + WEIGHTS["material"] * material
        + WEIGHTS["corroboration"] * corroboration
    )
    return weight * duplicate_penalty


def _increment(mode: str, event: TrackedEvent, corroboration: float, duplicate_penalty: float) -> float:
    if mode in {"raw_event_count", "deduped_event_count"}:
        return 1.0
    if mode == "weighted_presence":
        return (1.0 if event.program_id else 0.6) + (0.2 * corroboration)
    return _event_weight(event, corroboration, duplicate_penalty)


def aggregate_cells(grouped: dict[tuple[str, str], list[TrackedEvent]], mode: str, duplicate_map: dict[str, str]) -> dict[tuple[str, str], HeatmapCell]:
    cells: dict[tuple[str, str], HeatmapCell] = {}
    for (row, col), events in grouped.items():
        raw_count = 0
        weighted = 0.0
        programs: set[str] = set()
        event_ids: list[str] = []
        novelty_scores: list[float] = []
        success_scores: list[float] = []
        confidence_scores: list[float] = []
        compounds = Counter()
        targets = Counter()
        indications = Counter()
        corroboration = min(len({e.source for e in events}) / 3.0, 1.0)

        for event in events:
            raw_count += 1
            penalty = 0.25 if event.event_id in duplicate_map else 1.0
            weighted += _increment(mode, event, corroboration, penalty)
            if event.program_id:
                programs.add(event.program_id)
            event_ids.append(event.event_id)
            if event.novelty_score is not None:
                novelty_scores.append(event.novelty_score)
            if event.success_score is not None:
                success_scores.append(event.success_score)
            if event.confidence is not None:
                confidence_scores.append(event.confidence)
            compounds.update(event.compound_names)
            targets.update(event.targets)
            indications.update(event.indications)

        value = weighted if mode in {"weighted_presence", "weighted_signal"} else float(raw_count)
        cells[(row, col)] = HeatmapCell(
            row_key=row,
            col_key=col,
            value=value,
            raw_count=raw_count,
            weighted_count=round(weighted, 4),
            program_count=len(programs),
            event_count=len(event_ids),
            avg_novelty_score=(sum(novelty_scores) / len(novelty_scores)) if novelty_scores else None,
            avg_success_score=(sum(success_scores) / len(success_scores)) if success_scores else None,
            avg_confidence=(sum(confidence_scores) / len(confidence_scores)) if confidence_scores else None,
            top_compounds=[name for name, _ in compounds.most_common(3)] or None,
            top_targets=[name for name, _ in targets.most_common(3)] or None,
            top_indications=[name for name, _ in indications.most_common(3)] or None,
            supporting_event_ids=event_ids,
        )
    return cells


def _rank_axis(cells: dict[tuple[str, str], HeatmapCell], axis: int) -> list[tuple[str, float]]:
    totals = defaultdict(float)
    for (r, c), cell in cells.items():
        totals[r if axis == 0 else c] += cell.value
    return sorted(totals.items(), key=lambda x: x[1], reverse=True)


def trim_other(cells: dict[tuple[str, str], HeatmapCell], top_rows: int | None, top_cols: int | None) -> dict[tuple[str, str], HeatmapCell]:
    # Keep top-N by aggregate weight; merge tail buckets into Other.
    row_keep = {k for k, _ in _rank_axis(cells, 0)[:top_rows]} if top_rows else {k for k, _ in _rank_axis(cells, 0)}
    col_keep = {k for k, _ in _rank_axis(cells, 1)[:top_cols]} if top_cols else {k for k, _ in _rank_axis(cells, 1)}

    merged: dict[tuple[str, str], HeatmapCell] = {}
    for (row, col), cell in cells.items():
        rr = row if row in row_keep else "Other"
        cc = col if col in col_keep else "Other"
        key = (rr, cc)
        if key not in merged:
            merged[key] = cell.model_copy(deep=True)
            merged[key].row_key = rr
            merged[key].col_key = cc
            continue
        m = merged[key]
        m.value += cell.value
        m.raw_count += cell.raw_count
        m.weighted_count += cell.weighted_count
        m.program_count = (m.program_count or 0) + (cell.program_count or 0)
        m.event_count = (m.event_count or 0) + (cell.event_count or 0)
        m.supporting_event_ids = list(set(m.supporting_event_ids + cell.supporting_event_ids))
    return merged


def build_matrix(matrix_type: str, cells: dict[tuple[str, str], HeatmapCell], mode: str) -> HeatmapMatrix:
    row_label, col_label = MATRIX_META[matrix_type]
    rows = sorted({c.row_key for c in cells.values()})
    cols = sorted({c.col_key for c in cells.values()})
    if matrix_type == "company_phase":
        idx = {name: i for i, name in enumerate(PHASE_ORDER)}
        cols = sorted(cols, key=lambda x: idx.get(x, 999))

    row_totals = defaultdict(float)
    col_totals = defaultdict(float)
    for cell in cells.values():
        row_totals[cell.row_key] += cell.value
        col_totals[cell.col_key] += cell.value

    vals = [c.value for c in cells.values()] or [0.0]
    return HeatmapMatrix(
        matrix_type=matrix_type,
        row_label=row_label,
        col_label=col_label,
        rows=rows,
        cols=cols,
        cells=list(cells.values()),
        row_totals=dict(row_totals),
        col_totals=dict(col_totals),
        global_max=max(vals),
        global_min=min(vals),
        normalization_mode="none",
        count_mode=mode,
        legend={"description": "Higher values indicate denser competitive activity."},
    )


def detect_clusters(cells: list[HeatmapCell], events: list[TrackedEvent]) -> list[LandscapeCluster]:
    clusters: list[LandscapeCluster] = []
    if not cells:
        return clusters

    ordered = sorted(cells, key=lambda c: c.value, reverse=True)
    top = ordered[: max(1, int(0.2 * len(ordered)))]

    # Crowded: high value + multi-program support.
    for i, cell in enumerate([c for c in top if (c.program_count or 0) >= 2][:3], start=1):
        clusters.append(
            LandscapeCluster(
                cluster_id=f"crowded-{i}",
                label=f"{cell.row_key} x {cell.col_key}",
                cluster_type="crowded_area",
                summary=f"{cell.row_key} x {cell.col_key} is crowded with repeated multi-program activity.",
                row_keys=[cell.row_key],
                col_keys=[cell.col_key],
                supporting_event_ids=cell.supporting_event_ids,
            )
        )

    # Sparse: low but non-zero cells.
    for i, cell in enumerate([c for c in sorted(cells, key=lambda c: c.value) if c.value > 0][:2], start=1):
        clusters.append(
            LandscapeCluster(
                cluster_id=f"sparse-{i}",
                label=f"{cell.row_key} x {cell.col_key}",
                cluster_type="sparse_area",
                summary=f"{cell.row_key} x {cell.col_key} is sparse but non-zero.",
                row_keys=[cell.row_key],
                col_keys=[cell.col_key],
                supporting_event_ids=cell.supporting_event_ids,
            )
        )

    # Emerging: >=2 recent events in same cell within ~2 weeks.
    latest = max((e.published_datetime() for e in events if e.published_datetime()), default=None)
    if latest:
        recent_cutoff = latest - timedelta(days=14)
        recent_ids = {e.event_id for e in events if e.published_datetime() and e.published_datetime() >= recent_cutoff}
        for cell in ordered:
            rec = [eid for eid in cell.supporting_event_ids if eid in recent_ids]
            if len(rec) >= 2:
                clusters.append(
                    LandscapeCluster(
                        cluster_id="emerging-1",
                        label=f"{cell.row_key} x {cell.col_key}",
                        cluster_type="emerging_area",
                        summary=f"{cell.row_key} x {cell.col_key} shows recent activity acceleration.",
                        row_keys=[cell.row_key],
                        col_keys=[cell.col_key],
                        supporting_event_ids=rec,
                    )
                )
                break

    return clusters


def summarize(watchlist: WatchlistContext, matrix: HeatmapMatrix, clusters: list[LandscapeCluster]) -> HeatmapSummary:
    row_rank = sorted(matrix.row_totals.items(), key=lambda x: x[1], reverse=True)
    col_rank = sorted(matrix.col_totals.items(), key=lambda x: x[1], reverse=True)
    top_rows = ", ".join([k for k, _ in row_rank[:2]]) or "no dominant entities"
    top_cols = ", ".join([k for k, _ in col_rank[:2]]) or "no dominant segments"

    crowded = [c.label for c in clusters if c.cluster_type == "crowded_area"]
    sparse = [c.label for c in clusters if c.cluster_type == "sparse_area"]
    emerging = [c.label for c in clusters if c.cluster_type == "emerging_area"]

    return HeatmapSummary(
        headline=f"Activity in {watchlist.name} is concentrated around {top_rows} across {top_cols}.",
        key_observations=[
            f"Top {matrix.row_label.lower()} contributors: {top_rows}.",
            f"Most active {matrix.col_label.lower()} segments: {top_cols}.",
        ],
        crowded_areas=crowded,
        sparse_areas=sparse,
        emerging_areas=emerging,
        top_companies=[{"name": k, "value": v} for k, v in row_rank[:5]] if matrix.row_label == "Company" else [],
        top_targets=[{"name": k, "value": v} for k, v in row_rank[:5]] if matrix.row_label == "Target" else [],
        top_indications=[{"name": k, "value": v} for k, v in col_rank[:5] if matrix.col_label == "Indication"],
    )


def build_preview(matrix: HeatmapMatrix, summary: HeatmapSummary) -> HeatmapPreview:
    lookup = {(c.row_key, c.col_key): c for c in matrix.cells}
    grid: list[list[float]] = []
    tooltip: dict[str, dict[str, Any]] = {}
    for row in matrix.rows:
        r: list[float] = []
        for col in matrix.cols:
            cell = lookup.get((row, col))
            value = round(cell.value, 4) if cell else 0.0
            r.append(value)
            if cell:
                tooltip[f"{row}::{col}"] = {
                    "raw_count": cell.raw_count,
                    "program_count": cell.program_count,
                    "avg_novelty_score": cell.avg_novelty_score,
                    "avg_success_score": cell.avg_success_score,
                    "supporting_event_ids": cell.supporting_event_ids,
                }
        grid.append(r)

    return HeatmapPreview(
        rows=matrix.rows,
        cols=matrix.cols,
        grid=grid,
        tooltip_map=tooltip,
        ranking_summaries={
            "rows": [{"name": k, "value": v} for k, v in sorted(matrix.row_totals.items(), key=lambda x: x[1], reverse=True)[:5]],
            "cols": [{"name": k, "value": v} for k, v in sorted(matrix.col_totals.items(), key=lambda x: x[1], reverse=True)[:5]],
        },
        summary=summary,
    )


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def generate_heatmap(request: HeatmapRequest) -> HeatmapResponse:
    # 1) normalize + filter by window + filter by relevance
    start = _parse_iso(request.window_start)
    end = _parse_iso(request.window_end)
    normalized = [normalize_event(e.model_copy(deep=True)) for e in request.events]

    windowed = []
    for e in normalized:
        dt = e.published_datetime()
        if start and dt and dt < start:
            continue
        if end and dt and dt > end:
            continue
        if relevance_score(e, request.watchlist) < 0.05:
            continue
        windowed.append(e)

    # 2) dedupe handling
    deduped, duplicate_map = dedupe_events(windowed)
    events = deduped if request.count_mode == "deduped_event_count" else windowed

    # 3) group into matrix keys
    grouped: dict[tuple[str, str], list[TrackedEvent]] = defaultdict(list)
    for event in events:
        for key in project_keys(event, request.matrix_type):
            grouped[key].append(event)

    # 4) aggregate values
    mode = request.count_mode or "weighted_presence"
    cells = aggregate_cells(grouped, mode, duplicate_map)

    # 5) apply top-N tail grouping
    cells = trim_other(cells, request.top_n_rows, request.top_n_cols)

    # 6) optional min score threshold
    if request.min_cell_score is not None:
        cells = {k: c for k, c in cells.items() if c.value >= request.min_cell_score}

    # 7) final matrix + clusters + summary + compact preview
    matrix = build_matrix(request.matrix_type, cells, mode)
    clusters = detect_clusters(matrix.cells, events)
    summary = summarize(request.watchlist, matrix, clusters)
    preview = build_preview(matrix, summary)

    warnings = []
    if duplicate_map and request.count_mode != "deduped_event_count":
        warnings.append(f"Suppressed {len(duplicate_map)} duplicate or near-duplicate events.")

    return HeatmapResponse(
        watchlist_id=request.watchlist.watchlist_id,
        matrix=matrix,
        summary=summary,
        clusters=clusters,
        warnings=warnings,
        preview=preview,
    )


def preview_heatmap(request: HeatmapRequest) -> HeatmapPreview:
    return generate_heatmap(request).preview


# ---------- FastAPI Router ----------
router = APIRouter(prefix="/landscape", tags=["landscape"])


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/heatmap", response_model=HeatmapResponse)
def heatmap(request: HeatmapRequest) -> HeatmapResponse:
    return generate_heatmap(request)


@router.post("/heatmap/preview", response_model=HeatmapPreview)
def heatmap_preview(request: HeatmapRequest) -> HeatmapPreview:
    return preview_heatmap(request)

def main():
  from fastapi import FastAPI

  from landscape_heatmap import router as landscape_router

  app = FastAPI(title="Bio x AI Competitive Intelligence")
  app.include_router(landscape_router)

if __name__ == "__main__":
  main()
