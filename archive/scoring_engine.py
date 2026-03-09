"""
Bio x AI Paper Scoring API (single-file MVP)

What this file does:
- Exposes FastAPI routes for paper scoring (`/score/paper`, `/score/papers/batch`) and `/health`.
- Computes two independent scores per paper:
  - novelty_score: how strategically new/differentiated the paper looks
  - success_score: how credible/rigorous/influential the paper looks
- Uses deterministic rules only (no LLM dependency).
- Returns component breakdowns, feature details, plain-language explanations, confidence, and warnings.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field


# -------------------------------
# Input / output data contracts
# -------------------------------


class PaperEntities(BaseModel):
    companies: list[str] = Field(default_factory=list)
    compounds: list[str] = Field(default_factory=list)
    targets: list[str] = Field(default_factory=list)
    moas: list[str] = Field(default_factory=list)
    indications: list[str] = Field(default_factory=list)
    trial_phase: str | None = None
    modality: str | None = None
    assays: list[str] = Field(default_factory=list)
    readouts: list[str] = Field(default_factory=list)


class TopicClusterStats(BaseModel):
    mean_citations_per_month: float | None = None
    std_citations_per_month: float | None = None
    median_citations_per_month: float | None = None
    document_count: int | None = None


class HistoryContext(BaseModel):
    is_first_seen: bool | None = None
    num_prior_similar_docs: int | None = None
    num_prior_same_company_docs: int | None = None
    num_prior_same_target_indication_docs: int | None = None


class PaperScoringInput(BaseModel):
    document_id: str
    title: str
    abstract: str | None = None
    full_text: str | None = None
    publication_date: date | None = None
    citation_count: int | None = None
    journal_name: str | None = None
    journal_impact_factor: float | None = None
    authors: list[str] = Field(default_factory=list)
    affiliations: list[str] = Field(default_factory=list)
    entities: PaperEntities = Field(default_factory=PaperEntities)
    topic_cluster_id: str | None = None
    topic_cluster_stats: TopicClusterStats | None = None
    history_context: HistoryContext | None = None


class PaperScore(BaseModel):
    document_id: str
    novelty_score: float
    success_score: float
    confidence: float
    novelty_explanation: list[str]
    success_explanation: list[str]
    novelty_features: dict[str, Any]
    success_features: dict[str, Any]
    warnings: list[str]


class NoveltyComponents(BaseModel):
    originality: float
    significance: float
    competitive_gap_signal: float
    new_entity_combination: float
    first_seen_bonus: float
    incremental_penalty: float


class SuccessComponents(BaseModel):
    scientific_rigor: float
    methodological_soundness: float
    relevance_scope_fit: float
    clear_communication: float
    ethics_transparency: float
    impact_normalized: float
    author_authority: float
    structural_completeness: float


class PaperScoreBreakdown(BaseModel):
    document_id: str
    novelty_components: NoveltyComponents
    success_components: SuccessComponents


class PaperScoreResponse(BaseModel):
    score: PaperScore
    breakdown: PaperScoreBreakdown


# -------------------------------
# Tunable scoring weights
# -------------------------------


@dataclass(frozen=True)
class NoveltyWeights:
    originality: float = 0.24
    significance: float = 0.20
    competitive_gap_signal: float = 0.18
    new_entity_combination: float = 0.18
    first_seen_bonus: float = 0.10
    incremental_penalty: float = 0.10


@dataclass(frozen=True)
class SuccessWeights:
    scientific_rigor: float = 0.18
    methodological_soundness: float = 0.18
    relevance_scope_fit: float = 0.10
    clear_communication: float = 0.10
    ethics_transparency: float = 0.10
    impact_normalized: float = 0.18
    author_authority: float = 0.08
    structural_completeness: float = 0.08


@dataclass(frozen=True)
class ImpactWeights:
    citation_velocity: float = 0.45
    total_citations: float = 0.20
    topic_relative: float = 0.20
    recent_momentum: float = 0.10
    venue_signal: float = 0.05


NOVELTY_WEIGHTS = NoveltyWeights()
SUCCESS_WEIGHTS = SuccessWeights()
IMPACT_WEIGHTS = ImpactWeights()


# -------------------------------
# Helpers
# -------------------------------


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _months_since_publication(publication_date: date | None) -> int:
    if publication_date is None:
        return 12
    today = date.today()
    months = (today.year - publication_date.year) * 12 + (today.month - publication_date.month)
    return max(1, months)


def _scale_log(value: float, cap: float) -> float:
    return _clamp(math.log1p(max(0.0, value)) / math.log1p(cap))


def _pattern_score(text: str, patterns: list[str], max_hits: int = 3) -> float:
    hits = sum(1 for p in patterns if re.search(p, text))
    return _clamp(hits / max_hits)


def _presence_ratio(text: str, patterns: list[str]) -> float:
    hits = sum(1 for p in patterns if re.search(p, text))
    return _clamp(hits / max(1, len(patterns)))


def _redistributed_weighted_score(values: dict[str, float | None], weights: dict[str, float]) -> float:
    """Redistribute missing signal weights proportionally over available signals."""
    available = {k: v for k, v in values.items() if v is not None}
    if not available:
        return 0.0
    available_weight_sum = sum(weights[k] for k in available)
    if available_weight_sum <= 0:
        return 0.0
    return sum((weights[k] / available_weight_sum) * float(available[k]) for k in available)


# -------------------------------
# Structural completeness
# -------------------------------


_SECTION_PATTERNS = {
    "introduction": [r"\bintroduction\b", r"\bbackground\b"],
    "methods": [r"\bmethods?\b", r"\bmaterials? and methods?\b", r"\bmethodology\b"],
    "results_discussion": [r"\bresults?\b", r"\bdiscussion\b", r"\bresults? and discussion\b"],
    "conclusion": [r"\bconclusions?\b", r"\bsummary\b"],
    "references": [r"\breferences\b", r"\bbibliography\b"],
}


def detect_sections(paper: PaperScoringInput) -> dict[str, bool]:
    text = (paper.full_text or "").lower()
    sections = {
        "abstract": bool((paper.abstract or "").strip()),
        "introduction": False,
        "methods": False,
        "results_discussion": False,
        "conclusion": False,
        "references": False,
    }
    if text:
        for key, patterns in _SECTION_PATTERNS.items():
            sections[key] = any(re.search(pattern, text) for pattern in patterns)
    return sections


def structural_completeness_score(sections: dict[str, bool]) -> float:
    section_weights = {
        "abstract": 0.2,
        "introduction": 0.15,
        "methods": 0.2,
        "results_discussion": 0.2,
        "conclusion": 0.15,
        "references": 0.1,
    }
    return _clamp(sum(section_weights[k] for k, present in sections.items() if present))


# -------------------------------
# Impact normalization
# -------------------------------


def compute_impact_normalized(paper: PaperScoringInput) -> tuple[float, dict[str, float], list[str]]:
    warnings: list[str] = []
    age_months = _months_since_publication(paper.publication_date)

    # Citation-missing path: keep scoring via remaining signals and redistribute weight.
    if paper.citation_count is None:
        warnings.append("Citation data is missing; impact is estimated from available non-citation signals.")
        topic_relative = 0.5 if paper.topic_cluster_stats else None
        venue_signal = _clamp((paper.journal_impact_factor or 0.0) / 25.0) if paper.journal_impact_factor else None

        impact = _redistributed_weighted_score(
            {
                "citation_velocity": None,
                "total_citations": None,
                "topic_relative": topic_relative,
                "recent_momentum": None,
                "venue_signal": venue_signal,
            },
            {
                "citation_velocity": IMPACT_WEIGHTS.citation_velocity,
                "total_citations": IMPACT_WEIGHTS.total_citations,
                "topic_relative": IMPACT_WEIGHTS.topic_relative,
                "recent_momentum": IMPACT_WEIGHTS.recent_momentum,
                "venue_signal": IMPACT_WEIGHTS.venue_signal,
            },
        )
        if impact == 0.0:
            warnings.append("No impact signals are available; impact_normalized defaults to 0.")

        return (
            _clamp(impact),
            {
                "paper_age_months": float(age_months),
                "citations_per_month": 0.0,
                "scaled_log_citations_per_month": 0.0,
                "scaled_log_total_citations": 0.0,
                "topic_relative_score": topic_relative or 0.0,
                "recent_high_velocity_bonus": 0.0,
                "venue_signal": venue_signal or 0.0,
            },
            warnings,
        )

    citation_count = paper.citation_count
    cpm = citation_count / age_months
    velocity_scaled = _scale_log(cpm, cap=30.0)
    total_scaled = _scale_log(float(citation_count), cap=5000.0)

    topic_relative: float | None = None
    median = paper.topic_cluster_stats.median_citations_per_month if paper.topic_cluster_stats else None
    std = paper.topic_cluster_stats.std_citations_per_month if paper.topic_cluster_stats else None
    mean = paper.topic_cluster_stats.mean_citations_per_month if paper.topic_cluster_stats else None

    if mean is not None and std and std > 0:
        topic_relative = _clamp(0.5 + 0.2 * ((cpm - mean) / std))
    elif median is not None and median > 0:
        topic_relative = _clamp(math.log1p(cpm / median) / math.log1p(4.0))

    momentum = 0.0
    if age_months <= 12:
        if median is not None and median > 0 and cpm >= median:
            momentum = _clamp((cpm - median) / (median + 1.0))
        elif cpm >= 1.5:
            momentum = _clamp((cpm - 1.5) / 4.0)

    venue_signal = _clamp((paper.journal_impact_factor or 0.0) / 25.0) if paper.journal_impact_factor else None

    impact = _redistributed_weighted_score(
        {
            "citation_velocity": velocity_scaled,
            "total_citations": total_scaled,
            "topic_relative": topic_relative,
            "recent_momentum": momentum,
            "venue_signal": venue_signal,
        },
        {
            "citation_velocity": IMPACT_WEIGHTS.citation_velocity,
            "total_citations": IMPACT_WEIGHTS.total_citations,
            "topic_relative": IMPACT_WEIGHTS.topic_relative,
            "recent_momentum": IMPACT_WEIGHTS.recent_momentum,
            "venue_signal": IMPACT_WEIGHTS.venue_signal,
        },
    )

    # Very recent papers get a small protective floor to avoid raw-count bias.
    if age_months <= 2:
        impact = max(impact, 0.3 + 0.02 * (venue_signal or 0.0))

    return (
        _clamp(impact),
        {
            "paper_age_months": float(age_months),
            "citations_per_month": cpm,
            "scaled_log_citations_per_month": velocity_scaled,
            "scaled_log_total_citations": total_scaled,
            "topic_relative_score": topic_relative or 0.0,
            "recent_high_velocity_bonus": momentum,
            "venue_signal": venue_signal or 0.0,
        },
        warnings,
    )


# -------------------------------
# Novelty + success scoring
# -------------------------------


NOVELTY_PATTERNS = [
    r"\bfirst report\b",
    r"\bfirst demonstration\b",
    r"\bnovel\b",
    r"\bpreviously unreported\b",
    r"\bnew class\b",
    r"\bunprecedented\b",
]

SIGNIFICANCE_PATTERNS = [
    r"\bunmet need\b",
    r"\bmeaningful\b",
    r"\bsubstantial\b",
    r"\bbreakthrough\b",
    r"\bmajor advance\b",
]

INCREMENTAL_PATTERNS = [
    r"\breview\b",
    r"\bmini-review\b",
    r"\bupdate\b",
    r"\bfollow-up\b",
    r"\bconfirmatory\b",
]


def compute_novelty_components(paper: PaperScoringInput) -> tuple[dict[str, float], float]:
    text = f"{paper.title} {paper.abstract or ''} {paper.full_text or ''}".lower()
    history = paper.history_context
    entities = paper.entities

    originality = _pattern_score(text, NOVELTY_PATTERNS)
    significance = _clamp(0.2 + 0.5 * _pattern_score(text, SIGNIFICANCE_PATTERNS) + (0.1 if entities.indications and entities.targets else 0.0))

    same_ti = history.num_prior_same_target_indication_docs if history else None
    if same_ti is None:
        competitive_gap_signal = 0.5
    elif same_ti == 0:
        competitive_gap_signal = 0.95
    else:
        competitive_gap_signal = _clamp(1.0 / (1.0 + same_ti / 3.0))

    combination_signals = 0
    if entities.targets and entities.indications:
        combination_signals += 1
    if entities.compounds and entities.targets:
        combination_signals += 1
    if entities.modality and entities.targets:
        combination_signals += 1
    if entities.assays and entities.readouts:
        combination_signals += 1
    new_entity_combination = _clamp(combination_signals / 4.0)

    first_seen_bonus = 0.0
    if history:
        if history.is_first_seen is True:
            first_seen_bonus += 0.6
        if (history.num_prior_same_company_docs or 0) == 0 and entities.companies:
            first_seen_bonus += 0.2
        if (history.num_prior_same_target_indication_docs or 0) == 0 and entities.targets and entities.indications:
            first_seen_bonus += 0.2
    first_seen_bonus = _clamp(first_seen_bonus)

    incremental_penalty = _pattern_score(text, INCREMENTAL_PATTERNS)
    if history and (history.num_prior_similar_docs or 0) > 0:
        incremental_penalty = _clamp(incremental_penalty + min(0.5, (history.num_prior_similar_docs or 0) / 10.0))

    novelty_score = _clamp(
        NOVELTY_WEIGHTS.originality * originality
        + NOVELTY_WEIGHTS.significance * significance
        + NOVELTY_WEIGHTS.competitive_gap_signal * competitive_gap_signal
        + NOVELTY_WEIGHTS.new_entity_combination * new_entity_combination
        + NOVELTY_WEIGHTS.first_seen_bonus * first_seen_bonus
        - NOVELTY_WEIGHTS.incremental_penalty * incremental_penalty
    )

    components = {
        "originality": originality,
        "significance": significance,
        "competitive_gap_signal": competitive_gap_signal,
        "new_entity_combination": new_entity_combination,
        "first_seen_bonus": first_seen_bonus,
        "incremental_penalty": incremental_penalty,
    }
    return components, novelty_score


def compute_success_components(paper: PaperScoringInput) -> tuple[dict[str, float], float, dict[str, float], dict[str, bool], list[str]]:
    text = f"{paper.title} {paper.abstract or ''} {paper.full_text or ''}".lower()

    rigor_patterns = [r"\bwe (show|demonstrate|found)\b", r"\bdata suggest\b", r"\bconsistent with\b"]
    overclaim_patterns = [r"\bproves\b", r"\bcure\b", r"\bdefinitive\b"]
    scientific_rigor = _clamp(0.35 + 0.5 * _presence_ratio(text, rigor_patterns) - 0.25 * _presence_ratio(text, overclaim_patterns))

    method_patterns = [r"\bmethod\b", r"\bprotocol\b", r"\bcontrol\b", r"\breplicat", r"\blimitation\b"]
    methodological_soundness = _clamp(0.15 + 0.85 * _presence_ratio(text, method_patterns))

    entity_hits = sum(
        [
            1 if paper.entities.targets else 0,
            1 if paper.entities.indications else 0,
            1 if paper.entities.moas else 0,
            1 if (paper.entities.assays or paper.entities.readouts) else 0,
        ]
    )
    relevance_scope_fit = _clamp(entity_hits / 4.0)

    communication_patterns = [r"\bobjective\b", r"\bresults\b", r"\bconclusion\b", r"\btherefore\b"]
    clear_communication = _clamp(0.2 + 0.8 * _presence_ratio(text, communication_patterns))

    ethics_patterns = [
        r"\bethics\b",
        r"\binstitutional review board\b",
        r"\bconsent\b",
        r"\bdata availability\b",
        r"\bconflict of interest\b",
        r"\blimitation\b",
    ]
    ethics_transparency = _clamp(0.1 + 0.9 * _presence_ratio(text, ethics_patterns))

    impact_normalized, impact_features, impact_warnings = compute_impact_normalized(paper)

    authority = 0.35
    if paper.history_context:
        authority += min(0.35, (paper.history_context.num_prior_same_company_docs or 0) / 20.0)
        authority += min(0.3, (paper.history_context.num_prior_similar_docs or 0) / 30.0)
    author_authority = _clamp(authority)

    sections = detect_sections(paper)
    structural_completeness = structural_completeness_score(sections)

    success_score = _clamp(
        SUCCESS_WEIGHTS.scientific_rigor * scientific_rigor
        + SUCCESS_WEIGHTS.methodological_soundness * methodological_soundness
        + SUCCESS_WEIGHTS.relevance_scope_fit * relevance_scope_fit
        + SUCCESS_WEIGHTS.clear_communication * clear_communication
        + SUCCESS_WEIGHTS.ethics_transparency * ethics_transparency
        + SUCCESS_WEIGHTS.impact_normalized * impact_normalized
        + SUCCESS_WEIGHTS.author_authority * author_authority
        + SUCCESS_WEIGHTS.structural_completeness * structural_completeness
    )

    components = {
        "scientific_rigor": scientific_rigor,
        "methodological_soundness": methodological_soundness,
        "relevance_scope_fit": relevance_scope_fit,
        "clear_communication": clear_communication,
        "ethics_transparency": ethics_transparency,
        "impact_normalized": impact_normalized,
        "author_authority": author_authority,
        "structural_completeness": structural_completeness,
    }
    return components, success_score, impact_features, sections, impact_warnings


# -------------------------------
# Explanations + confidence
# -------------------------------


def novelty_explanations(components: dict[str, float]) -> list[str]:
    reasons: list[str] = []
    if components["competitive_gap_signal"] > 0.75:
        reasons.append("Sparse target-indication landscape suggests strategic differentiation.")
    if components["new_entity_combination"] >= 0.75:
        reasons.append("Multiple new entity combinations are present (target/indication/compound/modality/assay-readout).")
    if components["first_seen_bonus"] > 0.5:
        reasons.append("History context indicates first-seen behavior in this tracked space.")
    if components["incremental_penalty"] > 0.45:
        reasons.append("Novelty is reduced by incremental/repetitive framing signals.")
    if components["originality"] > 0.5:
        reasons.append("Language indicates original contribution (e.g., first report/previously unreported).")
    if not reasons:
        reasons.append("Novelty is moderate with mixed originality and overlap signals.")
    return reasons


def success_explanations(components: dict[str, float], impact_features: dict[str, float], sections: dict[str, bool]) -> list[str]:
    reasons: list[str] = []
    if components["methodological_soundness"] > 0.65:
        reasons.append("Methods/control/limitation signals support methodological robustness.")
    if impact_features["paper_age_months"] <= 12 and impact_features["citations_per_month"] > 0:
        reasons.append("Impact uses age-normalized citation velocity, not only raw citation totals.")
    if components["impact_normalized"] > 0.65:
        reasons.append("Age-normalized impact is strong after velocity/total/topic/momentum integration.")
    if components["ethics_transparency"] < 0.35:
        reasons.append("Limited transparency/ethics signals reduce success confidence.")
    if sections.get("methods") and sections.get("results_discussion"):
        reasons.append("Structural completeness is stronger with methods and results/discussion sections present.")
    missing_sections = [k for k, v in sections.items() if not v]
    if missing_sections:
        reasons.append(f"Missing sections ({', '.join(missing_sections)}) reduce structural confidence.")
    return reasons


def confidence_score(warnings: list[str], paper: PaperScoringInput, sections: dict[str, bool]) -> float:
    confidence = 0.9
    if paper.abstract is None:
        confidence -= 0.15
    if paper.full_text is None:
        confidence -= 0.15
    if not sections.get("methods"):
        confidence -= 0.1
    confidence -= 0.08 * len(warnings)
    return _clamp(confidence, 0.1, 1.0)


# -------------------------------
# API and route handlers
# -------------------------------


app = FastAPI(title="Bio x AI Competitive Intelligence Scoring API")


def score_single_paper(paper: PaperScoringInput) -> PaperScoreResponse:
    novelty_components, novelty_score = compute_novelty_components(paper)
    success_components, success_score, impact_features, sections, warnings = compute_success_components(paper)

    response_score = PaperScore(
        document_id=paper.document_id,
        novelty_score=novelty_score,
        success_score=success_score,
        confidence=confidence_score(warnings, paper, sections),
        novelty_explanation=novelty_explanations(novelty_components),
        success_explanation=success_explanations(success_components, impact_features, sections),
        novelty_features=novelty_components,
        success_features={**success_components, "impact_details": impact_features, "detected_sections": sections},
        warnings=warnings,
    )

    breakdown = PaperScoreBreakdown(
        document_id=paper.document_id,
        novelty_components=NoveltyComponents(**novelty_components),
        success_components=SuccessComponents(**success_components),
    )
    return PaperScoreResponse(score=response_score, breakdown=breakdown)


@app.post("/score/paper", response_model=PaperScoreResponse)
def score_paper(paper: PaperScoringInput) -> PaperScoreResponse:
    return score_single_paper(paper)


@app.post("/score/papers/batch", response_model=list[PaperScoreResponse])
def score_papers_batch(papers: list[PaperScoringInput]) -> list[PaperScoreResponse]:
    return [score_single_paper(paper) for paper in papers]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
