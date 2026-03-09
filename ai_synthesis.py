"""
ai_synthesis.py — LLM-powered Synthesis Layer (Features 9–12)

Features:
  9.  "Why it matters"       — 2–3 sentence strategic commentary per program, grounded in sources
  10. Hypothesis generator   — "Company X filed patents + started Ph1 → next move is…"
  11. Cross-source correlation — Link preprint → patent → trial into unified program timelines
  12. Competitive gap analysis — "No one is in this target × indication combo; here's why notable"

Design:
  - All 4 features are backed by the Anthropic API (claude-sonnet-4-20250514).
  - Each function degrades gracefully to deterministic fallbacks if ANTHROPIC_API_KEY is unset.
  - Structured JSON is requested from the model; plain-text fallback if parsing fails.
  - Batching: up to 8 programs or 20 events per API call to control cost.
  - The deterministic _correlate_events() in pipeline.py runs first; Claude enriches + re-ranks.

Setup:
  export ANTHROPIC_API_KEY="sk-ant-..."

Usage (standalone):
  python ai_synthesis.py "KRAS G12C"
  python ai_synthesis.py "KRAS G12C" --no-fetch          # use saved runs
  python ai_synthesis.py "KRAS G12C" --feature 9 10 11 12
"""

from __future__ import annotations

import json
import os
import sys
import re
import argparse
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Optional

# ── local imports ───────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from pipeline import (
    TrackedEvent, ProgramTimeline,
    _correlate_events, _dedup_events, _events_from_run, load_run_files,
    run_pipeline, RUNS_DIR, _safe_query,
)

# ── Anthropic client ─────────────────────────────────────────────────────────

def _get_api_key() -> Optional[str]:
    return os.environ.get("ANTHROPIC_API_KEY", "").strip() or None


def _call_claude(
    system: str,
    user: str,
    max_tokens: int = 1500,
    expect_json: bool = True,
) -> Optional[str]:
    """
    Single Anthropic API call.  Returns raw text content or None on failure.
    Uses urllib (stdlib) so no httpx/requests dependency needed.
    """
    import urllib.request, urllib.error

    api_key = _get_api_key()
    if not api_key:
        return None

    payload = json.dumps({
        "model": "claude-sonnet-4-20250514",
        "max_tokens": max_tokens,
        "system": system,
        "messages": [{"role": "user", "content": user}],
    }).encode()

    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=payload,
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            body = json.loads(resp.read())
            return body["content"][0]["text"].strip()
    except urllib.error.HTTPError as e:
        print(f"  [Claude API] HTTP {e.code}: {e.read()[:200].decode()}", file=sys.stderr)
        return None
    except Exception as e:
        print(f"  [Claude API] Error: {e}", file=sys.stderr)
        return None


def _parse_json_response(text: str) -> Optional[list | dict]:
    """Extract JSON from Claude's response, stripping markdown fences."""
    text = re.sub(r"```(?:json)?|```", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find the first [ or { block
        for start_char, end_char in [("[", "]"), ("{", "}")]:
            start = text.find(start_char)
            end   = text.rfind(end_char)
            if start != -1 and end > start:
                try:
                    return json.loads(text[start:end+1])
                except json.JSONDecodeError:
                    pass
        return None


# ── Shared context builder ───────────────────────────────────────────────────

def _timeline_context(tl: ProgramTimeline, max_events: int = 6) -> dict:
    """Serialise a ProgramTimeline into a compact dict for prompts."""
    return {
        "program_id":    tl.program_id,
        "label":         tl.label,
        "companies":     tl.companies[:4],
        "compounds":     tl.compounds[:4],
        "targets":       tl.targets[:4],
        "indications":   tl.indications[:4],
        "current_phase": tl.current_phase,
        "confidence":    tl.confidence,
        "sources":       sorted({ev.source for ev in tl.events}),
        "event_count":   len(tl.events),
        "events": [
            {
                "source":     ev.source,
                "event_type": ev.event_type,
                "title":      ev.title[:120],
                "date":       ev.published_at,
                "companies":  ev.company_names[:2],
                "targets":    ev.targets[:3],
                "phase":      ev.trial_phase,
                "novelty":    ev.novelty_score,
                "success":    ev.success_score,
                "summary":    (ev.summary or "")[:200],
            }
            for ev in sorted(tl.events, key=lambda e: e.published_at or "")[-max_events:]
        ],
    }


def _landscape_context(events: list[TrackedEvent]) -> dict:
    """Build a high-level landscape summary for gap analysis prompts."""
    from collections import Counter, defaultdict
    targets     = Counter(t for ev in events for t in ev.targets)
    indications = Counter(i for ev in events for i in ev.indications)
    companies   = Counter(c for ev in events for c in ev.company_names)

    # target × indication coverage
    ti_coverage: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    for ev in events:
        for t in ev.targets:
            for i in ev.indications:
                ti_coverage[t][i].add(ev.source)

    # Phase coverage per target
    phase_coverage: dict[str, list] = defaultdict(list)
    for ev in events:
        if ev.trial_phase:
            for t in ev.targets:
                phase_coverage[t].append(ev.trial_phase)

    return {
        "top_targets":     [{"name": k, "count": v} for k, v in targets.most_common(10)],
        "top_indications": [{"name": k, "count": v} for k, v in indications.most_common(10)],
        "top_companies":   [{"name": k, "count": v} for k, v in companies.most_common(10)],
        "total_events":    len(events),
        "sources_active":  sorted({ev.source for ev in events}),
        "target_indication_matrix": {
            t: {i: sorted(srcs) for i, srcs in ind_dict.items()}
            for t, ind_dict in list(ti_coverage.items())[:15]
        },
        "phase_coverage_by_target": {
            t: list(set(phases)) for t, phases in list(phase_coverage.items())[:15]
        },
    }


# ══════════════════════════════════════════════════════════════════════════════
# Feature 9 — "Why it matters" explainer
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class WhyItMattersCard:
    program_id:  str
    label:       str
    commentary:  str          # LLM-generated 2–3 sentence strategic commentary
    confidence:  float
    sources_used: list[str]
    is_llm:      bool = True  # False = deterministic fallback


_WHY_SYSTEM = """You are a senior biotech competitive intelligence analyst.
Your task is to write 2–3 sentence strategic commentary on drug development programs.
Be specific, grounded, and concise. Avoid generic statements.
Focus on: competitive positioning, timeline implications, IP considerations, clinical risk.
Output ONLY a JSON array — no preamble, no markdown."""

_WHY_USER_TEMPLATE = """Given the following biotech programs extracted from PubMed, ClinicalTrials, patents, and preprints,
write 2–3 sentence "why it matters" strategic commentary for each one.

Programs:
{programs_json}

Return a JSON array, one object per program:
[
  {{
    "program_id": "<id>",
    "commentary": "<2-3 sentences of strategic insight>"
  }},
  ...
]

Be specific about competitive dynamics, clinical stage implications, and IP signals.
Ground each commentary in the actual events listed for that program."""


def why_it_matters_llm(
    timelines: list[ProgramTimeline],
    batch_size: int = 6,
) -> list[WhyItMattersCard]:
    """
    Feature 9 — LLM strategic commentary for each program timeline.
    Batches up to `batch_size` programs per API call.
    Falls back to deterministic commentary if no API key.
    """
    if not timelines:
        return []

    # Deterministic fallback (already in pipeline.py)
    def _fallback(tl: ProgramTimeline) -> WhyItMattersCard:
        from pipeline import _why_it_matters
        reasons = _why_it_matters(tl)
        return WhyItMattersCard(
            program_id=tl.program_id, label=tl.label,
            commentary=" ".join(reasons),
            confidence=tl.confidence,
            sources_used=sorted({ev.source for ev in tl.events}),
            is_llm=False,
        )

    if not _get_api_key():
        print("  [Feature 9] No ANTHROPIC_API_KEY — using deterministic fallback.")
        return [_fallback(tl) for tl in timelines]

    cards: list[WhyItMattersCard] = []

    for batch_start in range(0, len(timelines), batch_size):
        batch = timelines[batch_start : batch_start + batch_size]
        programs_json = json.dumps([_timeline_context(tl) for tl in batch], indent=2)

        raw = _call_claude(
            system=_WHY_SYSTEM,
            user=_WHY_USER_TEMPLATE.format(programs_json=programs_json),
            max_tokens=1200,
        )

        parsed = _parse_json_response(raw) if raw else None
        by_id = {item["program_id"]: item for item in (parsed or [])} if isinstance(parsed, list) else {}

        for tl in batch:
            llm_item = by_id.get(tl.program_id)
            if llm_item and llm_item.get("commentary"):
                cards.append(WhyItMattersCard(
                    program_id=tl.program_id,
                    label=tl.label,
                    commentary=llm_item["commentary"],
                    confidence=tl.confidence,
                    sources_used=sorted({ev.source for ev in tl.events}),
                    is_llm=True,
                ))
            else:
                cards.append(_fallback(tl))

    return cards


# ══════════════════════════════════════════════════════════════════════════════
# Feature 10 — Hypothesis Generator
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Hypothesis:
    program_id:  str
    label:       str
    hypothesis:  str          # "Given X, likely next move is Y because Z"
    evidence:    list[str]    # supporting signal bullet points
    confidence:  str          # "high" | "medium" | "speculative"
    is_llm:      bool = True


_HYPO_SYSTEM = """You are a biotech competitive intelligence strategist.
Given evidence about a drug development program (patents, trials, publications),
generate a single forward-looking hypothesis about the company's likely next move.
Format: "Given [evidence], [company] will likely [predicted action] because [strategic rationale]."
Be specific and falsifiable. Output ONLY a JSON array."""

_HYPO_USER_TEMPLATE = """Based on these biotech programs' recent signals, generate one hypothesis per program
predicting the company's most likely next strategic move.

Programs:
{programs_json}

Return a JSON array:
[
  {{
    "program_id": "<id>",
    "hypothesis": "Given [specific evidence], [company] will likely [predicted action] because [rationale].",
    "evidence": ["signal 1", "signal 2", "signal 3"],
    "confidence": "high|medium|speculative"
  }},
  ...
]

Examples of good hypotheses:
- "Given Amgen filed 3 KRAS G12C patents in Q4 and initiated Phase 2, they will likely seek a combination trial with pembrolizumab in H1 2025 because IO combinations are now standard-of-care for NSCLC."
- "Given Mirati's Phase 3 data readout and concurrent IND for next-gen KRAS inhibitor, they are likely preparing a label expansion strategy targeting pancreatic cancer."

Base hypotheses only on the events listed. Distinguish between high confidence (multiple corroborating sources) and speculative (single source)."""


def generate_hypotheses_llm(
    timelines: list[ProgramTimeline],
    batch_size: int = 5,
) -> list[Hypothesis]:
    """
    Feature 10 — Predict likely next moves for each tracked program.
    """
    if not timelines:
        return []

    def _fallback(tl: ProgramTimeline) -> Hypothesis:
        sources = sorted({ev.source for ev in tl.events})
        phase = tl.current_phase or "preclinical"
        next_phase = {"Phase 1": "Phase 2", "Phase 2": "Phase 3", "Phase 3": "NDA/BLA filing"}.get(phase, "IND filing")
        hyp = (
            f"Given {len(tl.events)} signal(s) across {', '.join(sources)}, "
            f"{', '.join(tl.companies[:2]) or 'this program'} will likely advance toward "
            f"{next_phase} for {', '.join(tl.indications[:2]) or 'the tracked indication'} "
            f"based on current trajectory."
        )
        return Hypothesis(
            program_id=tl.program_id, label=tl.label,
            hypothesis=hyp, evidence=[ev.title[:80] for ev in tl.events[:3]],
            confidence="speculative", is_llm=False,
        )

    if not _get_api_key():
        print("  [Feature 10] No ANTHROPIC_API_KEY — using deterministic fallback.")
        return [_fallback(tl) for tl in timelines]

    hypotheses: list[Hypothesis] = []

    for batch_start in range(0, len(timelines), batch_size):
        batch = timelines[batch_start : batch_start + batch_size]
        programs_json = json.dumps([_timeline_context(tl) for tl in batch], indent=2)

        raw = _call_claude(
            system=_HYPO_SYSTEM,
            user=_HYPO_USER_TEMPLATE.format(programs_json=programs_json),
            max_tokens=1400,
        )

        parsed = _parse_json_response(raw) if raw else None
        by_id = {item["program_id"]: item for item in (parsed or [])} if isinstance(parsed, list) else {}

        for tl in batch:
            llm_item = by_id.get(tl.program_id)
            if llm_item and llm_item.get("hypothesis"):
                hypotheses.append(Hypothesis(
                    program_id=tl.program_id,
                    label=tl.label,
                    hypothesis=llm_item["hypothesis"],
                    evidence=llm_item.get("evidence", [])[:4],
                    confidence=llm_item.get("confidence", "medium"),
                    is_llm=True,
                ))
            else:
                hypotheses.append(_fallback(tl))

    return hypotheses


# ══════════════════════════════════════════════════════════════════════════════
# Feature 11 — Cross-Source Correlation
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class CorrelatedTimeline:
    timeline_id:   str
    label:         str
    companies:     list[str]
    compounds:     list[str]
    targets:       list[str]
    indications:   list[str]
    current_phase: Optional[str]
    event_ids:     list[str]
    source_chain:  list[str]   # e.g. ["preprint → patent", "patent → trial"]
    link_reasoning: str        # LLM explanation of why these events are one program
    confidence:    float
    is_llm:        bool = True


_CORR_SYSTEM = """You are a biotech intelligence expert who links drug development signals across sources.
Your task: given groups of events (publications, patents, trials), determine which ones
form a unified program timeline and explain the causal/temporal chain.
Output ONLY a JSON array. Be conservative — only link events with clear shared biology or entity overlap."""

_CORR_USER_TEMPLATE = """These event groups were clustered by shared targets/companies.
For each group, confirm whether the events form a coherent program timeline,
identify the source chain (e.g. "preprint → patent filing → trial registration"),
and explain the link in 1–2 sentences.

Event groups:
{groups_json}

Return a JSON array:
[
  {{
    "timeline_id": "<program_id>",
    "confirmed": true/false,
    "source_chain": ["preprint (2023-06)", "patent (2023-11)", "Phase 1 trial (2024-02)"],
    "link_reasoning": "1-2 sentences explaining why these events represent one program"
  }},
  ...
]

Only set confirmed=true if there is clear evidence of a unified program (shared compound, target, or company across ≥2 sources)."""


def correlate_cross_source_llm(
    events: list[TrackedEvent],
) -> list[CorrelatedTimeline]:
    """
    Feature 11 — Build unified program timelines from multi-source signals,
    with LLM confirmation and causal chain explanation.
    """
    # Step 1: deterministic grouping (already in pipeline.py)
    raw_timelines = _correlate_events(events)

    # Only send multi-source groups to Claude — single-source is unambiguous
    multi_source = [tl for tl in raw_timelines if len({ev.source for ev in tl.events}) >= 2]
    single_source = [tl for tl in raw_timelines if len({ev.source for ev in tl.events}) < 2]

    def _to_correlated(tl: ProgramTimeline, reasoning: str = "", chain: list = None, is_llm: bool = False) -> CorrelatedTimeline:
        if not reasoning:
            sources = sorted({ev.source for ev in tl.events})
            reasoning = f"Grouped by shared target/company across {', '.join(sources)}."
        return CorrelatedTimeline(
            timeline_id=tl.program_id, label=tl.label,
            companies=tl.companies, compounds=tl.compounds,
            targets=tl.targets, indications=tl.indications,
            current_phase=tl.current_phase,
            event_ids=[ev.event_id for ev in tl.events],
            source_chain=chain or sorted({ev.source for ev in tl.events}),
            link_reasoning=reasoning,
            confidence=tl.confidence,
            is_llm=is_llm,
        )

    # Pass single-source directly
    result = [_to_correlated(tl) for tl in single_source]

    if not multi_source:
        return result

    if not _get_api_key():
        print("  [Feature 11] No ANTHROPIC_API_KEY — using deterministic grouping.")
        return result + [_to_correlated(tl) for tl in multi_source]

    # Build compact groups for Claude
    groups = []
    for tl in multi_source[:12]:  # cap at 12 to stay within context
        ctx = _timeline_context(tl)
        groups.append({
            "program_id":  tl.program_id,
            "label":       tl.label,
            "companies":   tl.companies[:3],
            "targets":     tl.targets[:3],
            "indications": tl.indications[:3],
            "events": [
                {
                    "source":     ev.source,
                    "event_type": ev.event_type,
                    "title":      ev.title[:100],
                    "date":       ev.published_at,
                }
                for ev in sorted(tl.events, key=lambda e: e.published_at or "")
            ],
        })

    raw = _call_claude(
        system=_CORR_SYSTEM,
        user=_CORR_USER_TEMPLATE.format(groups_json=json.dumps(groups, indent=2)),
        max_tokens=1600,
    )

    parsed = _parse_json_response(raw) if raw else None
    by_id = {item["timeline_id"]: item for item in (parsed or [])} if isinstance(parsed, list) else {}

    for tl in multi_source:
        llm_item = by_id.get(tl.program_id)
        if llm_item and llm_item.get("confirmed") and llm_item.get("link_reasoning"):
            result.append(_to_correlated(
                tl,
                reasoning=llm_item["link_reasoning"],
                chain=llm_item.get("source_chain", []),
                is_llm=True,
            ))
        else:
            result.append(_to_correlated(tl))

    return sorted(result, key=lambda t: t.confidence, reverse=True)


# ══════════════════════════════════════════════════════════════════════════════
# Feature 12 — Competitive Gap Analysis
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class CompetitiveGap:
    gap_id:       str
    gap_type:     str          # "target_indication" | "phase_gap" | "modality_gap" | "company_absent"
    description:  str          # "No Phase 2 trials for KRAS G12C in pancreatic cancer"
    why_notable:  str          # LLM: strategic significance
    opportunity:  str          # LLM: what could be done to exploit this gap
    supporting_data: list[str] # data points that define the gap
    priority:     str          # "high" | "medium" | "low"
    is_llm:       bool = True


_GAP_SYSTEM = """You are a biotech competitive intelligence analyst specialising in pipeline gap analysis.
Given a landscape of drug development events, identify the most strategically significant gaps:
- Target × indication combinations with publications but no clinical trials
- Indications covered by preclinical data but no Phase 2+
- Targets heavily studied but with only one company
- Areas where patent filings exist but no IND has been filed

For each gap, explain why it is notable and what opportunity it represents.
Output ONLY a JSON array. Prioritise quality over quantity — return 3–6 high-quality gaps."""

_GAP_USER_TEMPLATE = """Analyse this biotech competitive landscape and identify the most notable strategic gaps.

Query: {query}
Landscape summary:
{landscape_json}

Return a JSON array of gaps:
[
  {{
    "gap_id": "gap_1",
    "gap_type": "target_indication|phase_gap|modality_gap|company_absent",
    "description": "Specific, factual description of what is absent (e.g. 'No Phase 2 trials for KRAS in pancreatic cancer despite 8 publications')",
    "why_notable": "1–2 sentences: strategic significance of this absence",
    "opportunity": "1 sentence: what a company could do to exploit this gap",
    "supporting_data": ["data point 1", "data point 2"],
    "priority": "high|medium|low"
  }},
  ...
]

Base your analysis only on the provided data. Be specific — cite actual target names, indications, company names, and counts."""


def competitive_gap_analysis_llm(
    query: str,
    events: list[TrackedEvent],
) -> list[CompetitiveGap]:
    """
    Feature 12 — Identify white-space opportunities and strategic gaps.
    """
    from collections import Counter, defaultdict

    # ── Always run deterministic gap detection ────────────────────────────
    det_gaps: list[CompetitiveGap] = []

    target_coverage: dict[str, set] = defaultdict(set)
    ind_coverage:    dict[str, set] = defaultdict(set)
    ti_sources:      dict[tuple, set] = defaultdict(set)

    for ev in events:
        for t in ev.targets:
            target_coverage[t].update(ev.company_names)
            for i in ev.indications:
                ti_sources[(t, i)].add(ev.source)
                ind_coverage[i].add(t)

    # Publications without trials
    pub_targets   = {t for ev in events if ev.source in ("pubmed","biorxiv") for t in ev.targets}
    trial_targets = {t for ev in events if ev.source == "clinicaltrials" for t in ev.targets}
    pub_only      = pub_targets - trial_targets

    for t in sorted(pub_only)[:3]:
        pub_count = sum(1 for ev in events if ev.source in ("pubmed","biorxiv") and t in ev.targets)
        det_gaps.append(CompetitiveGap(
            gap_id=f"det_pub_only_{t.lower()}",
            gap_type="phase_gap",
            description=f"{t}: {pub_count} publication(s) but no ClinicalTrials entry found",
            why_notable="Literature interest without clinical activity may signal emerging or unvalidated target.",
            opportunity=f"First-mover advantage available — IND filing in a validated indication for {t} could establish leadership.",
            supporting_data=[f"{pub_count} pubmed/biorxiv results for {t}"],
            priority="medium",
            is_llm=False,
        ))

    # Targets with only 1 company
    solo_targets = [(t, cos) for t, cos in target_coverage.items() if len(cos) == 1]
    for t, cos in sorted(solo_targets, key=lambda x: -len(ti_sources.get((x[0],), set())))[:2]:
        co = list(cos)[0] if cos else "unknown"
        det_gaps.append(CompetitiveGap(
            gap_id=f"det_solo_{t.lower()}",
            gap_type="company_absent",
            description=f"{t}: only {co} is actively tracked in this space",
            why_notable="Single-company target may be under-explored or proprietary.",
            opportunity=f"Entry into {t} by a second company could validate or challenge {co}'s position.",
            supporting_data=[f"Sole tracked company: {co}"],
            priority="low",
            is_llm=False,
        ))

    if not _get_api_key():
        print("  [Feature 12] No ANTHROPIC_API_KEY — using deterministic gap detection.")
        return det_gaps or [CompetitiveGap(
            gap_id="det_no_gaps", gap_type="target_indication",
            description="Insufficient data to identify specific gaps.",
            why_notable="More data needed.", opportunity="Run with more sources/days.",
            supporting_data=[], priority="low", is_llm=False,
        )]

    # ── LLM-powered gap analysis ───────────────────────────────────────────
    landscape = _landscape_context(events)

    raw = _call_claude(
        system=_GAP_SYSTEM,
        user=_GAP_USER_TEMPLATE.format(
            query=query,
            landscape_json=json.dumps(landscape, indent=2),
        ),
        max_tokens=1800,
    )

    parsed = _parse_json_response(raw) if raw else None
    llm_gaps: list[CompetitiveGap] = []

    if isinstance(parsed, list):
        for i, item in enumerate(parsed[:6]):
            if item.get("description"):
                llm_gaps.append(CompetitiveGap(
                    gap_id=item.get("gap_id", f"gap_{i+1}"),
                    gap_type=item.get("gap_type", "target_indication"),
                    description=item.get("description", ""),
                    why_notable=item.get("why_notable", ""),
                    opportunity=item.get("opportunity", ""),
                    supporting_data=item.get("supporting_data", [])[:4],
                    priority=item.get("priority", "medium"),
                    is_llm=True,
                ))

    # LLM gaps take priority; append deterministic ones not already covered
    covered = {g.description[:40].lower() for g in llm_gaps}
    for g in det_gaps:
        if g.description[:40].lower() not in covered:
            llm_gaps.append(g)

    priority_order = {"high": 0, "medium": 1, "low": 2}
    return sorted(llm_gaps, key=lambda g: priority_order.get(g.priority, 1))


# ══════════════════════════════════════════════════════════════════════════════
# RENDER: Formatted output for terminal / pipeline integration
# ══════════════════════════════════════════════════════════════════════════════

def render_ai_synthesis(
    query: str,
    timelines: list[ProgramTimeline],
    events: list[TrackedEvent],
    features: set[int],
) -> str:
    """
    Run requested AI synthesis features and return formatted report string.
    Called by pipeline.py's run_pipeline() when --ai-synthesis is passed.
    """
    lines = [
        "═" * 68,
        f"  AI SYNTHESIS REPORT — {query}",
        f"  Model  : claude-sonnet-4-20250514",
        f"  API key: {'✓ set' if _get_api_key() else '✗ not set (deterministic fallback)'}",
        f"  Date   : {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "═" * 68,
    ]

    sep = "\n" + "─" * 68 + "\n"

    # ── Feature 11: Cross-source correlation (run first — feeds 9 & 10) ───
    if 11 in features:
        lines.append(f"\n{sep}🔗 FEATURE 11 — CROSS-SOURCE CORRELATION\n")
        print("  [Feature 11] Correlating events across sources…", flush=True)
        corr_timelines = correlate_cross_source_llm(events)
        multi = [t for t in corr_timelines if len(t.source_chain) >= 2]
        lines.append(f"  {len(corr_timelines)} program timelines identified  "
                     f"({len(multi)} multi-source)")
        for i, tl in enumerate(corr_timelines[:8], 1):
            chain_str = " → ".join(tl.source_chain) if tl.source_chain else "single source"
            llm_badge = "🤖" if tl.is_llm else "📐"
            lines.append(f"\n  {i}. {llm_badge} {tl.label}  (conf={tl.confidence:.2f})")
            lines.append(f"     Chain    : {chain_str}")
            lines.append(f"     Reasoning: {tl.link_reasoning}")
        # Use LLM-correlated timelines for features 9 & 10 if available
        if corr_timelines:
            # Rebuild ProgramTimeline objects from CorrelatedTimeline for downstream use
            ev_by_id = {ev.event_id: ev for ev in events}
            enriched_timelines = []
            for ct in corr_timelines:
                ct_events = [ev_by_id[eid] for eid in ct.event_ids if eid in ev_by_id]
                enriched_timelines.append(ProgramTimeline(
                    program_id=ct.timeline_id, label=ct.label,
                    companies=ct.companies, compounds=ct.compounds,
                    targets=ct.targets, indications=ct.indications,
                    current_phase=ct.current_phase, events=ct_events,
                    confidence=ct.confidence, summary=ct.link_reasoning,
                ))
            timelines = enriched_timelines

    # ── Feature 9: Why it matters ──────────────────────────────────────────
    if 9 in features:
        lines.append(f"\n{sep}💡 FEATURE 9 — WHY IT MATTERS\n")
        print("  [Feature 9] Generating strategic commentary…", flush=True)
        cards = why_it_matters_llm(timelines[:8])
        for card in cards:
            badge = "🤖" if card.is_llm else "📐"
            lines.append(f"  {badge} {card.label}  (conf={card.confidence:.2f})")
            lines.append(f"     {card.commentary}")
            lines.append(f"     Sources: {', '.join(card.sources_used)}\n")

    # ── Feature 10: Hypotheses ─────────────────────────────────────────────
    if 10 in features:
        lines.append(f"\n{sep}🔮 FEATURE 10 — HYPOTHESIS GENERATOR\n")
        print("  [Feature 10] Generating forward-looking hypotheses…", flush=True)
        hypotheses = generate_hypotheses_llm(timelines[:6])
        conf_emoji = {"high": "🔴", "medium": "🟡", "speculative": "🟢"}
        for hyp in hypotheses:
            badge = "🤖" if hyp.is_llm else "📐"
            emoji = conf_emoji.get(hyp.confidence, "⚪")
            lines.append(f"  {badge} {emoji} [{hyp.confidence.upper()}]  {hyp.label}")
            lines.append(f"     {hyp.hypothesis}")
            if hyp.evidence:
                lines.append(f"     Evidence:")
                for e in hyp.evidence[:3]:
                    lines.append(f"       • {e[:90]}")
            lines.append("")

    # ── Feature 12: Competitive gaps ──────────────────────────────────────
    if 12 in features:
        lines.append(f"\n{sep}🕳️  FEATURE 12 — COMPETITIVE GAP ANALYSIS\n")
        print("  [Feature 12] Identifying strategic gaps…", flush=True)
        gaps = competitive_gap_analysis_llm(query, events)
        priority_emoji = {"high": "🔴", "medium": "🟡", "low": "🟢"}
        for gap in gaps:
            badge = "🤖" if gap.is_llm else "📐"
            emoji = priority_emoji.get(gap.priority, "⚪")
            lines.append(f"  {badge} {emoji} [{gap.priority.upper()}]  {gap.gap_type.replace('_',' ').title()}")
            lines.append(f"     Gap        : {gap.description}")
            lines.append(f"     Why notable: {gap.why_notable}")
            lines.append(f"     Opportunity: {gap.opportunity}")
            if gap.supporting_data:
                lines.append(f"     Data       : {' | '.join(gap.supporting_data[:3])}")
            lines.append("")

    lines += [
        "═" * 68,
        "  🤖 = LLM-generated   📐 = deterministic fallback",
        "═" * 68,
    ]
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# CLI — standalone or called from pipeline.py
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="AI Synthesis Layer — Features 9–12",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python ai_synthesis.py "KRAS G12C"                    # all 4 features
  python ai_synthesis.py "KRAS G12C" --feature 9 12     # why-it-matters + gaps only
  python ai_synthesis.py "KRAS G12C" --no-fetch         # use saved runs
  python ai_synthesis.py "KRAS G12C" --max 20 --days 180

Set your API key first:
  export ANTHROPIC_API_KEY="sk-ant-..."
        """,
    )
    parser.add_argument("query",         help='e.g. "KRAS G12C"')
    parser.add_argument("--feature",     type=int, nargs="+", choices=[9, 10, 11, 12],
                        help="Features to run (default: all 4)")
    parser.add_argument("--no-fetch",    action="store_true",
                        help="Skip fetch; use latest saved run")
    parser.add_argument("--max",         type=int, default=10)
    parser.add_argument("--days",        type=int, default=90)
    parser.add_argument("--runs-dir",    default=RUNS_DIR)
    args = parser.parse_args()

    features = set(args.feature) if args.feature else {9, 10, 11, 12}
    runs_dir = args.runs_dir

    # ── Fetch if needed ────────────────────────────────────────────────────
    if not args.no_fetch:
        print(f"\nRunning pipeline fetch for '{args.query}'…")
        run_pipeline(
            query=args.query,
            max_per_source=args.max,
            days_back=args.days,
            fetch=True,
            report_delta=False, report_heatmap=False,
            report_trends=False, report_synthesis=False,
            report_all=False,
            runs_dir=runs_dir,
        )

    # ── Load latest run ────────────────────────────────────────────────────
    runs = load_run_files(args.query, runs_dir)
    if not runs:
        print(f"⚠️  No saved runs for '{args.query}'. Run without --no-fetch first.")
        sys.exit(1)

    events = _dedup_events(_events_from_run(runs[-1]))
    if not events:
        print("⚠️  No events in latest run.")
        sys.exit(1)

    # ── Run deterministic correlation first ────────────────────────────────
    timelines = _correlate_events(events)
    print(f"\n  {len(events)} events → {len(timelines)} program timelines")
    print(f"  Features requested: {sorted(features)}\n")

    # ── Render AI synthesis ────────────────────────────────────────────────
    report = render_ai_synthesis(args.query, timelines, events, features)
    print(report)
