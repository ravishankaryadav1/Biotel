"""
intel_streamlit_app.py — Production Streamlit UI for the Competitive Intelligence Pipeline.

Run:
    streamlit run intel_streamlit_app.py

Requires pipeline.py, ai_synthesis.py, tamarind_intel.py, watchlist.py,
and entity_extractor.py in the same directory.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from datetime import datetime
from typing import Optional

import streamlit as st

# ── Path setup ─────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Pipeline imports ───────────────────────────────────────────────────────────
_IMPORT_ERROR: Optional[str] = None
_AI_FUNCS_OK = False
_AI_SCIENTIST_OK = False
_AIS_TAMARIND = None
try:
    from pipeline import (
        run_watchlist,
        annotate_results,
        adapt_all,
        score_events,
        save_events,
        load_run_files,
        weekly_delta_report,
        landscape_heatmap,
        trend_inflection_alerts,
        synthesis_report,
        _correlate_events,
        _dedup_events,
        _events_from_run,
        TrackedEvent,
        ProgramTimeline,
        RUNS_DIR,
    )
    from ai_synthesis import render_ai_synthesis
    try:
        from ai_synthesis import (
            why_it_matters_llm,
            generate_hypotheses_llm,
            correlate_cross_source_llm,
            competitive_gap_analysis_llm,
        )
        _AI_FUNCS_OK = True
    except ImportError:
        _AI_FUNCS_OK = False
    from tamarind_intel import run_tamarind_intel, check_and_interpret_jobs

    # Optional AI Scientist imports
    try:
        from ai_scientist_structural import (
            extract_candidate_targets,
            choose_primary_protein_target,
            resolve_gene_to_protein_if_needed,
            search_public_structures,
            extract_known_hits_from_report,
            submit_external_analysis_job,
            download_external_results,
            parse_external_candidates,
            rank_returned_candidates,
            _ti as _AIS_TAMARIND,
        )
        _AI_SCIENTIST_OK = True
    except ImportError:
        _AI_SCIENTIST_OK = False
        _AIS_TAMARIND = None

    _IMPORTS_OK = True
except ImportError as _ie:
    _IMPORT_ERROR = str(_ie)
    _IMPORTS_OK = False
    RUNS_DIR = "./runs"
    _AIS_TAMARIND = None
    _AI_SCIENTIST_OK = False


# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG  (must be first Streamlit call)
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Comp Intel Workbench",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# CSS
# ══════════════════════════════════════════════════════════════════════════════

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Syne:wght@400;600;700;800&display=swap');

      /* ── Global ──────────────────────────────────── */
      html, body, [class*="css"] { font-family: 'Syne', sans-serif; }

      /* ── Hero banner ─────────────────────────────── */
      .hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 55%, #0e7490 100%);
        border-radius: 16px;
        padding: 1.25rem 1.6rem;
        color: #e2e8f0;
        margin-bottom: 1.1rem;
        box-shadow: 0 8px 32px rgba(2,6,23,0.32);
        position: relative;
        overflow: hidden;
      }
      .hero::before {
        content: '';
        position: absolute; inset: 0;
        background: radial-gradient(ellipse at 80% 50%, rgba(6,182,212,0.18) 0%, transparent 65%);
        pointer-events: none;
      }
      .hero h2 { margin: 0 0 0.3rem 0; font-weight: 800; font-size: 1.55rem; letter-spacing: -0.03em; }
      .hero .sub { opacity: 0.85; font-size: 0.92rem; font-family: 'JetBrains Mono', monospace; margin-bottom: 0.55rem; }

      /* ── Chips ───────────────────────────────────── */
      .chip {
        display: inline-block;
        background: rgba(15, 23, 42, 0.7);
        border: 1px solid rgba(148, 163, 184, 0.3);
        color: #e2e8f0; border-radius: 999px;
        padding: 0.22rem 0.65rem; margin: 0.12rem 0.18rem;
        font-size: 0.8rem; font-family: 'JetBrains Mono', monospace;
      }
      .chip-green { border-color: rgba(34,197,94,0.5); color: #86efac; }
      .chip-amber { border-color: rgba(245,158,11,0.5); color: #fcd34d; }
      .chip-red   { border-color: rgba(239,68,68,0.5);  color: #fca5a5; }

      /* ── Badges ──────────────────────────────────── */
      .badge-ok   { color: #22c55e; font-weight: 700; font-size: 0.88rem; }
      .badge-warn { color: #f59e0b; font-weight: 700; font-size: 0.88rem; }
      .badge-err  { color: #ef4444; font-weight: 700; font-size: 0.88rem; }

      /* ── Monospace output ────────────────────────── */
      .mono-output {
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.8rem !important;
        white-space: pre-wrap; line-height: 1.6;
      }

      /* ── Metric cards ────────────────────────────── */
      [data-testid="stMetricValue"] { font-family: 'Syne', sans-serif; font-weight: 700; }

      /* ── Sidebar sections ────────────────────────── */
      .sidebar-label {
        font-size: 0.75rem; font-weight: 600; letter-spacing: 0.08em;
        text-transform: uppercase; color: #94a3b8; margin: 0.6rem 0 0.15rem 0;
      }

      /* ── Run history table ───────────────────────── */
      .run-count { font-size: 0.82rem; color: #64748b; margin-top: 0.4rem; }

      /* ── Section divider ─────────────────────────── */
      .section-sep {
        border: none; border-top: 1px solid rgba(148,163,184,0.2);
        margin: 1.1rem 0;
      }

      /* ── Structural pending table ────────────────── */
      .pending-row-COMPLETED { color: #22c55e; }
      .pending-row-RUNNING   { color: #f59e0b; }
      .pending-row-QUEUED    { color: #94a3b8; }
      .pending-row-FAILED    { color: #ef4444; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE INIT
# ══════════════════════════════════════════════════════════════════════════════

_defaults: dict = {
    "last_events": [],
    "last_run_at": None,
    "delta_output": "",
    "heatmap_output": "",
    "trends_output": "",
    "synthesis_output": "",
    "ai_synthesis_output": "",
    "tamarind_submit_output": "",
    "tamarind_poll_output": "",
    "active_query": "",
    "active_runs_dir": RUNS_DIR,
    "agent_report": None,
    "intel_report_md": "",
    # AI Scientist state
    "ai_scientist_submit": None,
    "ai_scientist_poll": None,
    "ai_scientist_job_name": None,
    # AI feature toggles
    "ai_feat_9": True,
    "ai_feat_10": True,
    "ai_feat_11": True,
    "ai_feat_12": True,
}
for _k, _v in _defaults.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("### Intel Workbench")
    st.markdown("---")

    # ── 1. Query & Sources ─────────────────────────────────────────────────
    # with st.expander("Query & Sources", expanded=True):
    #     query = st.text_input("Target / program query", value="KRAS G12C", key="query_input")
    #     sources = st.multiselect(
    #         "Sources",
    #         ["pubmed", "biorxiv", "clinicaltrials", "patents"],
    #         default=["pubmed", "biorxiv", "clinicaltrials", "patents"],
    #     )
    #     max_per = st.slider("Max results per source", 5, 50, 10)
    #     days_back = st.slider("Days lookback", 30, 365, 90)
    #     runs_dir = "./runs"

    # # Clear outputs when query changes
    # if query != st.session_state["active_query"]:
    #     for k in ["last_events", "last_run_at", "delta_output", "heatmap_output",
    #               "trends_output", "synthesis_output", "ai_synthesis_output",
    #               "tamarind_submit_output", "tamarind_poll_output", "agent_report",
    #               "intel_report_md"]:
    #         st.session_state[k] = _defaults[k]
    #     st.session_state["active_query"] = query
    #     st.session_state["active_runs_dir"] = runs_dir

    # Set default values for sidebar (not used anymore)
    query = "KRAS G12C"
    sources = ["pubmed", "biorxiv", "clinicaltrials", "patents"]
    max_per = 10
    days_back = 90
    runs_dir = "./runs"

    # ── 2. API Keys ────────────────────────────────────────────────────────
    with st.expander("API Keys", expanded=False):
        def _key_badge(env_var: str) -> str:
            return (
                '<span class="badge-ok">set</span>'
                if os.environ.get(env_var, "").strip()
                else '<span class="badge-err">not set</span>'
            )

        anthropic_key = st.text_input(
            "ANTHROPIC_API_KEY", type="password",
            value=os.environ.get("ANTHROPIC_API_KEY", ""),
            help="Required for Features 9–12 (AI synthesis)"
        )
        if anthropic_key:
            os.environ["ANTHROPIC_API_KEY"] = anthropic_key
        st.markdown(f"Claude API: {_key_badge('ANTHROPIC_API_KEY')}", unsafe_allow_html=True)

        st.markdown("")

        tamarind_key = st.text_input(
            "TAMARIND_API_KEY", type="password",
            value=os.environ.get("TAMARIND_API_KEY", ""),
            help="Required for Features 17–20 (structural biology)"
        )
        if tamarind_key:
            os.environ["TAMARIND_API_KEY"] = tamarind_key
        st.markdown(f"Tamarind API: {_key_badge('TAMARIND_API_KEY')}", unsafe_allow_html=True)

        st.markdown("")

        serpapi_key = st.text_input(
            "SERPAPI_KEY", type="password",
            value=os.environ.get("SERPAPI_KEY", ""),
            help="Required for patents source"
        )
        if serpapi_key:
            os.environ["SERPAPI_KEY"] = serpapi_key
        st.markdown(f"SerpApi: {_key_badge('SERPAPI_KEY')}", unsafe_allow_html=True)

    # ── 3. Structural Features ─────────────────────────────────────────────
    # with st.expander("Structural Features (Tamarind)", expanded=False):
    #     feat17 = st.checkbox("17 · AlphaFold — target structure", value=True)
    #     feat18 = st.checkbox("18 · DiffDock — molecule benchmarking", value=True)
    #     feat19 = st.checkbox("19 · RFdiffusion — de novo gap fill", value=True)
    #     feat20 = st.checkbox("20 · ThermoMPNN — selectivity risk", value=True)
    #     gap_text = st.text_input("Gap description (Feature 19)", placeholder="KRAS × Pancreatic Cancer")
    #     num_designs = st.slider("RFdiffusion designs", 1, 20, 5)

    # tamarind_features = {f for f, on in [(17, feat17), (18, feat18), (19, feat19), (20, feat20)] if on}
    tamarind_features = set()
    gap_text = ""
    num_designs = 5


# ══════════════════════════════════════════════════════════════════════════════
# IMPORT ERROR GUARD
# ══════════════════════════════════════════════════════════════════════════════

if not _IMPORTS_OK:
    st.error(
        f"❌ Failed to import pipeline modules: **{_IMPORT_ERROR}**\n\n"
        "Make sure `pipeline.py`, `ai_synthesis.py`, `tamarind_intel.py`, "
        "`watchlist.py`, and `entity_extractor.py` are all in the same directory as this file."
    )
    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _safe_query(q: str) -> str:
    """Filesystem-safe version of query string."""
    import re
    return re.sub(r"[^a-zA-Z0-9_\-]", "_", q)


def _load_runs() -> list[dict]:
    try:
        return load_run_files(query, runs_dir)
    except Exception:
        return []


def _get_events_from_state_or_disk() -> list:
    """Return last events from session state, or load latest run from disk."""
    if st.session_state["last_events"]:
        return st.session_state["last_events"]
    runs = _load_runs()
    if not runs:
        return []
    try:
        return list(_dedup_events(_events_from_run(runs[-1])))
    except Exception:
        return []


def _run_history_df(runs: list[dict]):
    """Build a compact dataframe of run history."""
    import pandas as pd
    rows = []
    for r in runs:
        evs = []
        try:
            evs = list(_events_from_run(r))
        except Exception:
            pass
        src_set = sorted({e.source for e in evs}) if evs else []
        nov_vals = [e.novelty_score for e in evs if e.novelty_score is not None]
        suc_vals = [e.success_score for e in evs if e.success_score is not None]
        rows.append({
            "Run Date": r.get("run_at", "?")[:16].replace("T", " "),
            "Events": len(evs),
            "Sources": ", ".join(src_set),
            "Avg Novelty": round(sum(nov_vals) / len(nov_vals), 3) if nov_vals else None,
            "Avg Success": round(sum(suc_vals) / len(suc_vals), 3) if suc_vals else None,
        })
    return pd.DataFrame(rows)


def _events_df(events: list):
    """Convert TrackedEvent list to a display dataframe."""
    import pandas as pd
    rows = []
    for ev in events:
        rows.append({
            "Source": ev.source,
            "Type": ev.event_type.replace("_", " "),
            "Title": (ev.title or "")[:70] + ("…" if len(ev.title or "") > 70 else ""),
            "URL": ev.url or "",
            "Companies": ", ".join(ev.company_names[:3]),
            "Targets": ", ".join(ev.targets[:3]),
            "Phase": ev.trial_phase or "",
            "Novelty": round(ev.novelty_score, 3) if ev.novelty_score is not None else None,
            "Success": round(ev.success_score, 3) if ev.success_score is not None else None,
            "Material": "yes" if ev.is_material_update else "",
            "_ev_idx": events.index(ev),
        })
    return pd.DataFrame(rows)


def _pending_jobs_df(query: str, runs_dir: str):
    """Load tamarind pending.json and return a dataframe."""
    import pandas as pd
    path = os.path.join(runs_dir, _safe_query(query), "tamarind", "pending.json")
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        with open(path) as f:
            pending = json.load(f)
        rows = []
        for j in pending:
            rows.append({
                "Job Name": j.get("job_name", ""),
                "Type": j.get("job_type", ""),
                "Feature": j.get("feature", ""),
                "Status": j.get("status", "QUEUED"),
                "Submitted": j.get("submitted_at", "")[:16].replace("T", " ") if j.get("submitted_at") else "",
            })
        return pd.DataFrame(rows)
    except Exception:
        return pd.DataFrame()


# ══════════════════════════════════════════════════════════════════════════════
# AI SCIENTIST HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _ai_scientist_submit_phase(query: str, events: list) -> dict:
    """Run AI Scientist submit phase: resolve target, find structure, submit job."""
    import traceback
    
    trace_log = []
    def trace(msg: str):
        trace_log.append(msg)
        print(f"[AI_SCIENTIST] {msg}")
    
    trace(f"Starting submit phase with query='{query}', events={len(events)}")
    
    if not _AI_SCIENTIST_OK:
        raise RuntimeError("AI Scientist not available - ai_scientist_structural.py not found")

    # Build report dict from events
    report = {
        "query": query,
        "program_timelines": [{
            "targets": list({t for ev in events for t in (ev.targets or [])}),
            "compounds": list({c for ev in events for c in (ev.compound_names or [])}),
            "label": query,
            "events": [{
                "targets": list(ev.targets or []),
                "title": ev.title or "",
                "compounds": list(ev.compound_names or []),
                "compound_names": list(ev.compound_names or [])
            } for ev in events]
        }]
    }
    trace(f"Built report: targets={report['program_timelines'][0]['targets']}")

    # Extract candidate targets
    candidates = extract_candidate_targets(report)
    trace(f"Extracted candidates: {candidates}")
    if not candidates:
        raise RuntimeError(f"No protein targets found in events. Trace: {'; '.join(trace_log)}")

    # Choose primary target
    primary_target, reason = choose_primary_protein_target(candidates, query)
    trace(f"Primary target: {primary_target}, reason: {reason}")
    if not primary_target:
        primary_target = "Unknown target"

    # Resolve to UniProt
    resolved = resolve_gene_to_protein_if_needed(primary_target)
    uniprot_id = resolved.get("uniprot_id", "")
    protein_name = resolved.get("selected_target_name", primary_target)
    trace(f"Resolved: uniprot_id={uniprot_id}, protein_name={protein_name}")

    # Search for structure
    structure_info = search_public_structures(protein_name, uniprot_id)
    pdb_id = structure_info.get("structure_id", "")
    structure_source = structure_info.get("structure_source", "unknown")
    trace(f"Structure: found={structure_info.get('structure_found')}, id={pdb_id}, source={structure_source}")

    # Extract known compounds from report
    known_hits = extract_known_hits_from_report(report)
    trace(f"Known hits: {known_hits}")

    # Download PDB file if we have a structure ID
    pdb_file_path = None
    if pdb_id:
        import tempfile
        temp_dir = tempfile.gettempdir()
        # Clean PDB ID - RCSB uses 4-character IDs
        clean_pdb = pdb_id.upper().split('_')[0] if '_' in pdb_id else pdb_id.upper()
        pdb_file_path = os.path.join(temp_dir, f"{clean_pdb}.pdb")
        trace(f"Attempting PDB download: {clean_pdb} -> {pdb_file_path}")
        
        # Try downloading from RCSB (multiple URL formats)
        urls_to_try = [
            f"https://files.rcsb.org/download/{clean_pdb}.pdb",
            f"https://files.rcsb.org/download/{clean_pdb.lower()}.pdb",
        ]
        
        for url in urls_to_try:
            try:
                import urllib.request
                trace(f"Trying URL: {url}")
                with urllib.request.urlopen(url, timeout=30) as resp:
                    data = resp.read()
                    with open(pdb_file_path, "wb") as f:
                        f.write(data)
                trace(f"PDB download successful: {len(data)} bytes from {url}")
                break
            except Exception as e:
                trace(f"URL failed: {url} - {type(e).__name__}: {e}")
                continue
        else:
            # Try RCSB Data API to get PDB file directly
            trace(f"Trying RCSB Data API for {clean_pdb}")
            data_api_url = f"https://data.rcsb.org/rest/v1/core/entry/{clean_pdb}"
            try:
                with urllib.request.urlopen(data_api_url, timeout=30) as resp:
                    entry_data = json.loads(resp.read())
                # Get download URL from entry data
                rcsb_info = entry_data.get("rcsb_download_files", {})
                pdb_url = rcsb_info.get("pdb") if isinstance(rcsb_info, dict) else None
                if not pdb_url:
                    # Construct standard URL
                    pdb_url = f"https://files.rcsb.org/download/{clean_pdb}.pdb"
                trace(f"Downloading PDB from: {pdb_url}")
                with urllib.request.urlopen(pdb_url, timeout=30) as resp:
                    data = resp.read()
                    with open(pdb_file_path, "wb") as f:
                        f.write(data)
                trace(f"RCSB Data API PDB download successful: {len(data)} bytes")
            except Exception as e:
                trace(f"RCSB Data API failed: {type(e).__name__}: {e}")
                # Fallback to AlphaFold
                if uniprot_id:
                    trace(f"Trying AlphaFold structure for {uniprot_id}")
                    af_url = f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}"
                    try:
                        with urllib.request.urlopen(af_url, timeout=30) as resp:
                            af_data = json.loads(resp.read())
                        if isinstance(af_data, list) and af_data:
                            pdb_url = af_data[0].get("pdbUrl")
                            if pdb_url:
                                trace(f"Downloading AlphaFold PDB from: {pdb_url}")
                                with urllib.request.urlopen(pdb_url, timeout=30) as resp:
                                    data = resp.read()
                                    with open(pdb_file_path, "wb") as f:
                                        f.write(data)
                                trace(f"AlphaFold PDB download successful: {len(data)} bytes")
                    except Exception as e2:
                        trace(f"AlphaFold also failed: {type(e2).__name__}: {e2}")
                        pdb_file_path = None
    
    if not pdb_file_path:
        raise RuntimeError(f"Could not download PDB file for {pdb_id}. Trace: {'; '.join(trace_log)}")

    # Build resolved_target with relative PDB filename for Tamarind API
    import os
    pdb_filename = os.path.basename(pdb_file_path) if pdb_file_path else None
    resolved_target = {
        "selected_target_name": protein_name,
        "target_type": resolved.get("target_type", "protein"),
        "structure_found": structure_info.get("structure_found", False),
        "structure_id": pdb_id,
        "structure_source": structure_source,
        "sequence": structure_info.get("sequence", ""),
        "pdb_file_path": pdb_filename,  # Use relative filename for Tamarind
        "notes": list(resolved.get("notes", [])) + list(structure_info.get("notes", [])),
    }

    # Submit job - FORCE RFdiffusion for de novo binder design
    job_type = "rfdiffusion"  # Force RFdiffusion, don't use env var
    trace(f"Submitting job: type={job_type}")
    
    try:
        job_result, submit_warnings = submit_external_analysis_job(
            query=query,
            resolved_target=resolved_target,
            known_hits=known_hits,
            job_type=job_type,
        )
        trace(f"Job result: {job_result}")
        trace(f"Submit warnings: {submit_warnings}")
        trace(f"Job submitted: job_name={job_result.get('job_name')}, submitted={job_result.get('submitted')}, reason={job_result.get('reason')}")
        
        if not job_result.get('submitted'):
            trace(f"SUBMISSION FAILED: reason={job_result.get('reason')}")
    except Exception as e:
        trace(f"Job submission FAILED with exception: {e}\n{traceback.format_exc()}")
        raise RuntimeError(f"Job submission failed: {e}. Trace: {'; '.join(trace_log)}")

    return {
        "resolved_target": resolved_target,
        "job_submission": job_result,
        "candidates": candidates,
        "known_hits": known_hits,
        "submit_warnings": submit_warnings,
        "trace_log": trace_log,
    }


def _ai_scientist_poll_phase(submit_result: dict, job_name: str) -> dict:
    """Poll AI Scientist job and parse results."""
    if not _AI_SCIENTIST_OK:
        raise RuntimeError("AI Scientist not available")

    from ai_scientist_structural import poll_external_job, download_external_results, parse_external_candidates, rank_returned_candidates

    # Poll job status
    status_result = poll_external_job(job_name)
    job_status = status_result.get("status", "UNKNOWN")

    if job_status != "COMPLETED":
        return {
            "job_status": job_status,
            "job_name": job_name,
            "candidates": [],
            "message": f"Job {job_name} is {job_status}",
        }

    # Download results - returns (payloads, warnings) tuple
    downloaded_payloads, dl_warnings = download_external_results(job_name)

    if not downloaded_payloads:
        return {
            "job_status": job_status,
            "job_name": job_name,
            "candidates": [],
            "message": "Job completed but no results downloaded",
            "download_warnings": dl_warnings,
        }

    # Parse candidates - takes payloads dict, not a file path
    candidates = parse_external_candidates(downloaded_payloads)

    # Rank and filter - known_hits is list[str] from submit_result
    known_hits = submit_result.get("known_hits", [])
    ranked_candidates, top_5 = rank_returned_candidates(candidates, known_hits, top_n=5)

    return {
        "job_status": job_status,
        "job_name": job_name,
        "candidates": top_5,  # Return the filtered top 5 novel candidates
        "all_candidates": ranked_candidates,
        "message": f"Found {len(top_5)} novel candidates",
        "download_warnings": dl_warnings,
    }


# ══════════════════════════════════════════════════════════════════════════════
# HERO BANNER
# ══════════════════════════════════════════════════════════════════════════════

st.markdown(
    """
    <div class="hero">
      <h2>Competitive Intelligence Workbench</h2>
    </div>
    """,
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════

tab_run, tab_events, tab_delta, tab_heatmap, tab_trends, tab_intel, tab_struct = st.tabs([
    "Run",
    "Events",
    "Delta",
    "Heatmap",
    "Trends",
    "Intelligence Report",
    "Structural",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Run
# ══════════════════════════════════════════════════════════════════════════════

with tab_run:
    col_actions, col_history = st.columns([1, 1.6], gap="large")

    with col_actions:
        st.subheader("Query & Sources")
        
        # ── Query & Sources Configuration ─────────────────────────────────────
        query = st.text_input("Target / program query", value="KRAS G12C", key="query_input")
        sources = st.multiselect(
            "Sources",
            ["pubmed", "biorxiv", "clinicaltrials", "patents"],
            default=["pubmed", "biorxiv", "clinicaltrials", "patents"],
            key="sources"
        )
        max_per = st.slider("Max results per source", 5, 50, 10, key="max_per")
        days_back = st.slider("Days lookback", 30, 365, 90, key="days_back")
        runs_dir = "./runs"

        # Clear outputs when query changes
        if query != st.session_state.get("active_query", ""):
            for k in ["last_events", "last_run_at", "delta_output", "heatmap_output",
                      "trends_output", "synthesis_output", "ai_synthesis_output",
                      "tamarind_submit_output", "tamarind_poll_output", "agent_report",
                      "intel_report_md"]:
                st.session_state[k] = _defaults[k]
            st.session_state["active_query"] = query
            st.session_state["active_runs_dir"] = runs_dir

        st.markdown("---")
        
        st.subheader("Actions")

        # ── Fetch & Save ───────────────────────────────────────────────────
        if st.button("Fetch & Save", use_container_width=True, type="primary"):
            os.makedirs(runs_dir, exist_ok=True)
            bar = st.progress(0, text="Fetching from sources…")
            try:
                raw = run_watchlist(
                    query=query,
                    sources=sources if sources else None,
                    max_per_source=max_per,
                    days_back=days_back,
                )
                n_raw = sum(len(v) for v in raw.values())
                bar.progress(25, text=f"Fetched {n_raw} results — extracting entities…")

                annotate_results(raw, verbose=False)
                bar.progress(50, text="Entities extracted — adapting events…")

                events = adapt_all(raw)
                bar.progress(68, text=f"{len(events)} events — scoring…")

                score_events(events)
                bar.progress(85, text="Scored — saving snapshot…")

                path = save_events(query, events, runs_dir)
                bar.progress(100, text="Done.")

                st.session_state["last_events"] = events
                st.session_state["last_run_at"] = datetime.now().isoformat()
                st.success(f"{len(events)} events saved → `{path}`")
            except Exception as e:
                bar.empty()
                st.error(f"Fetch failed: {e}")

        st.markdown("")

        # ── Run All Reports ────────────────────────────────────────────────
        # if st.button("Run All Reports", use_container_width=True):
        #     runs = _load_runs()
        #     if not runs:
        #         st.warning("No saved runs found. Fetch first.")
        #     else:
        #         with st.spinner("Generating delta report…"):
        #             try:
        #                 st.session_state["delta_output"] = weekly_delta_report(query, runs_dir)
        #             except Exception as e:
        #                 st.session_state["delta_output"] = f"Error: {e}"

        #         with st.spinner("Generating heatmap…"):
        #             try:
        #                 st.session_state["heatmap_output"] = landscape_heatmap(query, runs_dir)
        #             except Exception as e:
        #                 st.session_state["heatmap_output"] = f"Error: {e}"

        #         with st.spinner("Computing trend alerts…"):
        #             try:
        #                 st.session_state["trends_output"] = trend_inflection_alerts(query, runs_dir)
        #             except Exception as e:
        #                 st.session_state["trends_output"] = f"Error: {e}"

        #         with st.spinner("Building synthesis…"):
        #             try:
        #                 st.session_state["synthesis_output"] = synthesis_report(query, runs_dir)
        #             except Exception as e:
        #                 st.session_state["synthesis_output"] = f"Error: {e}"

        #         st.success("All reports generated — check tabs above.")

        st.markdown("")

        # ── AI Synthesis ───────────────────────────────────────────────────
        # if st.button("AI Synthesis", use_container_width=True):
        #     events = _get_events_from_state_or_disk()
        #     if not events:
        #         st.warning("No events available. Fetch first.")
        #     else:
        #         ai_features = {
        #             f for f, on in [
        #                 (9,  st.session_state.get("ai_feat_9",  True)),
        #                 (10, st.session_state.get("ai_feat_10", True)),
        #                 (11, st.session_state.get("ai_feat_11", True)),
        #                 (12, st.session_state.get("ai_feat_12", True)),
        #             ] if on
        #         }
        #         if not ai_features:
        #             ai_features = {9, 10, 11, 12}
        #         with st.spinner("Running AI synthesis (may take 30–60 s)…"):
        #             try:
        #                 timelines = list(_correlate_events(_dedup_events(events)))
        #                 out = render_ai_synthesis(query, timelines, events, ai_features)
        #                 st.session_state["ai_synthesis_output"] = out
        #                 st.success("AI synthesis complete — see AI Intel tab.")
        #             except Exception as e:
        #                 st.error(f"AI synthesis failed: {e}")

        st.markdown("")

        # ── Submit Tamarind Jobs ───────────────────────────────────────────
        # if st.button("Submit Tamarind Jobs", use_container_width=True):
        #     os.makedirs(runs_dir, exist_ok=True)
        #     if not os.environ.get("TAMARIND_API_KEY", "").strip():
        #         st.warning("TAMARIND_API_KEY not set — set it in the API Keys panel.")
        #     with st.spinner("Submitting structural jobs…"):
        #         try:
        #             out = run_tamarind_intel(
        #                 query=query,
        #                 runs_dir=runs_dir,
        #                 features=tamarind_features,
        #                 gap_description=gap_text or None,
        #                 num_rfd_designs=num_designs,
        #             )
        #             st.session_state["tamarind_submit_output"] = out
        #             st.success("Tamarind jobs submitted — see Structural tab.")
        #         except Exception as e:
        #             st.error(f"Tamarind submission failed: {e}")

        st.markdown("")

        # ── Poll Tamarind Jobs ─────────────────────────────────────────────
        # if st.button("Poll Tamarind Jobs", use_container_width=True):
        #     with st.spinner("Polling completed jobs and interpreting results…"):
        #         try:
        #             out = check_and_interpret_jobs(query=query, runs_dir=runs_dir)
        #             st.session_state["tamarind_poll_output"] = out
        #             st.success("Poll complete — see Structural tab.")
        #         except Exception as e:
        #             st.error(f"Tamarind poll failed: {e}")

    with col_history:
        st.subheader("Run History")
        runs = _load_runs()
        if not runs:
            st.info(
                f"No saved runs for **{query}** in `{runs_dir}` yet.\n\n"
                "Click **Fetch & Save** to create the first snapshot."
            )
        else:
            df_hist = _run_history_df(runs)
            st.dataframe(
                df_hist,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Avg Novelty": st.column_config.ProgressColumn("Avg Novelty", min_value=0, max_value=1),
                    "Avg Success": st.column_config.ProgressColumn("Avg Success", min_value=0, max_value=1),
                },
            )
            latest_date = runs[-1].get("run_at", "?")[:10]


            # Last run summary chips
            if st.session_state["last_run_at"]:
                st.markdown(
                    f'<span class="chip chip-green">Last fetch: '
                    f'{st.session_state["last_run_at"][:16].replace("T"," ")}</span> '
                    f'<span class="chip">{len(st.session_state["last_events"])} events loaded</span>',
                    unsafe_allow_html=True,
                )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Events
# ══════════════════════════════════════════════════════════════════════════════

with tab_events:
    events = _get_events_from_state_or_disk()

    if not events:
        st.info(f"No events for **{query}**. Fetch from the Run tab first.")
    else:
        # ── Metric cards ───────────────────────────────────────────────────
        mc1, mc2, mc3, mc4 = st.columns(4)
        unique_cos = {c for ev in events for c in ev.company_names}
        unique_tgts = {t for ev in events for t in ev.targets}
        n_material = sum(1 for ev in events if ev.is_material_update)
        pct_material = round(100 * n_material / max(len(events), 1), 1)

        mc1.metric("Total Events", len(events))
        mc2.metric("Unique Companies", len(unique_cos))
        mc3.metric("Unique Targets", len(unique_tgts))
        mc4.metric("Material Updates", f"{pct_material}%", f"{n_material} events")

        st.markdown("<hr class='section-sep'>", unsafe_allow_html=True)

        # ── Filters ────────────────────────────────────────────────────────
        fc1, fc2 = st.columns(2)
        all_sources = sorted({ev.source for ev in events})
        all_phases  = sorted({ev.trial_phase for ev in events if ev.trial_phase})

        with fc1:
            filter_sources = st.multiselect("Filter by Source", all_sources, default=all_sources, key="evt_src")
        with fc2:
            filter_phases = st.multiselect("Filter by Trial Phase", all_phases, default=all_phases, key="evt_ph")

        filtered = [
            ev for ev in events
            if ev.source in filter_sources
            and (ev.trial_phase in filter_phases if filter_phases else True)
        ]

        # ── Events table ───────────────────────────────────────────────────
        import pandas as pd
        df_ev = _events_df(filtered)
        display_cols = ["Source", "Type", "Title", "URL", "Companies", "Targets",
                        "Phase", "Novelty", "Success", "Material"]

        selection = st.dataframe(
            df_ev[display_cols],
            use_container_width=True,
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            column_config={
                "URL": st.column_config.LinkColumn("Title Link", display_text="↗"),
                "Novelty": st.column_config.ProgressColumn("Novelty", min_value=0, max_value=1, format="%.3f"),
                "Success": st.column_config.ProgressColumn("Success", min_value=0, max_value=1, format="%.3f"),
            },
        )

        # ── Row detail expander ────────────────────────────────────────────
        sel_rows = selection.selection.get("rows", []) if selection else []
        if sel_rows:
            idx = sel_rows[0]
            if idx < len(filtered):
                ev = filtered[idx]
                with st.expander(f"📄 Detail: {ev.title[:80]}", expanded=True):
                    d1, d2 = st.columns(2)
                    with d1:
                        st.markdown(f"**Source:** `{ev.source}`")
                        st.markdown(f"**Type:** `{ev.event_type}`")
                        st.markdown(f"**Published:** {ev.published_at or '—'}")
                        st.markdown(f"**Program ID:** `{ev.program_id or '—'}`")
                        st.markdown(f"**Trial Phase:** {ev.trial_phase or '—'}")
                        st.markdown(f"**Modality:** {ev.modality or '—'}")
                    with d2:
                        st.markdown(f"**Companies:** {', '.join(ev.company_names) or '—'}")
                        st.markdown(f"**Targets:** {', '.join(ev.targets) or '—'}")
                        st.markdown(f"**Indications:** {', '.join(ev.indications) or '—'}")
                        st.markdown(f"**Compounds:** {', '.join(ev.compound_names) or '—'}")
                        st.markdown(f"**Novelty:** {ev.novelty_score:.3f}" if ev.novelty_score is not None else "**Novelty:** —")
                        st.markdown(f"**Success:** {ev.success_score:.3f}" if ev.success_score is not None else "**Success:** —")
                    st.markdown(f"[{ev.url}]({ev.url})")
                    if ev.summary:
                        st.markdown("**Summary:**")
                        st.markdown(ev.summary)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Delta
# ══════════════════════════════════════════════════════════════════════════════

with tab_delta:
    runs = _load_runs()
    n_runs = len(runs)

    sc1, sc2 = st.columns([3, 1])
    with sc1:
        if n_runs < 2:
            st.warning(
                f"Need ≥ 2 saved runs for a delta report. "
                f"Currently have **{n_runs}**. Fetch again after some time."
            )
        else:
            pass  # Removed comparison message
    with sc2:
        if st.button("Refresh Delta", use_container_width=True):
            with st.spinner("Generating delta report…"):
                try:
                    st.session_state["delta_output"] = weekly_delta_report(query, runs_dir)
                except Exception as e:
                    st.session_state["delta_output"] = f"Error: {e}"

    # Auto-generate if we have runs but no cached output
    if n_runs >= 2 and not st.session_state["delta_output"]:
        with st.spinner("Generating delta report…"):
            try:
                st.session_state["delta_output"] = weekly_delta_report(query, runs_dir)
            except Exception as e:
                st.session_state["delta_output"] = f"Error: {e}"

    if st.session_state["delta_output"]:
        # Parse and format the delta report for better UI display
        output_text = st.session_state["delta_output"]
        
        # Extract key information using regex patterns
        import re
        
        # Extract title and period
        title_match = re.search(r'WEEKLY DELTA REPORT — (.+)', output_text)
        period_match = re.search(r'Period\s*:\s*(.+?)\n', output_text)
        new_items_match = re.search(r'New items:\s*(\d+)', output_text)
        sources_match = re.search(r'Sources active:\s*(.+)', output_text)
        
        # Create expandable box for the entire report
        report_title = f"{title_match.group(1).strip()}" if title_match else "Delta Report"
        
        with st.expander(report_title, expanded=False):
            # Action buttons at the top for easy access
            col_dl, col_refresh = st.columns([1, 1])
            with col_dl:
                st.download_button(
                    label="Download Report",
                    data=output_text,
                    file_name=f"delta_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain",
                    use_container_width=True
                )
            with col_refresh:
                if st.button("Refresh", use_container_width=True):
                    with st.spinner("Generating delta report…"):
                        try:
                            st.session_state["delta_output"] = weekly_delta_report(query, runs_dir)
                            st.rerun()
                        except Exception as e:
                            st.error(f"Error: {e}")
            
            st.markdown("---")  # Separator
            
            # Summary section
            st.markdown("Summary")
            
            # Create metrics row with better spacing - wider first column for period
            col1, col2, col3 = st.columns([0.4, 0.3, 0.3])
            
            with col1:
                if period_match:
                    st.markdown(f"Period: {period_match.group(1).strip()}")
            
            with col2:
                if new_items_match:
                    new_count = int(new_items_match.group(1))
                    st.markdown(f"New Items: {new_count}")
            
            with col3:
                if sources_match:
                    sources = sources_match.group(1).strip()
                    st.markdown(f"Sources: {sources}")
            
            # Status message without bold formatting
            if "No new items detected" in output_text:
                st.success("No changes detected since your last run")
            elif new_items_match and int(new_items_match.group(1)) > 0:
                st.info(f"{new_items_match.group(1)} new items detected since last run")
            
            st.markdown("---")  # Separator
            
            # Detailed report section - compact format
            st.markdown("Report Details")
            
            # Clean up the text for better display
            cleaned_text = output_text
            # Remove the box drawing characters
            cleaned_text = re.sub(r'[═─│┌┐└┘├┤┬┴┼]', '', cleaned_text)
            # Format as key-value pairs for compact display
            lines = cleaned_text.split('\n')
            key_value_pairs = {}
            
            for line in lines:
                if ':' in line and not line.strip().startswith('Status'):
                    key, value = line.split(':', 1)
                    key_value_pairs[key.strip()] = value.strip()
                elif line.strip().startswith('Status'):
                    key_value_pairs['Status'] = line.strip()
            
            # Display as compact info cards
            if key_value_pairs:
                # Use a fixed 2-column layout to prevent overflow
                col1, col2 = st.columns(2)
                
                items = list(key_value_pairs.items())
                for i, (key, value) in enumerate(items):
                    if i % 2 == 0:
                        with col1:
                            st.markdown(f"{key}: {value}")
                    else:
                        with col2:
                            st.markdown(f"{key}: {value}")
    elif n_runs < 2:
        st.info("Delta report will appear here once you have ≥ 2 runs.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Heatmap
# ══════════════════════════════════════════════════════════════════════════════

with tab_heatmap:
    runs = _load_runs()

    hc1, hc2 = st.columns([3, 1])
    with hc2:
        if st.button("Refresh Heatmap", use_container_width=True):
            with st.spinner("Building heatmap…"):
                try:
                    st.session_state["heatmap_output"] = landscape_heatmap(query, runs_dir)
                except Exception as e:
                    st.session_state["heatmap_output"] = f"Error: {e}"

    if not runs:
        st.info("No saved runs. Fetch from the Run tab first.")
    else:
        if not st.session_state["heatmap_output"]:
            with st.spinner("Building heatmap…"):
                try:
                    st.session_state["heatmap_output"] = landscape_heatmap(query, runs_dir)
                except Exception as e:
                    st.session_state["heatmap_output"] = f"Error: {e}"

        if st.session_state["heatmap_output"]:
            st.code(st.session_state["heatmap_output"], language=None)

        # ── Bar charts from events ─────────────────────────────────────────
        events = _get_events_from_state_or_disk()
        if events:
            st.markdown("<hr class='section-sep'>", unsafe_allow_html=True)
            bc1, bc2 = st.columns(2)

            with bc1:
                st.subheader("Companies by Event Count")
                co_counts = Counter(c for ev in events for c in ev.company_names)
                if co_counts:
                    import pandas as pd
                    df_co = pd.DataFrame(
                        co_counts.most_common(15),
                        columns=["Company", "Count"]
                    ).set_index("Company")
                    st.bar_chart(df_co)

            with bc2:
                st.subheader("Indications by Frequency")
                ind_counts = Counter(i for ev in events for i in ev.indications)
                if ind_counts:
                    import pandas as pd
                    df_ind = pd.DataFrame(
                        ind_counts.most_common(15),
                        columns=["Indication", "Count"]
                    ).set_index("Indication")
                    st.bar_chart(df_ind)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — Trends
# ══════════════════════════════════════════════════════════════════════════════

with tab_trends:
    runs = _load_runs()

    tc1, tc2 = st.columns([3, 1])
    with tc2:
        if st.button("Refresh Trends", use_container_width=True):
            with st.spinner("Computing trend alerts…"):
                try:
                    st.session_state["trends_output"] = trend_inflection_alerts(query, runs_dir)
                except Exception as e:
                    st.session_state["trends_output"] = f"Error: {e}"

    if len(runs) < 3:
        st.warning(
            f"Trend inflection detection needs ≥ 3 saved runs "
            f"(currently have {len(runs)})."
        )
    else:
        if not st.session_state["trends_output"]:
            with st.spinner("Computing trend alerts…"):
                try:
                    st.session_state["trends_output"] = trend_inflection_alerts(query, runs_dir)
                except Exception as e:
                    st.session_state["trends_output"] = f"Error: {e}"

    if st.session_state["trends_output"]:
        # Parse and format the trends output for better UI display
        output_text = st.session_state["trends_output"]
        
                
        # Extract title and analysis details
        title_match = re.search(r'TREND INFLECTION ALERTS — (.+)', output_text)
        analysis_match = re.search(r'Analysing (\d+) runs \((.+?)\)', output_text)
        threshold_match = re.search(r'Z-score threshold: ([\d.]+)', output_text)
        
        # Display formatted report
        if title_match:
            st.markdown(f"### Trend Analysis: {title_match.group(1).strip()}")
        
        if analysis_match and threshold_match:
            runs_count = analysis_match.group(1)
            period = analysis_match.group(2)
            threshold = threshold_match.group(1)
            st.markdown(f"**{runs_count} runs** from **{period}** | Z-score threshold: **{threshold}**")
        
        # Parse source data and create visualizations
        sources = ['PUBMED', 'BIORXIV', 'CLINICALTRIALS', 'PATENTS', 'TOTAL']
        
        # Create data structure for all sources
        source_data = {}
        
        for source in sources:
            # Find the section for this source - updated pattern based on actual format
            source_pattern = rf'{source}\s+(.+?)\s*\n.*?Trend\s*:\s*([0-9→\s]+)\s*\n.*?Latest\s*:\s*([\d.]+)\s*\(mean=([\d.]+),\s*z=([+\-\d.]+)\)'
            source_match = re.search(source_pattern, output_text, re.DOTALL)
            
            if source_match:
                status = source_match.group(1).strip()
                trend_str = source_match.group(2).strip()
                latest = float(source_match.group(3))
                mean = float(source_match.group(4))
                z_score_str = source_match.group(5)
                z_score = float(z_score_str.replace('+', ''))
                
                # Parse trend data
                trend_values = [float(x) for x in re.findall(r'[\d.]+', trend_str)]
                
                source_data[source] = {
                    'status': status,
                    'trend_values': trend_values,
                    'latest': latest,
                    'mean': mean,
                    'z_score': z_score
                }
        
        # Create summary table
        if source_data:
            st.markdown("#### Summary Statistics")
            summary_data = []
            for source, data in source_data.items():
                status_color = "Alert" if data['z_score'] > 1.5 else "Normal" if data['z_score'] < -1.5 else "Stable"
                summary_data.append({
                    'Source': source,
                    'Status': data['status'],
                    'Latest': data['latest'],
                    'Mean': f"{data['mean']:.2f}",
                    'Z-Score': f"{data['z_score']:.2f}",
                    'Alert': status_color
                })
            
            df_summary = pd.DataFrame(summary_data)
            st.dataframe(df_summary, use_container_width=True, hide_index=True)
            
            # Create trend line charts
            st.markdown("#### Trend Visualizations")
            
            # Create line chart for all sources
            chart_data = {}
            for source, data in source_data.items():
                if data['trend_values']:
                    chart_data[source] = data['trend_values']
            
            if chart_data:
                df_chart = pd.DataFrame(dict([(k, pd.Series(v)) for k, v in chart_data.items()]))
                st.line_chart(df_chart, use_container_width=True)
        else:
            st.warning("No trend data could be parsed from the output.")
        
        # Extract and display overall insights
        if 'No significant trend inflections detected' in output_text:
            st.success("No significant trend inflections detected across all sources")
        elif 'significant inflections detected' in output_text:
            st.warning("Significant trend inflections detected - check individual sources above")
        
        # Add download button
        st.download_button(
            label="Download Trend Analysis",
            data=output_text,
            file_name=f"trends_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain"
        )

    # # ── Event-count line chart ─────────────────────────────────────────────
    # if len(runs) >= 3:
    #     st.markdown("<hr class='section-sep'>", unsafe_allow_html=True)
    #     st.subheader("Event Volume Over Time")
    #     import pandas as pd
    #     ts_rows = []
    #     for r in runs:
    #         try:
    #             cnt = len(list(_events_from_run(r)))
    #             ts_rows.append({"Run": r.get("run_at", "?")[:10], "Events": cnt})
    #         except Exception:
    #             pass
    #     if ts_rows:
    #         df_ts = pd.DataFrame(ts_rows).set_index("Run")
    #         st.line_chart(df_ts)


# ══════════════════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 — Intelligence Report
# ══════════════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 — Intelligence Report
# ══════════════════════════════════════════════════════════════════════════════

def _src_label(src: str) -> str:
    return {"pubmed": "PubMed", "biorxiv": "Preprint",
            "clinicaltrials": "ClinicalTrials", "patents": "Patent"}.get(src, src.title())

def _conf_word(c: float) -> str:
    return "high" if c >= 0.75 else ("moderate" if c >= 0.55 else "preliminary")

def _esc(s: str) -> str:
    return (s or "").replace("&","&amp;").replace("<","&lt;").replace(">","&gt;").replace('"',"&quot;")

def _generate_intel_report(query: str, events: list, runs_dir: str) -> str:
    from collections import Counter, defaultdict

    now_str   = datetime.now().strftime("%B %d, %Y")
    runs      = _load_runs()
    deduped   = list(_dedup_events(events))
    timelines = list(_correlate_events(deduped))

    src_counts  = Counter(ev.source for ev in deduped)
    co_counts   = Counter(c for ev in deduped for c in ev.company_names)
    tgt_counts  = Counter(t for ev in deduped for t in ev.targets)
    ind_counts  = Counter(i for ev in deduped for i in ev.indications)
    ph_counts   = Counter(ev.trial_phase for ev in deduped if ev.trial_phase)
    cpd_counts  = Counter(c for ev in deduped for c in ev.compound_names)
    n_material  = sum(1 for ev in deduped if ev.is_material_update)

    # Run all four AI features unconditionally
    why_cards, hypotheses, corr_timelines, gaps = [], [], [], []
    ai_mode = "deterministic"
    try:
        if _AI_FUNCS_OK:
            corr_timelines = correlate_cross_source_llm(deduped)
            ev_by_id = {ev.event_id: ev for ev in deduped}
            if corr_timelines:
                enriched = []
                for ct in corr_timelines:
                    ct_evs = [ev_by_id[eid] for eid in ct.event_ids if eid in ev_by_id]
                    enriched.append(ProgramTimeline(
                        program_id=ct.timeline_id, label=ct.label,
                        companies=ct.companies, compounds=ct.compounds,
                        targets=ct.targets, indications=ct.indications,
                        current_phase=ct.current_phase, events=ct_evs,
                        confidence=ct.confidence, summary=ct.link_reasoning,
                    ))
                timelines = enriched or timelines
            why_cards  = why_it_matters_llm(timelines[:10])
            hypotheses = generate_hypotheses_llm(timelines[:8])
            gaps       = competitive_gap_analysis_llm(query, deduped)
            if any(getattr(w, "is_llm", False) for w in why_cards):
                ai_mode = "Claude claude-sonnet-4-20250514"
    except Exception:
        pass

    why_by_id = {w.program_id: w for w in why_cards}
    hyp_by_id = {h.program_id: h for h in hypotheses}

    # Build numbered source index
    src_idx: dict[str, int] = {}
    src_list: list[dict] = []
    for ev in sorted(deduped, key=lambda e: e.published_at or "", reverse=True):
        if ev.url and ev.url not in src_idx:
            n = len(src_idx) + 1
            src_idx[ev.url] = n
            src_list.append({"n": n, "ev": ev})

    def ref(ev) -> str:
        if not ev.url or ev.url not in src_idx:
            return ""
        n = src_idx[ev.url]
        return f'<a href="{ev.url}" target="_blank" class="ref">[{n}]</a>'

    def link(ev, max_len=100) -> str:
        t = _esc((ev.title or "")[:max_len] + ("..." if len(ev.title or "") > max_len else ""))
        return f'<a href="{ev.url}" target="_blank">{t}</a>' if ev.url else t

    # ── CSS: plain, clean, legible ────────────────────────────────────────
    css = """
<style>
  .rp {
    font-family: 'JetBrains Mono', 'Fira Mono', 'Consolas', monospace;
    color: #111827;
    line-height: 1.85;
    max-width: 860px;
    font-size: 0.875rem;
  }
  .rp-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.1rem;
    font-weight: 800;
    color: #030712;
    margin: 0 0 0.1rem 0;
  }
  .rp-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    color: #4b5563;
    margin-bottom: 2rem;
  }
  .rp h2 {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #4b5563;
    margin: 2.4rem 0 0.8rem 0;
    padding-bottom: 0.35rem;
    border-bottom: 1px solid #d1d5db;
  }
  .rp h3 {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.9rem;
    font-weight: 700;
    color: #030712;
    margin: 1.8rem 0 0.15rem 0;
  }
  .rp p { margin: 0.5rem 0; }
  .rp a { color: #1d4ed8; text-decoration: none; }
  .rp a:hover { text-decoration: underline; }
  .rp a.ref {
    font-size: 0.68rem;
    vertical-align: super;
    line-height: 0;
    color: #2563eb;
    font-family: 'JetBrains Mono', monospace;
  }
  .rp .meta {
    font-size: 0.78rem;
    color: #374151;
    font-family: 'JetBrains Mono', monospace;
    margin-bottom: 0.5rem;
  }
  .rp .meta strong { color: #111827; font-weight: 700; }
  .rp .note {
    font-size: 0.78rem;
    color: #4b5563;
    font-style: italic;
    margin: 0.3rem 0 0.8rem 0;
  }
  .rp ol.ev {
    margin: 0.5rem 0 0.5rem 1.2rem;
    padding: 0;
  }
  .rp ol.ev li {
    font-size: 0.8rem;
    color: #1f2937;
    margin-bottom: 0.45rem;
    line-height: 1.65;
    font-family: 'JetBrains Mono', monospace;
  }
  .rp ol.ev li a { color: #1d4ed8; }
  .rp ol.ev li .snip {
    display: block;
    color: #4b5563;
    font-size: 0.75rem;
    margin-top: 0.05rem;
  }
  .rp .gap-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-right: 0.4rem;
  }
  .rp .pri-high   { color: #dc2626; }
  .rp .pri-medium { color: #d97706; }
  .rp .pri-low    { color: #16a34a; }
  .rp .src-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: #4b5563;
    margin-right: 0.4rem;
  }
  .rp table.refs {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.75rem;
    font-family: 'JetBrains Mono', monospace;
  }
  .rp table.refs th {
    text-align: left;
    color: #4b5563;
    font-size: 0.65rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    padding: 0.3rem 0.6rem 0.3rem 0;
    border-bottom: 1px solid #d1d5db;
    font-weight: 700;
  }
  .rp table.refs td {
    padding: 0.3rem 0.6rem 0.3rem 0;
    color: #374151;
    border-bottom: 1px solid #e5e7eb;
    vertical-align: top;
  }
  .rp table.refs td a { color: #1d4ed8; }
  .rp table.refs tr:last-child td { border-bottom: none; }
  .rp hr {
    border: none;
    border-top: 1px solid #e5e7eb;
    margin: 0.5rem 0;
  }
</style>
"""

    H = [css, '<div class="rp">']

    # ── Title ─────────────────────────────────────────────────────────────
    H.append(f'<div class="rp-title">Competitive Intelligence Report: {_esc(query)}</div>')
    src_str = " / ".join(f"{_src_label(s)} ({c})" for s, c in sorted(src_counts.items()))
    H.append(
        f'<div class="rp-sub">'
        f'{now_str} &nbsp;&middot;&nbsp; {len(deduped)} events &nbsp;&middot;&nbsp; '
        f'{src_str} &nbsp;&middot;&nbsp; Analysis: {ai_mode}'
        f'</div>'
    )

    # ── Executive Summary ─────────────────────────────────────────────────
    H.append('<h2>Executive Summary</h2>')

    top_cos  = ", ".join(c for c, _ in co_counts.most_common(6))
    top_tgts = ", ".join(t for t, _ in tgt_counts.most_common(6))
    top_inds = ", ".join(i for i, _ in ind_counts.most_common(5))
    ph_str   = ", ".join(f"{ph} ({n})" for ph, n in sorted(ph_counts.items())) or "not specified"

    in_clinical = [t for t in timelines if t.current_phase]
    multi_src   = [t for t in timelines if len({ev.source for ev in t.events}) >= 2]
    high_conf   = [t for t in timelines if t.confidence >= 0.75]
    ph3_progs   = [t for t in timelines if t.current_phase and any(x in (t.current_phase or "") for x in ("3","III"))]
    patent_evs  = [ev for ev in deduped if ev.source == "patents"]
    trial_evs   = [ev for ev in deduped if ev.source == "clinicaltrials"]
    preprint_evs= [ev for ev in deduped if ev.source == "biorxiv"]

    # Para 1: scope
    H.append(
        f'<p>This report covers <strong>{len(deduped)} events</strong> related to '
        f'<strong>{_esc(query)}</strong>, collected from {len(src_counts)} independent data sources '
        f'({src_str}). The dataset spans {len(trial_evs)} clinical trial records, '
        f'{len(preprint_evs)} preprints and peer-reviewed publications, and {len(patent_evs)} patent '
        f'filings. {n_material} events were flagged as material updates — disclosures likely to '
        f'affect competitive positioning, valuation, or strategic decision-making.</p>'
    )

    # Para 2: program landscape
    H.append(
        f'<p>Across this dataset, <strong>{len(timelines)} distinct drug development programs</strong> '
        f'were identified. {len(in_clinical)} of these programs have at least one active clinical trial '
        f'registration{f", including {len(ph3_progs)} in Phase 3 or pivotal studies" if ph3_progs else ""}. '
        f'{len(multi_src)} programs are corroborated across two or more independent sources, and '
        f'{len(high_conf)} carry a high-confidence designation based on cross-source signal strength. '
        f'The remaining programs are tracked from a single source and should be interpreted as '
        f'preliminary signals pending further corroboration.</p>'
    )

    # Para 3: key players and targets
    if top_cos:
        top5_tl  = sorted(timelines[:5], key=lambda t: t.confidence, reverse=True)
        lead_prog = top5_tl[0].label if top5_tl else "unknown"
        H.append(
            f'<p>The most active organizations in this landscape are <strong>{top_cos}</strong>. '
            f'Key molecular targets under investigation include <strong>{top_tgts}</strong>, '
            f'with the primary indications being <strong>{top_inds}</strong>. '
            f'The highest-confidence program identified is <strong>{_esc(lead_prog)}</strong>. '
            f'Clinical stage distribution across all programs: {ph_str}.</p>'
        )

    # Para 4: deterministic synthesis note
    try:
        det_synth = synthesis_report(query, runs_dir)
        synth_lines = [l.strip() for l in det_synth.splitlines()
                       if l.strip() and not l.startswith("═") and not l.startswith("─")
                       and "SYNTHESIS REPORT" not in l and "Generated" not in l]
        if synth_lines:
            H.append(f'<p class="note">{_esc(" ".join(synth_lines[:3]))}</p>')
    except Exception:
        pass

    # ── Competitive Landscape ─────────────────────────────────────────────
    H.append('<h2>Competitive Landscape</h2>')
    H.append(
        f'<p><strong>Companies ({len(co_counts)} identified):</strong> '
        f'{", ".join(c for c, _ in co_counts.most_common(12)) or "None identified"}.</p>'
    )
    H.append(
        f'<p><strong>Molecular targets ({len(tgt_counts)} identified):</strong> '
        f'{", ".join(t for t, _ in tgt_counts.most_common(12)) or "None identified"}.</p>'
    )
    if cpd_counts:
        H.append(
            f'<p><strong>Drug compounds ({len(cpd_counts)} identified):</strong> '
            f'{", ".join(c for c, _ in cpd_counts.most_common(12))}.</p>'
        )
    if ind_counts:
        H.append(
            f'<p><strong>Indications ({len(ind_counts)} identified):</strong> '
            f'{", ".join(i for i, _ in ind_counts.most_common(10))}.</p>'
        )

    # Cross-source correlations prose (F11)
    multi_corr = [ct for ct in corr_timelines if len(ct.source_chain) >= 2]
    if multi_corr:
        H.append(
            f'<p>{len(multi_corr)} programs are confirmed across multiple independent data sources, '
            f'indicating high-confidence signals. '
        )
        chains = []
        for ct in multi_corr[:4]:
            chain = " \u2192 ".join(ct.source_chain)
            chains.append(f'{_esc(ct.label)} ({chain})')
        H.append(f'Cross-source programs include: {"; ".join(chains)}.</p>')

    # ── Program Analysis ──────────────────────────────────────────────────
    H.append('<h2>Program Analysis</h2>')
    H.append(
        f'<p>The following {len(timelines)} drug development programs were identified from the '
        f'event data. Programs are ordered by confidence score, which reflects the number of '
        f'independent sources corroborating each program.</p>'
    )

    for i, tl in enumerate(timelines, 1):
        w   = why_by_id.get(tl.program_id)
        hyp = hyp_by_id.get(tl.program_id)
        prog_srcs = sorted({ev.source for ev in tl.events})
        conf_word = _conf_word(tl.confidence)

        H.append(f'<h3>{i}. {_esc(tl.label)}</h3>')

        # One-line meta
        meta_parts = []
        if tl.current_phase:    meta_parts.append(f'<strong>Phase:</strong> {_esc(tl.current_phase)}')
        if tl.companies:        meta_parts.append(f'<strong>Companies:</strong> {_esc(", ".join(tl.companies))}')
        if tl.targets:          meta_parts.append(f'<strong>Targets:</strong> {_esc(", ".join(tl.targets))}')
        if tl.indications:      meta_parts.append(f'<strong>Indications:</strong> {_esc(", ".join(tl.indications))}')
        if tl.compounds:        meta_parts.append(f'<strong>Compounds:</strong> {_esc(", ".join(tl.compounds))}')
        meta_parts.append(f'<strong>Confidence:</strong> {conf_word} ({tl.confidence:.2f})')
        meta_parts.append(f'<strong>Sources:</strong> {", ".join(_src_label(s) for s in prog_srcs)}')
        H.append(f'<p class="meta">{" &nbsp;&middot;&nbsp; ".join(meta_parts)}</p>')

        # Strategic commentary (F9 — Why It Matters)
        if w and w.commentary:
            H.append(f'<p>{_esc(w.commentary)}</p>')
        else:
            H.append(f'<p>{_esc(tl.summary)}</p>')

        # Forward hypothesis (F10)
        if hyp and hyp.hypothesis:
            tier = hyp.confidence.upper()
            H.append(
                f'<p class="note"><strong>Forward hypothesis [{tier}]:</strong> '
                f'{_esc(hyp.hypothesis)}'
            )
            if hyp.evidence:
                ev_str = "; ".join(_esc(e[:90]) for e in hyp.evidence[:3])
                H.append(f' Supporting evidence: {ev_str}.')
            H.append('</p>')

        # Evidence trail — every item a hyperlink
        sorted_evs = sorted(tl.events, key=lambda e: e.published_at or "", reverse=True)
        H.append('<ol class="ev">')
        for ev in sorted_evs[:8]:
            date   = (ev.published_at or "")[:10] or "n.d."
            ph_tag = f', {_esc(ev.trial_phase)}' if ev.trial_phase else ''
            co_tag = f', {_esc(", ".join(ev.company_names[:2]))}' if ev.company_names else ''
            snip   = f'<span class="snip">{_esc((ev.summary or "").strip()[:160])}...</span>' \
                     if (ev.summary or "").strip() else ''
            H.append(
                f'<li>'
                f'<span class="src-label">{_src_label(ev.source)} &middot; {date}{ph_tag}{co_tag}</span>'
                f'{link(ev)}{ref(ev)}'
                f'{snip}'
                f'</li>'
            )
        if len(tl.events) > 8:
            H.append(f'<li style="color:#4b5563;font-style:italic;">...and {len(tl.events)-8} additional events.</li>')
        H.append('</ol>')

    # ── Strategic Gaps ────────────────────────────────────────────────────
    if gaps:
        H.append('<h2>Strategic Gaps and White Space</h2>')
        H.append(
            '<p>The following gaps were identified by cross-referencing clinical activity, '
            'patent filings, and published research. Gaps represent areas where scientific '
            'evidence exists but clinical or commercial development is absent or limited.</p>'
        )
        for gap in gaps:
            pri     = gap.priority.lower()
            pri_cls = f"pri-{pri}" if pri in ("high","medium","low") else "pri-medium"
            H.append(
                f'<p><span class="gap-label {pri_cls}">[{gap.priority.upper()}]</span>'
                f'<strong>{_esc(gap.description)}</strong> — '
                f'{_esc(gap.why_notable)} '
                f'<span style="color:#16a34a;">Opportunity: {_esc(gap.opportunity)}</span>'
            )
            if gap.supporting_data:
                H.append(f' Data: {"; ".join(_esc(d) for d in gap.supporting_data[:3])}.')
            H.append('</p>')

    # ── Cross-Source Signal Details ───────────────────────────────────────
    if multi_corr:
        H.append('<h2>Cross-Source Signal Details</h2>')
        H.append(
            '<p>Programs below were independently detected across two or more data sources, '
            'increasing confidence that these represent real development activity rather than '
            'single-source artifacts.</p>'
        )
        for ct in multi_corr:
            chain = " \u2192 ".join(ct.source_chain) if ct.source_chain else "n/a"
            H.append(
                f'<p><strong>{_esc(ct.label)}</strong> &nbsp; '
                f'<span style="color:#4b5563;font-size:0.82rem;">Signal chain: {_esc(chain)}</span><br>'
                f'{_esc(ct.link_reasoning)}</p>'
            )

    # ── Sources ───────────────────────────────────────────────────────────
    H.append('<h2>Sources</h2>')
    H.append(
        '<p class="note">All sources are hyperlinked above. The full reference list is below '
        'for verification. Click any title to open the original record.</p>'
    )
    H.append(
        '<table class="refs"><thead><tr>'
        '<th>#</th><th>Type</th><th>Date</th><th>Title</th><th>Company</th><th>Phase</th>'
        '</tr></thead><tbody>'
    )
    for item in src_list:
        ev    = item["ev"]
        cos   = _esc(", ".join(ev.company_names[:2])) if ev.company_names else "—"
        phase = _esc(ev.trial_phase) if ev.trial_phase else "—"
        H.append(
            f'<tr>'
            f'<td style="color:#6b7280;white-space:nowrap;">{item["n"]}</td>'
            f'<td style="white-space:nowrap;color:#6b7280;">{_src_label(ev.source)}</td>'
            f'<td style="white-space:nowrap;">{(ev.published_at or "")[:10] or "—"}</td>'
            f'<td><a href="{ev.url}" target="_blank">{_esc((ev.title or "")[:100])}</a></td>'
            f'<td>{cos}</td>'
            f'<td>{phase}</td>'
            f'</tr>'
        )
    H.append('</tbody></table>')
    if len(src_list) > 120:
        H.append(f'<p class="note">{len(src_list)-120} additional sources not shown.</p>')

    H.append('</div>')  # rp
    return "\n".join(H)

with tab_intel:

    runs = _load_runs()

    btn_col, dl1_col, dl2_col, info_col = st.columns([1.2, 1, 1, 3])
    with btn_col:
        gen_btn = st.button("Generate Report", type="primary", use_container_width=True)

    if not runs:
        st.info("No saved runs. Go to Run tab and click Fetch & Save first.")
    else:
        events = _get_events_from_state_or_disk()
        if not events:
            st.info("No events found in saved runs.")
        else:
            if gen_btn:
                with st.spinner("Building full intelligence report — AI analysis may take 30–60 seconds..."):
                    try:
                        html = _generate_intel_report(query, events, runs_dir)
                        st.session_state["intel_report_md"] = html
                    except Exception as e:
                        st.error(f"Report failed: {e}")
            elif not st.session_state.get("intel_report_md"):
                st.info("Click **Generate Report** to build the latest intelligence brief.")

            if st.session_state.get("intel_report_md"):
                # ── Build plain-text and JSON exports from cached report data ──
                deduped   = list(_dedup_events(events))
                timelines = list(_correlate_events(deduped))

                def _to_text() -> str:
                    from collections import Counter
                    import re as _re
                    now_str = datetime.now().strftime("%B %d, %Y %H:%M")
                    src_counts = Counter(ev.source for ev in deduped)
                    src_str = " / ".join(f"{_src_label(s)} ({c})" for s, c in sorted(src_counts.items()))
                    lines = [
                        f"COMPETITIVE INTELLIGENCE REPORT",
                        f"Query: {query}",
                        f"Generated: {now_str}",
                        f"Events: {len(deduped)}  |  Sources: {src_str}",
                        "",
                        "=" * 72,
                        "EXECUTIVE SUMMARY",
                        "=" * 72,
                    ]
                    in_clinical = [t for t in timelines if t.current_phase]
                    multi_src   = [t for t in timelines if len({ev.source for ev in t.events}) >= 2]
                    n_mat       = sum(1 for ev in deduped if ev.is_material_update)
                    lines += [
                        f"{len(deduped)} events across {src_str}.",
                        f"{len(timelines)} programs identified. {len(in_clinical)} in clinical trials.",
                        f"{len(multi_src)} multi-source corroborated. {n_mat} material updates.",
                        "",
                    ]
                    lines += ["=" * 72, "PROGRAM ANALYSIS", "=" * 72, ""]
                    for i, tl in enumerate(timelines, 1):
                        lines.append(f"{i}. {tl.label}")
                        lines.append(f"   Phase: {tl.current_phase or 'n/a'}  |  Confidence: {_conf_word(tl.confidence)} ({tl.confidence:.2f})")
                        if tl.companies:   lines.append(f"   Companies: {', '.join(tl.companies)}")
                        if tl.targets:     lines.append(f"   Targets: {', '.join(tl.targets)}")
                        if tl.indications: lines.append(f"   Indications: {', '.join(tl.indications)}")
                        if tl.compounds:   lines.append(f"   Compounds: {', '.join(tl.compounds)}")
                        lines.append(f"   Summary: {tl.summary}")
                        lines.append("")
                        sorted_evs = sorted(tl.events, key=lambda e: e.published_at or "", reverse=True)
                        for ev in sorted_evs[:6]:
                            date = (ev.published_at or "")[:10] or "n.d."
                            lines.append(f"   - [{_src_label(ev.source)}] {date}  {ev.title}")
                            lines.append(f"     {ev.url}")
                        lines.append("")
                    return "\n".join(lines)

                def _to_json() -> str:
                    from collections import Counter
                    import json as _json
                    src_counts = Counter(ev.source for ev in deduped)
                    tl_dicts = []
                    for tl in timelines:
                        tl_dicts.append({
                            "program_id": tl.program_id,
                            "label": tl.label,
                            "current_phase": tl.current_phase,
                            "confidence": tl.confidence,
                            "companies": tl.companies,
                            "targets": tl.targets,
                            "indications": tl.indications,
                            "compounds": tl.compounds,
                            "summary": tl.summary,
                            "events": [
                                {
                                    "source": ev.source,
                                    "title": ev.title,
                                    "url": ev.url,
                                    "date": ev.published_at,
                                    "phase": ev.trial_phase,
                                    "companies": ev.company_names,
                                    "summary": (ev.summary or "")[:300],
                                    "novelty_score": ev.novelty_score,
                                    "success_score": ev.success_score,
                                    "is_material": ev.is_material_update,
                                }
                                for ev in sorted(tl.events, key=lambda e: e.published_at or "", reverse=True)[:10]
                            ],
                        })
                    report = {
                        "query": query,
                        "generated_at": datetime.now().isoformat(),
                        "total_events": len(deduped),
                        "sources": dict(src_counts),
                        "programs": tl_dicts,
                    }
                    return _json.dumps(report, indent=2, default=str)

                fname_base = f"intel_{_safe_query(query)}_{datetime.now().strftime('%Y%m%d')}"
                with dl1_col:
                    st.download_button(
                        "Download .txt",
                        data=_to_text(),
                        file_name=f"{fname_base}.txt",
                        mime="text/plain",
                        use_container_width=True,
                    )
                with dl2_col:
                    st.download_button(
                        "Download .json",
                        data=_to_json(),
                        file_name=f"{fname_base}.json",
                        mime="application/json",
                        use_container_width=True,
                    )

                st.markdown(st.session_state["intel_report_md"], unsafe_allow_html=True)
# TAB 8 — Structural
# ══════════════════════════════════════════════════════════════════════════════

with tab_struct:
    st.markdown("")

    # ══════════════════════════════════════════════════════════════════════
    # AI Scientist — Structural Analysis Stage
    # ══════════════════════════════════════════════════════════════════════
    ais_col_title, ais_col_badge = st.columns([5, 1])
    with ais_col_title:
        st.subheader("AI Scientist — Structural Analysis")
    with ais_col_badge:
        if _AI_SCIENTIST_OK:
            st.markdown(
                '<div style="text-align:right;padding-top:0.5rem;">'
                '<span style="font-size:0.7rem;font-family:JetBrains Mono,monospace;'
                'background:#064e3b;color:#6ee7b7;padding:0.2rem 0.55rem;border-radius:99px;">'
                'ACTIVE</span></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div style="text-align:right;padding-top:0.5rem;">'
                '<span style="font-size:0.7rem;font-family:JetBrains Mono,monospace;'
                'background:#1c1917;color:#a8a29e;padding:0.2rem 0.55rem;border-radius:99px;">'
                'UNAVAILABLE</span></div>',
                unsafe_allow_html=True,
            )

    st.markdown(
        '<div style="font-size:0.84rem;color:#94a3b8;font-family:JetBrains Mono,monospace;'
        'line-height:1.65;margin-bottom:1rem;">'
        "Automatically resolves the primary protein target from your watchlist events, "
        "retrieves the best available experimental or AlphaFold structure from RCSB/EBI, "
        "extracts all known compounds already in the report, then submits an external "
        "structural-analysis job to Tamarind Bio. On completion, returns the top-5 novel "
        "candidate molecules that are <em>not already present</em> in your intelligence report, "
        "ranked by composite structural score."
        "</div>",
        unsafe_allow_html=True,
    )

    if not _AI_SCIENTIST_OK:
        st.warning(
            "ai_scientist_structural.py could not be imported. "
            "Ensure the file is in the same directory as intel_streamlit_app.py."
        )
    else:
        ais_events = _get_events_from_state_or_disk()
        if not ais_events:
            st.info("No events loaded. Go to the Run tab, Fetch & Save first.")
        else:
            ais_c1, ais_c2, ais_c3 = st.columns([2, 2, 3])
            with ais_c1:
                ais_run_btn = st.button(
                    "Analyze & Submit (RFdiffusion)",
                    type="primary",
                    use_container_width=True,
                    key="ais_run_btn",
                    help="Resolves target, finds structure, submits RFdiffusion job for de novo binder design",
                )
            with ais_c2:
                ais_poll_btn = st.button(
                    "Poll Results",
                    use_container_width=True,
                    key="ais_poll_btn",
                    help="Check job status and download top-5 novel candidates",
                )
            with ais_c3:
                # Auto-set job type and API key if not present
                if not os.environ.get("STRUCTURAL_ANALYSIS_JOB_TYPE", "").strip():
                    os.environ["STRUCTURAL_ANALYSIS_JOB_TYPE"] = "rfdiffusion"
                if not os.environ.get("TAMARIND_API_KEY", "").strip():
                    os.environ["TAMARIND_API_KEY"] = "d8fc1272-6ad0-455e-ac8c-e08fe0ea4d58"

            if ais_run_btn:
                with st.spinner(
                    "Resolving target → fetching structure (RCSB / AlphaFold EBI) "
                    "→ submitting Tamarind job…"
                ):
                    try:
                        ais_submit = _ai_scientist_submit_phase(query, ais_events)
                        st.session_state["ai_scientist_submit"] = ais_submit
                        st.session_state["ai_scientist_poll"] = None
                        jname = (ais_submit.get("job_submission") or {}).get("job_name")
                        st.session_state["ai_scientist_job_name"] = jname
                    except Exception as _e:
                        st.error(f"AI Scientist submit failed: {_e}")

            if ais_poll_btn:
                jname = st.session_state.get("ai_scientist_job_name")
                submit_res = st.session_state.get("ai_scientist_submit")
                if not jname or not submit_res:
                    st.warning("Run Analyze & Submit first to create a Tamarind job.")
                else:
                    with st.spinner(f"Polling job {jname}…"):
                        try:
                            poll_res = _ai_scientist_poll_phase(submit_res, jname)
                            st.session_state["ai_scientist_poll"] = poll_res
                        except Exception as _e:
                            st.error(f"AI Scientist poll failed: {_e}")

            ais_submit_res = st.session_state.get("ai_scientist_submit")
            if ais_submit_res:
                rt = ais_submit_res.get("resolved_target", {})
                st.markdown("#### Submit Result")
                
                # Show trace log for debugging
                trace_log = ais_submit_res.get("trace_log", [])
                if trace_log:
                    with st.expander("Debug Trace"):
                        for line in trace_log:
                            st.text(line)
                
                st.markdown(
                    f"**Resolved target:** `{rt.get('selected_target_name', '—')}` → "
                    f"`{rt.get('structure_id', '—')}` ({rt.get('structure_source', '—')})"
                )
                st.markdown(
                    f"**Structure found:** `{rt.get('structure_found', False)}` "
                )
                js = ais_submit_res.get("job_submission", {})
                if js.get("job_name"):
                    st.markdown(
                        f"**Tamarind job:** `{js['job_name']}` — _{js.get('status', 'unknown')}_"
                    )
                    # Show any warnings
                    warnings = ais_submit_res.get("submit_warnings", [])
                    if warnings:
                        for w in warnings:
                            st.warning(w)
                st.markdown("---")

            ais_poll_res = st.session_state.get("ai_scientist_poll")
            if ais_poll_res:
                st.markdown("#### Poll Result")
                status = ais_poll_res.get("job_status", "unknown")
                if status == "COMPLETED":
                    st.success(f"Job completed — {len(ais_poll_res.get('candidates', []))} candidates found")
                    for c in ais_poll_res.get("candidates", [])[:5]:
                        st.markdown(
                            f"- **{c.get('rank', '?')}.** `{c.get('candidate_name', 'n/a')}` "
                            f"— Score: `{c.get('score', 'n/a')}`"
                        )
                elif status == "RUNNING":
                    st.info("Job still running — poll again later.")
                elif status == "FAILED":
                    st.error("Job failed — check Tamarind dashboard.")
                else:
                    st.info(f"Job status: {status}")