"""
tamarind_intel.py — Structural Intelligence Layer (Features 17–20)

Integrates Tamarind Bio API into the competitive intelligence pipeline:

  17. Target structural intelligence   — AlphaFold structure prediction per target
                                         → pocket analysis, druggability, mutation impact
  18. Competitor molecule benchmarking — DiffDock all extracted compounds vs target
                                         → ranked binding confidence, threat assessment
  19. De novo gap filling              — RFdiffusion binder design for white-space targets
                                         → novel scaffolds for gaps found in Feature 12
  20. Selectivity risk flagging        — ThermoMPNN ΔΔG across KRAS mutants (G12C/G12D/WT)
                                         → flag if competitor selectivity claims look fragile

Design:
  - Jobs are async (5–30 min queue). Submit → persist job ID → poll later.
  - Pending jobs stored at ./runs/<query>/tamarind/pending.json
  - Completed results stored at ./runs/<query>/tamarind/<job_id>/
  - Claude (via ai_synthesis._call_claude) interprets downloaded results.
  - All features degrade gracefully if TAMARIND_API_KEY not set.

Setup:
  export TAMARIND_API_KEY="your_tamarind_key"

Usage:
  # Submit structural jobs triggered from latest watchlist run:
  python tamarind_intel.py "KRAS G12C"

  # Check and download completed jobs, then interpret:
  python tamarind_intel.py "KRAS G12C" --check-jobs

  # Run specific features:
  python tamarind_intel.py "KRAS G12C" --feature 17 18
  python tamarind_intel.py "KRAS G12C" --feature 19 --gap "KRAS G12C × Pancreatic Cancer"

  # From pipeline.py:
  python pipeline.py "KRAS G12C" --tamarind
  python pipeline.py "KRAS G12C" --check-jobs
"""

from __future__ import annotations

import json
import os
import sys
import re
import time
import argparse
import urllib.request
import urllib.error
import urllib.parse
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Optional
from collections import defaultdict

# ── local imports ───────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import (
    TrackedEvent, ProgramTimeline,
    _correlate_events, _dedup_events, _events_from_run, load_run_files,
    RUNS_DIR, _safe_query,
)

# ── Tamarind API client ──────────────────────────────────────────────────────

TAMARIND_BASE = "https://app.tamarind.bio/api/"

# Cache of available tool type strings, populated on first use
_TOOLS_CACHE: dict[str, dict] = {}


def _discover_tools() -> dict[str, dict]:
    """Call GET /tools to get exact type strings and settings from the live API."""
    global _TOOLS_CACHE
    if _TOOLS_CACHE:
        return _TOOLS_CACHE
    resp = _tamarind_request("GET", "tools")
    if isinstance(resp, list):
        _TOOLS_CACHE = {t.get("type", t.get("name", "")): t for t in resp}
    elif isinstance(resp, dict):
        tools = resp.get("tools", resp.get("data", []))
        _TOOLS_CACHE = {t.get("type", t.get("name", "")): t for t in tools}
    if _TOOLS_CACHE:
        print(f"    [Tamarind] Available tools: {sorted(_TOOLS_CACHE.keys())}")
    return _TOOLS_CACHE


def _resolve_tool_type(preferred: str, alternatives: list[str]) -> str:
    """
    Return the correct API type string for a tool.
    Tries preferred name first, then alternatives, then falls back to preferred.
    Uses /tools discovery if API key is set.
    """
    tools = _discover_tools()
    if not tools:
        return preferred   # no key or couldn't reach API — use preferred and let it fail naturally
    for name in [preferred] + alternatives:
        if name in tools:
            return name
    # Fuzzy match: case-insensitive substring
    preferred_lower = preferred.lower()
    for key in tools:
        if preferred_lower in key.lower() or key.lower() in preferred_lower:
            return key
    return preferred  # best effort


def _tamarind_key() -> Optional[str]:
    return os.environ.get("TAMARIND_API_KEY", "").strip() or None


def _tamarind_request(
    method: str,
    endpoint: str,
    payload: dict = None,
    binary: bool = False,
) -> Optional[dict | bytes]:
    """
    Make a Tamarind API call.  Returns parsed JSON dict, raw bytes (binary=True), or None.
    """
    api_key = _tamarind_key()
    if not api_key:
        print(f"  [Tamarind] ERROR: No API key set", file=sys.stderr)
        return None

    url  = TAMARIND_BASE + endpoint.lstrip("/")
    data = json.dumps(payload).encode() if payload else None
    req  = urllib.request.Request(
        url, data=data, method=method,
        headers={
            "x-api-key":    api_key,
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
            if binary:
                return raw
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return {"raw_text": raw.decode(errors="replace")}
    except urllib.error.HTTPError as e:
        body = e.read()[:500].decode(errors="replace")
        print(f"  [Tamarind] HTTP ERROR {e.code} {endpoint}: {body}", file=sys.stderr)
        print(f"  [Tamarind] API Key used (first 8 chars): {api_key[:8]}...", file=sys.stderr)
        return {"error": f"HTTP {e.code}", "body": body}
    except Exception as e:
        print(f"  [Tamarind] Request ERROR {endpoint}: {type(e).__name__}: {e}", file=sys.stderr)
        return None


def _submit_job(job_name: str, job_type: str, settings: dict) -> tuple[Optional[str], Optional[str]]:
    """Submit a job. Returns (job_name/ID string or None, error_reason or None)."""
    api_key = _tamarind_key()
    if not api_key:
        return None, "TAMARIND_API_KEY not set"
    
    resp = _tamarind_request("POST", "submit-job", {
        "jobName": job_name,
        "type":    job_type,
        "settings": settings,
    })
    if resp is None:
        return None, "API request failed - check network or API key validity"
    if isinstance(resp, dict) and "error" in resp:
        return None, f"API error: {resp['error']} - {resp.get('body', 'No details')}"
    raw = resp.get("raw_text", str(resp))
    # Response is plain text: "myJobName submitted to queue."
    if "submitted" in raw.lower() or job_name in raw:
        return job_name, None
    return None, f"Unexpected response: {raw[:200]}"


def _get_job_status(job_name: str) -> Optional[str]:
    """Returns 'COMPLETED', 'RUNNING', 'QUEUED', 'FAILED', or None."""
    resp = _tamarind_request("GET", f"jobs?jobName={urllib.parse.quote(job_name)}")
    if not resp:
        return None
    jobs = resp if isinstance(resp, list) else resp.get("jobs", [])
    for job in jobs:
        if job.get("jobName") == job_name:
            return job.get("status", "UNKNOWN").upper()
    return None


def _download_result(job_name: str, file_path: str) -> Optional[bytes]:
    """Download a specific result file from a completed job."""
    return _tamarind_request("POST", "result", {
        "jobName":  job_name,
        "filePath": file_path,
    }, binary=True)


# ── Persistence: pending job queue ──────────────────────────────────────────

def _pending_path(query: str, runs_dir: str) -> str:
    d = os.path.join(runs_dir, _safe_query(query), "tamarind")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "pending.json")


def _load_pending(query: str, runs_dir: str) -> list[dict]:
    path = _pending_path(query, runs_dir)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return json.load(f)


def _save_pending(query: str, runs_dir: str, jobs: list[dict]) -> None:
    with open(_pending_path(query, runs_dir), "w") as f:
        json.dump(jobs, f, indent=2)


def _results_dir(query: str, job_name: str, runs_dir: str) -> str:
    d = os.path.join(runs_dir, _safe_query(query), "tamarind", job_name)
    os.makedirs(d, exist_ok=True)
    return d


def _enqueue_job(
    query: str, runs_dir: str,
    job_name: str, job_type: str, feature: int,
    context: dict,          # whatever Claude will need to interpret results
    result_files: list[str] = None,  # expected output file paths
) -> None:
    jobs = _load_pending(query, runs_dir)
    # Avoid duplicates
    if any(j["job_name"] == job_name for j in jobs):
        print(f"    ↩  Job already queued: {job_name}")
        return
    jobs.append({
        "job_name":    job_name,
        "job_type":    job_type,
        "feature":     feature,
        "submitted_at": datetime.now().isoformat(),
        "status":      "SUBMITTED",
        "context":     context,
        "result_files": result_files or [],
    })
    _save_pending(query, runs_dir, jobs)


# ── Helpers: sequences, SMILES, UniProt ─────────────────────────────────────

# Well-known oncology target sequences (UniProt canonical)
# Keyed by common name → UniProt ID for live fetch, with hardcoded fallback
_KNOWN_SEQUENCES: dict[str, str] = {
    # KRAS G12C mutant (P01116 with G12C substitution)
    "KRAS G12C": (
        "MTEYKLVVVGACGVGKSALTIQLIQNHFVDEYDPTIEDSY"
        "RKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRNGQGDVGA"
        "QNLPSQRAAINLVRNVSRAQAENVESAFQEALEQYKEDLAE"
        "EKVSGELLSNFLPQSRTPVQQPSTPGWRHQRESGRHKSSGA"
        "GGSVNRATAQQNRAANQDLPAQHRNAGKSGVFKKKGKSV"
    ),
    "KRAS": (
        "MTEYKLVVVGAGVGKSALTIQLIQNHFVDEYDPTIEDSY"
        "RKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRNGQGDVGA"
        "QNLPSQRAAINLVRNVSRAQAENVESAFQEALEQYKEDLAE"
        "EKVSGELLSNFLPQSRTPVQQPSTPGWRHQRESGRHKSSGA"
        "GGSVNRATAQQNRAANQDLPAQHRNAGKSGVFKKKGKSV"
    ),
    "EGFR": (
        "MRPSGTAGAALLALLAALCPASRALEEKKVCQGTSNKLTQLGTFEDHFLSLQRMFNNCEVVLGNLEITYVQRNYDLSFLKTIQEVAGYVLIALNTVERIPLENLQIIRGNMYYENSYALAVLSNYDANKTGLKELPMRNLQEILHGAVRFSNNPALCNVESIQWRDIVSSDFLSNMSMDFQNHLGSCQKCDPSCPNGSCWGAGEENCQKLTKIICAQQCSGRCRGKSPSDCCHNQCAAGCTGPRESDCLVCRKFRDEATCKDTCPPLMLYNPTTYQMDVNPEGKYSFGATCVKKCPRNYVVTDHGSCVRACGADSYEMEEDGVRKCKKCEGPCRKVCNGIGIGEFKDSLSINATNIKHFKNCTSISGDLHILPVAFRGDSFTHTPPLDPQELDILKTVKEITGFLLIQAWPENRTDLHAFENLEIIRGRTKQHGQFSLAVVSLNITSLGLRSLKEISDGDVIISGNKNLCYANTINWKKLFGTSGQKTKIISNRGENSCKATGQVCHALCSPEGCWGPEPRDCVSCRNVSRGRECVDKCNLLEGEPREFVENSECIQCHPECLPQAMNITCTGRGPDNCIQCAHYIDGPHCVKTCPAGVMGENNTLVWKYADAGHVCHLCHPNCTYGCTGPGLEGCPTNGPKIPSIATGMVGALLLLLVVALGIGLFMRRRHIVRKRTLRRLLQERELVEPLTPSGEAPNQALLRILKETEFKKIKVLGSGAFGTVYKGLWIPEGEKVKIPVAIKELREATSPKANKEILDEAYVMASVDNPHVCRLLGICLTSTVQLITQLMPFGCLLDYVREHKDNIGSQYLLNWCVQIAKGMNYLEDRRLVHRDLAARNVLVKTPQHVKITDFGLAKLLGAEEKEYHAEGGKVPIKWMALESILHRIYTHQSDVWSYGVTVWELMTFGSKPYDGIPASEISSILEKGERLPQPPICTIDVYMIMVKCWMIDADSRPKFRELIIEFSKMARDPQRYLVIQGDERMHLPSPTDSNFYRALMDEEDMDDVVDADEYLIPQQGFFSSPSTSRTPLLSSLSATSNNSTVACIDRNGLQSCPIKEDSFLQRYSSDPTGALTEDSIDDTFLPVPEYINQSVPKRPAGSVQNPVYHNQPLNPAPSRDPHYQDPHSTAVGNPEYLNTVQPTCVNSTFDSPAHWAQKGSHQISLDNPDYQQDFFPKEAKPNGIFKGSTAENAEYLRVAPQSSEFIGA"
    ),
}

_KNOWN_SMILES: dict[str, str] = {
    # Approved KRAS G12C inhibitors
    "sotorasib":  "CC1=NC2=NC(=NC(=C2C(=C1)C3=CC(=CC(=C3)F)F)Cl)NC4=CC=C(C=C4)C(F)(F)F",
    "adagrasib":  "CC1CC(=O)N2CC(C2=N1)C3=CC4=C(C=C3)N=C(N4)NC5=CC=C(C=C5)N6CCNCC6",
    "mrtx849":    "CC1CC(=O)N2CC(C2=N1)C3=CC4=C(C=C3)N=C(N4)NC5=CC=C(C=C5)N6CCNCC6",
    # Common EGFR inhibitors
    "osimertinib":"COC1=CC2=C(C=C1OCCCN3CCN(CC3)C)NC(=O)/C=C/CN4CCCC4",
    "erlotinib":  "CCCOC1=CC2=C(C=C1OCC)C(=NC=N2)NC3=CC=CC(=C3)C#C",
}


def _fetch_uniprot_sequence(uniprot_id: str) -> Optional[str]:
    """Fetch canonical FASTA sequence from UniProt (free, no key)."""
    url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta"
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            fasta = resp.read().decode()
        lines = fasta.strip().split("\n")
        return "".join(l for l in lines if not l.startswith(">"))
    except Exception:
        return None


def _get_sequence(target_name: str) -> Optional[str]:
    """Get protein sequence for a target — hardcoded → UniProt lookup."""
    name_upper = target_name.upper().strip()
    for key, seq in _KNOWN_SEQUENCES.items():
        if key.upper() in name_upper or name_upper in key.upper():
            return seq

    # Try UniProt search as fallback
    UNIPROT_IDS = {
        "KRAS": "P01116", "EGFR": "P00533", "BRAF": "P15056",
        "ALK":  "Q9UM73", "MET":  "P08581", "RET":  "P07949",
        "CDK4": "P11802", "CDK6": "Q00534", "BRCA1":"P38398",
    }
    for gene, uid in UNIPROT_IDS.items():
        if gene in name_upper:
            seq = _fetch_uniprot_sequence(uid)
            if seq:
                print(f"    → Fetched {gene} sequence from UniProt ({uid}): {len(seq)} aa")
                return seq
    return None


def _fetch_pubchem_smiles(compound_name: str) -> Optional[str]:
    """Look up SMILES for a compound name via PubChem (free, no key)."""
    # First check hardcoded
    for key, smiles in _KNOWN_SMILES.items():
        if key.lower() in compound_name.lower():
            return smiles

    name_enc = urllib.parse.quote(compound_name)
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{name_enc}/property/CanonicalSMILES/JSON"
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            data = json.loads(resp.read())
        props = data.get("PropertyTable", {}).get("Properties", [])
        if props:
            smiles = props[0].get("CanonicalSMILES")
            print(f"    → PubChem SMILES for {compound_name}: {smiles[:60]}…")
            return smiles
    except Exception:
        pass
    return None


# ── Claude interpretation helper ─────────────────────────────────────────────

def _interpret_with_claude(system: str, user: str) -> Optional[str]:
    """Call Claude for structural result interpretation.  Falls back to None."""
    try:
        from ai_synthesis import _call_claude
        return _call_claude(system, user, max_tokens=800, expect_json=False)
    except ImportError:
        return None


# ══════════════════════════════════════════════════════════════════════════════
# Feature 17 — Target Structural Intelligence (AlphaFold)
# ══════════════════════════════════════════════════════════════════════════════

def submit_alphafold_jobs(
    query: str,
    events: list[TrackedEvent],
    runs_dir: str = RUNS_DIR,
    max_targets: int = 3,
) -> list[str]:
    """
    Feature 17: Submit AlphaFold structure prediction for top targets extracted
    from the watchlist.  Returns list of submitted job names.
    """
    from collections import Counter
    target_counts = Counter(t for ev in events for t in ev.targets)
    top_targets = [t for t, _ in target_counts.most_common(max_targets)]

    submitted = []
    for target in top_targets:
        seq = _get_sequence(target)
        if not seq:
            print(f"    ⚠  No sequence found for {target} — skipping AlphaFold")
            continue

        job_name = f"af_{_safe_query(target)}_{datetime.now().strftime('%Y%m%d%H%M%S')}"
        print(f"    Submitting AlphaFold for {target} ({len(seq)} aa)…")

        job_type = _resolve_tool_type("alphafold", ["alphafold2", "alphafold-2"])
        result = _submit_job(job_name, job_type, {
            "sequence":    seq,
            "numModels":   "1",       # must be string enum: "1"–"5"
            "numRecycles": 3,
            "useMSA":      True,
            "numRelax":    0,
        })
        if result:
            print(f"      ✓ Queued: {job_name}")
            _enqueue_job(query, runs_dir, job_name, "alphafold", 17, {
                "target":   target,
                "sequence": seq[:60] + "…",
                "query":    query,
                "competing_companies": sorted({
                    c for ev in events if target in ev.targets
                    for c in ev.company_names
                })[:5],
            }, result_files=["best_model.pdb", "scores.json"])
            submitted.append(job_name)
        else:
            print(f"      ✗ Submission failed for {target}")

    return submitted


def interpret_alphafold_result(job: dict, pdb_bytes: bytes) -> str:
    """
    Interpret AlphaFold output.  Since we can't run PyMOL, we analyse the PDB
    text for structural features (chain length, confidence via B-factor, etc.)
    and ask Claude to interpret competitive implications.
    """
    ctx     = job["context"]
    target  = ctx.get("target", "Unknown")
    companies = ctx.get("competing_companies", [])

    # Parse basic PDB stats from text
    pdb_text  = pdb_bytes.decode(errors="replace")
    ca_lines  = [l for l in pdb_text.split("\n") if l.startswith("ATOM") and " CA " in l]
    n_residues = len(ca_lines)

    # B-factors in AlphaFold PDBs encode pLDDT confidence (0–100)
    bfactors = []
    for line in ca_lines:
        try:
            bfactors.append(float(line[60:66].strip()))
        except (ValueError, IndexError):
            pass

    mean_plddt = sum(bfactors) / len(bfactors) if bfactors else 0.0
    high_conf  = sum(1 for b in bfactors if b > 70) / max(len(bfactors), 1)

    pdb_summary = (
        f"Target: {target}\n"
        f"Residues modelled: {n_residues}\n"
        f"Mean pLDDT confidence: {mean_plddt:.1f}/100\n"
        f"High-confidence residues (>70): {high_conf:.0%}\n"
        f"Competing companies tracked: {', '.join(companies) or 'none identified'}\n"
    )

    llm_text = _interpret_with_claude(
        system=(
            "You are a structural biologist and drug discovery expert. "
            "Given AlphaFold structural summary data, provide 2–3 sentences of competitive "
            "intelligence commentary: Is the pocket druggable? What does confidence tell us "
            "about the target's tractability? What should a drug discovery team watch for?"
        ),
        user=(
            f"AlphaFold prediction summary for a competitive intelligence query on '{job['context']['query']}':\n\n"
            f"{pdb_summary}\n"
            f"Provide 2–3 sentences of strategic commentary on druggability and competitive positioning."
        ),
    )

    lines = [
        f"  🧬 Feature 17 — AlphaFold: {target}",
        f"     Residues: {n_residues}  |  Mean pLDDT: {mean_plddt:.1f}  "
        f"|  High-conf: {high_conf:.0%}",
        f"     Competitors tracked: {', '.join(companies) or 'none'}",
    ]
    if llm_text:
        lines.append(f"     💡 {llm_text.strip()}")
    else:
        if mean_plddt > 80:
            lines.append("     💡 High-confidence structure — well-folded target, likely druggable pocket.")
        elif mean_plddt > 60:
            lines.append("     💡 Moderate confidence — some disordered regions; binding site accessibility uncertain.")
        else:
            lines.append("     💡 Low confidence — largely disordered; may require experimental structure.")
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# Feature 18 — Competitor Molecule Benchmarking (DiffDock)
# ══════════════════════════════════════════════════════════════════════════════

def submit_diffdock_jobs(
    query: str,
    events: list[TrackedEvent],
    runs_dir: str = RUNS_DIR,
    max_compounds: int = 5,
    target_pdb_job: str = None,   # job_name of a prior AlphaFold run to use as receptor
) -> list[str]:
    """
    Feature 18: Dock all extracted compounds against the primary target.
    Uses a prior AlphaFold PDB if available, otherwise skips.
    """
    from collections import Counter
    compound_counts = Counter(c for ev in events for c in ev.compound_names)
    top_compounds   = [c for c, _ in compound_counts.most_common(max_compounds)]
    target_counts   = Counter(t for ev in events for t in ev.targets)
    primary_target  = target_counts.most_common(1)[0][0] if target_counts else None

    if not top_compounds:
        print("    ⚠  No compounds extracted — skipping DiffDock")
        return []
    if not primary_target:
        print("    ⚠  No primary target identified — skipping DiffDock")
        return []
    if not target_pdb_job:
        # Look for a completed AlphaFold job we can chain from
        pending = _load_pending(query, runs_dir)
        af_jobs = [j for j in pending if j["job_type"] == "alphafold"
                   and j["context"].get("target", "").upper() == primary_target.upper()
                   and j["status"] == "COMPLETED"]
        if af_jobs:
            target_pdb_job = af_jobs[-1]["job_name"]
            print(f"    Using AlphaFold result: {target_pdb_job}")
        else:
            print(f"    ⚠  No completed AlphaFold job for {primary_target}")
            print(f"       Run Feature 17 first, then --check-jobs, then retry Feature 18")
            return []

    submitted = []
    for compound in top_compounds:
        smiles = _fetch_pubchem_smiles(compound)
        if not smiles:
            print(f"    ⚠  No SMILES found for {compound} — skipping")
            continue

        job_name = f"dd_{_safe_query(compound)}_{datetime.now().strftime('%Y%m%d%H%M%S')}"
        print(f"    Submitting DiffDock: {compound} vs {primary_target}…")

        dd_type = _resolve_tool_type("diffdock", ["diffDock", "DiffDock"])
        result = _submit_job(job_name, dd_type, {
            "proteinFile":  f"{target_pdb_job}/best_model.pdb",
            "ligandSmiles": smiles,
            "numPoses":     5,
        })
        if result:
            print(f"      ✓ Queued: {job_name}")
            _enqueue_job(query, runs_dir, job_name, "diffdock", 18, {
                "compound":       compound,
                "smiles":         smiles[:80],
                "target":         primary_target,
                "query":          query,
                "target_pdb_job": target_pdb_job,
            }, result_files=["confidence_scores.json", "pose_0.sdf"])
            submitted.append(job_name)

    return submitted


def interpret_diffdock_result(job: dict, scores_bytes: bytes, all_jobs: list[dict]) -> str:
    """
    Interpret DiffDock confidence scores in competitive context.
    Compares this compound's score against all other DiffDock jobs for the same target.
    """
    ctx      = job["context"]
    compound = ctx.get("compound", "Unknown")
    target   = ctx.get("target",   "Unknown")

    try:
        scores_data = json.loads(scores_bytes)
        # DiffDock returns list of pose scores; top-1 is most relevant
        if isinstance(scores_data, list):
            top_score = max(scores_data) if scores_data else 0.0
        else:
            top_score = scores_data.get("confidence", scores_data.get("score", 0.5))
    except (json.JSONDecodeError, TypeError):
        # Try parsing as text
        text = scores_bytes.decode(errors="replace")
        nums = re.findall(r"[-+]?\d*\.\d+|\d+", text)
        top_score = max(float(n) for n in nums) if nums else 0.5

    # Gather all completed DiffDock scores for the same target for ranking
    sibling_scores: dict[str, float] = {compound: top_score}
    for j in all_jobs:
        if (j["job_type"] == "diffdock"
                and j["status"] == "COMPLETED"
                and j["context"].get("target") == target
                and j["job_name"] != job["job_name"]):
            cached = j.get("cached_score")
            if cached is not None:
                sibling_scores[j["context"]["compound"]] = cached

    ranking = sorted(sibling_scores.items(), key=lambda x: x[1], reverse=True)
    rank_pos = next((i+1 for i, (c, _) in enumerate(ranking) if c == compound), 1)

    # Threat tier
    if top_score >= 0.75:
        tier = "HIGH THREAT"
    elif top_score >= 0.50:
        tier = "MEDIUM THREAT"
    else:
        tier = "LOW THREAT"

    llm_text = _interpret_with_claude(
        system=(
            "You are a medicinal chemist and competitive intelligence analyst. "
            "Interpret DiffDock docking confidence scores (0–1 scale, higher = better predicted binding). "
            "Give 2 sentences: threat assessment of this competitor molecule, "
            "and what it means for the watched drug program."
        ),
        user=(
            f"DiffDock result for competitive intelligence on '{ctx.get('query', '')}':\n"
            f"  Compound: {compound}\n"
            f"  Target: {target}\n"
            f"  Top-1 confidence score: {top_score:.3f}\n"
            f"  Ranking vs other tracked compounds: #{rank_pos} of {len(ranking)}\n"
            f"  All tracked scores: {dict(ranking)}\n\n"
            f"Provide 2-sentence competitive assessment."
        ),
    )

    lines = [
        f"  🔬 Feature 18 — DiffDock: {compound} vs {target}",
        f"     Score: {top_score:.3f}  |  Rank: #{rank_pos}/{len(ranking)}  |  {tier}",
    ]
    if len(ranking) > 1:
        lines.append("     All compounds ranked:")
        for i, (c, s) in enumerate(ranking, 1):
            marker = " ◀" if c == compound else ""
            lines.append(f"       {i}. {c:<25} {s:.3f}{marker}")
    if llm_text:
        lines.append(f"     💡 {llm_text.strip()}")
    else:
        lines.append(f"     💡 {tier}: score {top_score:.2f} {'indicates strong binding potential' if top_score > 0.6 else 'suggests limited binding, low competitive threat'}.")

    # Cache score back to job record for future sibling comparisons
    job["cached_score"] = top_score
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# Feature 19 — De Novo Gap Filling (RFdiffusion)
# ══════════════════════════════════════════════════════════════════════════════

def submit_rfdiffusion_jobs(
    query: str,
    events: list[TrackedEvent],
    runs_dir: str = RUNS_DIR,
    gap_description: str = None,   # override: specific gap to design for
    num_designs: int = 5,
) -> list[str]:
    """
    Feature 19: Design novel protein binders for white-space target × indication gaps.
    Requires a completed AlphaFold PDB for the target.
    """
    # Find gap target from events: targets with only 1 company = white space
    from collections import Counter, defaultdict
    target_coverage: dict[str, set] = defaultdict(set)
    for ev in events:
        for t in ev.targets:
            target_coverage[t].update(ev.company_names)

    sparse_targets = [
        (t, cos) for t, cos in target_coverage.items()
        if len(cos) <= 1 and len(t) >= 3
    ]
    if not sparse_targets and not gap_description:
        # Fall back to the most-mentioned target
        tc = Counter(t for ev in events for t in ev.targets)
        if tc:
            primary = tc.most_common(1)[0][0]
            sparse_targets = [(primary, set())]
        else:
            print("    ⚠  No suitable gap target found for RFdiffusion")
            return []

    target = sparse_targets[0][0] if sparse_targets else query.split()[0]
    gap_label = gap_description or f"{target} — white space (≤1 company tracked)"

    # Find completed AlphaFold job for this target (exact match, then fuzzy)
    pending = _load_pending(query, runs_dir)
    af_jobs = [j for j in pending
               if j["job_type"] == "alphafold"
               and j["context"].get("target", "").upper() == target.upper()
               and j["status"] == "COMPLETED"]

    # Fuzzy fallback: any completed AlphaFold where target is a substring
    if not af_jobs:
        af_jobs = [j for j in pending
                   if j["job_type"] == "alphafold"
                   and j["status"] == "COMPLETED"
                   and (target.upper() in j["context"].get("target","").upper()
                        or j["context"].get("target","").upper() in target.upper())]

    if not af_jobs:
        print(f"    ⚠  No completed AlphaFold structure for {target}")
        print("       Run Feature 17 → --check-jobs → then retry Feature 19")
        return []

    pdb_job = af_jobs[-1]["job_name"]

    # G12C hotspot residues — known switch-II pocket
    hotspots = _HOTSPOTS.get(target.upper(), [])
    job_name = f"rfd_{_safe_query(target)}_{datetime.now().strftime('%Y%m%d%H%M%S')}"
    print(f"    Submitting RFdiffusion binder design for {target} (gap: {gap_label[:50]})…")
    if hotspots:
        print(f"      Hotspot residues: {hotspots}")

    settings: dict = {
        "task":          "binder_design",
        "pdbFile":       f"{pdb_job}/best_model.pdb",
        "targetChains":  ["A"],       # required by Tamarind RFdiffusion API
        "binderLength":  "50-80",
        "numDesigns":    num_designs,
        "verify":        True,
    }
    if hotspots:
        settings["binderHotspots"] = hotspots

    rfd_type = _resolve_tool_type("rfdiffusion", ["rfDiffusion", "RFdiffusion", "rf_diffusion"])
    result = _submit_job(job_name, rfd_type, settings)
    if result:
        print(f"      ✓ Queued: {job_name}")
        _enqueue_job(query, runs_dir, job_name, "rfdiffusion", 19, {
            "target":         target,
            "gap_label":      gap_label,
            "pdb_job":        pdb_job,
            "hotspots":       hotspots,
            "num_designs":    num_designs,
            "query":          query,
        }, result_files=["designs.pdb", "scores.json", "verified_designs.csv"])
        return [job_name]
    return []


# Known binding hotspot residues for competitive targets
_HOTSPOTS: dict[str, list[str]] = {
    "KRAS":    ["G12", "C12", "Y32", "Q61"],   # switch-I/II pocket
    "KRAS G12C": ["C12", "G13", "Y32", "Q61"],
    "EGFR":    ["L858", "T790", "C797"],
    "BRAF":    ["V600", "L505", "F595"],
    "CDK4":    ["V96",  "D97",  "K35"],
    "CDK6":    ["V101", "D102", "K43"],
}


def interpret_rfdiffusion_result(job: dict, scores_bytes: bytes) -> str:
    """Interpret RFdiffusion binder design results."""
    ctx    = job["context"]
    target = ctx.get("target", "Unknown")
    gap    = ctx.get("gap_label", "")
    n_des  = ctx.get("num_designs", 5)

    # Parse scores
    n_passed = 0
    best_ipae = None
    try:
        scores = json.loads(scores_bytes)
        if isinstance(scores, list):
            n_passed  = sum(1 for s in scores if s.get("verified", False) or s.get("pae_interaction", 99) < 20)
            ipae_vals = [s.get("pae_interaction", s.get("ipae")) for s in scores
                         if s.get("pae_interaction") is not None or s.get("ipae") is not None]
            best_ipae = min(ipae_vals) if ipae_vals else None
    except (json.JSONDecodeError, TypeError, AttributeError):
        pass

    llm_text = _interpret_with_claude(
        system=(
            "You are a protein engineer and competitive intelligence analyst. "
            "Interpret RFdiffusion binder design results for a drug discovery gap. "
            "Give 2–3 sentences: what does the design quality imply for filling the gap, "
            "and what would be the next experimental step?"
        ),
        user=(
            f"RFdiffusion binder design results for '{ctx.get('query', '')}':\n"
            f"  Target: {target}\n"
            f"  Gap being filled: {gap}\n"
            f"  Designs attempted: {n_des}\n"
            f"  Designs passing verification: {n_passed}\n"
            f"  Best interface PAE (lower=better): {f'{best_ipae:.1f}' if best_ipae is not None else 'N/A'}\n"
            f"  Hotspot residues targeted: {', '.join(ctx.get('hotspots', []))}\n\n"
            f"Provide 2-3 sentences of strategic commentary on the design quality "
            f"and implications for filling this competitive gap."
        ),
    )

    lines = [
        f"  🧪 Feature 19 — RFdiffusion: Novel binders for {target}",
        f"     Gap addressed: {gap[:70]}",
        f"     Designs generated: {n_des}  |  Passed verification: {n_passed}",
    ]
    if best_ipae is not None:
        lines.append(f"     Best interface PAE: {best_ipae:.1f} (< 10 = excellent)")
    if llm_text:
        lines.append(f"     💡 {llm_text.strip()}")
    else:
        if n_passed > 0:
            lines.append(
                f"     💡 {n_passed}/{n_des} designs passed verification — "
                "viable starting scaffolds for the identified white space. "
                "Recommend SPR validation as next step."
            )
        else:
            lines.append(
                "     💡 No designs passed verification — target may require different hotspot "
                "selection or longer binder length. Try extending binderLength to 80–120."
            )
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# Feature 20 — Selectivity Risk Flagging (ThermoMPNN)
# ══════════════════════════════════════════════════════════════════════════════


def submit_thermoMPNN_jobs(
    query: str,
    events: list[TrackedEvent],
    runs_dir: str = RUNS_DIR,
) -> list[str]:
    """
    Feature 20: Submit ThermoMPNN site-saturation mutagenesis on completed AlphaFold structure.
    ThermoMPNN takes a PDB file (not a sequence) — must chain from Feature 17.
    Outputs ΔΔG for every point mutation; we use this to compare mutant vs WT stability.
    """
    from collections import Counter
    target_counts  = Counter(t for ev in events for t in ev.targets)
    primary_target = target_counts.most_common(1)[0][0] if target_counts else None

    if not primary_target:
        print("    ⚠  No primary target for selectivity analysis")
        return []

    # ThermoMPNN requires a PDB — find a completed AlphaFold job
    pending = _load_pending(query, runs_dir)
    af_jobs = [j for j in pending
               if j["job_type"] == "alphafold"
               and j["status"] == "COMPLETED"]

    if not af_jobs:
        print(f"    ⚠  ThermoMPNN needs a completed AlphaFold structure.")
        print(f"       Run Feature 17 → --check-jobs → then retry Feature 20")
        return []

    pdb_job = af_jobs[-1]["job_name"]

    # Check if any competitor claims selectivity in the watchlist
    selectivity_events = [
        ev for ev in events
        if any(kw in (ev.title + " " + (ev.summary or "")).lower()
               for kw in ["selective", "selectivity", "g12c-specific", "mutant-specific",
                          "wild-type sparing", "wt-sparing"])
    ]

    job_name = f"thermo_{_safe_query(primary_target)}_{datetime.now().strftime('%Y%m%d%H%M%S')}"
    thermo_type = _resolve_tool_type("thermoMPNN", ["thermo-mpnn", "thermompnn", "ThermoMPNN"])
    print(f"    Submitting ThermoMPNN site-saturation for {primary_target} (using {pdb_job})…")

    result = _submit_job(job_name, thermo_type, {
        "pdbFile": f"{pdb_job}/best_model.pdb",
        "chains":  ["A"],
    })

    if result:
        print(f"      ✓ Queued: {job_name}")
        _enqueue_job(query, runs_dir, job_name, thermo_type, 20, {
            "target":              primary_target,
            "pdb_job":             pdb_job,
            "query":               query,
            "selectivity_claimed": len(selectivity_events) > 0,
            "claiming_companies":  list({
                c for ev in selectivity_events for c in ev.company_names
            })[:3],
        }, result_files=["ddg_predictions.csv", "results.csv"])
        return [job_name]

    return []


def interpret_thermoMPNN_results(
    query: str,
    completed_thermo_jobs: list[tuple[dict, bytes]],
) -> str:
    """
    Interpret ThermoMPNN site-saturation results.
    Output is a CSV of every point mutation with ddG_pred (kcal/mol).
    We identify the most stabilizing / destabilizing mutations and flag
    positions relevant to known mutation hotspots (e.g. G12 in KRAS).
    """
    if not completed_thermo_jobs:
        return ""

    job, result_bytes = completed_thermo_jobs[0]
    ctx    = job["context"]
    target = ctx.get("target", "Unknown")
    selectivity_claimed = ctx.get("selectivity_claimed", False)
    claiming_cos        = ctx.get("claiming_companies", [])

    # Parse CSV output: columns include position, wildtype_aa, mutant_aa, ddg_pred
    mutations: list[dict] = []
    try:
        import csv, io
        text = result_bytes.decode(errors="replace")
        reader = csv.DictReader(io.StringIO(text))
        for row in reader:
            # Normalise column names (Tamarind may vary)
            ddg_key = next((k for k in row if "ddg" in k.lower()), None)
            pos_key = next((k for k in row if "pos" in k.lower() or "residue" in k.lower()), None)
            wt_key  = next((k for k in row if "wild" in k.lower() or k.lower() in ("wt", "wildtype", "wt_aa")), None)
            mut_key = next((k for k in row if "mut" in k.lower() and k != wt_key), None)
            if ddg_key:
                try:
                    mutations.append({
                        "pos": row.get(pos_key, "?"),
                        "wt":  row.get(wt_key,  "?"),
                        "mut": row.get(mut_key, "?"),
                        "ddg": float(row[ddg_key]),
                    })
                except (ValueError, KeyError):
                    pass
    except Exception:
        pass

    # Identify mutations at known competitive hotspots
    hotspot_positions = {"12", "13", "61", "146"}  # KRAS key positions
    hotspot_muts = [m for m in mutations if str(m["pos"]) in hotspot_positions]

    # Top stabilizing (most negative ddG) and destabilizing mutations
    stabilizing   = sorted(mutations, key=lambda m: m["ddg"])[:5]
    destabilizing = sorted(mutations, key=lambda m: m["ddg"], reverse=True)[:5]

    top_stab  = ", ".join(f'{m["wt"]}{m["pos"]}{m["mut"]} ({m["ddg"]:+.2f})' for m in stabilizing[:3])
    top_destab = ", ".join(f'{m["wt"]}{m["pos"]}{m["mut"]} ({m["ddg"]:+.2f})' for m in destabilizing[:3])
    summary_text = (
        f"Target: {target}\n"
        f"Total mutations scored: {len(mutations)}\n"
        f"Hotspot mutations (pos {', '.join(sorted(hotspot_positions))}): {len(hotspot_muts)}\n"
        f"Most stabilizing: {top_stab}\n"
        f"Most destabilizing: {top_destab}\n"
        f"Selectivity claimed by competitor: {selectivity_claimed}\n"
        f"Claiming companies: {', '.join(set(claiming_cos)) or 'none'}\n"
    )

    llm_text = _interpret_with_claude(
        system=(
            "You are a structural biologist and competitive intelligence analyst. "
            "Given ThermoMPNN site-saturation mutagenesis results (ΔΔG, kcal/mol) "
            "for a drug target, assess selectivity risk and competitive implications. "
            "Negative ΔΔG = stabilizing mutation; Positive = destabilizing. "
            "Reply in 2–3 sentences."
        ),
        user=(
            f"ThermoMPNN site-saturation results for '{query}':\n\n"
            f"{summary_text}\n"
            f"Focus on: are hotspot positions (G12, G13, Q61) tolerant of mutation? "
            f"Does this support or challenge competitor selectivity claims?"
        ),
    )

    lines = [
        f"  🌡️ Feature 20 — ThermoMPNN: {target} site-saturation mutagenesis",
        f"     Mutations scored: {len(mutations)}  |  Hotspot positions: {len(hotspot_muts)}",
        f"     Selectivity claimed: {'YES — ' + ', '.join(set(claiming_cos)) if selectivity_claimed and claiming_cos else 'not detected in watchlist'}",
    ]
    if stabilizing:
        stab_str = ", ".join(f'{m["wt"]}{m["pos"]}{m["mut"]} ({m["ddg"]:+.2f})' for m in stabilizing[:3])
        lines.append(f"     Top stabilizing  : {stab_str}")
    if destabilizing:
        destab_str = ", ".join(f'{m["wt"]}{m["pos"]}{m["mut"]} ({m["ddg"]:+.2f})' for m in destabilizing[:3])
        lines.append(f"     Most destabilizing: {destab_str}")
    if hotspot_muts:
        lines.append(f"     Hotspot ΔΔG summary:")
        for m in sorted(hotspot_muts, key=lambda x: x["ddg"])[:6]:
            flag = " ⚠" if abs(m["ddg"]) < 0.5 else ""
            lines.append(f"       {m['wt']}{m['pos']}{m['mut']}: {m['ddg']:+.2f} kcal/mol{flag}")
    if llm_text:
        lines.append(f"     💡 {llm_text.strip()}")
    elif mutations:
        lines.append(
            "     💡 Site-saturation complete — check hotspot ΔΔG values to assess "
            "whether competitor selectivity at G12C is thermodynamically supported."
        )
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# Job polling + download + interpret (--check-jobs)
# ══════════════════════════════════════════════════════════════════════════════

def check_and_interpret_jobs(query: str, runs_dir: str = RUNS_DIR) -> str:
    """
    Poll all pending Tamarind jobs, download completed ones, and interpret results.
    Call with --check-jobs flag after submitting.
    """
    pending = _load_pending(query, runs_dir)
    if not pending:
        return "  No pending Tamarind jobs found."

    lines = [
        "═" * 68,
        f"  TAMARIND STRUCTURAL RESULTS — {query}",
        f"  {len(pending)} tracked job(s)",
        "═" * 68,
    ]

    updated      = False
    thermo_batch: list[tuple[dict, bytes]] = []

    for job in pending:
        jname  = job["job_name"]
        jtype  = job["job_type"]
        status = job.get("status", "SUBMITTED")

        if status == "COMPLETED":
            lines.append(f"\n  ✓ {jname} [{jtype}] — already processed")
            continue

        lines.append(f"\n  Checking {jname} [{jtype}]…")
        live_status = _get_job_status(jname)

        if live_status is None:
            lines.append("    ⚠  Could not reach Tamarind API — check TAMARIND_API_KEY")
            continue

        lines.append(f"    Status: {live_status}")

        if live_status in ("QUEUED", "RUNNING"):
            lines.append("    ⏳ Still running — check back later")
            continue

        if live_status == "FAILED":
            job["status"] = "FAILED"
            updated = True
            lines.append("    ✗ Job failed")
            continue

        if live_status == "COMPLETED":
            job["status"] = "COMPLETED"
            updated = True

            # Download primary result file
            result_files = job.get("result_files", [])
            primary_file = result_files[0] if result_files else "scores.json"
            result_bytes = _download_result(jname, primary_file)

            if result_bytes is None:
                # Try common fallbacks
                for fallback in ("ddg_predictions.csv", "results.csv",
                                 "scores.json", "best_model.pdb", "results.json"):
                    result_bytes = _download_result(jname, fallback)
                    if result_bytes:
                        break

            if result_bytes:
                # Save to disk
                out_dir = _results_dir(query, jname, runs_dir)
                out_path = os.path.join(out_dir, primary_file.replace("/", "_"))
                with open(out_path, "wb") as f:
                    f.write(result_bytes)
                job["result_path"] = out_path
                lines.append(f"    ✓ Downloaded → {out_path}")

                # Interpret
                feature = job.get("feature", 0)
                if jtype == "alphafold":
                    lines.append(interpret_alphafold_result(job, result_bytes))
                elif jtype == "diffdock":
                    lines.append(interpret_diffdock_result(job, result_bytes, pending))
                elif jtype == "rfdiffusion":
                    lines.append(interpret_rfdiffusion_result(job, result_bytes))
                elif jtype in ("thermoMPNN", "thermo-mpnn", "thermompnn"):
                    thermo_batch.append((job, result_bytes))
            else:
                lines.append("    ⚠  Could not download result — may still be processing")

    # Interpret all ThermoMPNN results together for cross-variant comparison
    if thermo_batch:
        lines.append(interpret_thermoMPNN_results(query, thermo_batch))

    if updated:
        _save_pending(query, runs_dir, pending)

    # Summary table
    from collections import Counter as _Counter
    by_status = _Counter(j.get("status", "SUBMITTED") for j in pending)
    lines += [
        "",
        "─" * 68,
        f"  Summary: " + "  ".join(f"{s}: {c}" for s, c in by_status.items()),
        "─" * 68,
    ]
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT: submit all structural jobs from latest pipeline run
# ══════════════════════════════════════════════════════════════════════════════

def run_tamarind_intel(
    query: str,
    runs_dir: str = RUNS_DIR,
    features: set[int] = None,
    gap_description: str = None,
    num_rfd_designs: int = 5,
) -> str:
    """
    Submit Tamarind jobs triggered by the latest pipeline run.
    Called by pipeline.py --tamarind, or directly.
    """
    if features is None:
        features = {17, 18, 19, 20}

    lines = [
        "═" * 68,
        f"  TAMARIND BIO STRUCTURAL INTELLIGENCE — {query}",
        f"  API key: {'✓ set' if _tamarind_key() else '✗ not set (set TAMARIND_API_KEY)'}",
        f"  Features: {sorted(features)}",
        "═" * 68,
    ]

    if not _tamarind_key():
        lines.append(
            "\n  To enable structural intelligence:\n"
            "    export TAMARIND_API_KEY=\"your_key\"\n"
            "  Sign up at https://app.tamarind.bio  (free tier: 10 jobs/month)"
        )
        return "\n".join(lines)

    # Load latest events
    runs = load_run_files(query, runs_dir)
    if not runs:
        lines.append("  ⚠  No saved runs found. Run pipeline.py first.")
        return "\n".join(lines)

    events = _dedup_events(_events_from_run(runs[-1]))
    lines.append(f"\n  Latest run: {runs[-1].get('run_at','?')[:10]}  |  {len(events)} events\n")

    submitted_total = 0

    if 17 in features:
        lines.append("─── Feature 17: AlphaFold — Target Structure Prediction")
        jobs = submit_alphafold_jobs(query, events, runs_dir)
        lines.append(f"    Submitted: {len(jobs)} job(s)" if jobs else "    Nothing to submit")
        submitted_total += len(jobs)

    if 18 in features:
        lines.append("\n─── Feature 18: DiffDock — Competitor Molecule Benchmarking")
        jobs = submit_diffdock_jobs(query, events, runs_dir)
        lines.append(f"    Submitted: {len(jobs)} job(s)" if jobs else
                     "    Waiting on AlphaFold (Feature 17) — run --check-jobs first")
        submitted_total += len(jobs)

    if 19 in features:
        lines.append("\n─── Feature 19: RFdiffusion — De Novo Gap Filling")
        jobs = submit_rfdiffusion_jobs(query, events, runs_dir,
                                       gap_description=gap_description,
                                       num_designs=num_rfd_designs)
        lines.append(f"    Submitted: {len(jobs)} job(s)" if jobs else
                     "    Waiting on AlphaFold (Feature 17) — run --check-jobs first")
        submitted_total += len(jobs)

    if 20 in features:
        lines.append("\n─── Feature 20: ThermoMPNN — Selectivity Risk Flagging")
        jobs = submit_thermoMPNN_jobs(query, events, runs_dir)
        lines.append(f"    Submitted: {len(jobs)} job(s)" if jobs else "    Nothing to submit")
        submitted_total += len(jobs)

    lines += [
        "",
        "═" * 68,
        f"  {submitted_total} structural job(s) queued.",
        "  Jobs run asynchronously (typically 5–30 min).",
        f"  Check progress:  python tamarind_intel.py \"{query}\" --check-jobs",
        f"  Or via pipeline: python pipeline.py \"{query}\" --check-jobs",
        "═" * 68,
    ]
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    from collections import Counter

    parser = argparse.ArgumentParser(
        description="Tamarind Bio Structural Intelligence — Features 17–20",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Workflow:
  Step 1 — Submit jobs (triggered from latest pipeline run):
    python tamarind_intel.py "KRAS G12C"

  Step 2 — Check completed jobs and interpret (run after 5–30 min):
    python tamarind_intel.py "KRAS G12C" --check-jobs

  Step 3 — Run specific features only:
    python tamarind_intel.py "KRAS G12C" --feature 17 18
    python tamarind_intel.py "KRAS G12C" --feature 19 --gap "KRAS × Pancreatic Cancer"

  Via pipeline.py:
    python pipeline.py "KRAS G12C" --tamarind
    python pipeline.py "KRAS G12C" --check-jobs

Setup:
  export TAMARIND_API_KEY="your_key_here"
  # Free tier: 10 jobs/month at https://app.tamarind.bio
        """,
    )
    parser.add_argument("query",           help='e.g. "KRAS G12C"')
    parser.add_argument("--check-jobs",    action="store_true",
                        help="Poll pending jobs, download completed, interpret results")
    parser.add_argument("--feature",       type=int, nargs="+", choices=[17, 18, 19, 20],
                        help="Features to submit (default: all 4)")
    parser.add_argument("--gap",           type=str, default=None,
                        help="Specific gap for Feature 19, e.g. 'KRAS × Pancreatic Cancer'")
    parser.add_argument("--num-designs",   type=int, default=5,
                        help="Number of RFdiffusion designs to generate (default: 5)")
    parser.add_argument("--runs-dir",      default=RUNS_DIR)
    args = parser.parse_args()

    if args.check_jobs:
        print(check_and_interpret_jobs(args.query, args.runs_dir))
    else:
        feats = set(args.feature) if args.feature else {17, 18, 19, 20}
        print(run_tamarind_intel(
            query=args.query,
            runs_dir=args.runs_dir,
            features=feats,
            gap_description=args.gap,
            num_rfd_designs=args.num_designs,
        ))