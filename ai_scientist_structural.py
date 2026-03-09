"""Downstream structural-analysis stage for Bio x AI competitive intelligence reports.

This stage consumes an existing synthesis/intel JSON report, resolves the most plausible
protein target, orchestrates a preconfigured external structural-analysis job, and returns
novel top candidates that are not already present in the source report.

Example:
    python ai_scientist_structural.py --input runs/kras_g12c/ai_report.json --output runs/kras_g12c/structural_stage.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

# Optional Tamarind integration (reusing existing orchestration patterns)
try:
    import tamarind_intel as _ti
except Exception:  # pragma: no cover
    _ti = None


GENE_RE = re.compile(r"\b[A-Z0-9]{2,8}\b")
BAD_TARGET_TOKENS = {
    "LLC", "INC", "LTD", "DNA", "RNA", "MUTATION", "VARIANT", "TITLE", "SUMMARY",
    "PHASE", "PROGRAM", "G12C", "G12D", "G12V", "NCT", "US",
}

def _download_pdb(pdb_id: str, out_path: str) -> bool:
    """Download PDB file from RCSB. Returns True if successful."""
    # Clean PDB ID - sometimes structure_id has extra info
    clean_id = pdb_id.upper().split('_')[0] if pdb_id else ""
    if len(clean_id) != 4:
        print(f"  [PDB] Invalid PDB ID format: {pdb_id} (cleaned: {clean_id})")
        return False
    
    url = f"https://files.rcsb.org/download/{clean_id}.pdb"
    print(f"  [PDB] Downloading from: {url}")
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            data = resp.read()
            print(f"  [PDB] Downloaded {len(data)} bytes")
            with open(out_path, "wb") as f:
                f.write(data)
        print(f"  [PDB] Saved to: {out_path}")
        return True
    except urllib.error.HTTPError as e:
        print(f"  [PDB] HTTP error {e.code}: {e.read()[:200].decode(errors='replace')}")
        return False
    except Exception as e:
        print(f"  [PDB] Error downloading: {type(e).__name__}: {e}")
        return False


# Known binding hotspot residues for competitive targets (for RFdiffusion)
_HOTSPOTS: dict[str, list[str]] = {
    "KRAS":    ["G12", "C12", "Y32", "Q61"],   # switch-I/II pocket
    "KRAS G12C": ["C12", "G13", "Y32", "Q61"],
    "GTPase KRas": ["G12", "C12", "Y32", "Q61"],
    "EGFR":    ["L858", "T790", "C797"],
    "BRAF":    ["V600", "L505", "F595"],
    "CDK4":    ["V96",  "D97",  "K35"],
    "CDK6":    ["V101", "D102", "K43"],
}


def _get_hotspots(target_name: str) -> list[str]:
    """Get known binding hotspot residues for a target."""
    name_upper = target_name.upper()
    for key, hotspots in _HOTSPOTS.items():
        if key.upper() in name_upper or name_upper in key.upper():
            return hotspots
    return []


def load_report_json(path_or_dict: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(path_or_dict, dict):
        return path_or_dict
    with open(path_or_dict) as f:
        return json.load(f)


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def _norm_hit(s: str) -> str:
    s = (s or "").lower().strip()
    s = re.sub(r"\([^)]*\)", "", s)
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s


def _collect_strings(value: Any) -> list[str]:
    out: list[str] = []
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, dict):
        for v in value.values():
            out.extend(_collect_strings(v))
    elif isinstance(value, list):
        for v in value:
            out.extend(_collect_strings(v))
    return out


def extract_candidate_targets(report: dict[str, Any]) -> list[str]:
    candidates: list[str] = []
    query = report.get("query", "")
    if query:
        candidates.append(query)

    ls = report.get("landscape_summary", {}) or {}
    top_targets = ls.get("top_targets", [])
    for t in top_targets:
        if isinstance(t, dict):
            if t.get("name"):
                candidates.append(str(t["name"]))
        elif isinstance(t, str):
            candidates.append(t)

    for tl in report.get("program_timelines", []) or []:
        candidates.extend(_collect_strings(tl.get("targets", [])))
        candidates.append(str(tl.get("label", "")))
        candidates.extend(_collect_strings(tl.get("summary", "")))
        for ev in tl.get("events", []) or []:
            candidates.extend(_collect_strings(ev.get("targets", [])))
            candidates.extend(_collect_strings(ev.get("title", "")))

    cleaned: list[str] = []
    for raw in candidates:
        txt = _norm_text(raw)
        if not txt:
            continue
        tokens = [t for t in re.split(r"[^A-Za-z0-9]+", txt) if t]
        if not tokens:
            continue
        # keep short plausible symbols and known target-like phrases
        if any(tok.upper() in BAD_TARGET_TOKENS for tok in tokens):
            continue
        if len(tokens) > 6 and not any(GENE_RE.fullmatch(t.upper()) for t in tokens):
            continue
        cleaned.append(txt)

    # deterministic dedup preserving order
    seen = set()
    out = []
    for c in cleaned:
        key = c.lower()
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def _score_target_candidate(candidate: str, query: str) -> float:
    score = 0.0
    up = candidate.upper()
    if any(x in up for x in ["KRAS", "EGFR", "BRAF", "ALK", "MET", "RET", "PIK3CA", "TP53"]):
        score += 3.0
    if GENE_RE.search(up):
        score += 1.0
    if query and any(tok.upper() in up for tok in re.findall(r"[A-Za-z0-9]+", query)):
        score += 1.0
    if "MUTATION" in up or re.search(r"G\d{2}[A-Z]", up):
        score += 0.5
    return score


def choose_primary_protein_target(candidates: list[str], query: str = "") -> tuple[str | None, str]:
    if not candidates:
        return None, "No candidate targets extracted from report."
    ranked = sorted(candidates, key=lambda c: (-_score_target_candidate(c, query), len(c)))
    return ranked[0], f"Selected highest-scoring target candidate from {len(candidates)} extracted candidates."


def resolve_gene_to_protein_if_needed(target: str) -> dict[str, Any]:
    target = _norm_text(target)
    symbol = target.split()[0].upper() if target else ""
    if not symbol:
        return {"selected_target_name": "", "target_type": "protein", "uniprot_id": None, "notes": ["Empty target name."]}

    q = urllib.parse.quote(f"gene_exact:{symbol} AND organism_id:9606")
    url = (
        "https://rest.uniprot.org/uniprotkb/search"
        f"?query={q}&fields=accession,protein_name,gene_names,organism_name,reviewed&format=json&size=8"
    )
    try:
        with urllib.request.urlopen(url, timeout=20) as resp:
            data = json.loads(resp.read())
        hits = data.get("results") or []
        # Prefer reviewed (Swiss-Prot) entries and exact gene-symbol match.
        def _hit_score(h: dict[str, Any]) -> tuple[int, int]:
            reviewed = 1 if h.get("entryType", "").lower().startswith("swiss") else 0
            genes = [
                ((g.get("geneName") or {}).get("value") or "").upper()
                for g in (h.get("genes") or [])
            ]
            exact = 1 if symbol in genes else 0
            return reviewed, exact

        hit = sorted(hits, key=_hit_score, reverse=True)[0] if hits else None
        if not hit:
            return {
                "selected_target_name": target,
                "target_type": "protein",
                "uniprot_id": None,
                "notes": ["UniProt gene lookup returned no hits; using extracted target verbatim."],
            }

        prot = (
            (((hit.get("proteinDescription") or {}).get("recommendedName") or {}).get("fullName") or {}).get("value")
            or target
        )
        gene_names = [((g.get("geneName") or {}).get("value") or "") for g in (hit.get("genes") or []) if (g.get("geneName") or {}).get("value")]
        return {
            "selected_target_name": prot,
            "target_type": "gene_resolved_to_protein",
            "uniprot_id": hit.get("primaryAccession"),
            "source_symbol": symbol,
            "notes": [f"Resolved via UniProt search for human gene symbol {symbol}."] + ([f"Gene aliases: {', '.join(gene_names)}"] if gene_names else []),
        }
    except Exception as exc:
        return {
            "selected_target_name": target,
            "target_type": "protein",
            "uniprot_id": None,
            "notes": [f"UniProt lookup failed ({exc}); using extracted target verbatim."],
        }


def _http_json(method: str, url: str, payload: dict[str, Any] | None = None, timeout: int = 25) -> dict[str, Any] | list[Any] | None:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except Exception:
        return None


def search_public_structures(target_name: str, uniprot_id: str | None) -> dict[str, Any]:
    notes: list[str] = []

    # Experimental-first path via RCSB polymer_entity search
    query_value = uniprot_id or target_name.split()[0]
    rcsb_query = {
        "query": {
            "type": "terminal",
            "service": "text",
            "parameters": {
                "attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
                "operator": "exact_match",
                "value": query_value,
            },
        },
        "request_options": {"paginate": {"start": 0, "rows": 10}},
        "return_type": "polymer_entity",
    }
    search = _http_json("POST", "https://search.rcsb.org/rcsbsearch/v2/query", rcsb_query)
    results = (search or {}).get("result_set", []) if isinstance(search, dict) else []

    best: dict[str, Any] | None = None
    for r in results:
        ident = r.get("identifier", "")  # e.g., 6OIM_1
        if "_" not in ident:
            continue
        pdb_id, entity_id = ident.split("_", 1)
        
        # Validate PDB entry exists before accepting
        entry = _http_json("GET", f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}")
        if not entry:
            continue  # Skip entries that don't exist in RCSB
        
        poly = _http_json("GET", f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb_id}/{entity_id}") or {}
        seq = ((poly.get("entity_poly") or {}).get("pdbx_seq_one_letter_code_can") or "").replace("\n", "")
        resolutions = ((entry.get("rcsb_entry_info") or {}).get("resolution_combined") or [])
        resolution = min(resolutions) if resolutions else 99.0
        method = ", ".join((entry.get("exptl") or [{}])[0].get("method", "") for _ in [0]).strip(", ")
        score = (100 - float(resolution)) + (20 if "X-RAY" in method.upper() else 0)
        item = {
            "structure_id": pdb_id,
            "polymer_entity_id": entity_id,
            "structure_source": "experimental",
            "sequence": seq,
            "metadata": {
                "resolution": resolution,
                "method": method,
            },
            "score": score,
        }
        if not best or item["score"] > best["score"]:
            best = item

    if best:
        notes.append("Selected best experimental structure from RCSB polymer entity matches.")
        return {"structure_found": True, **best, "notes": notes}

    # Computed fallback: AlphaFold EBI API by UniProt accession
    if uniprot_id:
        af = _http_json("GET", f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}")
        if isinstance(af, list) and af:
            first = af[0]
            notes.append("No experimental structure found; using AlphaFold computed model.")
            return {
                "structure_found": True,
                "structure_id": first.get("entryId") or f"AF-{uniprot_id}",
                "polymer_entity_id": None,
                "structure_source": "computed",
                "sequence": first.get("uniprotSequence") or "",
                "metadata": {
                    "model_created": first.get("modelCreatedDate"),
                    "pdb_url": first.get("pdbUrl"),
                },
                "notes": notes,
            }

    notes.append("No public structure model found; falling back to sequence-only mode when possible.")
    return {
        "structure_found": False,
        "structure_id": None,
        "polymer_entity_id": None,
        "structure_source": "external_sequence_mode",
        "sequence": "",
        "metadata": {},
        "notes": notes,
    }


def extract_known_hits_from_report(report: dict[str, Any]) -> list[str]:
    hits: list[str] = []
    for tl in report.get("program_timelines", []) or []:
        hits.extend(_collect_strings(tl.get("compounds", [])))
        for ev in tl.get("events", []) or []:
            hits.extend(_collect_strings(ev.get("compounds", [])))
            hits.extend(_collect_strings(ev.get("compound_names", [])))

    seen: set[str] = set()
    deduped: list[str] = []
    for h in hits:
        txt = _norm_text(h)
        if not txt:
            continue
        n = _norm_hit(txt)
        if not n or n in seen:
            continue
        seen.add(n)
        deduped.append(txt)
    return deduped


def submit_external_analysis_job(
    query: str,
    resolved_target: dict[str, Any],
    known_hits: list[str],
    job_type: str | None = None,
) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    if _ti is None:
        return {"submitted": False, "reason": "tamarind_intel import failed"}, ["tamarind_intel module unavailable; cannot submit external job."]

    job_type = job_type or os.environ.get("STRUCTURAL_ANALYSIS_JOB_TYPE", "").strip()
    if not job_type:
        warnings.append("STRUCTURAL_ANALYSIS_JOB_TYPE not set; skipped external structural-analysis job submission.")
        return {"submitted": False, "reason": "missing job type"}, warnings

    job_name = f"struct_{re.sub(r'[^a-zA-Z0-9]+', '_', query)[:28]}_{int(time.time())}"
    
    # Get PDB file path - either from resolved_target or download it
    pdb_file_path = resolved_target.get("pdb_file_path")
    pdb_id = resolved_target.get("structure_id")
    
    if not pdb_file_path and pdb_id:
        # Download PDB file if not provided
        import tempfile
        temp_dir = tempfile.gettempdir()
        clean_pdb = pdb_id.upper().split('_')[0] if '_' in pdb_id else pdb_id.upper()
        pdb_file_path = os.path.join(temp_dir, f"{clean_pdb}.pdb")
        if not _download_pdb(clean_pdb, pdb_file_path):
            warnings.append(f"Could not download PDB file for {pdb_id}")
            pdb_file_path = None
    
    if not pdb_file_path:
        return {
            "submitted": False,
            "reason": "No PDB file available for RFdiffusion",
            "job_name": job_name,
            "job_type": job_type,
            "settings": {},
        }, warnings
    
    # RFdiffusion settings for de novo binder design
    settings = {
        "task": "Binder Design",  # Tamarind API uses title case
        "pdbFile": pdb_file_path,  # Actual PDB file path
        "targetChains": ["A"],
        "binderLength": "50-80",
        "numDesigns": 5,
        "verify": True,
    }
    
    # Add hotspot residues if we have a known target
    target_name = resolved_target.get("selected_target_name", "")
    hotspots = _get_hotspots(target_name)
    if hotspots:
        settings["binderHotspots"] = hotspots

    try:
        submitted_name, error_reason = _ti._submit_job(job_name=job_name, job_type=job_type, settings=settings)
        if not submitted_name:
            warnings.append(f"External structural-analysis job submission failed: {error_reason or 'unknown error'}")
            return {
                "submitted": False,
                "reason": error_reason or "submission failed",
                "job_name": job_name,
                "job_type": job_type,
                "settings": settings,
            }, warnings
    except Exception as exc:
        warnings.append(f"External job submission error: {exc}")
        return {
            "submitted": False,
            "reason": str(exc),
            "job_name": job_name,
            "job_type": job_type,
            "settings": settings,
        }, warnings

    return {
        "submitted": True,
        "job_name": submitted_name,
        "job_type": job_type,
        "settings": settings,
    }, warnings


def poll_external_job(job_name: str, poll_seconds: int = 20, timeout_seconds: int = 900) -> dict[str, Any]:
    if _ti is None:
        return {"status": "UNKNOWN", "history": [], "error": "tamarind_intel unavailable"}
    history: list[dict[str, Any]] = []
    started = time.time()
    while True:
        status = _ti._get_job_status(job_name) or "UNKNOWN"
        history.append({"timestamp": int(time.time()), "status": status})
        if status in {"COMPLETED", "FAILED", "CANCELLED"}:
            return {"status": status, "history": history}
        if time.time() - started > timeout_seconds:
            return {"status": "TIMEOUT", "history": history}
        time.sleep(max(3, poll_seconds))


def download_external_results(job_name: str) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    if _ti is None:
        return {}, ["tamarind_intel unavailable; cannot download external results."]

    file_list = [x.strip() for x in os.environ.get("STRUCTURAL_ANALYSIS_RESULT_FILES", "results.json").split(",") if x.strip()]
    payloads: dict[str, Any] = {}
    for path in file_list:
        blob = _ti._download_result(job_name, path)
        if not blob:
            continue
        try:
            payloads[path] = json.loads(blob)
        except Exception:
            payloads[path] = {"raw_text": blob.decode(errors="replace")}

    if not payloads:
        warnings.append("No downloadable result payload found for configured result files.")
    return payloads, warnings


def _candidate_metric_score(c: dict[str, Any]) -> tuple[float, dict[str, float]]:
    metrics = c.get("supporting_metrics", {}) if isinstance(c.get("supporting_metrics"), dict) else {}
    combined = 0.0
    used: dict[str, float] = {}
    for key in ["score", "rank_score", "confidence", "composite_score", "binding_score", "predicted_affinity", "novelty"]:
        val = metrics.get(key, c.get(key))
        if isinstance(val, (int, float)):
            weight = 1.0
            if key in {"confidence", "novelty", "composite_score"}:
                weight = 1.2
            combined += float(val) * weight
            used[key] = float(val)
    return combined, used


def parse_external_candidates(results_payloads: dict[str, Any]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for _, payload in results_payloads.items():
        if isinstance(payload, dict):
            pool = (
                payload.get("candidates")
                or payload.get("results")
                or payload.get("hits")
                or payload.get("molecules")
                or payload.get("structures")
                or []
            )
            if isinstance(pool, list):
                for i, item in enumerate(pool):
                    if not isinstance(item, dict):
                        continue
                    cid = str(item.get("candidate_id") or item.get("id") or f"cand_{len(candidates)+i+1}")
                    cname = str(item.get("candidate_name") or item.get("name") or cid)
                    metrics = item.get("supporting_metrics") if isinstance(item.get("supporting_metrics"), dict) else item
                    candidates.append({
                        "candidate_id": cid,
                        "candidate_name": cname,
                        "supporting_metrics": metrics if isinstance(metrics, dict) else {},
                        "artifact_paths": item.get("artifact_paths") if isinstance(item.get("artifact_paths"), dict) else {},
                    })
    return candidates


def rank_returned_candidates(candidates: list[dict[str, Any]], known_hits: list[str], top_n: int = 5) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    known_norm = {_norm_hit(k) for k in known_hits}
    ranked: list[dict[str, Any]] = []

    for cand in candidates:
        nname = _norm_hit(cand.get("candidate_name", ""))
        is_dup = nname in known_norm
        score, used_metrics = _candidate_metric_score(cand)
        if is_dup:
            score -= 100.0
        ranked.append({
            **cand,
            "score": round(score, 4),
            "is_already_in_report": is_dup,
            "why_promising": [f"Ranked using returned metrics: {', '.join(sorted(used_metrics)) or 'none'}"],
            "supporting_metrics": cand.get("supporting_metrics", {}),
            "not_in_report_reason": "Name-normalized candidate not found in extracted known report hits." if not is_dup else "Name-normalized candidate matched known report hit.",
        })

    ranked.sort(key=lambda x: x.get("score", 0.0), reverse=True)

    top = []
    for r in ranked:
        if r["is_already_in_report"]:
            continue
        top.append({
            "rank": len(top) + 1,
            "candidate_id": r["candidate_id"],
            "candidate_name": r["candidate_name"],
            "score": r["score"],
            "why_selected": r["why_promising"],
            "supporting_metrics": r.get("supporting_metrics", {}),
            "not_in_report_reason": r["not_in_report_reason"],
        })
        if len(top) >= top_n:
            break

    return ranked, top


def run_structural_ai_scientist_stage(report_or_path: str | dict[str, Any]) -> dict[str, Any]:
    report = load_report_json(report_or_path)
    warnings: list[str] = []

    candidates = extract_candidate_targets(report)
    query = report.get("query", "")
    primary_target, reason = choose_primary_protein_target(candidates, query)
    if not primary_target:
        warnings.append("No plausible primary target identified from report.")
        primary_target = "Unknown target"

    target_res = resolve_gene_to_protein_if_needed(primary_target)
    structure = search_public_structures(target_res.get("selected_target_name", primary_target), target_res.get("uniprot_id"))
    known_hits = extract_known_hits_from_report(report)

    resolved_target = {
        "input_query": query,
        "selected_target_name": target_res.get("selected_target_name") or primary_target,
        "target_type": target_res.get("target_type", "protein"),
        "selection_reason": reason,
        "structure_found": structure.get("structure_found", False),
        "structure_id": structure.get("structure_id"),
        "structure_source": structure.get("structure_source"),
        "sequence": structure.get("sequence") or "",
        "notes": list(target_res.get("notes", [])) + list(structure.get("notes", [])),
    }

    if not resolved_target["structure_found"] and not resolved_target["sequence"]:
        warnings.append("No structure or sequence available; external analysis may fail depending on provider requirements.")

    job_submit, submit_warn = submit_external_analysis_job(query=query or resolved_target["selected_target_name"], resolved_target=resolved_target, known_hits=known_hits)
    warnings.extend(submit_warn)

    poll_info: dict[str, Any] = {}
    downloaded_payloads: dict[str, Any] = {}
    if job_submit.get("submitted") and job_submit.get("job_name"):
        poll_info = poll_external_job(job_submit["job_name"])
        if poll_info.get("status") == "COMPLETED":
            downloaded_payloads, dl_warn = download_external_results(job_submit["job_name"])
            warnings.extend(dl_warn)
        elif poll_info.get("status") in {"FAILED", "CANCELLED", "TIMEOUT"}:
            warnings.append(f"External structural-analysis job ended with status {poll_info.get('status')}.")
    else:
        warnings.append("External structural-analysis stage skipped because submission prerequisites were not met.")

    returned_candidates = parse_external_candidates(downloaded_payloads)
    ranked_candidates, top_5 = rank_returned_candidates(returned_candidates, known_hits, top_n=5)
    if not returned_candidates:
        warnings.append("No candidates returned from external structural-analysis payload.")

    return {
        "resolved_target": resolved_target,
        "known_hits_from_report": known_hits,
        "external_jobs": {
            "analysis_job": {
                "submission": job_submit,
                "polling": poll_info,
                "downloaded_files": list(downloaded_payloads.keys()),
            }
        },
        "returned_candidates": ranked_candidates,
        "top_5_novel_candidates": top_5,
        "warnings": warnings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run downstream structural-analysis stage on an existing synthesis/intel report JSON.")
    parser.add_argument("--input", required=True, help="Path to AI synthesis/intel JSON report.")
    parser.add_argument("--output", default="", help="Optional output JSON path.")
    args = parser.parse_args()

    result = run_structural_ai_scientist_stage(args.input)
    out_text = json.dumps(result, indent=2)
    if args.output:
        with open(args.output, "w") as f:
            f.write(out_text)
        print(f"Saved structural-analysis stage output to {args.output}")
    else:
        print(out_text)


if __name__ == "__main__":
    main()