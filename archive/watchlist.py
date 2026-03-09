"""
Multi-Source Watchlist
Pulls from PubMed, bioRxiv, ClinicalTrials.gov, and USPTO/EPO
given a disease area, gene target, drug name, or MoA.
"""

import requests
import time
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional
from xml.etree import ElementTree as ET


# ─────────────────────────────────────────────
# Data model
# ─────────────────────────────────────────────

@dataclass
class WatchlistResult:
    source: str          # "pubmed" | "biorxiv" | "clinicaltrials" | "uspto" | "epo"
    title: str
    url: str
    date: Optional[str] = None
    authors: list[str] = field(default_factory=list)
    abstract: Optional[str] = None
    extra: dict = field(default_factory=dict)  # source-specific metadata

    def __str__(self):
        lines = [f"[{self.source.upper()}] {self.title}"]
        if self.date:
            lines.append(f"  Date   : {self.date}")
        if self.authors:
            lines.append(f"  Authors: {', '.join(self.authors[:3])}{'...' if len(self.authors) > 3 else ''}")
        lines.append(f"  URL    : {self.url}")
        if self.extra:
            for k, v in self.extra.items():
                lines.append(f"  {k.capitalize()}: {v}")
        return "\n".join(lines)


# ─────────────────────────────────────────────
# Source fetchers
# ─────────────────────────────────────────────

def fetch_pubmed(query: str, max_results: int = 10, days_back: int = 90) -> list[WatchlistResult]:
    """
    Search PubMed via the NCBI E-utilities API (no key required for low volume).
    Docs: https://www.ncbi.nlm.nih.gov/books/NBK25499/
    """
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    since = (datetime.now() - timedelta(days=days_back)).strftime("%Y/%m/%d")

    # Step 1: search for IDs
    search_resp = requests.get(f"{base}/esearch.fcgi", params={
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "datetype": "pdat",
        "mindate": since,
        "retmode": "json",
    }, timeout=10)
    search_resp.raise_for_status()
    ids = search_resp.json().get("esearchresult", {}).get("idlist", [])
    if not ids:
        return []

    # Step 2: fetch summaries
    time.sleep(0.34)  # NCBI rate limit: 3 req/s without API key
    summary_resp = requests.get(f"{base}/esummary.fcgi", params={
        "db": "pubmed",
        "id": ",".join(ids),
        "retmode": "json",
    }, timeout=10)
    summary_resp.raise_for_status()
    result_data = summary_resp.json().get("result", {})

    results = []
    for uid in ids:
        doc = result_data.get(uid, {})
        authors = [a.get("name", "") for a in doc.get("authors", [])]
        results.append(WatchlistResult(
            source="pubmed",
            title=doc.get("title", "N/A"),
            url=f"https://pubmed.ncbi.nlm.nih.gov/{uid}/",
            date=doc.get("pubdate"),
            authors=authors,
            extra={"journal": doc.get("source", ""), "pmid": uid},
        ))
    return results


def fetch_biorxiv(query: str, max_results: int = 10, days_back: int = 90) -> list[WatchlistResult]:
    """
    Search bioRxiv + medRxiv preprints via Europe PMC.
    Europe PMC indexes both servers with real keyword search — free, no signup.
    Docs: https://europepmc.org/RestfulWebService
    """
    since = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")
    # SRC:PPR = preprints (covers bioRxiv, medRxiv, and others)
    full_query = f'({query}) AND SRC:PPR AND FIRST_PDATE:[{since} TO *]'

    resp = requests.get(
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
        params={
            "query": full_query,
            "format": "json",
            "pageSize": max_results,
            "sort": "P_PDATE_D desc",
            "resultType": "core",
        },
        timeout=15,
    )
    resp.raise_for_status()

    results = []
    for item in resp.json().get("resultList", {}).get("result", []):
        authors_list = item.get("authorList", {}).get("author", [])
        authors = [f"{a.get('lastName','')}, {a.get('initials','')}" for a in authors_list]
        doi = item.get("doi", "")
        server = item.get("bookOrReportDetails", {}).get("publisher", "") or "preprint"
        results.append(WatchlistResult(
            source="biorxiv",
            title=item.get("title", "N/A"),
            url=f"https://doi.org/{doi}" if doi else f"https://europepmc.org/article/{item.get('source','')}/{item.get('id','')}",
            date=item.get("firstPublicationDate"),
            authors=authors,
            abstract=(item.get("abstractText") or "")[:300] + "...",
            extra={"server": server, "doi": doi},
        ))
    return results


def fetch_clinicaltrials(query: str, max_results: int = 10) -> list[WatchlistResult]:
    """
    Search ClinicalTrials.gov via their v2 REST API.
    Docs: https://clinicaltrials.gov/data-api/api
    """
    resp = requests.get("https://clinicaltrials.gov/api/v2/studies", params={
        "query.term": query,
        "pageSize": max_results,
        "format": "json",
        "fields": "NCTId,BriefTitle,StartDate,Phase,OverallStatus,LeadSponsorName,BriefSummary",
    }, timeout=10)
    resp.raise_for_status()

    results = []
    for study in resp.json().get("studies", []):
        ps = study.get("protocolSection", {})
        id_mod = ps.get("identificationModule", {})
        status_mod = ps.get("statusModule", {})
        sponsor_mod = ps.get("sponsorCollaboratorsModule", {})
        desc_mod = ps.get("descriptionModule", {})
        design_mod = ps.get("designModule", {})

        nct_id = id_mod.get("nctId", "")
        results.append(WatchlistResult(
            source="clinicaltrials",
            title=id_mod.get("briefTitle", "N/A"),
            url=f"https://clinicaltrials.gov/study/{nct_id}",
            date=status_mod.get("startDateStruct", {}).get("date"),
            abstract=desc_mod.get("briefSummary", "")[:300] + "...",
            extra={
                "nct_id": nct_id,
                "status": status_mod.get("overallStatus", ""),
                "phase": ", ".join(design_mod.get("phaseList", {}).get("phase", [])),
                "sponsor": sponsor_mod.get("leadSponsor", {}).get("name", ""),
            },
        ))
    return results


def fetch_patents(query: str, max_results: int = 10) -> list[WatchlistResult]:
    """
    Search patents via SerpApi's Google Patents engine.
    Free tier: 100 searches/month — sufficient for hackathon use.

    Setup (2 min):
      1. Sign up at https://serpapi.com/users/sign_up
      2. Copy your API key from https://serpapi.com/manage-api-key
      3. export SERPAPI_KEY="your_key_here"
    """
    import os
    api_key = os.environ.get("SERPAPI_KEY")
    if not api_key:
        print("  [Patents] Set SERPAPI_KEY to enable patent search.")
        print("            Free signup at: https://serpapi.com/users/sign_up")
        return []

    resp = requests.get(
        "https://serpapi.com/search.json",
        params={
            "engine": "google_patents",
            "q": f'"{query}"',
            "api_key": api_key,
            "num": max(10, max_results),
            "no_cache": "true",
        },
        timeout=15,
    )
    if resp.status_code != 200:
        print(f"  [Patents] SerpApi returned {resp.status_code}: {resp.text[:200]}")
        return []

    results = []
    for hit in resp.json().get("organic_results", [])[:max_results]:
        results.append(WatchlistResult(
            source="patents",
            title=hit.get("title", "N/A"),
            url=hit.get("patent_link", ""),
            date=hit.get("filing_date") or hit.get("publication_date", ""),
            authors=[hit.get("inventor", "")] if hit.get("inventor") else [],
            abstract=hit.get("snippet", ""),
            extra={
                "publication_number": hit.get("publication_number", ""),
                "assignee": hit.get("assignee", ""),
                "grant_date": hit.get("grant_date", ""),
                "priority_date": hit.get("priority_date", ""),
            },
        ))
    return results


# ─────────────────────────────────────────────
# Watchlist orchestrator
# ─────────────────────────────────────────────

SOURCES = {
    "pubmed":         fetch_pubmed,
    "biorxiv":        fetch_biorxiv,
    "clinicaltrials": fetch_clinicaltrials,
    "patents":        fetch_patents,
}


def run_watchlist(
    query: str,
    sources: list[str] | None = None,
    max_per_source: int = 5,
    days_back: int = 90,
) -> dict[str, list[WatchlistResult]]:
    """
    Run the multi-source watchlist for a given query.

    Args:
        query:          Disease area, gene target, drug name, or MoA
        sources:        Subset of ["pubmed","biorxiv","clinicaltrials","uspto"]
                        Defaults to all sources.
        max_per_source: Max results per source
        days_back:      How far back to search (where supported)

    Returns:
        Dict mapping source name → list of WatchlistResult
    """
    active_sources = sources or list(SOURCES.keys())
    all_results = {}

    for src in active_sources:
        if src not in SOURCES:
            print(f"  [WARN] Unknown source: {src}")
            continue

        print(f"  Fetching {src}...")
        try:
            kwargs = {"query": query, "max_results": max_per_source}
            if src in ("pubmed", "biorxiv"):
                kwargs["days_back"] = days_back
            all_results[src] = SOURCES[src](**kwargs)
            print(f"    → {len(all_results[src])} results")
        except Exception as e:
            print(f"    → ERROR: {e}")
            all_results[src] = []

        time.sleep(0.5)  # be polite to all APIs

    return all_results


def print_results(results: dict[str, list[WatchlistResult]]):
    total = sum(len(v) for v in results.values())
    print(f"\n{'═'*60}")
    print(f"  WATCHLIST RESULTS  ({total} total)")
    print(f"{'═'*60}")
    for source, items in results.items():
        print(f"\n── {source.upper()} ({len(items)} results) " + "─" * 30)
        if not items:
            print("  No results found.")
        for item in items:
            print()
            print(str(item))


# ─────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Multi-source biotech watchlist")
    parser.add_argument("query", help='Search term e.g. "KRAS G12C" or "non-small cell lung cancer"')
    parser.add_argument("--sources", nargs="+", choices=list(SOURCES.keys()),                        help="Restrict to specific sources (default: all)")
    parser.add_argument("--max", type=int, default=5, help="Max results per source (default: 5)")
    parser.add_argument("--days", type=int, default=90, help="Days back for literature search (default: 90)")
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    args = parser.parse_args()

    print(f"\nWatchlist query: '{args.query}'")
    print(f"Sources: {args.sources or 'all'} | Max/source: {args.max} | Days back: {args.days}\n")

    results = run_watchlist(
        query=args.query,
        sources=args.sources,
        max_per_source=args.max,
        days_back=args.days,
    )

    if args.json:
        import dataclasses
        print(json.dumps(
            {k: [dataclasses.asdict(r) for r in v] for k, v in results.items()},
            indent=2
        ))
    else:
        print_results(results)
