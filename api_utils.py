"""Literature-coverage lookups against PubMed and Wikipedia.

Important framing
-----------------
These lookups establish only that a *topic* appears in the medical
literature. They do NOT corroborate the specific claim being made: PubMed
returns hits for "arsenic" and "cancer" whether an article reports a real
trial or invents one. Treating a hit as evidence of truth is what previously
let a fabricated cancer-cure claim score "High" credibility.

So coverage is reported alongside the model verdict as *context*, and is
deliberately not allowed to change the verdict.
"""

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

import requests

REQUEST_TIMEOUT = 5
MAX_TERMS_CHECKED = 5
CACHE_TTL_SECONDS = 60 * 60 * 6

# NCBI asks unauthenticated clients to identify themselves and stay under
# 3 requests/second. An API key (NCBI_API_KEY) raises that to 10/s.
NCBI_TOOL = "BioVeritas"
NCBI_EMAIL = os.environ.get("NCBI_EMAIL", "")
NCBI_API_KEY = os.environ.get("NCBI_API_KEY", "")


class _TTLCache:
    """Small thread-safe TTL cache so repeat analyses don't refetch."""

    def __init__(self, ttl=CACHE_TTL_SECONDS):
        self._ttl = ttl
        self._data = {}
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                return None
            value, stored_at = entry
            if time.time() - stored_at > self._ttl:
                del self._data[key]
                return None
            return value

    def set(self, key, value):
        with self._lock:
            self._data[key] = (value, time.time())


class APIVerifier:
    def __init__(self):
        self.pubmed_base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        self.wikipedia_base_url = "https://en.wikipedia.org/api/rest_v1/page/summary/"
        self._cache = _TTLCache()
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": f"{NCBI_TOOL}/1.0"})

    # -- single-term lookups ---------------------------------------------
    def _pubmed_term(self, keyword):
        cache_key = ("pubmed", keyword)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        params = {
            "db": "pubmed",
            "term": keyword,
            "retmode": "json",
            "retmax": 1,
            "tool": NCBI_TOOL,
        }
        if NCBI_EMAIL:
            params["email"] = NCBI_EMAIL
        if NCBI_API_KEY:
            params["api_key"] = NCBI_API_KEY

        try:
            response = self._session.get(
                self.pubmed_base_url, params=params, timeout=REQUEST_TIMEOUT
            )
            response.raise_for_status()
            count = int(response.json().get("esearchresult", {}).get("count", 0))
            result = {"term": keyword, "count": count, "error": None}
        except Exception as exc:
            # Distinguish "looked and found nothing" from "could not look".
            result = {"term": keyword, "count": 0, "error": str(exc)}

        self._cache.set(cache_key, result)
        return result

    def _wikipedia_term(self, keyword):
        cache_key = ("wikipedia", keyword)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        try:
            response = self._session.get(
                f"{self.wikipedia_base_url}{quote(keyword)}", timeout=REQUEST_TIMEOUT
            )
            if response.status_code == 404:
                result = {"term": keyword, "summary": None, "error": None}
            else:
                response.raise_for_status()
                extract = response.json().get("extract") or ""
                result = {
                    "term": keyword,
                    "summary": extract[:300] if extract else None,
                    "error": None,
                }
        except Exception as exc:
            result = {"term": keyword, "summary": None, "error": str(exc)}

        self._cache.set(cache_key, result)
        return result

    # -- combined lookup --------------------------------------------------
    def verify_keywords(self, keywords):
        """Look up the most salient terms in both sources, concurrently.

        `keywords` is expected to be ordered by salience (most important
        first), not alphabetically -- previously this sliced an
        alphabetically sorted list and so always checked whichever terms
        happened to start with 'a'.
        """
        terms = list(keywords)[:MAX_TERMS_CHECKED]
        if not terms:
            return self._empty_result()

        with ThreadPoolExecutor(max_workers=min(10, len(terms) * 2)) as pool:
            pubmed_future = [pool.submit(self._pubmed_term, t) for t in terms]
            wiki_future = [pool.submit(self._wikipedia_term, t) for t in terms]
            pubmed_results = [f.result() for f in pubmed_future]
            wiki_results = [f.result() for f in wiki_future]

        pubmed_hits = [r for r in pubmed_results if r["count"] > 0]
        wiki_hits = [r for r in wiki_results if r["summary"]]

        pubmed_errors = [r for r in pubmed_results if r["error"]]
        wiki_errors = [r for r in wiki_results if r["error"]]

        return {
            "terms_checked": terms,
            "pubmed": {
                "verified_keywords": [r["term"] for r in pubmed_hits],
                "total_articles": sum(r["count"] for r in pubmed_hits),
                "per_term": pubmed_hits,
                "available": len(pubmed_errors) < len(pubmed_results),
                "error": pubmed_errors[0]["error"] if pubmed_errors else None,
            },
            "wikipedia": {
                "verified_terms": [
                    {"term": r["term"], "summary": r["summary"]} for r in wiki_hits
                ],
                "available": len(wiki_errors) < len(wiki_results),
                "error": wiki_errors[0]["error"] if wiki_errors else None,
            },
            "coverage_summary": {
                "pubmed_verified": len(pubmed_hits),
                "wikipedia_verified": len(wiki_hits),
                "total_checked": len(terms),
                "sources_available": len(pubmed_errors) < len(pubmed_results)
                or len(wiki_errors) < len(wiki_results),
            },
        }

    @staticmethod
    def _empty_result():
        return {
            "terms_checked": [],
            "pubmed": {
                "verified_keywords": [],
                "total_articles": 0,
                "per_term": [],
                "available": True,
                "error": None,
            },
            "wikipedia": {"verified_terms": [], "available": True, "error": None},
            "coverage_summary": {
                "pubmed_verified": 0,
                "wikipedia_verified": 0,
                "total_checked": 0,
                "sources_available": True,
            },
        }
