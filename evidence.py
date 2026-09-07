"""Claim-level verification against the medical literature.

What this adds
--------------
Everything before this phase judged *how text is written*. This module checks
what it *says*: it extracts individual assertions, retrieves PubMed abstracts
that actually bear on each one, and runs natural-language inference to decide
whether the literature supports, refutes, or simply does not address the claim.

The distinction from `api_utils`
--------------------------------
`api_utils` asks whether a *topic* appears in PubMed -- true for "arsenic" and
"cancer" whether an article reports a real trial or invents one. This module
asks whether a *specific assertion* is entailed or contradicted by a retrieved
abstract, and shows the abstract so a reader can judge for themselves.

Honest limits
-------------
- "Unaddressed" is the common outcome and is not evidence of falsehood. It
  usually means retrieval found nothing on point, which is a retrieval result,
  not a verdict on the claim.
- NLI models are conservative about entailment: a true claim frequently reads
  as "neutral" against an abstract that supports it only indirectly. Treat
  "supported" as a strong signal and its absence as weak.
- Refutation is the most reliable direction, so it is what the interface
  leads with.

Requires the optional transformers stack (see requirements-embeddings.txt);
`is_available()` reports whether it can run at all.
"""

import os
import re
import threading
import xml.etree.ElementTree as ET
from urllib.parse import urlencode

import requests

from preprocess import TextPreprocessor

ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
PUBMED_URL = "https://pubmed.ncbi.nlm.nih.gov/{pmid}/"

NLI_MODEL = os.environ.get(
    "BIOVERITAS_NLI_MODEL", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
)

REQUEST_TIMEOUT = 15
DEFAULT_ABSTRACTS = 3
MAX_CLAIMS = 5
# Passages scored per abstract. Each is a separate inference pass, so this
# trades latency for the ability to find the one sentence that matters.
MAX_PASSAGES = 8

# An abstract must clear this to count as supporting or refuting. Below it the
# claim is reported as unaddressed rather than nudged toward a verdict.
ENTAILMENT_THRESHOLD = 0.60
CONTRADICTION_THRESHOLD = 0.60

# An abstract must actually be about the claim before its stance counts.
#
# Without this gate the pipeline reported "drinking bleach cures cancer" as
# REFUTED, citing papers on sunscreen and tooth-whitening: an NLI model reads
# an unrelated premise as a contradiction, so topical mismatch masquerades as
# refutation. Confident false refutation is worse than no answer, because it
# would fire on true claims too.
#
# Measured separation on observed cases: spurious matches scored 0.18-0.20,
# genuine ones 0.35-0.73. The threshold sits between, but it is a heuristic
# set from few examples -- widen the sample before trusting it further.
RELEVANCE_THRESHOLD = 0.30

NCBI_TOOL = "BioVeritas"
NCBI_EMAIL = os.environ.get("NCBI_EMAIL", "")
NCBI_API_KEY = os.environ.get("NCBI_API_KEY", "")

# Sentences that assert something checkable, as opposed to questions, hedged
# asides and headings.
_ASSERTION = re.compile(
    r"\b(is|are|was|were|has|have|can|will|causes?|cures?|prevents?|reduces?|"
    r"increases?|decreases?|improves?|treats?|kills?|eliminates?|leads?|shows?|"
    r"found|showed|demonstrated|proves?|reverses?|blocks?|protects?)\b",
    re.IGNORECASE,
)

# Words that describe *how* a claim is presented rather than what it is about.
# Querying PubMed for "published" or "randomized controlled trial" retrieves
# the entire methods literature instead of papers on the actual subject.
_STOP_QUERY_WORDS = {
    "study", "studies", "research", "researchers", "scientists", "doctors",
    "found", "shows", "showed", "reported", "according", "published", "journal",
    "trial", "trials", "randomized", "randomised", "controlled", "double",
    "blind", "peer", "reviewed", "paper", "papers", "article", "articles",
    "results", "result", "evidence", "data", "author", "authors", "compared",
    "patients", "patient", "people", "adults", "children", "would", "could",
    "these", "those", "their", "there", "which", "while", "after", "before",
    "about", "other", "another", "between", "increased", "decreased",
}


def is_available():
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


class _NLI:
    """Lazily-loaded entailment model, shared process-wide."""

    _instance = None
    _lock = threading.Lock()

    def __init__(self, model_name):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        self.labels = {i: l.lower() for i, l in self.model.config.id2label.items()}

    @classmethod
    def get(cls, model_name=NLI_MODEL):
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls(model_name)
            return cls._instance

    def score(self, premise, hypothesis):
        torch = self._torch
        batch = self.tokenizer(
            premise, hypothesis, truncation=True, max_length=512, return_tensors="pt"
        )
        with torch.no_grad():
            probabilities = torch.softmax(self.model(**batch).logits[0], -1)
        return {
            self.labels[i]: float(probabilities[i]) for i in range(len(probabilities))
        }


class EvidenceChecker:
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": f"{NCBI_TOOL}/1.0"})
        self._abstract_cache = {}

    # -- claim extraction -------------------------------------------------
    def extract_claims(self, text, limit=MAX_CLAIMS):
        """Sentences that assert something checkable about a medical topic."""
        claims = []
        for sentence in self.preprocessor.split_sentences(text):
            sentence = sentence.strip()
            if len(sentence.split()) < 5 or sentence.endswith("?"):
                continue
            if not _ASSERTION.search(sentence):
                continue
            if not self.preprocessor.extract_keywords(sentence):
                continue
            claims.append(sentence)
            if len(claims) >= limit:
                break
        return claims

    # -- retrieval --------------------------------------------------------
    def build_query(self, claim, max_terms=5):
        """Turn a claim into a PubMed query about its actual subject.

        Ranking by the project's medical vocabulary alone is wrong here: that
        vocabulary contains study-design terms, so the arsenic claim produced
        `"randomized controlled trial" AND cancer AND published` and retrieved
        the generic methods literature. What identifies a claim is its
        *distinctive* content -- arsenic, homeopathic, pancreatic -- so terms
        describing how a claim is framed are dropped, and specific words are
        preferred over generic ones.
        """
        stop = self.preprocessor.stop_words | _STOP_QUERY_WORDS

        medical = [
            k
            for k in self.preprocessor.extract_keywords(claim)
            if k.lower() not in stop and not any(w in _STOP_QUERY_WORDS for w in k.split())
        ]

        seen = {m.lower() for m in medical}
        content = []
        for word in re.findall(r"[a-zA-Z][a-zA-Z-]{3,}", claim.lower()):
            if word in stop or word in seen:
                continue
            seen.add(word)
            content.append(word)

        # Longer words carry more information than short ones, which is a
        # crude but effective stand-in for inverse document frequency.
        content.sort(key=len, reverse=True)

        # Interleave so the most specific words survive truncation: a long
        # distinctive word ("homeopathic"), then the top medical keyword, then
        # the rest.
        ordered = []
        for pair in zip(content, medical + [None] * len(content)):
            ordered.extend(t for t in pair if t)
        ordered.extend(t for t in content + medical if t not in ordered)
        terms = ordered[:max_terms]
        return " AND ".join(f'"{t}"' if " " in t else t for t in terms)

    def _params(self, **extra):
        params = {"db": "pubmed", "tool": NCBI_TOOL, **extra}
        if NCBI_EMAIL:
            params["email"] = NCBI_EMAIL
        if NCBI_API_KEY:
            params["api_key"] = NCBI_API_KEY
        return params

    def _search(self, query, count):
        search = self._session.get(
            ESEARCH,
            params=self._params(
                term=query, retmode="json", retmax=count, sort="relevance"
            ),
            timeout=REQUEST_TIMEOUT,
        )
        search.raise_for_status()
        return search.json().get("esearchresult", {}).get("idlist", [])

    def retrieve(self, query, count=DEFAULT_ABSTRACTS):
        """Fetch the most relevant abstracts, broadening until something hits.

        A conjunction of five specific terms frequently matches nothing at all
        -- which reads as "no evidence" when it really means "query too
        narrow". So terms are dropped one at a time, and the last resort ORs
        what remains.
        """
        if query in self._abstract_cache:
            return self._abstract_cache[query]

        terms = [t.strip() for t in query.split(" AND ") if t.strip()]

        # Drop terms from the end, where build_query puts the least specific
        # ones, and never drop below the first two. Broadening once discarded
        # "bleach" from a bleach claim and matched sunscreen papers instead.
        attempts = [" AND ".join(terms[:n]) for n in range(len(terms), 1, -1)]
        if len(terms) > 2:
            attempts.append(" OR ".join(terms[:2]))
        elif terms:
            attempts.append(terms[0])

        try:
            pmids = []
            for attempt in attempts:
                pmids = self._search(attempt, count)
                if pmids:
                    break
            if not pmids:
                self._abstract_cache[query] = []
                return []

            fetch = self._session.get(
                EFETCH,
                params=self._params(
                    id=",".join(pmids), retmode="xml", rettype="abstract"
                ),
                timeout=REQUEST_TIMEOUT,
            )
            fetch.raise_for_status()
            articles = self._parse_abstracts(fetch.text)
        except Exception:
            # A retrieval failure must not read as "no evidence exists".
            return None

        self._abstract_cache[query] = articles
        return articles

    @staticmethod
    def _parse_abstracts(xml_text):
        articles = []
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            return articles

        for article in root.findall(".//PubmedArticle"):
            pmid = article.findtext(".//PMID") or ""
            title = article.findtext(".//ArticleTitle") or ""
            paragraphs = [
                (node.text or "").strip()
                for node in article.findall(".//AbstractText")
                if (node.text or "").strip()
            ]
            abstract = " ".join(paragraphs)
            if not abstract:
                continue
            articles.append(
                {
                    "pmid": pmid,
                    "title": title,
                    "abstract": abstract,
                    "url": PUBMED_URL.format(pmid=pmid),
                }
            )
        return articles

    # -- assessment -------------------------------------------------------
    def assess_claim(self, claim, count=DEFAULT_ABSTRACTS):
        if not is_available():
            return {
                "claim": claim,
                "verdict": "unavailable",
                "reason": "The entailment model is not installed.",
                "evidence": [],
            }

        query = self.build_query(claim)
        articles = self.retrieve(query, count)

        if articles is None:
            return {
                "claim": claim,
                "query": query,
                "verdict": "unavailable",
                "reason": "PubMed could not be reached.",
                "evidence": [],
            }
        if not articles:
            return {
                "claim": claim,
                "query": query,
                "verdict": "no_evidence_found",
                "reason": "No PubMed abstracts matched this claim's terms.",
                "evidence": [],
            }

        nli = _NLI.get()
        evidence = []
        for article in articles:
            scores, snippet, relevance = self._best_passage(nli, article, claim)
            if relevance < RELEVANCE_THRESHOLD:
                stance = "off_topic"
            elif scores.get("contradiction", 0) >= CONTRADICTION_THRESHOLD:
                stance = "refutes"
            elif scores.get("entailment", 0) >= ENTAILMENT_THRESHOLD:
                stance = "supports"
            else:
                stance = "does_not_address"
            evidence.append(
                {
                    "pmid": article["pmid"],
                    "title": article["title"],
                    "url": article["url"],
                    "snippet": snippet,
                    "stance": stance,
                    "relevance": round(relevance, 3),
                    "scores": {k: round(v, 3) for k, v in scores.items()},
                }
            )

        # Refutation is the most reliable NLI direction, so it wins when
        # present. Support requires that nothing contradicts the claim.
        stances = [item["stance"] for item in evidence]
        if "refutes" in stances:
            verdict = "refuted"
        elif "supports" in stances:
            verdict = "supported"
        elif all(s == "off_topic" for s in stances):
            verdict = "no_relevant_evidence"
        else:
            verdict = "unaddressed"

        return {
            "claim": claim,
            "query": query,
            "verdict": verdict,
            "evidence": sorted(
                evidence,
                key=lambda e: (
                    {
                        "refutes": 0,
                        "supports": 1,
                        "does_not_address": 2,
                        "off_topic": 3,
                    }[e["stance"]],
                    -e["relevance"],
                ),
            ),
        }

    def _best_passage(self, nli, article, claim):
        """Score the claim against each passage, keeping the strongest.

        Running inference over a whole abstract dilutes the one sentence that
        bears on the claim: the surrounding methods and background text pull
        the result toward "neutral". Scoring passages separately and keeping
        the most decisive one recovers that signal, and gives the reader the
        specific sentence rather than a whole abstract to wade through.
        """
        passages = [article["title"]] + self.preprocessor.split_sentences(
            article["abstract"]
        )
        passages = [p.strip() for p in passages if len(p.strip().split()) >= 5]
        passages = passages[:MAX_PASSAGES] or [article["abstract"][:400]]

        # Relevance is judged on what the article is *about* -- its title and
        # the opening of its abstract -- not on the best-matching sentence
        # inside it. A paper on sunscreen contains a sentence about side
        # effects that superficially matches "cures cancer with no side
        # effects"; the paper is still not evidence about bleach.
        topic = f"{article['title']} {article['abstract'][:300]}"
        article_relevance = self._relevance(claim, [topic])[0]

        relevance = self._relevance(claim, passages)

        best, best_snippet, best_strength = None, passages[0], -1.0
        for passage, similarity in zip(passages, relevance):
            scores = nli.score(passage, claim)
            strength = max(scores.get("entailment", 0), scores.get("contradiction", 0))
            # Weight by relevance so an on-topic passage outranks an
            # off-topic one that merely scores confidently.
            weighted = strength * similarity
            if weighted > best_strength:
                best, best_snippet = scores, passage
                best_strength = weighted
        return best, best_snippet[:400], article_relevance

    def _relevance(self, claim, passages):
        """Cosine similarity between the claim and each passage."""
        try:
            from embeddings import EmbeddingVectorizer

            vectors = EmbeddingVectorizer().transform([claim] + list(passages))
        except Exception:
            # Without embeddings there is no relevance signal; treat every
            # passage as relevant rather than silently discarding evidence.
            return [1.0] * len(passages)
        claim_vector = vectors[0]
        return [float(claim_vector @ v) for v in vectors[1:]]

    def check_article(self, text, limit=MAX_CLAIMS, count=DEFAULT_ABSTRACTS):
        claims = self.extract_claims(text, limit)
        results = [self.assess_claim(claim, count) for claim in claims]
        verdicts = [r["verdict"] for r in results]
        return {
            "available": is_available(),
            "claims_checked": len(results),
            "results": results,
            "summary": {
                "refuted": verdicts.count("refuted"),
                "supported": verdicts.count("supported"),
                "unaddressed": verdicts.count("unaddressed"),
                "no_relevant_evidence": verdicts.count("no_relevant_evidence"),
                "no_evidence_found": verdicts.count("no_evidence_found"),
                "unavailable": verdicts.count("unavailable"),
            },
        }
