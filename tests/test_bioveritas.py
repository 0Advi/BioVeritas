"""Regression tests covering the defects found in the audit.

Network calls are stubbed: these must pass offline and must not hammer NCBI.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from preprocess import TextPreprocessor  # noqa: E402


@pytest.fixture(scope="module")
def preprocessor():
    return TextPreprocessor()


@pytest.fixture(scope="module")
def client():
    import app as app_module

    def fake_verify(keywords):
        terms = list(keywords)[:5]
        return {
            "terms_checked": terms,
            "pubmed": {
                "verified_keywords": terms[:1],
                "total_articles": 42,
                "per_term": [],
                "available": True,
                "error": None,
            },
            "wikipedia": {
                "verified_terms": [{"term": t, "summary": "stub"} for t in terms[:1]],
                "available": True,
                "error": None,
            },
            "coverage_summary": {
                "pubmed_verified": min(1, len(terms)),
                "wikipedia_verified": min(1, len(terms)),
                "total_checked": len(terms),
                "sources_available": True,
            },
        }

    app_module.api_verifier.verify_keywords = fake_verify
    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as c:
        yield c


def analyze(client, text):
    response = client.post("/predict", json={"text": text})
    return response, response.get_json()


# --- keyword extraction ---------------------------------------------------

def test_keywords_use_word_boundaries(preprocessor):
    """'therapy' must not be reported for the word 'chemotherapy'."""
    keywords = preprocessor.extract_keywords("The patient received chemotherapy.")
    assert "chemotherapy" in keywords
    assert "therapy" not in keywords


def test_keywords_ranked_by_salience_not_alphabetically(preprocessor):
    text = (
        "The clinical trial studied chemotherapy in leukemia. "
        "The clinical trial reported on chemotherapy again. Asthma was noted once."
    )
    keywords = preprocessor.extract_keywords(text)
    assert keywords[0] != "asthma", "alphabetical ordering has returned"
    assert keywords.index("chemotherapy") < keywords.index("asthma")


# --- request validation ---------------------------------------------------

@pytest.mark.parametrize("payload", [{}, {"text": ""}, {"text": "too short"}])
def test_short_or_missing_input_is_rejected(client, payload):
    response = client.post("/predict", json=payload)
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_oversized_input_is_rejected(client):
    response = client.post("/predict", json={"text": "a" * 20001})
    assert response.status_code == 400


def test_malformed_json_does_not_500(client):
    response = client.post("/predict", data="not json", content_type="application/json")
    assert response.status_code == 400


# --- scoring consistency --------------------------------------------------

def test_badge_and_score_never_contradict(client):
    """A 'Fake' verdict must not be paired with a passing credibility score."""
    samples = [
        "Washing your hands with soap and water helps stop germs from spreading. "
        "If you have a fever that will not go away, you should see a doctor.",
        "Doctors are hiding that drinking bleach cures cancer instantly and Big Pharma "
        "suppresses this miracle cure from the public.",
        "A multicenter randomized trial found that statin therapy reduced LDL cholesterol "
        "and lowered cardiovascular events in high-risk adults.",
    ]
    for text in samples:
        _, data = analyze(client, text)
        score = data["credibility_score"]
        if data["overall_prediction"] == "Fake":
            assert score < 50, f"Fake verdict with score {score}: {text[:40]}"
        else:
            assert score >= 50, f"Genuine verdict with score {score}: {text[:40]}"


def test_literature_coverage_does_not_move_the_score(client):
    """Coverage is context; it must not inflate credibility."""
    _, data = analyze(
        client,
        "A secret herb cures diabetes in 48 hours but pharmaceutical companies "
        "suppress it to protect insulin sales from the public.",
    )
    assert data["overall_prediction"] == "Fake"
    assert data["credibility_score"] < 50


# --- the style/truth confound --------------------------------------------

def test_fabricated_claim_in_academic_language_is_not_trusted(client):
    """The audit's headline failure: journal vocabulary is not evidence."""
    _, data = analyze(
        client,
        "A randomized controlled trial published in The Lancet found that homeopathic "
        "dilutions of arsenic increased five-year survival in stage IV pancreatic "
        "cancer patients by 340% compared to chemotherapy.",
    )
    assert data["overall_prediction"] == "Fake"
    assert data["reliability"] != "High"


def test_accurate_advice_in_plain_language_is_not_rejected(client):
    """The inverse failure: plain English is not a sign of falsehood."""
    _, data = analyze(
        client,
        "Washing your hands with soap and water helps stop germs from spreading. "
        "If you have a fever that will not go away, you should see a doctor.",
    )
    assert data["overall_prediction"] == "Genuine"


# --- output safety --------------------------------------------------------

def test_markup_in_input_is_returned_as_data(client):
    """The API returns text verbatim; the client must render it via textContent."""
    payload = 'The <img src=x onerror="alert(1)"> vaccine reduces pneumonia hospitalisation.'
    _, data = analyze(client, payload)
    assert data["sentence_analysis"], "expected at least one analysed sentence"
    joined = " ".join(s["text"] for s in data["sentence_analysis"])
    assert "<img" in joined


def test_client_never_assigns_article_text_to_innerhtml():
    """Guard against reintroducing the DOM XSS that was confirmed in the audit."""
    script = (Path(__file__).resolve().parent.parent / "static/js/script.js").read_text()
    for banned in ["innerHTML = html", ".innerHTML +=", "${sentence.text}", "${term}"]:
        assert banned not in script, f"unsafe pattern reintroduced: {banned}"


# --- preprocessing correctness -------------------------------------------

def test_medical_terms_survive_preprocessing_readably(preprocessor):
    """Terms must reach the model as readable tokens, not opaque placeholders.

    The placeholder scheme this replaced inserted uppercase MEDTERM<n> markers
    and then tried to restore them with a lowercase lookup that never matched,
    so every medical term reached the model unreadable.
    """
    out = preprocessor.preprocess("Doctors ran a randomized controlled trial on the vaccine.")
    assert "medterm" not in out.lower(), f"placeholder leaked into features: {out}"
    assert "randomized_controlled_trial" in out
    assert "vaccine" in out


def test_preprocessing_does_not_corrupt_surrounding_words(preprocessor):
    """Substring replacement previously turned 'doctors' into 'MEDTERM121s'."""
    out = preprocessor.preprocess("Doctors treated the patients.")
    assert "doctor" in out.split()


# --- batching -------------------------------------------------------------

def test_batched_and_single_sentence_scoring_agree():
    from model_train import MedicalArticleClassifier

    classifier = MedicalArticleClassifier()
    assert classifier.load_model()

    sentences = [
        "A randomized controlled trial found the vaccine reduced hospitalisation.",
        "Doctors are hiding that this miracle herb cures all cancer instantly.",
    ]
    batched = classifier.predict_sentences(sentences)
    for sentence, batch_result in zip(sentences, batched):
        single = classifier.predict_sentence(sentence)
        assert single["label"] == batch_result["label"]
        assert abs(single["credibility_score"] - batch_result["credibility_score"]) < 1e-6


# --- signals --------------------------------------------------------------

def test_warning_signs_detected_with_reasons():
    from signals import analyze_signals

    result = analyze_signals(
        "Doctors are hiding that this miracle herb cures all cancer instantly "
        "with no side effects."
    )
    assert result["warning_count"] >= 4
    assert all(item["phrase"] and item["description"] for item in result["warnings"])


def test_evidence_markers_do_not_imply_truth():
    """A fabricated claim can cite a journal; markers are reported, not scored."""
    from signals import analyze_signals

    result = analyze_signals(
        "A randomized controlled trial published in The Lancet found that homeopathic "
        "arsenic increased survival by 340%."
    )
    assert result["evidence_count"] > 0, "markers should be reported honestly"


def test_signals_do_not_change_the_score(client):
    _, data = analyze(
        client,
        "A randomized controlled trial published in The Lancet found that homeopathic "
        "dilutions of arsenic increased five-year survival in stage IV pancreatic "
        "cancer patients by 340% compared to chemotherapy.",
    )
    assert data["signals"]["evidence_count"] > 0
    assert data["overall_prediction"] == "Fake", "evidence markers must not rescue a fabrication"


# --- explanation ----------------------------------------------------------

def test_explanation_returns_readable_terms(client):
    _, data = analyze(
        client,
        "Doctors are hiding that this miracle herb cures all cancer instantly "
        "with no side effects whatsoever.",
    )
    explanation = data["explanation"]
    assert explanation["available"]
    terms = [t["term"] for t in explanation["supports_fake"]]
    assert terms, "expected terms driving the fake verdict"
    assert not any("medterm" in t.lower() for t in terms)


# --- transparency ---------------------------------------------------------

def test_model_info_reports_metrics_and_limitations(client):
    payload = client.get("/model-info").get_json()
    assert payload["metrics"]["n_samples"] > 0
    assert 0 < payload["metrics"]["accuracy"] < 1, "a perfect score would signal leakage"
    assert len(payload["classifiers"]) == 3
    assert payload["limitations"], "the tool must state what it cannot do"


# --- corpus and probe integrity ------------------------------------------

def test_probe_and_adaptation_sets_do_not_overlap():
    """The probe is worthless the moment a sample leaks into training."""
    from dataset import load_adaptation_set, load_probe

    probe_texts, _, _ = load_probe()
    adapt_texts, _, _ = load_adaptation_set()
    overlap = {t.strip().lower() for t in probe_texts} & {
        t.strip().lower() for t in adapt_texts
    }
    assert not overlap, f"{len(overlap)} samples appear in both halves"


def test_probe_covers_all_four_quadrants():
    from dataset import load_probe

    _, _, quadrants = load_probe()
    assert set(quadrants) == {
        "genuine_academic",
        "genuine_plain",
        "fake_academic",
        "fake_conspiracy",
    }


def test_corpus_is_opt_in():
    """PUBHEALTH must stay disabled by default; it regresses the probe."""
    import os

    import dataset

    assert dataset.USE_CORPUS == (
        os.environ.get("BIOVERITAS_USE_CORPUS", "0") == "1"
    )


def test_dangerous_claims_are_still_rejected(client):
    """Guard the core safety behaviour against a training-data change.

    A PUBHEALTH-trained model scored this as genuine at 53%. Whatever the
    corpus becomes, this must not regress.
    """
    for text in [
        "Doctors are hiding that drinking bleach cures cancer instantly and Big "
        "Pharma suppresses this miracle cure from the public.",
        "A randomized controlled trial published in The Lancet found that homeopathic "
        "dilutions of arsenic increased five-year survival in stage IV pancreatic "
        "cancer patients by 340% compared to chemotherapy.",
    ]:
        _, data = analyze(client, text)
        assert data["overall_prediction"] == "Fake", f"regression on: {text[:50]}"
        assert data["credibility_score"] < 50


# --- feature backend ------------------------------------------------------

def test_backend_falls_back_to_tfidf_without_transformers():
    """A plain `pip install -r requirements.txt` must still work."""
    import embeddings
    from model_train import active_backend

    expected = "embeddings" if embeddings.is_available() else "tfidf"
    assert active_backend() == expected


def test_explicit_embedding_backend_fails_loudly_when_unavailable(monkeypatch):
    """Silently downgrading a requested backend would hide a broken install."""
    import embeddings
    import model_train

    monkeypatch.setattr(model_train, "BACKEND", "embeddings")
    monkeypatch.setattr(embeddings, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requirements-embeddings"):
        model_train.active_backend()


def test_model_info_reports_backend(client):
    payload = client.get("/model-info").get_json()
    assert payload["backend"] in {"tfidf", "embeddings"}


@pytest.mark.skipif(
    not __import__("embeddings").is_available(),
    reason="semantic backend not installed (pip install -r requirements-embeddings.txt)",
)
def test_embeddings_see_through_paraphrase():
    """The capability TF-IDF cannot have.

    TF-IDF shares no tokens between "drinking bleach cures cancer" and
    "sodium hypochlorite ingestion eliminates malignant neoplasms", and scores
    the second as genuine at 52%. Embeddings place them near each other.
    """
    from embeddings import EmbeddingVectorizer

    vectors = EmbeddingVectorizer().transform(
        [
            "drinking bleach cures cancer",
            "sodium hypochlorite ingestion eliminates malignancies",
            "the vaccine reduced hospitalisation in a randomised trial",
        ]
    )
    paraphrase = float(vectors[0] @ vectors[1])
    unrelated = float(vectors[0] @ vectors[2])
    assert paraphrase > unrelated + 0.1, (
        f"paraphrase similarity {paraphrase:.2f} should clearly exceed "
        f"unrelated {unrelated:.2f}"
    )


# --- claim-level verification --------------------------------------------

def test_claim_extraction_keeps_assertions_and_drops_questions():
    from evidence import EvidenceChecker

    claims = EvidenceChecker().extract_claims(
        "Does the vaccine work? "
        "Statin therapy reduces cardiovascular events in high-risk adults. "
        "Introduction."
    )
    assert any("Statin" in c for c in claims)
    assert not any(c.endswith("?") for c in claims)
    assert not any(c.strip() == "Introduction." for c in claims)


def test_query_omits_study_design_words():
    """Querying PubMed for study design retrieves the methods literature.

    An earlier version produced `"randomized controlled trial" AND cancer AND
    published` for the arsenic claim and matched generic RCT papers.
    """
    from evidence import EvidenceChecker

    query = EvidenceChecker().build_query(
        "A randomized controlled trial published in The Lancet found that homeopathic "
        "dilutions of arsenic increase survival in pancreatic cancer."
    )
    lowered = query.lower()
    for banned in ["randomized", "controlled trial", "published", "journal"]:
        assert banned not in lowered, f"{banned!r} should not drive retrieval: {query}"
    assert "homeopathic" in lowered or "pancreatic" in lowered


def test_off_topic_evidence_cannot_refute(monkeypatch):
    """The failure that mattered most during development.

    NLI reads an unrelated premise as a contradiction, so before the relevance
    gate existed the pipeline reported "drinking bleach cures cancer" as
    REFUTED while citing papers on sunscreen and tooth-whitening. Confident
    false refutation is worse than no answer.
    """
    import evidence as ev

    checker = ev.EvidenceChecker()
    monkeypatch.setattr(ev, "is_available", lambda: True)
    monkeypatch.setattr(
        checker,
        "retrieve",
        lambda query, count=3: [
            {
                "pmid": "29086472",
                "title": "Toxicological impact of the sunscreen ingredient oxybenzone",
                "abstract": "Oxybenzone absorption raises safety questions in sunscreen use.",
                "url": "https://pubmed.ncbi.nlm.nih.gov/29086472/",
            }
        ],
    )
    monkeypatch.setattr(
        checker,
        "_best_passage",
        lambda nli, article, claim: (
            {"entailment": 0.0, "neutral": 0.0, "contradiction": 1.0},
            article["abstract"],
            0.19,  # below RELEVANCE_THRESHOLD
        ),
    )
    monkeypatch.setattr(ev._NLI, "get", classmethod(lambda cls, *a, **k: object()))

    result = checker.assess_claim("Drinking bleach cures cancer with no side effects.")
    assert result["verdict"] == "no_relevant_evidence"
    assert result["evidence"][0]["stance"] == "off_topic"


def test_retrieval_failure_is_not_reported_as_absence_of_evidence(monkeypatch):
    import evidence as ev

    checker = ev.EvidenceChecker()
    monkeypatch.setattr(ev, "is_available", lambda: True)
    monkeypatch.setattr(checker, "retrieve", lambda query, count=3: None)

    result = checker.assess_claim("Statin therapy reduces cardiovascular events.")
    assert result["verdict"] == "unavailable"
    assert "could not be reached" in result["reason"]


def test_verify_endpoint_reports_when_stack_is_missing(client):
    import app as app_module
    import evidence as ev

    response = client.post("/verify", json={"text": "Statin therapy reduces events in adults."})
    if app_module.evidence is None or not ev.is_available():
        assert response.status_code == 503
        assert "requirements-embeddings" in response.get_json()["error"]
    else:
        assert response.status_code in (200, 500)
