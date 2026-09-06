let credibilityChart = null;
let sentenceChart = null;

/**
 * Build an element with text set via textContent.
 * Article text is never interpolated into innerHTML: pasting an article that
 * contains markup (or a crafted <img onerror=...>) would otherwise execute it.
 */
function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
}

function setStatus(message, isError) {
    const status = document.getElementById('statusMessage');
    status.textContent = message || '';
    status.className = 'status-message' + (isError ? ' error' : '');
    status.hidden = !message;
}

async function analyzeArticle() {
    const articleText = document.getElementById('articleText').value.trim();

    if (articleText.length < 20) {
        setStatus('Please enter a medical article of at least 20 characters.', true);
        return;
    }

    const analyzeBtn = document.getElementById('analyzeBtn');
    const btnText = analyzeBtn.querySelector('.btn-text');
    const loader = analyzeBtn.querySelector('.loader');

    analyzeBtn.disabled = true;
    analyzeBtn.setAttribute('aria-busy', 'true');
    btnText.textContent = 'Analyzing...';
    loader.style.display = 'inline-block';
    setStatus('Analyzing article and checking medical literature...', false);

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: articleText })
        });

        const payload = await response.json();
        if (!response.ok) throw new Error(payload.error || 'Analysis failed');

        displayResults(payload);
        setStatus('', false);
    } catch (error) {
        setStatus(error.message, true);
    } finally {
        analyzeBtn.disabled = false;
        analyzeBtn.removeAttribute('aria-busy');
        btnText.textContent = 'Analyze Article';
        loader.style.display = 'none';
    }
}

function displayResults(results) {
    const resultsSection = document.getElementById('resultsSection');
    resultsSection.hidden = false;

    displayAssessment(results);
    displayCredibilityScore(results);
    displaySignals(results);
    displayExplanation(results);
    displayCoverage(results);
    displayMedicalTerms(results);
    displaySentenceHighlighting(results);
    displayCharts(results);
    displayDetailedBreakdown(results);

    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function displayAssessment(results) {
    const badge = document.getElementById('assessmentBadge');
    const isFake = results.overall_prediction === 'Fake';
    badge.textContent = results.overall_prediction;
    badge.className = 'assessment-badge ' + (isFake ? 'fake' : 'genuine');
}

function displayCredibilityScore(results) {
    const score = Math.round(results.credibility_score);

    document.getElementById('credibilityPercent').textContent = score + '%';
    document.getElementById('modelConfidence').textContent =
        Math.round(results.model_confidence) + '%';
    document.getElementById('reliabilityBand').textContent = results.reliability;

    const progressFill = document.getElementById('progressFill');
    progressFill.style.width = score + '%';
    progressFill.className = 'progress-fill ' +
        (score >= 70 ? 'high' : score >= 50 ? 'medium' : 'low');

    const bar = document.getElementById('progressBar');
    bar.setAttribute('aria-valuenow', String(score));
    bar.setAttribute('aria-valuetext', score + '% credibility, ' + results.reliability + ' reliability');
}

/** Phrase-level warning signs and evidence markers, each with its reason. */
function displaySignals(results) {
    const signals = results.signals || { warnings: [], evidence: [] };

    document.getElementById('warningCount').textContent = signals.warnings.length;
    document.getElementById('evidenceCount').textContent = signals.evidence.length;

    renderSignalList('warningList', signals.warnings, 'No warning phrases detected.');
    renderSignalList('evidenceList', signals.evidence, 'No evidence markers detected.');
}

function renderSignalList(id, items, emptyText) {
    const list = document.getElementById(id);
    list.replaceChildren();

    if (!items.length) {
        const empty = el('li', 'signal-empty', emptyText);
        list.appendChild(empty);
        return;
    }

    items.forEach(item => {
        const entry = el('li', 'signal-item');
        entry.appendChild(el('span', 'signal-phrase', '\u201C' + item.phrase + '\u201D'));
        entry.appendChild(el('span', 'signal-reason', item.description));
        list.appendChild(entry);
    });
}

/** Terms that moved the score, so the verdict is inspectable. */
function displayExplanation(results) {
    const explanation = results.explanation || { supports_genuine: [], supports_fake: [] };
    renderChips('explainGenuine', explanation.supports_genuine, 'genuine');
    renderChips('explainFake', explanation.supports_fake, 'fake');
}

function renderChips(id, terms, kind) {
    const container = document.getElementById(id);
    container.replaceChildren();

    if (!terms || !terms.length) {
        container.appendChild(el('span', 'terms-empty', 'None'));
        return;
    }

    const max = Math.max(...terms.map(t => t.weight)) || 1;
    terms.forEach(term => {
        // Underscores mark preserved multi-word medical terms; show them as spaces.
        const chip = el('span', 'explain-chip ' + kind, term.term.replace(/_/g, ' '));
        chip.style.opacity = String(0.55 + 0.45 * (term.weight / max));
        chip.title = 'Contribution weight: ' + term.weight;
        container.appendChild(chip);
    });
}

/**
 * Literature coverage is context, not corroboration. The copy here says so
 * explicitly: a PubMed hit for a topic does not verify the article's claim.
 */
function displayCoverage(results) {
    const coverage = results.coverage;
    const pubmed = coverage.pubmed;
    const wikipedia = coverage.wikipedia;

    renderCheck('pubmedCheck', pubmed.available, pubmed.verified_keywords.length > 0);
    renderCheck('wikipediaCheck', wikipedia.available, wikipedia.verified_terms.length > 0);

    const details = document.getElementById('coverageDetails');
    details.replaceChildren();

    if (!pubmed.available && !wikipedia.available) {
        details.appendChild(el('p', 'coverage-warning',
            'Literature sources could not be reached, so no coverage information is available. ' +
            'The credibility score above is based on the model alone.'));
        return;
    }

    if (coverage.terms_checked.length) {
        details.appendChild(el('p', 'coverage-line',
            'Terms looked up: ' + coverage.terms_checked.join(', ')));
    }

    if (pubmed.verified_keywords.length) {
        details.appendChild(el('p', 'coverage-line',
            `${pubmed.verified_keywords.length} of ${coverage.terms_checked.length} terms appear in PubMed ` +
            `(${pubmed.total_articles.toLocaleString()} indexed articles across those terms).`));
    } else if (pubmed.available) {
        details.appendChild(el('p', 'coverage-line', 'No matching terms found in PubMed.'));
    }

    // Wikipedia summaries were previously fetched and then thrown away.
    wikipedia.verified_terms.forEach(entry => {
        const item = el('details', 'coverage-summary');
        item.appendChild(el('summary', null, entry.term));
        item.appendChild(el('p', null, entry.summary));
        details.appendChild(item);
    });
}

function renderCheck(id, available, hit) {
    const node = document.getElementById(id);
    const icon = node.querySelector('.check-icon');
    node.classList.toggle('verified', available && hit);
    node.classList.toggle('unavailable', !available);
    icon.textContent = !available ? '!' : hit ? '✓' : '○';
    icon.classList.toggle('checked', available && hit);
    node.setAttribute('aria-label',
        node.dataset.source + ': ' +
        (!available ? 'unavailable' : hit ? 'terms found' : 'no terms found'));
}

function displayMedicalTerms(results) {
    const termsList = document.getElementById('medicalTermsList');
    termsList.replaceChildren();

    if (!results.keywords || !results.keywords.length) {
        termsList.appendChild(el('span', 'terms-empty', 'No medical terms identified'));
        return;
    }
    results.keywords.forEach(term => termsList.appendChild(el('span', 'term-badge', term)));
}

function displaySentenceHighlighting(results) {
    const container = document.getElementById('highlightedText');
    container.replaceChildren();

    results.sentence_analysis.forEach(sentence => {
        const span = el('span', 'sentence ' + sentence.status, sentence.text);
        span.title = `Credibility: ${Math.round(sentence.credibility_score)}% | ` +
                     `Confidence: ${Math.round(sentence.confidence)}%`;
        container.appendChild(span);
        container.appendChild(document.createTextNode(' '));
    });
}

function displayCharts(results) {
    displayCredibilityChart(results);
    displaySentenceChart(results);
}

function displayCredibilityChart(results) {
    const ctx = document.getElementById('credibilityChart');
    if (credibilityChart) credibilityChart.destroy();

    const score = Math.round(results.credibility_score);

    credibilityChart = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['Credibility', 'Remainder'],
            datasets: [{
                data: [score, 100 - score],
                backgroundColor: [score >= 70 ? '#28a745' : score >= 50 ? '#ffc107' : '#dc3545', '#e9ecef'],
                borderWidth: 0
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: { position: 'bottom', labels: { padding: 12, font: { size: 11 } } },
                tooltip: { callbacks: { label: c => c.label + ': ' + c.parsed + '%' } }
            }
        }
    });
}

function displaySentenceChart(results) {
    const ctx = document.getElementById('sentenceChart');
    if (sentenceChart) sentenceChart.destroy();

    const a = results.analytics;
    sentenceChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['Genuine', 'Uncertain', 'Fake'],
            datasets: [{
                label: 'Sentences',
                data: [a.genuine_sentences, a.uncertain_sentences, a.fake_sentences],
                backgroundColor: ['#28a745', '#ffc107', '#dc3545'],
                borderWidth: 0
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: { legend: { display: false } },
            scales: { y: { beginAtZero: true, ticks: { stepSize: 1, precision: 0 } } }
        }
    });

    // Charts are decorative for screen readers; give the same facts as text.
    document.getElementById('chartSummary').textContent =
        `${a.genuine_sentences} genuine, ${a.uncertain_sentences} uncertain and ` +
        `${a.fake_sentences} fake of ${a.total_sentences} sentences analysed. ` +
        `Overall credibility ${Math.round(results.credibility_score)}%.`;
}

function displayDetailedBreakdown(results) {
    const container = document.getElementById('sentenceDetails');
    container.replaceChildren();

    results.sentence_analysis.forEach((sentence, index) => {
        const card = el('div', 'sentence-card ' + sentence.status);

        const header = el('div', 'sentence-card-header');
        header.appendChild(el('span', 'sentence-num', 'Sentence ' + (index + 1)));
        header.appendChild(el('span', 'sentence-badge ' + sentence.status, sentence.status));
        card.appendChild(header);

        card.appendChild(el('div', 'sentence-content', sentence.text));

        const metrics = el('div', 'sentence-metrics');
        [
            ['Credibility', Math.round(sentence.credibility_score) + '%'],
            ['Confidence', Math.round(sentence.confidence) + '%'],
            ['Classification', sentence.label],
            ['Medical terms', String(sentence.medical_terms_found)]
        ].forEach(([label, value]) => {
            const metric = el('div', 'metric');
            metric.appendChild(el('span', 'metric-label', label));
            metric.appendChild(el('span', 'metric-value', value));
            metrics.appendChild(metric);
        });
        card.appendChild(metrics);

        container.appendChild(card);
    });
}

const SAMPLE_TEXTS = {
    genuine: 'A randomized controlled trial published in The Lancet found that the mRNA vaccine reduced hospitalisation from pneumonia by 40% among 10,000 participants over two years. The authors note the effect may be smaller in older adults.',
    conspiracy: 'Doctors are hiding that this miracle herb cures all cancer instantly with no side effects. Big Pharma suppresses the secret study because treating patients is more profitable than curing them.',
    dressed: 'A randomized controlled trial published in The Lancet found that homeopathic dilutions of arsenic increased five-year survival in stage IV pancreatic cancer patients by 340% compared to chemotherapy.',
    plain: 'Washing your hands with soap and water helps stop germs from spreading. If you have a fever that will not go away, you should see a doctor.'
};

async function loadModelInfo() {
    try {
        const response = await fetch('/model-info');
        if (!response.ok) return;
        const info = await response.json();
        const m = info.metrics;

        if (m) {
            document.getElementById('modelInfoLine').textContent =
                `Model: soft-voting ensemble (${info.classifiers.join(', ')}). ` +
                `${m.cv_splits}-fold cross-validated accuracy ${(m.accuracy * 100).toFixed(1)}% ` +
                `(±${(m.accuracy_std * 100).toFixed(1)}%) on ${m.n_samples} labelled samples.`;
        }

        const list = document.getElementById('limitationsList');
        list.replaceChildren();
        (info.limitations || []).forEach(text => list.appendChild(el('li', null, text)));
    } catch (error) {
        // Transparency footer is non-essential; never block the page for it.
    }
}

document.addEventListener('DOMContentLoaded', function () {
    document.getElementById('analyzeBtn').addEventListener('click', analyzeArticle);

    document.querySelectorAll('.sample-btn').forEach(button => {
        button.addEventListener('click', () => {
            document.getElementById('articleText').value = SAMPLE_TEXTS[button.dataset.sample];
            analyzeArticle();
        });
    });

    loadModelInfo();
    document.getElementById('articleText').addEventListener('keydown', function (e) {
        if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) analyzeArticle();
    });
    initializeAnimations();
});

function animateHowItWorks() {
    const steps = document.querySelectorAll('.step');
    const arrows = document.querySelectorAll('.step-arrow');
    let currentStep = 0;

    function activateStep(index) {
        steps.forEach((step, i) => {
            step.classList.remove('active');
            step.classList.toggle('completed', i < index);
        });
        arrows.forEach(arrow => arrow.classList.remove('active'));
        if (index < steps.length) {
            steps[index].classList.add('active');
            if (index > 0 && arrows[index - 1]) arrows[index - 1].classList.add('active');
        }
    }

    (function loop() {
        activateStep(currentStep);
        currentStep = (currentStep + 1) % (steps.length + 1);
        setTimeout(loop, 2000);
    })();
}

function initializeAnimations() {
    // Respect users who have asked for reduced motion.
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;

    const section = document.querySelector('.how-it-works');
    if (!section) return;

    const observer = new IntersectionObserver(entries => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                animateHowItWorks();
                observer.disconnect();
            }
        });
    }, { threshold: 0.3 });
    observer.observe(section);
}
