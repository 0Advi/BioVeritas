let credibilityChart = null;
let sentenceChart = null;

async function analyzeArticle() {
    const articleText = document.getElementById('articleText').value.trim();
    
    if (!articleText || articleText.length < 20) {
        alert('Please enter a valid medical article (minimum 20 characters)');
        return;
    }
    
    const analyzeBtn = document.getElementById('analyzeBtn');
    const btnText = analyzeBtn.querySelector('.btn-text');
    const loader = analyzeBtn.querySelector('.loader');
    
    analyzeBtn.disabled = true;
    btnText.textContent = 'Analyzing...';
    loader.style.display = 'inline-block';
    
    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ text: articleText })
        });
        
        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.error || 'Analysis failed');
        }
        
        const results = await response.json();
        displayResults(results);
        
    } catch (error) {
        alert('Error: ' + error.message);
    } finally {
        analyzeBtn.disabled = false;
        btnText.textContent = 'Analyze Article';
        loader.style.display = 'none';
    }
}

function displayResults(results) {
    const resultsSection = document.getElementById('resultsSection');
    resultsSection.style.display = 'block';
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
    
    displayAssessment(results);
    displayCredibilityScore(results);
    displayDatabaseReference(results);
    displayMedicalTerms(results);
    displaySentenceHighlighting(results);
    displayCharts(results);
    displayDetailedBreakdown(results);
}

function displayAssessment(results) {
    const badge = document.getElementById('assessmentBadge');
    const isFake = results.overall_prediction === 'Fake';
    
    badge.textContent = isFake ? 'Fake' : 'Genuine';
    badge.className = 'assessment-badge ' + (isFake ? 'fake' : 'genuine');
}

function displayCredibilityScore(results) {
    const score = Math.round(results.credibility_score);
    const confidence = Math.round(results.base_confidence);
    
    document.getElementById('credibilityPercent').textContent = score + '%';
    document.getElementById('modelConfidence').textContent = confidence + '%';
    
    const progressFill = document.getElementById('progressFill');
    progressFill.style.width = score + '%';
    
    progressFill.className = 'progress-fill';
    if (score >= 70) {
        progressFill.classList.add('high');
    } else if (score >= 50) {
        progressFill.classList.add('medium');
    } else {
        progressFill.classList.add('low');
    }
}

function displayDatabaseReference(results) {
    const pubmedCheck = document.getElementById('pubmedCheck');
    const wikipediaCheck = document.getElementById('wikipediaCheck');
    const pubmedDetails = document.getElementById('pubmedDetails');
    
    pubmedCheck.classList.remove('verified');
    pubmedCheck.querySelector('.check-icon').textContent = '○';
    pubmedCheck.querySelector('.check-icon').classList.remove('checked');
    
    wikipediaCheck.classList.remove('verified');
    wikipediaCheck.querySelector('.check-icon').textContent = '○';
    wikipediaCheck.querySelector('.check-icon').classList.remove('checked');
    
    pubmedDetails.textContent = '';
    
    const pubmedVerified = results.verification.pubmed.verified_keywords.length > 0;
    const wikipediaVerified = results.verification.wikipedia.verified_terms.length > 0;
    
    if (pubmedVerified) {
        pubmedCheck.classList.add('verified');
        pubmedCheck.querySelector('.check-icon').textContent = '✓';
        pubmedCheck.querySelector('.check-icon').classList.add('checked');
        
        const count = results.verification.pubmed.verified_keywords.length;
        pubmedDetails.textContent = `Found ${count} related article${count > 1 ? 's' : ''} in PubMed`;
    }
    
    if (wikipediaVerified) {
        wikipediaCheck.classList.add('verified');
        wikipediaCheck.querySelector('.check-icon').textContent = '✓';
        wikipediaCheck.querySelector('.check-icon').classList.add('checked');
    }
}

function displayMedicalTerms(results) {
    const termsList = document.getElementById('medicalTermsList');
    
    if (results.keywords && results.keywords.length > 0) {
        termsList.innerHTML = results.keywords.map(term => 
            `<span class="term-badge">${term}</span>`
        ).join('');
    } else {
        termsList.innerHTML = '<span style="color: #5a7a8f;">No medical terms identified</span>';
    }
}

function displaySentenceHighlighting(results) {
    const highlightedText = document.getElementById('highlightedText');
    const sentenceAnalyses = results.sentence_analysis;
    
    let html = '';
    sentenceAnalyses.forEach(sentence => {
        html += `<span class="sentence ${sentence.status}" title="Credibility: ${Math.round(sentence.credibility_score)}% | Confidence: ${Math.round(sentence.confidence)}%">${sentence.text}</span> `;
    });
    
    highlightedText.innerHTML = html;
}

function displayCharts(results) {
    displayCredibilityChart(results);
    displaySentenceChart(results);
}

function displayCredibilityChart(results) {
    const ctx = document.getElementById('credibilityChart');
    
    if (credibilityChart) {
        credibilityChart.destroy();
    }
    
    const mlScore = Math.round(results.base_confidence);
    const apiBoost = results.verification.total_boost;
    const finalScore = Math.round(results.credibility_score);
    
    credibilityChart = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['ML Confidence', 'API Boost', 'Uncertainty'],
            datasets: [{
                data: [mlScore, apiBoost, Math.max(0, 100 - finalScore)],
                backgroundColor: [
                    '#3498db',
                    '#28a745',
                    '#dc3545'
                ],
                borderWidth: 0
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: {
                        padding: 12,
                        font: {
                            size: 11
                        }
                    }
                },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            return context.label + ': ' + context.parsed + '%';
                        }
                    }
                }
            }
        }
    });
}

function displaySentenceChart(results) {
    const ctx = document.getElementById('sentenceChart');
    
    if (sentenceChart) {
        sentenceChart.destroy();
    }
    
    const analytics = results.analytics;
    
    sentenceChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['Genuine', 'Uncertain', 'Fake'],
            datasets: [{
                label: 'Sentences',
                data: [
                    analytics.genuine_sentences,
                    analytics.uncertain_sentences,
                    analytics.fake_sentences
                ],
                backgroundColor: [
                    '#28a745',
                    '#ffc107',
                    '#dc3545'
                ],
                borderWidth: 0
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    display: false
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    ticks: {
                        stepSize: 1
                    }
                }
            }
        }
    });
}

function displayDetailedBreakdown(results) {
    const sentenceDetails = document.getElementById('sentenceDetails');
    const sentenceAnalyses = results.sentence_analysis;
    
    let html = '';
    sentenceAnalyses.forEach((sentence, index) => {
        html += `
            <div class="sentence-card ${sentence.status}">
                <div class="sentence-card-header">
                    <span class="sentence-num">Sentence ${index + 1}</span>
                    <span class="sentence-badge ${sentence.status}">${sentence.status}</span>
                </div>
                <div class="sentence-content">${sentence.text}</div>
                <div class="sentence-metrics">
                    <div class="metric">
                        <span class="metric-label">Credibility</span>
                        <span class="metric-value">${Math.round(sentence.credibility_score)}%</span>
                    </div>
                    <div class="metric">
                        <span class="metric-label">Confidence</span>
                        <span class="metric-value">${Math.round(sentence.confidence)}%</span>
                    </div>
                    <div class="metric">
                        <span class="metric-label">Classification</span>
                        <span class="metric-value">${sentence.label}</span>
                    </div>
                </div>
            </div>
        `;
    });
    
    sentenceDetails.innerHTML = html;
}

document.getElementById('articleText').addEventListener('keypress', function(e) {
    if (e.key === 'Enter' && e.ctrlKey) {
        analyzeArticle();
    }
});

function animateHowItWorks() {
    const steps = document.querySelectorAll('.step');
    const arrows = document.querySelectorAll('.step-arrow');
    let currentStep = 0;
    
    function activateStep(index) {
        steps.forEach((step, i) => {
            step.classList.remove('active');
            if (i < index) {
                step.classList.add('completed');
            }
        });
        
        arrows.forEach((arrow, i) => {
            arrow.classList.remove('active');
        });
        
        if (index < steps.length) {
            steps[index].classList.add('active');
            if (index > 0 && arrows[index - 1]) {
                arrows[index - 1].classList.add('active');
            }
        }
    }
    
    function animationLoop() {
        activateStep(currentStep);
        currentStep++;
        
        if (currentStep > steps.length) {
            currentStep = 0;
        }
        
        setTimeout(animationLoop, 2000);
    }
    
    animationLoop();
}

function initializeAnimations() {
    const howItWorksSection = document.querySelector('.how-it-works');
    
    if (howItWorksSection) {
        const observer = new IntersectionObserver((entries) => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    animateHowItWorks();
                    observer.disconnect();
                }
            });
        }, { threshold: 0.3 });
        
        observer.observe(howItWorksSection);
    }
}

document.addEventListener('DOMContentLoaded', function() {
    initializeAnimations();
});
