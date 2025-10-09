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
    const resultsContainer = document.getElementById('resultsContainer');
    resultsContainer.style.display = 'block';
    resultsContainer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    
    displayOverallScore(results);
    displayCredibilityChart(results);
    displaySentenceChart(results);
    displayVerificationInfo(results);
    displayStatistics(results);
    displayHighlightedText(results);
    displaySentenceDetails(results);
}

function displayOverallScore(results) {
    const overallScore = document.getElementById('overallScore');
    const score = Math.round(results.credibility_score);
    const reliability = results.reliability;
    
    overallScore.className = 'overall-score';
    if (reliability === 'High') {
        overallScore.classList.add('score-high');
    } else if (reliability === 'Medium') {
        overallScore.classList.add('score-medium');
    } else {
        overallScore.classList.add('score-low');
    }
    
    overallScore.innerHTML = `
        <div style="font-size: 2.5rem;">${score}%</div>
        <div style="font-size: 1rem; opacity: 0.9;">Credibility Score</div>
        <div style="font-size: 0.9rem; margin-top: 5px;">${reliability} Reliability</div>
    `;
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
            labels: ['ML Confidence', 'API Verification Boost', 'Uncertainty'],
            datasets: [{
                data: [mlScore, apiBoost, Math.max(0, 100 - finalScore)],
                backgroundColor: [
                    'rgba(102, 126, 234, 0.8)',
                    'rgba(56, 239, 125, 0.8)',
                    'rgba(255, 107, 107, 0.8)'
                ],
                borderWidth: 2,
                borderColor: '#fff'
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: {
                        padding: 15,
                        font: {
                            size: 12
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
                label: 'Number of Sentences',
                data: [
                    analytics.genuine_sentences,
                    analytics.uncertain_sentences,
                    analytics.fake_sentences
                ],
                backgroundColor: [
                    'rgba(56, 239, 125, 0.8)',
                    'rgba(255, 217, 61, 0.8)',
                    'rgba(255, 107, 107, 0.8)'
                ],
                borderWidth: 2,
                borderColor: [
                    'rgba(56, 239, 125, 1)',
                    'rgba(255, 217, 61, 1)',
                    'rgba(255, 107, 107, 1)'
                ]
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

function displayVerificationInfo(results) {
    const verificationInfo = document.getElementById('verificationInfo');
    const verification = results.verification;
    
    const pubmedCount = verification.pubmed.verified_keywords.length;
    const wikiCount = verification.wikipedia.verified_terms.length;
    const totalBoost = verification.total_boost;
    
    verificationInfo.innerHTML = `
        <div class="verification-item">
            <span>PubMed Verified Keywords:</span>
            <span class="badge ${pubmedCount > 0 ? 'badge-success' : 'badge-warning'}">${pubmedCount}</span>
        </div>
        <div class="verification-item">
            <span>Wikipedia Verified Terms:</span>
            <span class="badge ${wikiCount > 0 ? 'badge-success' : 'badge-warning'}">${wikiCount}</span>
        </div>
        <div class="verification-item">
            <span>Total Credibility Boost:</span>
            <span class="badge badge-info">+${totalBoost}%</span>
        </div>
        ${verification.pubmed.verified_keywords.length > 0 ? `
        <div style="margin-top: 15px; padding-top: 15px; border-top: 1px solid #e0e0e0;">
            <strong>Verified Keywords:</strong>
            <div style="margin-top: 8px;">
                ${verification.pubmed.verified_keywords.map(kw => 
                    `<span class="badge badge-success" style="margin: 3px;">${kw}</span>`
                ).join('')}
            </div>
        </div>
        ` : ''}
    `;
}

function displayStatistics(results) {
    const statisticsInfo = document.getElementById('statisticsInfo');
    const analytics = results.analytics;
    
    statisticsInfo.innerHTML = `
        <div class="stat-item">
            <span>Total Sentences Analyzed:</span>
            <strong>${analytics.total_sentences}</strong>
        </div>
        <div class="stat-item">
            <span>Genuine Sentences:</span>
            <strong style="color: #38ef7d;">${analytics.genuine_sentences} (${Math.round(analytics.genuine_percentage)}%)</strong>
        </div>
        <div class="stat-item">
            <span>Uncertain Sentences:</span>
            <strong style="color: #ffd93d;">${analytics.uncertain_sentences} (${Math.round(analytics.uncertain_percentage)}%)</strong>
        </div>
        <div class="stat-item">
            <span>Fake/Suspicious Sentences:</span>
            <strong style="color: #ff6b6b;">${analytics.fake_sentences} (${Math.round(analytics.fake_percentage)}%)</strong>
        </div>
        <div class="stat-item">
            <span>Medical Keywords Found:</span>
            <strong>${analytics.total_keywords}</strong>
        </div>
        <div class="stat-item">
            <span>Keywords Verified:</span>
            <strong>${analytics.verified_keywords}</strong>
        </div>
    `;
}

function displayHighlightedText(results) {
    const highlightedText = document.getElementById('highlightedText');
    const sentenceAnalyses = results.sentence_analysis;
    
    let html = '';
    sentenceAnalyses.forEach(sentence => {
        html += `<span class="sentence ${sentence.status}" title="Credibility: ${Math.round(sentence.credibility_score)}% | Confidence: ${Math.round(sentence.confidence)}%">${sentence.text}</span> `;
    });
    
    highlightedText.innerHTML = html;
}

function displaySentenceDetails(results) {
    const sentenceDetails = document.getElementById('sentenceDetails');
    const sentenceAnalyses = results.sentence_analysis;
    
    let html = '';
    sentenceAnalyses.forEach((sentence, index) => {
        html += `
            <div class="sentence-detail-card ${sentence.status}">
                <div class="sentence-detail-header">
                    <span class="sentence-number">Sentence ${index + 1}</span>
                    <span class="badge ${sentence.status === 'genuine' ? 'badge-success' : sentence.status === 'uncertain' ? 'badge-warning' : 'badge-warning'}">${sentence.status.toUpperCase()}</span>
                </div>
                <div class="sentence-text">${sentence.text}</div>
                <div class="sentence-metrics">
                    <div class="metric">
                        <span class="metric-label">Credibility Score</span>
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
