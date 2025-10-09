# Medical Article Credibility Checker

## Overview

This is an enhanced Flask-based web application that detects fake medical articles using Machine Learning, Natural Language Processing, and external API verification. The system provides sentence-level analysis with visual highlighting, data visualization, and comprehensive analytics.

**Last Updated**: October 09, 2025

## Recent Changes

### October 09, 2025 - BioVeritas Professional Redesign
- **Complete UI/UX Overhaul**: Redesigned interface with professional "BioVeritas" branding matching clean, minimalist aesthetic
- **Sentence-Level Analysis**: Implemented granular analysis that evaluates each sentence individually and tags fake/suspicious parts
- **Data Visualization**: Integrated Chart.js for interactive analytics (credibility breakdown, sentence analysis charts)
- **Visual Highlighting System**: Color-coded sentence highlighting (red for fake, yellow for uncertain, green for genuine)
- **Professional Theme**: Light blue/white color scheme with clean cards, modern typography, and smooth animations
- **Feature Showcase**: Added feature cards and "How It Works" section explaining the 4-step verification process
- **Enhanced Verification Report**: Clean assessment badges, progress bars, database checkmarks, and medical term tags
- **Bug Fix**: Resolved database verification reset issue to prevent stale checkmarks between analyses

## User Preferences

- Simple, everyday language for communication
- Visual feedback preferred over text-heavy explanations
- Focus on practical, actionable insights

## Project Architecture

### Technology Stack

**Backend**: Python 3.11 + Flask
- `app.py` - Main Flask application with enhanced /predict endpoint
- `preprocess.py` - Text preprocessing with sentence tokenization
- `model_train.py` - ML model training with sentence-level credibility scoring
- `api_utils.py` - External API verification (PubMed, Wikipedia)

**Frontend**: HTML5 + CSS3 + Vanilla JavaScript
- Professional "BioVeritas" branding with light blue/white theme
- Clean, minimalist design with feature cards and workflow visualization
- Chart.js for data visualizations
- Interactive sentence highlighting system
- Responsive design for mobile/desktop

**ML Pipeline**:
- TF-IDF vectorization with bigrams (1-2 word combinations)
- Logistic Regression classifier for binary classification (Genuine/Fake)
- Sentence-level prediction with confidence scores
- External API verification boost system (+15% PubMed, +10% Wikipedia)

### Key Features

1. **Sentence-Level Credibility Analysis**
   - Each sentence evaluated individually
   - Credibility scores (0-100%) per sentence
   - Visual color coding: Red (<40%), Yellow (40-60%), Green (>60%)

2. **Interactive Data Visualization**
   - Doughnut chart showing credibility breakdown (ML confidence + API boost)
   - Bar chart displaying sentence analysis (Genuine/Uncertain/Fake counts)
   - Real-time statistics dashboard

3. **Visual Highlighting System**
   - Color-coded sentences in the original article text
   - Hover tooltips showing credibility and confidence scores
   - Detailed sentence-by-sentence breakdown cards

4. **External Verification**
   - PubMed API integration for medical literature verification
   - Wikipedia API for medical terminology validation
   - Verified keyword badges and boost indicators

5. **Comprehensive Analytics**
   - Total sentences analyzed
   - Fake vs genuine percentage breakdown
   - Medical keywords found and verified
   - Source verification summary

### Project Structure

```
/
├── app.py                      # Main Flask application
├── preprocess.py               # Text preprocessing utilities
├── model_train.py              # ML model training script
├── api_utils.py                # External API integration
├── model.pkl                   # Trained classifier model
├── vectorizer.pkl              # TF-IDF vectorizer
├── preprocessor.pkl            # Text preprocessor
├── templates/
│   └── index.html              # Main web interface
├── static/
│   ├── css/
│   │   └── style.css           # Modern gradient styling
│   └── js/
│       └── script.js           # Chart.js integration & interactions
├── pyproject.toml              # Python dependencies
└── replit.md                   # This file
```

### Dependencies

**Python Packages** (via uv):
- flask==3.1.2 - Web framework
- scikit-learn==1.7.2 - ML algorithms
- nltk==3.9.2 - Natural language processing
- requests==2.32.5 - API calls
- joblib==1.5.2 - Model serialization
- numpy==2.3.3 - Numerical operations
- pandas==2.3.3 - Data manipulation

**Frontend Libraries** (CDN):
- Chart.js - Data visualization library

**NLTK Data**:
- punkt - Sentence/word tokenization
- punkt_tab - Tokenization tables
- stopwords - Common word filtering
- wordnet - Lemmatization

### Workflow Configuration

**Server Workflow**:
- Command: `python app.py`
- Port: 5000
- Type: webview
- Status: Running

### External APIs

1. **PubMed E-utilities API**
   - Endpoint: `https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi`
   - Purpose: Verify medical keywords against scientific literature
   - Rate Limit: 3 requests/second (free tier)

2. **Wikipedia REST API**
   - Endpoint: `https://en.wikipedia.org/api/rest_v1/page/summary/{term}`
   - Purpose: Validate medical terminology
   - Rate Limit: Generous for low-volume use

### ML Model Details

**Training Data**: 30 samples (15 genuine + 15 fake medical articles)

**Model Performance**:
- Accuracy: ~33% (small dataset baseline)
- Precision: ~33%
- Recall: 100%
- F1 Score: ~50%

**Note**: The model serves as a proof-of-concept. Production deployment would require larger training datasets for improved accuracy.

**Feature Extraction**: TF-IDF with max 1000 features and bigrams (1-2 word phrases)

**Classification**: Logistic Regression with L2 regularization

### Sentence-Level Analysis Logic

Each sentence receives:
1. **ML Prediction**: Genuine (1) or Fake (0) classification
2. **Confidence Score**: Model's certainty (0-100%)
3. **Credibility Score**: Calculated as:
   - Genuine: 50 + (confidence / 2) = 50-100%
   - Fake: 50 - (confidence / 2) = 0-50%
4. **Status Tag**:
   - Fake: credibility < 40% (red)
   - Uncertain: 40-60% (yellow)
   - Genuine: > 60% (green)

### Future Enhancement Ideas

- User accounts and analysis history tracking
- PDF export of analysis reports with highlighting
- Batch article processing
- User feedback mechanism for model improvement
- Expanded training dataset with more diverse medical content
- Additional external API sources (FDA, WHO, medical journals)
- Historical analytics and trend visualization
- Comparison feature for side-by-side article analysis

### Development Notes

- All API calls use 5-second timeouts to prevent hanging
- Sentence tokenization uses NLTK's sent_tokenize
- Short sentences (<10 characters) are skipped in analysis
- Charts are responsive and rebuild on each analysis
- Frontend uses async/await for clean API communication
