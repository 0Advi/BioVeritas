from flask import Flask, render_template, request, jsonify
import os
from model_train import MedicalArticleClassifier
from api_utils import APIVerifier
from preprocess import TextPreprocessor

app = Flask(__name__)
app.secret_key = os.environ.get('SESSION_SECRET', 'dev-secret-key-change-in-production')

classifier = MedicalArticleClassifier()
api_verifier = APIVerifier()
preprocessor = TextPreprocessor()

if not classifier.load_model():
    print("Training new model...")
    classifier.train()
    classifier.save_model()
    print("Model trained and saved!")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        article_text = data.get('text', '')
        
        if not article_text or len(article_text.strip()) < 20:
            return jsonify({'error': 'Please provide a valid medical article (minimum 20 characters)'}), 400
        
        overall_result = classifier.predict(article_text)
        
        sentences = preprocessor.split_sentences(article_text)
        sentence_analyses = []
        
        fake_count = 0
        genuine_count = 0
        uncertain_count = 0
        
        for idx, sentence in enumerate(sentences):
            if len(sentence.strip()) > 10:
                sentence_result = classifier.predict_sentence(sentence)
                
                if sentence_result['credibility_score'] < 40:
                    status = 'fake'
                    fake_count += 1
                elif sentence_result['credibility_score'] > 60:
                    status = 'genuine'
                    genuine_count += 1
                else:
                    status = 'uncertain'
                    uncertain_count += 1
                
                sentence_analyses.append({
                    'index': idx,
                    'text': sentence,
                    'credibility_score': sentence_result['credibility_score'],
                    'confidence': sentence_result['confidence'],
                    'status': status,
                    'label': sentence_result['label']
                })
        
        keywords = preprocessor.extract_keywords(article_text)
        
        verification_results = api_verifier.verify_keywords(keywords)
        
        base_credibility = overall_result['confidence'] if overall_result['prediction'] == 1 else (100 - overall_result['confidence'])
        
        final_credibility = min(100, base_credibility + verification_results['total_boost'])
        
        if final_credibility >= 70:
            reliability = 'High'
        elif final_credibility >= 50:
            reliability = 'Medium'
        else:
            reliability = 'Low'
        
        analytics = {
            'total_sentences': len(sentence_analyses),
            'fake_sentences': fake_count,
            'genuine_sentences': genuine_count,
            'uncertain_sentences': uncertain_count,
            'fake_percentage': (fake_count / len(sentence_analyses) * 100) if sentence_analyses else 0,
            'genuine_percentage': (genuine_count / len(sentence_analyses) * 100) if sentence_analyses else 0,
            'uncertain_percentage': (uncertain_count / len(sentence_analyses) * 100) if sentence_analyses else 0,
            'total_keywords': len(keywords),
            'verified_keywords': verification_results['verification_summary']['total_verified']
        }
        
        response = {
            'overall_prediction': overall_result['label'],
            'base_confidence': overall_result['confidence'],
            'credibility_score': final_credibility,
            'reliability': reliability,
            'sentence_analysis': sentence_analyses,
            'keywords': keywords,
            'verification': verification_results,
            'analytics': analytics
        }
        
        return jsonify(response)
    
    except Exception as e:
        print(f"Error in prediction: {str(e)}")
        return jsonify({'error': 'An error occurred during analysis. Please try again.'}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy', 'model_loaded': True})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5001))
    app.run(host='0.0.0.0', port=port, debug=True)
