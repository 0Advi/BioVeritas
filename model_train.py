import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from preprocess import TextPreprocessor

genuine_articles = [
    "A clinical trial published in the New England Journal of Medicine shows that the new cancer treatment increased survival rates by 30% over 5 years.",
    "Researchers at Johns Hopkins University discovered a protein marker that can detect Alzheimer's disease 10 years before symptoms appear.",
    "The CDC reports that annual flu vaccinations reduce the risk of flu-related hospitalizations by 40-60% when the vaccine matches circulating strains.",
    "A double-blind study involving 10,000 participants found that daily aspirin therapy reduced cardiovascular events in high-risk patients.",
    "According to research published in The Lancet, the new mRNA vaccine showed 95% efficacy in preventing COVID-19 infections in phase 3 trials.",
    "Scientists at MIT developed a new diagnostic tool that can detect early-stage lung cancer with 87% accuracy using blood samples.",
    "A peer-reviewed study in JAMA found that Mediterranean diet adherence was associated with a 25% reduction in heart disease risk.",
    "The FDA approved a new immunotherapy drug after clinical trials demonstrated significant tumor reduction in 42% of melanoma patients.",
    "Researchers discovered that vitamin D supplementation reduced the risk of respiratory infections by 12% in a meta-analysis of 25 studies.",
    "A longitudinal study tracking 50,000 nurses over 20 years found that regular exercise reduced breast cancer risk by 15%.",
    "The WHO confirmed that contact tracing and isolation protocols reduced disease transmission by 60% in outbreak scenarios.",
    "A randomized controlled trial showed that cognitive behavioral therapy was as effective as medication for treating moderate depression.",
    "Scientists identified a genetic mutation responsible for a rare form of muscular dystrophy, paving the way for targeted gene therapy.",
    "Research published in Nature demonstrated that CRISPR gene editing successfully corrected a mutation causing sickle cell disease in human cells.",
    "A study in Diabetes Care found that continuous glucose monitoring improved blood sugar control and reduced complications in type 1 diabetes patients.",
    "Cardiologists at Cleveland Clinic reported that statin therapy reduced cholesterol levels by an average of 25% in a 5-year follow-up study.",
    "A multicenter trial showed that early detection through mammography screening reduced breast cancer mortality by 20% in women over 50.",
    "Research in Neurology journal found that physical exercise improved cognitive function and delayed dementia progression in elderly patients.",
    "The American Heart Association published guidelines showing that controlling hypertension reduces stroke risk by approximately 40%.",
    "A systematic review in The BMJ analyzed 50 studies and confirmed that smoking cessation significantly reduces lung cancer incidence.",
    "Oncologists at Memorial Sloan Kettering reported a 60% response rate to a new CAR-T cell therapy for certain blood cancers.",
    "A prospective cohort study found that Mediterranean diet adherence correlated with 30% lower cardiovascular disease risk.",
    "Pediatricians recommend HPV vaccination for adolescents, with studies showing 90% reduction in cervical cancer precursors.",
    "Clinical data from the Mayo Clinic indicates that bariatric surgery leads to diabetes remission in 60-80% of obese patients.",
    "Neurologists found that early intervention with disease-modifying drugs slows multiple sclerosis progression by 30-40%.",
]

fake_articles = [
    "Doctors are hiding the fact that drinking lemon water every morning cures all types of cancer within 3 weeks without any side effects.",
    "Big Pharma doesn't want you to know that essential oils can replace all prescription medications and cure any disease naturally.",
    "A secret study suppressed by the government proves that 5G towers are the real cause of the coronavirus pandemic and all respiratory diseases.",
    "This one weird trick discovered by a mom in Nebraska will cure diabetes instantly without diet or exercise, doctors hate her!",
    "Vaccines contain microchips designed by Bill Gates to track and control the population through electromagnetic waves.",
    "Scientists confirm that eating alkaline foods changes your blood pH and cures cancer, AIDS, and all autoimmune diseases permanently.",
    "Pharmaceutical companies are hiding the cure for cancer because treating patients is more profitable than curing them.",
    "Drinking hydrogen peroxide and bleach can kill any virus or bacteria in your body and boost your immune system naturally.",
    "WiFi radiation causes autism and brain damage in children, but the wireless industry covers up all the evidence with fake studies.",
    "Chemotherapy actually causes cancer and kills more people than it saves, but oncologists prescribe it for profit.",
    "Colloidal silver is the miracle cure suppressed by doctors that can treat any infection better than antibiotics with zero side effects.",
    "The medical establishment doesn't want you to know that magnets can realign your energy fields and cure chronic pain instantly.",
    "Pharmaceutical companies add toxins to vaccines on purpose to create lifelong customers and keep people sick for profit.",
    "Eating apple seeds in large quantities will detoxify your entire body and cure any disease naturally without medical intervention.",
    "Doctors won't tell you that simply thinking positive thoughts can cure terminal cancer through the power of manifestation and energy healing.",
    "A secret herb from the Amazon rainforest cures diabetes in 48 hours but pharmaceutical companies suppress it to protect insulin sales.",
    "Drinking baking soda water alkalizes your blood and prevents all diseases including cancer, heart disease, and Alzheimer's instantly.",
    "Chiropractors discovered that spinal adjustments can cure asthma, allergies, and even vision problems without any medication.",
    "The government is poisoning our water with fluoride to make people docile and controllable, causing cancer and lowering IQ.",
    "Eating raw garlic cloves daily will eliminate all viruses from your body forever, including HIV and hepatitis.",
    "Mainstream doctors suppress the truth that coffee enemas cure stage 4 cancer better than chemotherapy with no side effects.",
    "Pharmaceutical giants hide the fact that apple cider vinegar dissolves tumors and reverses diabetes within weeks.",
    "Crystals and healing stones emit frequencies that destroy cancer cells and boost immunity better than any medical treatment.",
    "The medical mafia doesn't want you to know that vitamin megadoses cure autism, ADHD, and all mental health disorders.",
    "Drinking your own urine cures all diseases naturally, but doctors won't tell you because they profit from keeping you sick.",
]

class MedicalArticleClassifier:
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.vectorizer = TfidfVectorizer(
            max_features=2000, 
            ngram_range=(1, 3),
            min_df=1,
            max_df=0.9
        )
        self.model = LogisticRegression(
            max_iter=2000, 
            random_state=42,
            C=1.0,
            class_weight='balanced'
        )
        
    def train(self):
        labels = [1] * len(genuine_articles) + [0] * len(fake_articles)
        articles = genuine_articles + fake_articles
        
        processed_articles = [self.preprocessor.preprocess(article) for article in articles]
        
        X = self.vectorizer.fit_transform(processed_articles)
        y = np.array(labels)
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        self.model.fit(X_train, y_train)
        
        y_pred = self.model.predict(X_test)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0)
        }
        
        return metrics
    
    def save_model(self):
        joblib.dump(self.model, 'model.pkl')
        joblib.dump(self.vectorizer, 'vectorizer.pkl')
        joblib.dump(self.preprocessor, 'preprocessor.pkl')
        print("Model saved successfully!")
    
    def load_model(self):
        try:
            self.model = joblib.load('model.pkl')
            self.vectorizer = joblib.load('vectorizer.pkl')
            self.preprocessor = joblib.load('preprocessor.pkl')
            return True
        except FileNotFoundError:
            return False
    
    def predict(self, text):
        processed = self.preprocessor.preprocess(text)
        X = self.vectorizer.transform([processed])
        prediction = self.model.predict(X)[0]
        confidence = self.model.predict_proba(X)[0]
        
        medical_density = self.preprocessor.get_medical_term_density(text)
        medical_boost = min(medical_density * 2, 15)
        
        final_confidence = float(max(confidence)) * 100
        if prediction == 1 and medical_density > 5:
            final_confidence = min(final_confidence + medical_boost, 100)
        
        return {
            'prediction': int(prediction),
            'label': 'Genuine' if prediction == 1 else 'Fake',
            'confidence': final_confidence
        }
    
    def predict_sentence(self, sentence):
        processed = self.preprocessor.preprocess(sentence)
        if len(processed.split()) < 3:
            return {
                'prediction': -1,
                'label': 'Too Short',
                'confidence': 0,
                'credibility_score': 50
            }
        
        X = self.vectorizer.transform([processed])
        prediction = self.model.predict(X)[0]
        confidence_scores = self.model.predict_proba(X)[0]
        confidence = float(max(confidence_scores)) * 100
        
        medical_terms_count = self.preprocessor.count_medical_terms(sentence)
        medical_density = self.preprocessor.get_medical_term_density(sentence)
        
        if prediction == 1:
            base_credibility = 55 + (confidence * 0.4)
            if medical_density > 8:
                base_credibility += 5
            credibility_score = min(base_credibility, 95)
        else:
            base_credibility = 45 - (confidence * 0.4)
            if medical_density < 3 and any(word in sentence.lower() for word in ['cure', 'miracle', 'instantly', 'secret', 'hidden']):
                base_credibility -= 10
            credibility_score = max(base_credibility, 5)
        
        return {
            'prediction': int(prediction),
            'label': 'Genuine' if prediction == 1 else 'Fake',
            'confidence': confidence,
            'credibility_score': credibility_score,
            'medical_terms_found': medical_terms_count
        }

if __name__ == "__main__":
    classifier = MedicalArticleClassifier()
    print("Training model...")
    metrics = classifier.train()
    print(f"Training completed!")
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(f"Precision: {metrics['precision']:.2%}")
    print(f"Recall: {metrics['recall']:.2%}")
    print(f"F1 Score: {metrics['f1_score']:.2%}")
    classifier.save_model()
