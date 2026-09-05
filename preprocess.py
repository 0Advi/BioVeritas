import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)

class TextPreprocessor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        self.medical_terms = {
            'diseases': ['cancer', 'diabetes', 'hypertension', 'asthma', 'alzheimer', 'parkinson', 
                        'arthritis', 'tuberculosis', 'malaria', 'hepatitis', 'pneumonia', 'sepsis',
                        'stroke', 'heart disease', 'kidney disease', 'liver disease', 'copd',
                        'epilepsy', 'multiple sclerosis', 'lupus', 'leukemia', 'lymphoma', 
                        'melanoma', 'carcinoma', 'sarcoma', 'autism', 'schizophrenia'],
            
            'treatments': ['chemotherapy', 'radiotherapy', 'immunotherapy', 'surgery', 'transplant',
                          'dialysis', 'therapy', 'rehabilitation', 'medication', 'antibiotic',
                          'antiviral', 'vaccine', 'vaccination', 'immunization', 'treatment',
                          'procedure', 'operation', 'intervention', 'prescription'],
            
            'medical_terms': ['symptom', 'syndrome', 'diagnosis', 'prognosis', 'pathology',
                             'epidemiology', 'etiology', 'clinical', 'acute', 'chronic',
                             'benign', 'malignant', 'metastasis', 'remission', 'relapse',
                             'complication', 'adverse effect', 'side effect', 'contraindication'],
            
            'body_systems': ['cardiovascular', 'respiratory', 'nervous', 'digestive', 'immune',
                            'endocrine', 'musculoskeletal', 'reproductive', 'urinary', 'lymphatic',
                            'circulatory', 'neurological', 'gastrointestinal', 'pulmonary'],
            
            'research': ['clinical trial', 'study', 'research', 'meta-analysis', 'systematic review',
                        'randomized controlled trial', 'double-blind', 'placebo', 'cohort study',
                        'case study', 'peer-reviewed', 'published', 'journal', 'evidence-based',
                        'efficacy', 'effectiveness', 'protocol', 'FDA approved', 'WHO'],
            
            'biological': ['virus', 'bacteria', 'pathogen', 'infection', 'immunity', 'antibody',
                          'antigen', 'protein', 'enzyme', 'hormone', 'gene', 'DNA', 'RNA',
                          'chromosome', 'cell', 'tissue', 'organ', 'molecule', 'receptor',
                          'biomarker', 'stem cell', 'mutation', 'genetic'],
            
            'professionals': ['doctor', 'physician', 'surgeon', 'nurse', 'pharmacist', 'therapist',
                             'specialist', 'oncologist', 'cardiologist', 'neurologist', 'psychiatrist',
                             'pediatrician', 'radiologist', 'pathologist', 'researcher', 'scientist'],
            
            'facilities': ['hospital', 'clinic', 'laboratory', 'pharmacy', 'emergency room',
                          'ICU', 'intensive care', 'outpatient', 'inpatient', 'medical center'],
            
            'measurements': ['blood pressure', 'heart rate', 'temperature', 'glucose level',
                            'cholesterol', 'BMI', 'dosage', 'concentration', 'frequency']
        }
        
        self.all_medical_keywords = []
        for category in self.medical_terms.values():
            self.all_medical_keywords.extend(category)
    
    def clean_text(self, text):
        text = text.lower()
        text = re.sub(r'[^a-zA-Z0-9\s\.\-]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def preprocess(self, text, preserve_medical_terms=True):
        cleaned = self.clean_text(text)
        
        if preserve_medical_terms:
            protected_terms = {}
            for idx, term in enumerate(self.all_medical_keywords):
                if term in cleaned:
                    placeholder = f"MEDTERM{idx}"
                    protected_terms[placeholder] = term
                    cleaned = cleaned.replace(term, placeholder)
        
        tokens = word_tokenize(cleaned)
        tokens = [self.lemmatizer.lemmatize(word) for word in tokens 
                  if word not in self.stop_words and len(word) > 2]
        
        processed_text = ' '.join(tokens)
        
        if preserve_medical_terms:
            for placeholder, original_term in protected_terms.items():
                processed_text = processed_text.replace(placeholder.lower(), original_term)
        
        return processed_text
    
    def split_sentences(self, text):
        return sent_tokenize(text)
    
    def preprocess_sentence(self, sentence):
        return self.preprocess(sentence)
    
    def extract_keywords(self, text):
        """Return medical terms found in `text`, most salient first.

        Ordering matters: downstream code only looks up the first handful of
        terms. Returning them alphabetically meant an article about
        chemotherapy and leukaemia would get "asthma" looked up simply
        because it sorts earlier. Terms are ranked by how often they occur,
        then by specificity (multi-word terms are more informative than
        single words), then alphabetically as a stable tiebreak.
        """
        text_lower = text.lower()
        found_keywords = set()

        # Word-boundary matching only. A plain substring test reports
        # "therapy" inside "chemotherapy" and "clinic" inside "clinical",
        # which floods the results with terms the article never used.
        pattern = r'\b(' + '|'.join(
            re.escape(term) for term in sorted(self.all_medical_keywords, key=len, reverse=True)
        ) + r')\b'
        found_keywords.update(re.findall(pattern, text_lower))

        additional_medical_pattern = r'\b(covid[-\s]?19|sars[-\s]?cov[-\s]?2|h1n1|hiv|aids|ebola|zika)\b'
        found_keywords.update(re.findall(additional_medical_pattern, text_lower))

        def salience(term):
            occurrences = text_lower.count(term)
            word_count = len(term.split())
            return (-occurrences, -word_count, term)

        return sorted(found_keywords, key=salience)
    
    def count_medical_terms(self, text):
        keywords = self.extract_keywords(text)
        return len(keywords)
    
    def get_medical_term_density(self, text):
        words = text.lower().split()
        if len(words) == 0:
            return 0
        medical_count = self.count_medical_terms(text)
        return (medical_count / len(words)) * 100
