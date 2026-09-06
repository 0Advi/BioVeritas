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

        # Longest-first so "clinical trial" matches before "clinical".
        self._medical_term_pattern = re.compile(
            r'\b(' + '|'.join(
                re.escape(term)
                for term in sorted(set(self.all_medical_keywords), key=len, reverse=True)
            ) + r')\b'
        )
    
    def clean_text(self, text):
        text = text.lower()
        text = re.sub(r'[^a-zA-Z0-9\s\.\-]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def preprocess(self, text, preserve_medical_terms=True):
        """Normalise text for the classifier.

        Multi-word medical terms are joined with underscores
        ("randomized controlled trial" -> "randomized_controlled_trial") so
        tokenisation keeps them intact.

        The previous implementation swapped each term for an opaque
        "MEDTERM<n>" placeholder and tried to restore it afterwards. The
        restore looked for a lowercase placeholder while the inserted one was
        uppercase, so it never matched: every medical term reached the model
        as an unreadable placeholder, and because the swap was a plain
        substring replacement it also corrupted surrounding words
        ("doctors" -> "MEDTERM121s"). Underscore joining needs no restore
        step and keeps the features human-readable, which is what makes
        model explanations legible.
        """
        cleaned = self.clean_text(text)

        if preserve_medical_terms:
            cleaned = self._medical_term_pattern.sub(
                lambda m: m.group(0).replace(" ", "_").replace("-", "_"), cleaned
            )

        tokens = word_tokenize(cleaned)
        tokens = [
            token if "_" in token else self.lemmatizer.lemmatize(token)
            for token in tokens
            if token not in self.stop_words and len(token) > 2
        ]
        return " ".join(tokens)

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
        found_keywords.update(self._medical_term_pattern.findall(text_lower))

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
