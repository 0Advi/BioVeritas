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
    
    def clean_text(self, text):
        text = text.lower()
        text = re.sub(r'[^a-zA-Z0-9\s\.]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def preprocess(self, text):
        cleaned = self.clean_text(text)
        tokens = word_tokenize(cleaned)
        tokens = [self.lemmatizer.lemmatize(word) for word in tokens 
                  if word not in self.stop_words and len(word) > 2]
        return ' '.join(tokens)
    
    def split_sentences(self, text):
        return sent_tokenize(text)
    
    def preprocess_sentence(self, sentence):
        return self.preprocess(sentence)
    
    def extract_keywords(self, text):
        medical_keywords_pattern = r'\b(cancer|disease|treatment|vaccine|clinical trial|study|research|' \
                                  r'therapy|diagnosis|symptom|drug|medicine|cure|health|medical|' \
                                  r'patient|doctor|hospital|coronavirus|covid|virus|bacteria|' \
                                  r'infection|immunity|antibody|protein|gene|DNA|RNA|cell)\b'
        keywords = re.findall(medical_keywords_pattern, text.lower())
        return list(set(keywords))
