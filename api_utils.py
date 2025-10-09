import requests
from urllib.parse import quote

class APIVerifier:
    def __init__(self):
        self.pubmed_base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        self.wikipedia_base_url = "https://en.wikipedia.org/api/rest_v1/page/summary/"
    
    def verify_with_pubmed(self, keywords):
        verified_keywords = []
        total_articles = 0
        
        for keyword in keywords[:5]:
            try:
                params = {
                    'db': 'pubmed',
                    'term': keyword,
                    'retmode': 'json',
                    'retmax': 1
                }
                response = requests.get(self.pubmed_base_url, params=params, timeout=5)
                
                if response.status_code == 200:
                    data = response.json()
                    count = int(data.get('esearchresult', {}).get('count', 0))
                    if count > 0:
                        verified_keywords.append(keyword)
                        total_articles += count
            except Exception as e:
                continue
        
        return {
            'verified_keywords': verified_keywords,
            'total_articles': total_articles,
            'boost': 15 if verified_keywords else 0
        }
    
    def verify_with_wikipedia(self, keywords):
        verified_terms = []
        
        for keyword in keywords[:5]:
            try:
                url = f"{self.wikipedia_base_url}{quote(keyword)}"
                response = requests.get(url, timeout=5)
                
                if response.status_code == 200:
                    data = response.json()
                    if 'extract' in data and len(data['extract']) > 0:
                        verified_terms.append({
                            'term': keyword,
                            'summary': data['extract'][:200]
                        })
            except Exception as e:
                continue
        
        return {
            'verified_terms': verified_terms,
            'boost': 10 if verified_terms else 0
        }
    
    def verify_keywords(self, keywords):
        pubmed_results = self.verify_with_pubmed(keywords)
        wikipedia_results = self.verify_with_wikipedia(keywords)
        
        total_boost = pubmed_results['boost'] + wikipedia_results['boost']
        
        return {
            'pubmed': pubmed_results,
            'wikipedia': wikipedia_results,
            'total_boost': total_boost,
            'verification_summary': {
                'pubmed_verified': len(pubmed_results['verified_keywords']),
                'wikipedia_verified': len(wikipedia_results['verified_terms']),
                'total_verified': len(pubmed_results['verified_keywords']) + len(wikipedia_results['verified_terms'])
            }
        }
