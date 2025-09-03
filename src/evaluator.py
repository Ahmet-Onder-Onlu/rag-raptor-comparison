import pandas as pd
from typing import Dict, List

class RAGEvaluator:
    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe
    
    def evaluate_answer_quality(self, answer: str, query: str) -> Dict:
        relevant_terms = self._extract_query_terms(query)
        relevant_plants = self._find_relevant_plants(relevant_terms)
        
        mentioned_plants = 0
        correct_plants = 0
        
        for plant in relevant_plants:
            if plant.lower() in answer.lower():
                mentioned_plants += 1
                correct_plants += 1
        
        accuracy = (correct_plants / max(len(relevant_plants), 1)) * 100
        completeness = (mentioned_plants / max(len(relevant_plants), 1)) * 100
        
        return {
            'accuracy': min(accuracy, 100),
            'completeness': min(completeness, 100),
            'relevant_plants_found': relevant_plants,
            'mentioned_plants': mentioned_plants,
            'total_relevant_plants': len(relevant_plants)
        }
    
    def _extract_query_terms(self, query: str) -> List[str]:
        query_lower = query.lower()
        term_mapping = {
            'bağışıklık': ['bağışıklık', 'immune', 'antiviral', 'antioksidan'],
            'sindirim': ['sindirim', 'mide', 'karın', 'digestive'],
            'stres': ['stres', 'anksiyete', 'sakinleştirici', 'stress'],
            'uyku': ['uyku', 'insomnia', 'melatonin', 'sleep'],
            'ağrı': ['ağrı', 'pain', 'antiinflamatuar', 'inflammation']
        }
        
        relevant_terms = []
        for key, terms in term_mapping.items():
            if any(term in query_lower for term in terms):
                relevant_terms.extend(terms)
        
        return relevant_terms if relevant_terms else [query_lower]
    
    def _find_relevant_plants(self, terms: List[str]) -> List[str]:
        relevant_plants = []
        for _, row in self.df.iterrows():
            etki = str(row['Farmakolojik Etki']).lower()
            if any(term in etki for term in terms):
                relevant_plants.append(row['Bitki Adı'])
        
        return list(set(relevant_plants))  # Remove duplicates
    
    def compare_systems(self, rag_result: Dict, raptor_result: Dict, query: str) -> Dict:
        rag_eval = self.evaluate_answer_quality(rag_result['answer'], query)
        raptor_eval = self.evaluate_answer_quality(raptor_result['answer'], query)
        
        rag_score = (rag_eval['accuracy'] + rag_eval['completeness']) / 2
        raptor_score = (raptor_eval['accuracy'] + raptor_eval['completeness']) / 2
        
        winner = "RAPTOR" if raptor_score > rag_score else "Traditional RAG" if rag_score > raptor_score else "Tie"
        
        return {
            'traditional_rag': rag_eval,
            'raptor': raptor_eval,
            'winner': winner,
            'score_difference': abs(raptor_score - rag_score)
        }