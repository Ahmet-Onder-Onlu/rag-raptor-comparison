import os
import google.generativeai as genai
from config.settings import GOOGLE_API_KEY

def setup_google_api():
    """Configure Google API with the provided key"""
    genai.configure(api_key=GOOGLE_API_KEY)
    os.environ['GOOGLE_API_KEY'] = GOOGLE_API_KEY

def print_results(comparison_result: dict, query: str):
    """Print formatted comparison results"""
    print("\n" + "="*80)
    print("RAG COMPARISON RESULTS")
    print("="*80)
    
    print(f"\nQuery: {query}")
    
    print(f"\nTraditional RAG:")
    rag_result = comparison_result['traditional_rag']
    print(f"  Accuracy: {rag_result['accuracy']:.1f}%")
    print(f"  Completeness: {rag_result['completeness']:.1f}%")
    print(f"  Plants found: {rag_result['mentioned_plants']}/{rag_result['total_relevant_plants']}")
    
    print(f"\nRAPTOR:")
    raptor_result = comparison_result['raptor']
    print(f"  Accuracy: {raptor_result['accuracy']:.1f}%")
    print(f"  Completeness: {raptor_result['completeness']:.1f}%")
    print(f"  Plants found: {raptor_result['mentioned_plants']}/{raptor_result['total_relevant_plants']}")
    
    print(f"\nWinner: {comparison_result['winner']}")
    print(f"Score difference: {comparison_result['score_difference']:.1f}%")
    
    print(f"\nRelevant plants in dataset:")
    print(f"  {', '.join(rag_result['relevant_plants_found'])}")
    
    print("="*80)

def ensure_directories():
    """Ensure necessary directories exist"""
    directories = [
        './dataset',
        './dataset/vectorstore',
        './models'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)