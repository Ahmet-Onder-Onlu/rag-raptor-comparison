#!/usr/bin/env python3

import warnings
warnings.filterwarnings('ignore')

from src.data_loader import DataLoader
from src.traditional_rag import TraditionalRAG
from src.raptor_rag import RAPTORSystem
from src.evaluator import RAGEvaluator
from src.utils import setup_google_api, print_results, ensure_directories
from config.settings import (
    EMBEDDING_MODEL, LLM_MODEL, LLM_TEMPERATURE,
    CHROMADB_PERSIST_DIR, COLLECTION_NAME,
    MAX_CLUSTERS, MAX_LEVELS, RETRIEVAL_TOP_K,
    DATASET_PATH, PROMPT_TEMPLATE
)

def main():
    """Main function to run RAG comparison"""
    
    print("RAG Comparison System Starting...")
    
    # Setup
    setup_google_api()
    ensure_directories()
    
    # Load data
    print("\nLoading dataset...")
    data_loader = DataLoader(DATASET_PATH)
    dataframe = data_loader.load_excel()
    documents = data_loader.create_documents()
    
    print(f"Loaded {len(documents)} documents from dataset")
    
    # Initialize evaluator
    evaluator = RAGEvaluator(dataframe)
    
    # Test query
    test_query = "Hangi bitkiler bağışıklık güçlendirme etkisine sahiptir?"
    
    print(f"\nTest Query: {test_query}")
    
    # Traditional RAG
    print("\n1. Setting up Traditional RAG...")
    traditional_rag = TraditionalRAG(
        embedding_model=EMBEDDING_MODEL,
        llm_model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        persist_dir=CHROMADB_PERSIST_DIR,
        collection_name=COLLECTION_NAME
    )
    
    traditional_rag.create_vectorstore(documents)
    traditional_rag.setup_qa_chain(PROMPT_TEMPLATE, RETRIEVAL_TOP_K)
    
    print("Querying Traditional RAG...")
    rag_result = traditional_rag.query(test_query)
    
    # RAPTOR
    print("\n2. Setting up RAPTOR System...")
    raptor = RAPTORSystem(
        embedding_model=EMBEDDING_MODEL,
        llm_model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        max_clusters=MAX_CLUSTERS,
        max_levels=MAX_LEVELS
    )
    
    raptor.build_tree(documents)
    
    print("Querying RAPTOR...")
    raptor_result = raptor.query(test_query, PROMPT_TEMPLATE, RETRIEVAL_TOP_K)
    
    # Evaluation
    print("\n3. Evaluating Results...")
    comparison = evaluator.compare_systems(rag_result, raptor_result, test_query)
    
    # Display results
    print_results(comparison, test_query)
    
    # Display actual answers
    print("\nActual Answers:")
    print("\nTraditional RAG Answer:")
    print("-" * 50)
    print(rag_result['answer'])
    
    print("\nRAPTOR Answer:")
    print("-" * 50)
    print(raptor_result['answer'])
    
    print("\nComparison completed successfully!")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nProcess interrupted by user.")
    except Exception as e:
        print(f"Error occurred: {str(e)}")
        print("Please check your configuration and dataset file.")