#!/usr/bin/env python3

import os
import sys
from pathlib import Path

def create_env_file():
    """Create .env file if it doesn't exist"""
    env_content = """# Google API Configuration
GOOGLE_API_KEY=your_google_api_key_here

# Model Configuration
EMBEDDING_MODEL=models/embedding-001
LLM_MODEL=models/gemini-2.0-flash
LLM_TEMPERATURE=0.7

# Vector Store Configuration
CHROMADB_PERSIST_DIR=./dataset/vectorstore
COLLECTION_NAME=herbal_supplements

# RAPTOR Configuration
MAX_CLUSTERS=3
MAX_LEVELS=3
RETRIEVAL_TOP_K=3"""
    
    if not os.path.exists('.env'):
        with open('.env', 'w', encoding='utf-8') as f:
            f.write(env_content)
        print("Created .env file. Please add your Google API key.")
    else:
        print(".env file already exists.")

def create_directories():
    """Create necessary directories"""
    directories = [
        'config',
        'dataset',
        'dataset/vectorstore',
        'models',
        'src',
        'scripts'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {directory}")

def check_dataset():
    """Check if dataset file exists"""
    dataset_path = 'dataset/bitkisel_takviyeler.xlsx'
    if not os.path.exists(dataset_path):
        print(f"WARNING: Dataset file not found at {dataset_path}")
        print("Please add your bitkisel_takviyeler.xlsx file to the dataset/ directory")
        return False
    else:
        print(f"Dataset file found: {dataset_path}")
        return True

def main():
    """Setup environment for RAG comparison project"""
    print("Setting up RAG Comparison Project...")
    
    create_directories()
    create_env_file()
    dataset_exists = check_dataset()
    
    if not dataset_exists:
        print("\nSetup completed with warnings. Please add the dataset file.")
    else:
        print("\nSetup completed successfully!")
    
    print("\nNext steps:")
    print("1. Edit .env file with your Google API key")
    print("2. Ensure dataset file is in dataset/ directory")
    print("3. Run: python main.py")

if __name__ == "__main__":
    main()