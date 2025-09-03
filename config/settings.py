import os
from dotenv import load_dotenv

load_dotenv()

# API Configuration
GOOGLE_API_KEY = os.getenv('GOOGLE_API_KEY')
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in environment variables")

# Model Configuration
EMBEDDING_MODEL = os.getenv('EMBEDDING_MODEL', 'models/embedding-001')
LLM_MODEL = os.getenv('LLM_MODEL', 'models/gemini-2.0-flash')
LLM_TEMPERATURE = float(os.getenv('LLM_TEMPERATURE', '0.7'))

# Vector Store Configuration
CHROMADB_PERSIST_DIR = os.getenv('CHROMADB_PERSIST_DIR', './dataset/vectorstore')
COLLECTION_NAME = os.getenv('COLLECTION_NAME', 'herbal_supplements')

# RAPTOR Configuration
MAX_CLUSTERS = int(os.getenv('MAX_CLUSTERS', '3'))
MAX_LEVELS = int(os.getenv('MAX_LEVELS', '3'))
RETRIEVAL_TOP_K = int(os.getenv('RETRIEVAL_TOP_K', '3'))

# Data Configuration
DATASET_PATH = './dataset/bitkisel_takviyeler.xlsx'

# Prompt Template
PROMPT_TEMPLATE = """
Bir doktor olarak, aşağıdaki bilgileri kullanarak soruyu yanıtlayın. Temkinli ve bilimsel yaklaşım sergileyin.

Bağlam:
{context}

Soru: {question}

Cevap: Mevcut bilgilere göre,"""