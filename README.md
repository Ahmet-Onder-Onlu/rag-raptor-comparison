# RAG Comparison Project

A modular comparison between Traditional RAG and RAPTOR (Recursive Abstractive Processing for Tree-Organized Retrieval) systems for herbal supplement information retrieval.

## Project Structure

```
rag-comparison-project/
├── .env
├── .gitignore
├── README.md
├── requirements.txt
├── main.py
├── config/
│   └── settings.py
├── dataset/
│   ├── bitkisel_takviyeler.xlsx
│   └── vectorstore/
├── models/
│   └── supported_models.txt
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── traditional_rag.py
│   ├── raptor_rag.py
│   ├── evaluator.py
│   └── utils.py
└── scripts/
    └── setup_env.py
```

## Setup Instructions

### 1. Environment Setup

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration

```bash
# Copy environment template
cp .env.example .env

# Edit .env file with your Google API key
# GOOGLE_API_KEY=your_actual_api_key_here
```

### 3. Data Preparation

- Place your `bitkisel_takviyeler.xlsx` file in the `dataset/` directory
- The vector database will be automatically created in `dataset/vectorstore/`

### 4. Running the Comparison

```bash
# Run the full comparison
python main.py

# Or run setup first (optional)
python scripts/setup_env.py
```

## Features

- **Traditional RAG**: Standard retrieval-augmented generation using ChromaDB
- **RAPTOR**: Hierarchical document clustering and summarization for better retrieval
- **Performance Evaluation**: Automated comparison metrics
- **Modular Architecture**: Easy to extend and modify components

## Configuration Options

All settings can be modified in `.env`:
- Model selection (Gemini models)
- Vector store configuration
- RAPTOR clustering parameters
- Retrieval settings

## API Requirements

- Google Gemini API key (for embeddings and LLM)
- Internet connection for API calls

## Output

The system provides:
- Side-by-side comparison results
- Performance metrics (accuracy, completeness)
- Detailed evaluation reports
- Vector database persistence for faster subsequent runs

## Extending the System

- Add new RAG implementations in `src/`
- Modify evaluation criteria in `src/evaluator.py`
- Add new data sources in `src/data_loader.py`
- Configure different models via environment variables