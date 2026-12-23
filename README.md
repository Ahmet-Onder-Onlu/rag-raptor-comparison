# RAG vs. RAPTOR Comparison

A small, modular comparison of traditional retrieval-augmented generation (RAG) and RAPTOR (Recursive Abstractive Processing for Tree-Organized Retrieval) on a Turkish herbal supplement dataset.

| System | Retrieval |
|---|---|
| Traditional RAG | Vector search over individual records in ChromaDB |
| RAPTOR | Records are clustered and summarised into a tree, and all levels are searched |

Both systems use the same Gemini embedding model, language model and prompt. The evaluator then compares their answers to the same question.

## Getting started

```bash
python -m venv venv
source venv/bin/activate         # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_api_key
```

Run the comparison:

```bash
python main.py
```

The test question is defined in `main.py`.

## Configuration

Optional `.env` settings:

| Variable | Default |
|---|---|
| `EMBEDDING_MODEL` | `models/embedding-001` |
| `LLM_MODEL` | `models/gemini-2.0-flash` |
| `LLM_TEMPERATURE` | `0.7` |
| `RETRIEVAL_TOP_K` | `3` |
| `MAX_CLUSTERS` | `3` |
| `MAX_LEVELS` | `3` |

## Project structure

```
main.py                   runs the comparison
config/settings.py        settings and prompt
dataset/                  herbal supplement data (Excel)
src/traditional_rag.py    ChromaDB pipeline
src/raptor_rag.py         clustering, summarisation and tree retrieval
src/evaluator.py          answer comparison
```

The evaluation is rule-based and runs on a single question, so it illustrates the two approaches rather than measuring them rigorously. For a broader comparison, see [rag-methods-benchmark](https://github.com/Ahmet-Onder-Onlu/rag-methods-benchmark).

## License

[Apache License 2.0](LICENSE)
