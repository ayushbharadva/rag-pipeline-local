# rag-pipeline-local

A local RAG pipeline for learning: ChromaDB + BGE-small embeddings + Groq for answers.

## How we work
- Always ask for approval when modifying files. Get his approval before any other repo change too (commits, pushes, deletes).
- For every file change, state why it's needed.
- Ayush is new to the AI engineering stack. When a decision matters (a library, model, setting or approach), explain what was chosen, why, and the main alternatives.

## How to explain
- Include only the important information, in simple, clear terms. No filler.
- Don't leave out anything important.
- Use a concrete example, plus an analogy that makes it easy to remember.

## Setup (Python 3.15)
- onnxruntime has no Python 3.15 build, so chromadb is installed without its dependencies:
  `pip install -r requirements.txt`, then `pip install --no-deps "chromadb==1.5.9"`.
- Don't downgrade Python to fix install problems.
- If the model download fails with a 403, use `HF_HUB_DISABLE_XET=1`.

## Run
- `python main.py`: ingest `docs/*.md` into `./chroma_db`
- `python query.py`: retrieve chunks and answer with Groq (`openai/gpt-oss-20b`)

## Gotchas
- The collection remembers its embedding function. If you change the embedder, delete `chroma_db/` and re-ingest.
- Pass the embedder a list of texts, never a bare string (a string gets embedded one character at a time).

## Secrets
- The Groq key is in `.env` (gitignored). Never read, print or commit `.env`.
- The repo is public: never add employer or client data.
