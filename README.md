# AskMyBook — Advanced RAG Document Intelligence System

Ask your book anything — answers grounded in retrieved passages, with source citations.

A document Q&A web app: upload a PDF, TXT, or DOCX book/document — or paste a website URL — and ask
questions about it. Answers are grounded in the document's own text using
retrieval-augmented generation (RAG), with study tools on top — summary,
quiz, and flashcards.

## What it does

- **Upload & index** — PDF / TXT / DOCX text extraction, split into
  overlapping chunks (900 chars, 150 overlap) so answers that span a chunk
  boundary still match.
- **NLP retrieval** — chunks are embedded with
  [sentence-transformers](https://www.sbert.net/) (`all-MiniLM-L6-v2`) when
  that package is installed; otherwise retrieval automatically falls back to
  TF-IDF + cosine similarity (scikit-learn). The response tells you which
  path was used.
- **LLM answering (optional, honest)** — if `OPENAI_API_KEY` is set, the
  retrieved chunks are sent to an OpenAI-compatible chat API
  (`OPENAI_MODEL`, `OPENAI_BASE_URL`) and the model writes the answer from
  those excerpts only. **If no key is set, answers are extractive** — the
  best-matching sentences from the document itself — and every response is
  labeled `extractive-fallback`. The app never claims AI-generated answers
  when no LLM was called. If an LLM call fails, it falls back and says so.
- **Summarization** — extractive summary (keyword-frequency sentence scoring,
  returned in reading order) plus document keywords.
- **Quiz** — fill-in-the-blank questions built from key terms in the document.
- **Flashcards** — key term on the front, a sentence using it on the back.
- **Accounts & history** — register/login with PBKDF2-hashed passwords and
  bearer-token sessions; every Q&A is saved per user in SQLite.


## Advanced RAG pipeline

1. **Ingestion & chunking** — PDF/DOCX/TXT uploads and website URLs are
   extracted to text and split into overlapping chunks (900 chars, 150 overlap).
2. **Embeddings & vector store** — chunks are embedded with
   sentence-transformers (`all-MiniLM-L6-v2`) when installed and stored as
   vectors in SQLite; cosine-similarity search runs in NumPy. Without the
   package, TF-IDF vectors are used instead.
3. **Hybrid semantic search** — retrieval combines semantic embedding
   similarity (65%) with TF-IDF keyword similarity (35%) to find the top
   candidate passages.
4. **Reranking** — candidates are reranked by a cross-encoder when
   `RERANK_MODEL` is set, otherwise by a lexical reranker rewarding exact
   phrase matches and question-keyword coverage.
5. **Grounded answers with citations** — the LLM (or extractive fallback)
   answers only from retrieved passages and cites them inline as `[1]`,
   `[2]`, …; the API returns each citation's chunk, snippet, and scores.
6. **Retrieval evaluation** — `python evaluate.py` benchmarks retrieval on
   labeled questions and reports Recall@k, Precision@k, MRR, and hit rate.
   The same metrics are available via `POST /api/evaluate`.

Sample evaluation (built-in labeled set): Recall@3 = 1.0, Precision@3 = 0.9,
MRR = 1.0.

## Why it's built this way

- **RAG instead of fine-tuning:** the book changes per user, so retrieving the
  relevant passages at question time keeps answers grounded in the actual
  document and works for any upload.
- **Embeddings with a TF-IDF fallback:** semantic search is better, but the
  app must still run on a laptop without a heavy ML install — TF-IDF gives
  solid keyword retrieval with zero extra setup.
- **Extractive fallback instead of fake AI:** without an API key there is no
  LLM, so the honest answer is the document's own best sentences, labeled as
  such. This also makes the project demoable anywhere.
- **SQLite:** one file, no server to run, enough for users/documents/chunks/
  history at this scale.

## Tech stack

Python · FastAPI · SQLite · scikit-learn (TF-IDF) · sentence-transformers
(optional) · PyPDF2 · python-docx · httpx · vanilla HTML/CSS/JS frontend

## Setup

```bash
cd askmybook-ai-llm
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Optional: semantic embeddings instead of TF-IDF
pip install sentence-transformers

# Optional: real LLM answers (any OpenAI-compatible API)
export OPENAI_API_KEY="your-key-here"
export OPENAI_MODEL="gpt-4o-mini"          # default
export OPENAI_BASE_URL="https://api.openai.com/v1"   # default

python main.py
# Open http://127.0.0.1:8000
```

See `.env.example` for the environment variables. Without a key, everything
still works — answers are extractive and labeled as such. Check
`GET /api/status` to see which mode the server is in.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/register` | Create account, returns token |
| POST | `/api/login` | Log in, returns token |
| GET | `/api/status` | LLM configured? embeddings available? |
| POST | `/api/upload` | Upload PDF/TXT/DOCX, chunk + index it |
| POST | `/api/upload-url` | Fetch a website URL, extract its text, chunk + index it |
| GET | `/api/documents` | Your uploaded documents |
| POST | `/api/ask` | Ask a question (`document_id`, `question`) |
| GET | `/api/documents/{id}/summary` | Extractive summary + keywords |
| GET | `/api/documents/{id}/quiz` | Fill-in-the-blank quiz |
| GET | `/api/documents/{id}/flashcards` | Flashcards |
| GET | `/api/history` | Your past Q&A with answer mode |
| POST | `/api/evaluate` | Retrieval quality: Recall@k, Precision@k, MRR |

All endpoints except register/login/status need `Authorization: Bearer <token>`.

## Project structure

```
askmybook-ai-llm/
├── main.py            # FastAPI backend: auth, upload, retrieval, LLM/fallback, study tools
├── index.html         # Single-page frontend
├── requirements.txt   # Python dependencies (sentence-transformers optional)
├── .env.example       # Environment variables template
└── README.md
```
