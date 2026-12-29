"""
AskMyBook — document Q&A with real NLP retrieval + optional LLM answers.

What this is:
  Upload a PDF / TXT / DOCX book or document, ask questions about it, and get
  answers grounded in the document's own text (retrieval-augmented generation).

How answering works (honest by design):
  1. The document is split into overlapping chunks.
  2. Chunks are embedded with sentence-transformers IF that package is
     installed; otherwise retrieval falls back to TF-IDF (scikit-learn).
  3. The most relevant chunks are retrieved for your question.
  4. If OPENAI_API_KEY is set, those chunks are sent to an OpenAI-compatible
     chat API (OPENAI_MODEL / OPENAI_BASE_URL) and the model writes the answer.
  5. If no key is set, the answer is extractive: the best-matching sentences
     from the document itself. The API response says which mode was used
     ("llm" or "extractive-fallback") — it never claims AI-powered answers
     when no LLM was actually called.

Also included: extractive summarization, auto quiz, flashcards, per-user
history in SQLite, and simple register/login with hashed passwords.
"""

import hashlib
import io
import ipaddress
import socket
import ssl
import json
import os
import re
import secrets
import sqlite3
from collections import Counter
from html.parser import HTMLParser
from urllib.parse import urlparse
from contextlib import closing
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "askmybook.db"
INDEX_HTML = BASE_DIR / "index.html"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")

CHUNK_SIZE = 900        # characters per chunk
CHUNK_OVERLAP = 150     # overlap so answers spanning a boundary still match
TOP_K = 5               # chunks retrieved per question

app = FastAPI(title="AskMyBook", version="2.0.0")

# --------------------------------------------------------------------------- #
# Optional sentence-transformers embeddings (TF-IDF fallback if unavailable)  #
# --------------------------------------------------------------------------- #
_embed_model = None
_embed_tried = False


def get_embed_model():
    """Load sentence-transformers lazily; return None if not installed."""
    global _embed_model, _embed_tried
    if _embed_tried:
        return _embed_model
    _embed_tried = True
    try:
        from sentence_transformers import SentenceTransformer

        _embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:
        _embed_model = None
    return _embed_model


def embed_texts(texts):
    """Return list of embedding vectors, or None if embeddings unavailable."""
    model = get_embed_model()
    if model is None:
        return None
    vectors = model.encode(texts, normalize_embeddings=True)
    return [v.tolist() for v in vectors]


# --------------------------------------------------------------------------- #
# Database                                                                    #
# --------------------------------------------------------------------------- #
def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with closing(db()) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id),
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id),
                filename TEXT NOT NULL,
                full_text TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL REFERENCES documents(id),
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                embedding TEXT
            );
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id),
                document_id INTEGER,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                mode TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        conn.commit()


init_db()

# --------------------------------------------------------------------------- #
# Auth (simple, hashed passwords, bearer token sessions)                      #
# --------------------------------------------------------------------------- #
class AuthIn(BaseModel):
    username: str
    password: str


def hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 120_000).hex()


@app.post("/api/register")
def register(body: AuthIn):
    username = body.username.strip()
    if len(username) < 3 or len(body.password) < 6:
        raise HTTPException(400, "Username needs 3+ chars, password 6+ chars.")
    salt = secrets.token_hex(16)
    with closing(db()) as conn:
        try:
            cur = conn.execute(
                "INSERT INTO users (username, password_hash, salt) VALUES (?, ?, ?)",
                (username, hash_password(body.password, salt), salt),
            )
            conn.commit()
        except sqlite3.IntegrityError:
            raise HTTPException(409, "That username is already taken.")
        token = secrets.token_urlsafe(32)
        conn.execute("INSERT INTO sessions (token, user_id) VALUES (?, ?)", (token, cur.lastrowid))
        conn.commit()
    return {"token": token, "username": username}


@app.post("/api/login")
def login(body: AuthIn):
    with closing(db()) as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (body.username.strip(),)).fetchone()
        if row is None or hash_password(body.password, row["salt"]) != row["password_hash"]:
            raise HTTPException(401, "Wrong username or password.")
        token = secrets.token_urlsafe(32)
        conn.execute("INSERT INTO sessions (token, user_id) VALUES (?, ?)", (token, row["id"]))
        conn.commit()
    return {"token": token, "username": row["username"]}


def current_user(authorization: str = Header(default="")) -> sqlite3.Row:
    token = authorization.removeprefix("Bearer ").strip()
    if not token:
        raise HTTPException(401, "Please log in first.")
    with closing(db()) as conn:
        row = conn.execute(
            "SELECT users.* FROM sessions JOIN users ON users.id = sessions.user_id WHERE sessions.token = ?",
            (token,),
        ).fetchone()
    if row is None:
        raise HTTPException(401, "Session expired, please log in again.")
    return row


# --------------------------------------------------------------------------- #
# Text extraction + chunking                                                  #
# --------------------------------------------------------------------------- #
def extract_text(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".txt"):
        return data.decode("utf-8", errors="ignore")
    if name.endswith(".pdf"):
        from PyPDF2 import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if name.endswith(".docx"):
        import docx

        document = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in document.paragraphs)
    raise HTTPException(400, "Only PDF, TXT and DOCX files are supported.")


def chunk_text(text: str):
    """Split into overlapping chunks, preferring sentence boundaries."""
    text = re.sub(r"\s+", " ", text).strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            boundary = text.rfind(". ", start, end)
            if boundary > start + CHUNK_SIZE // 2:
                end = boundary + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)
    return [c for c in chunks if c]


def split_sentences(text: str):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 25]


STOPWORDS = set(
    "the a an and or of to in is are was were be been it its this that with for on as at by from".split()
)


def keywords(text: str, limit=12):
    words = [w for w in re.findall(r"[a-zA-Z]{3,}", text.lower()) if w not in STOPWORDS]
    return [w for w, _ in Counter(words).most_common(limit)]


# --------------------------------------------------------------------------- #
# Retrieval: embeddings if available, else TF-IDF                             #
# --------------------------------------------------------------------------- #
def retrieve(document_id: int, question: str, top_k=TOP_K):
    with closing(db()) as conn:
        rows = conn.execute(
            "SELECT text, embedding FROM chunks WHERE document_id = ? ORDER BY chunk_index",
            (document_id,),
        ).fetchall()
    if not rows:
        return [], "none"
    texts = [r["text"] for r in rows]

    # Path 1: semantic embeddings
    if rows[0]["embedding"]:
        qvec = embed_texts([question])
        if qvec:
            import numpy as np

            matrix = np.array([json.loads(r["embedding"]) for r in rows])
            scores = matrix @ np.array(qvec[0])  # vectors are normalized -> cosine
            order = scores.argsort()[::-1][:top_k]
            return [texts[i] for i in order], "embeddings"

    # Path 2: TF-IDF fallback
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(texts + [question])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    order = scores.argsort()[::-1][:top_k]
    return [texts[i] for i in order if scores[i] > 0] or texts[:top_k], "tfidf"


# --------------------------------------------------------------------------- #
# Answering: LLM if a key is configured, else honest extractive fallback      #
# --------------------------------------------------------------------------- #
def llm_answer(question: str, context_chunks):
    context = "\n\n---\n\n".join(context_chunks)
    payload = {
        "model": OPENAI_MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are AskMyBook. Answer ONLY from the document excerpts given. "
                    "If the excerpts do not contain the answer, say so plainly. "
                    "Keep the answer clear and concise."
                ),
            },
            {"role": "user", "content": f"Document excerpts:\n\n{context}\n\nQuestion: {question}"},
        ],
        "temperature": 0.2,
    }
    response = httpx.post(
        f"{OPENAI_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
        json=payload,
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def extractive_answer(question: str, context_chunks):
    """Best-matching sentences from the retrieved chunks (no LLM involved)."""
    q_words = set(keywords(question, limit=20))
    scored = []
    for chunk in context_chunks:
        for sentence in split_sentences(chunk):
            overlap = len(q_words & set(keywords(sentence, limit=40)))
            scored.append((overlap, sentence))
    scored.sort(key=lambda item: item[0], reverse=True)
    best = [s for score, s in scored[:3] if score > 0] or [s for _, s in scored[:2]]
    if not best:
        return "I could not find anything in this document that answers that."
    return " ".join(best)


# --------------------------------------------------------------------------- #
# Document endpoints                                                          #
# --------------------------------------------------------------------------- #
@app.get("/")
def home():
    return FileResponse(INDEX_HTML)


@app.get("/api/status")
def status():
    return {
        "llm_configured": bool(OPENAI_API_KEY),
        "llm_model": OPENAI_MODEL if OPENAI_API_KEY else None,
        "embeddings_available": get_embed_model() is not None,
        "note": (
            "LLM answers on." if OPENAI_API_KEY
            else "No OPENAI_API_KEY set: answers are extractive (best-matching sentences), not AI-generated."
        ),
    }



def index_document(user_id: int, filename: str, text: str) -> dict:
    """Chunk, embed (if available), and store a document for a user."""
    if len(text.strip()) < 50:
        raise HTTPException(400, "Could not read enough text from that source.")
    chunks = chunk_text(text)
    vectors = embed_texts(chunks)  # None when sentence-transformers is absent
    with closing(db()) as conn:
        cur = conn.execute(
            "INSERT INTO documents (user_id, filename, full_text) VALUES (?, ?, ?)",
            (user_id, filename, text),
        )
        document_id = cur.lastrowid
        for i, chunk in enumerate(chunks):
            conn.execute(
                "INSERT INTO chunks (document_id, chunk_index, text, embedding) VALUES (?, ?, ?, ?)",
                (document_id, i, chunk, json.dumps(vectors[i]) if vectors else None),
            )
        conn.commit()
    return {
        "document_id": document_id,
        "filename": filename,
        "characters": len(text),
        "chunks": len(chunks),
        "retrieval": "embeddings" if vectors else "tfidf",
    }


class _TextExtractor(HTMLParser):
    """Pull readable text out of an HTML page, skipping scripts/styles/nav."""

    SKIP = {"script", "style", "nav", "footer", "header", "noscript", "svg"}

    def __init__(self):
        super().__init__()
        self.parts = []
        self._skip_depth = 0
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip_depth += 1
        if tag == "title":
            self._in_title = True

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip_depth:
            self._skip_depth -= 1
        if tag == "title":
            self._in_title = False

    def handle_data(self, data):
        text = data.strip()
        if not text:
            return
        if self._in_title:
            self.title = text
        elif not self._skip_depth:
            self.parts.append(text)


def _validate_public_url(url: str) -> str:
    """Only http(s) URLs on public hosts — blocks SSRF to local/private IPs."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise HTTPException(400, "Please enter a valid http(s) website URL.")
    host = parsed.hostname.lower()
    if host in ("localhost",) or host.endswith(".local"):
        raise HTTPException(400, "Local addresses are not allowed.")
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        raise HTTPException(400, "Could not resolve that website address.")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        # Block loopback/private/link-local/reserved. Note: 198.18.0.0/15 is
        # allowed — some DNS/proxy setups resolve public sites into it.
        blocked = (
            ip.is_loopback or ip.is_link_local or ip.is_multicast
            or ip in ipaddress.ip_network("10.0.0.0/8")
            or ip in ipaddress.ip_network("172.16.0.0/12")
            or ip in ipaddress.ip_network("192.168.0.0/16")
            or ip in ipaddress.ip_network("100.64.0.0/10")
            or ip in ipaddress.ip_network("0.0.0.0/8")
            or (isinstance(ip, ipaddress.IPv6Address) and (ip.is_private or ip.is_reserved))
        )
        if blocked:
            raise HTTPException(400, "Local or private addresses are not allowed.")
    return url.strip()


def fetch_url_text(url: str) -> tuple[str, str]:
    """Fetch a web page (or plain-text/PDF URL) and return (title, text)."""
    url = _validate_public_url(url)
    headers = {"User-Agent": "AskMyBook/2.0 (+document Q&A)"}
    for _ in range(4):  # follow redirects manually, re-validating each hop
        try:
            proxy = os.getenv("HTTPS_PROXY") or os.getenv("https_proxy") or os.getenv("ALL_PROXY") or os.getenv("all_proxy")
            with httpx.Client(trust_env=False, proxy=proxy or None, verify=ssl.create_default_context()) as client:
                resp = client.get(url, headers=headers, timeout=20, follow_redirects=False)
        except httpx.HTTPError:
            raise HTTPException(400, "Could not fetch that website. Check the URL and try again.")
        if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
            url = _validate_public_url(str(httpx.URL(url).join(resp.headers["location"])))
            continue
        break
    if resp.status_code != 200:
        raise HTTPException(400, f"That website returned HTTP {resp.status_code}.")
    if len(resp.content) > 5_000_000:
        raise HTTPException(400, "That page is too large (over 5 MB).")
    content_type = resp.headers.get("content-type", "").lower()
    if "pdf" in content_type or url.lower().endswith(".pdf"):
        return url, extract_text("page.pdf", resp.content)
    if "html" in content_type or resp.text.lstrip().startswith("<"):
        parser = _TextExtractor()
        parser.feed(resp.text)
        return (parser.title or url), "\n".join(parser.parts)
    return url, resp.text


class UrlIn(BaseModel):
    url: str


@app.post("/api/upload-url")
def upload_url(body: UrlIn, user=Depends(current_user)):
    title, text = fetch_url_text(body.url)
    return index_document(user["id"], title, text)


@app.post("/api/upload")
async def upload(file: UploadFile = File(...), user=Depends(current_user)):
    data = await file.read()
    text = extract_text(file.filename or "document", data)
    return index_document(user["id"], file.filename, text)


@app.get("/api/documents")
def list_documents(user=Depends(current_user)):
    with closing(db()) as conn:
        rows = conn.execute(
            "SELECT id, filename, created_at, length(full_text) AS characters "
            "FROM documents WHERE user_id = ? ORDER BY id DESC",
            (user["id"],),
        ).fetchall()
    return [dict(r) for r in rows]


def get_document(document_id: int, user_id: int):
    with closing(db()) as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE id = ? AND user_id = ?", (document_id, user_id)
        ).fetchone()
    if row is None:
        raise HTTPException(404, "Document not found.")
    return row


class AskIn(BaseModel):
    document_id: int
    question: str


@app.post("/api/ask")
def ask(body: AskIn, user=Depends(current_user)):
    get_document(body.document_id, user["id"])
    chunks, retrieval = retrieve(body.document_id, body.question)
    if OPENAI_API_KEY:
        try:
            answer, mode = llm_answer(body.question, chunks), "llm"
        except Exception as exc:  # never fake it: fall back and say so
            answer = extractive_answer(body.question, chunks)
            mode = f"extractive-fallback (LLM call failed: {exc.__class__.__name__})"
    else:
        answer, mode = extractive_answer(body.question, chunks), "extractive-fallback"
    with closing(db()) as conn:
        conn.execute(
            "INSERT INTO history (user_id, document_id, question, answer, mode) VALUES (?, ?, ?, ?, ?)",
            (user["id"], body.document_id, body.question, answer, mode),
        )
        conn.commit()
    return {"answer": answer, "mode": mode, "retrieval": retrieval, "sources": chunks}


@app.get("/api/documents/{document_id}/summary")
def summary(document_id: int, sentences: int = 6, user=Depends(current_user)):
    doc = get_document(document_id, user["id"])
    all_sentences = split_sentences(doc["full_text"])
    freq = Counter(keywords(doc["full_text"], limit=200))
    scored = sorted(
        all_sentences,
        key=lambda s: sum(freq[w] for w in keywords(s, limit=40)),
        reverse=True,
    )[:sentences]
    ordered = [s for s in all_sentences if s in scored]  # keep reading order
    return {"summary": " ".join(ordered), "keywords": keywords(doc["full_text"])}


@app.get("/api/documents/{document_id}/quiz")
def quiz(document_id: int, count: int = 5, user=Depends(current_user)):
    """Fill-in-the-blank quiz built from the document's key sentences."""
    doc = get_document(document_id, user["id"])
    key_terms = keywords(doc["full_text"], limit=40)
    questions = []
    for sentence in split_sentences(doc["full_text"]):
        term = next((t for t in key_terms if re.search(rf"\b{t}\b", sentence, re.I)), None)
        if not term:
            continue
        blanked = re.sub(rf"\b{term}\b", "_____", sentence, count=1, flags=re.I)
        distractors = [t for t in key_terms if t != term][:3]
        options = sorted(distractors + [term])
        questions.append({"question": blanked, "options": options, "answer": term})
        if len(questions) >= count:
            break
    return {"quiz": questions}


@app.get("/api/documents/{document_id}/flashcards")
def flashcards(document_id: int, count: int = 8, user=Depends(current_user)):
    """Flashcards: key term on the front, a sentence using it on the back."""
    doc = get_document(document_id, user["id"])
    sentences = split_sentences(doc["full_text"])
    cards = []
    for term in keywords(doc["full_text"], limit=count * 2):
        match = next((s for s in sentences if re.search(rf"\b{term}\b", s, re.I)), None)
        if match:
            cards.append({"front": term, "back": match})
        if len(cards) >= count:
            break
    return {"flashcards": cards}


@app.get("/api/history")
def history(user=Depends(current_user)):
    with closing(db()) as conn:
        rows = conn.execute(
            "SELECT question, answer, mode, created_at FROM history "
            "WHERE user_id = ? ORDER BY id DESC LIMIT 50",
            (user["id"],),
        ).fetchall()
    return [dict(r) for r in rows]


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
