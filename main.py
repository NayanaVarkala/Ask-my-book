from fastapi import FastAPI, UploadFile, Form
from fastapi.responses import FileResponse
from docx import Document
import io, re
from PyPDF2 import PdfReader

app = FastAPI()

@app.get("/")
def home():
    return FileResponse("index.html")

@app.post("/ask")
async def ask_book(file: UploadFile, question: str = Form(...)):
    content = await file.read()
    if file.filename.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(content))
        text = "\n".join((p.extract_text() or "") for p in reader.pages)
    elif file.filename.lower().endswith(".docx"):
        doc = Document(io.BytesIO(content))
        text = "\n".join(p.text for p in doc.paragraphs)
    else:
        text = content.decode("utf-8", errors="ignore")
    text = re.sub(r"[#│├└─★☆•◆■□▲▼]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    words = [w for w in re.findall(r"[a-z]+", question.lower()) if len(w) > 3]
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if ".py" not in s and ".txt" not in s and ".html" not in s and ".css" not in s]
    if "summary" in question.lower() or "about" in question.lower():
     return {"answer": " ".join(sentences[:3])}
    stop = {"what","how","does","the","this","that","with","from"}
    words = [w for w in re.findall(r"[a-z]+", question.lower()) if len(w) > 3 and w not in stop]
    ranked = sorted(sentences, key=lambda s: sum(w in s.lower() for w in words), reverse=True)
    best = " ".join(ranked[:2])
    return {"answer": best or "I could not find that in the book."}