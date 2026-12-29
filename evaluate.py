"""Retrieval-quality evaluation for AskMyBook (Advanced RAG).

Usage:
    python evaluate.py

Indexes a small built-in sample document in a temporary database, runs
labeled questions through the same hybrid-search + reranking pipeline the
API uses, and prints Recall@k, Precision@k, MRR, and hit rate.
"""

import json
import tempfile
from pathlib import Path

import main

SAMPLE = """
Photosynthesis is how plants convert sunlight, water, and carbon dioxide
into oxygen and glucose. Chlorophyll in leaves captures sunlight for
photosynthesis, and the rate depends on light intensity and temperature.

Mitochondria produce energy in animal cells through cellular respiration,
converting glucose and oxygen into ATP, the cell's energy currency.

Gravity keeps planets in orbit around the Sun. Newton's law of gravitation
describes the attraction between masses, while Einstein's general relativity
describes gravity as the curvature of spacetime.

The water cycle moves water through evaporation from oceans, condensation
into clouds, precipitation as rain or snow, and collection in rivers and
groundwater.

DNA carries genetic instructions in a double helix of nucleotides. Genes are
segments of DNA that code for proteins, and mutations can change traits.
"""

CASES = [
    {"question": "How do plants make glucose from sunlight?",
     "expected_keywords": ["photosynthesis", "glucose", "sunlight"]},
    {"question": "What produces energy in animal cells?",
     "expected_keywords": ["mitochondria", "energy", "respiration"]},
    {"question": "Why do planets orbit the Sun?",
     "expected_keywords": ["gravity", "orbit"]},
    {"question": "How does water move through evaporation and rain?",
     "expected_keywords": ["evaporation", "condensation", "precipitation"]},
    {"question": "What carries genetic instructions?",
     "expected_keywords": ["DNA", "genetic", "genes"]},
]


def main_cli() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        main.DB_PATH = Path(tmp) / "eval.db"
        main.init_db()
        # A throwaway user row so document ownership checks pass.
        from contextlib import closing

        with closing(main.db()) as conn:
            cur = conn.execute(
                "INSERT INTO users (username, password_hash, salt) VALUES (?, ?, ?)",
                ("eval", "x", "y"),
            )
            user_id = cur.lastrowid
            conn.commit()

        # Smaller chunks for the sample so retrieval has several passages to rank.
        main.CHUNK_SIZE = 350
        main.CHUNK_OVERLAP = 60
        doc = main.index_document(user_id, "sample.txt", SAMPLE)
        print(f"Indexed sample document: {doc['chunks']} chunks, "
              f"retrieval={doc['retrieval']}\n")
        results = main.evaluate_retrieval(doc["document_id"], CASES, top_k=3)
        print(json.dumps(results, indent=2))
        print(
            f"\nRecall@3={results['recall_at_k']}  "
            f"Precision@3={results['precision_at_k']}  "
            f"MRR={results['mrr']}  HitRate={results['hit_rate']}"
        )


if __name__ == "__main__":
    main_cli()
