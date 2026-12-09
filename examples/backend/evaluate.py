"""Compare chunk sizes and strategies. Add --keyword-only to run without a model."""
import sys
from pathlib import Path
import rag
DEMO = Path(__file__).parent.parent / "database" / "demo"
# question, expected phrase (None = unanswerable)
QUESTIONS = [("How many times can I retake a failed exam?", "twice"), ("When is the first retake?", "February"),
 ("Who must consent to the second retake?", "dean"), ("How soon must a medical certificate arrive?", "seven days"),
 ("When are results published?", "ten working days"), ("How many books may I borrow?", "five books"),
 ("How long is the loan period?", "thirty days"), ("What is the penalty for returning late?", "one zloty"),
 ("What is the tuition fee?", None), ("Who is the rector?", None)]
offline = "--keyword-only" in sys.argv
for size, overlap in [(15, 3), (30, 8), (60, 15)]:
    db = rag.connect(":memory:")
    for f in sorted(DEMO.glob("*.md")):
        rag.ingest(db, f.name, f.read_text(), size, overlap, None if offline else rag.embed)
    for strategy in ["keyword"] if offline else ["keyword", "vector", "hybrid"]:
        hit = grounded = refused = 0
        for q, fact in QUESTIONS:
            if fact:
                hit += any(fact.lower() in h["text"].lower() for h in rag.search(db, q, strategy))
            if not offline:
                a = rag.answer(db, q, strategy)
                if fact:
                    grounded += fact.lower() in a["answer"].lower() and any(fact.lower() in s["text"].lower() for s in a["sources"])
                else:
                    refused += not a["supported"]
        line = f"size={size} overlap={overlap} {strategy}: hit@3={hit}/8"
        print(line if offline else line + f" grounded={grounded}/8 refused={refused}/2")
