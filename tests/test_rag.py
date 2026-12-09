import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "examples" / "backend"))
import rag
fake = lambda t: [t.lower().count("exam"), t.lower().count("book"), 1]

class RagTest(unittest.TestCase):
    def setUp(self):
        self.db = rag.connect(":memory:")
        rag.ingest(self.db, "a", "A student may retake an exam twice.", embedder=fake)
    def ask(self, reply):
        return rag.answer(self.db, "exam retake?", embedder=fake, llm=lambda p: reply)
    def test_overlap(self):
        self.assertEqual(rag.chunk("a b c d e", 3, 1), ["a b c", "c d e"])
    def test_bad_overlap(self):
        with self.assertRaises(ValueError): rag.chunk("a", 3, 3)
    def test_supported_with_source(self):
        self.assertEqual(self.ask("Twice [1]")["sources"][0]["source"], "a")
    def test_unanswerable(self):
        self.assertFalse(self.ask("NOT_FOUND")["supported"])
    def test_invented_citation_rejected(self):
        self.assertFalse(self.ask("Twice [9]")["supported"])
    def test_reingest_replaces(self):
        rag.ingest(self.db, "a", "new text", embedder=fake)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0], 1)

if __name__ == "__main__": unittest.main()
