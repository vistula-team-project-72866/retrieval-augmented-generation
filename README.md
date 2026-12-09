# Retrieval-Augmented Generation (A17)

**Team Project – IT · Vistula University · Topic A17 – [AI] Retrieval-Augmented Generation (RAG)**
**Student IDs: 72866 · 76034**

## Authors and contributions
- **Adam Mikael Bin Aris Abdillah, 72866** ([GitHub](https://github.com/vistula-team-project-72866)): built the demo application *AI Document Assistant* (Python backend, RAG logic with hybrid BM25 + vector search, SQLite schema, browser UI, demo documents), unit tests and the evaluation script; prepared the main presentation (27 slides with speaker notes) and produced the video (text-to-speech narration, editing in Premiere Pro, timestamps).
- **Mykhailo Kozlov, 76034** ([GitHub](https://github.com/vistula-team-project-76034-lab)): researched the topic and wrote an extended presentation script; prepared an extended version of the presentation (52 slides: pipeline, pgvector data model, hybrid search and reranking, security, evaluation metrics, worked examples) with a narrated video version; wrote the repository README.

## Links
- GitHub repository: https://github.com/vistula-team-project-72866/retrieval-augmented-generation.git
- YouTube recording: https://youtu.be/UwjPENHb6rY
- PowerPoint: [presentation.pptx](presentation.pptx)
- PDF: [presentation.pdf](presentation.pdf)

## Learning objectives
After this presentation you should be able to:
1. Explain why a language model alone is not enough for questions about specific or recent documents
2. Describe the ingestion and query pipelines of a RAG system
3. Understand chunking, embeddings and vector retrieval
4. Build context for the model and cite sources
5. Recognise hallucinations and retrieval limits

## Contents and timestamps
- 0:00:00 Introduction and student IDs (Slide 1)
- 0:02:01 Learning objectives (Slide 2)
- 0:04:45 Limits of a standalone LLM (Slide 3)
- 0:07:42 What is RAG? (Slide 4)
- 0:10:25 Architecture: two pipelines (Slide 5)
- 0:13:19 Ingestion and text extraction (Slide 6)
- 0:16:20 Chunking (Slide 7)
- 0:19:10 Embeddings (Slide 8)
- 0:21:59 Vector retrieval (Slide 9)
- 0:24:52 Keyword, hybrid search and reranking (Slide 10)
- 0:27:50 Context construction and citations (Slide 11)
- 0:30:46 Hallucinations and retrieval limits (Slide 12)
- 0:33:51 Evaluation (Slide 13)
- 0:36:43 Worked example: chunking (Slide 14)
- 0:39:22 Worked example: cosine similarity (Slide 15)
- 0:41:56 Worked example: rank fusion (Slide 16)
- 0:44:26 Retrieval metrics (Slide 17)
- 0:46:59 Security and privacy (Slide 18)
- 0:49:39 RAG compared with alternatives (Slide 19)
- 0:52:21 Application architecture and design decisions (Slide 20)
- 0:55:26 Database design (Slide 21)
- 0:57:50 Code walkthrough: ingestion (Slide 22)
- 1:00:17 Code walkthrough: search and answer (Slide 23)
- 1:02:51 API and user interface (Slide 24)
- 1:05:15 Live demonstration: setup (Slide 25)
- 1:06:58 Live demonstration: retrieval case
- 1:49:51 Testing and verification (Slide 26)
- 1:51:34 Testing: citation test
- 1:57:50 Conclusions and references (Slide 27)

## Application
AI Document Assistant: browser UI -> HTTP API (Python) -> SQLite; Ollama for embeddings and answers.

```mermaid
flowchart LR
 UI[Browser] --> API[Python API] --> DB[(SQLite)]
 API --> O[Ollama: embeddings + LLM]
```

How it answers a question:
1. The question is searched with BM25 (keywords) and with vector similarity (cosine on `nomic-embed-text` embeddings).
2. The two rankings are merged with Reciprocal Rank Fusion; the top 3 chunks become numbered sources.
3. The LLM (`llama3.2`, temperature 0) must answer only from the sources and cite them as `[1]`.
4. If the model replies `NOT_FOUND`, cites nothing, or cites a source number that does not exist, the API returns a refusal instead of the answer.

Limits: .txt/.md text only, linear search, one local user, no authentication. A valid citation number does not prove the source supports the claim.

![Application running](doc/Application%20Running.JPG)

## Setup and run
Needs Python 3.10+ and [Ollama](https://ollama.com).

    ollama pull llama3.2
    ollama pull nomic-embed-text
    python examples/backend/app.py        # http://localhost:8000
    python -m unittest discover -s tests
    python examples/backend/evaluate.py

Variables: `OLLAMA_URL`, `LLM_MODEL`, `EMBED_MODEL`. Paste the files from `examples/database/demo` into the UI.

## Repository structure
```
README.md
presentation.pptx / presentation.pdf
examples/backend/    app.py (HTTP API), rag.py (RAG logic), evaluate.py
examples/frontend/   index.html (browser UI)
examples/database/   schema.sql, demo/ (invented demo documents)
tests/               test_rag.py (unit tests)
doc/                 diagrams and screenshots
```

## API
- `POST /api/documents` `{"name":"exams","text":"..."}` -> 201 `{"chunks":1}`
- `GET /api/documents`
- `POST /api/ask` `{"question":"...","strategy":"hybrid"}` -> `{"answer","supported","sources"}` (strategy: `keyword`, `vector` or `hybrid`)
- Errors: 400 invalid input, 404 unknown path, 503 model unavailable

## Database
`documents` (1) -> (many) `chunks`; each chunk stores its position, text and embedding. See [examples/database/schema.sql](examples/database/schema.sql).

![Database schema](doc/database-schema.png)

## Verification
Unit tests (`python -m unittest discover -s tests`), run with fake embedder and fake LLM, so no Ollama needed:

```
......
----------------------------------------------------------------------
Ran 6 tests in 0.007s

OK
```

The tests check chunk overlap, invalid overlap, an answer with a correct source, an unanswerable question, rejection of an invented citation, and that re-ingesting a document replaces its old chunks.

Evaluation run: see [doc/evaluate.JPG](doc/evaluate.JPG). Groundedness is a simple proxy: expected phrase in both the answer and a cited chunk. Review answers by hand too.

## Use of AI tools
AI assistants were used to help draft the script and code; the narration is text-to-speech. All content was reviewed by the authors.

## References
- Lewis et al. (2020), Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks, https://arxiv.org/abs/2005.11401
- Robertson & Zaragoza (2009), The Probabilistic Relevance Framework: BM25 and Beyond
- Cormack, Clarke & Büttcher (2009), Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods, SIGIR 2009
- Ollama API documentation, https://github.com/ollama/ollama/blob/main/docs/api.md
- SQLite documentation, https://www.sqlite.org/docs.html
