# Ask the MCFC Decision

A RAG chat app over the 958-page Independent Commission decision in Premier League v Manchester City.

**[Try the live app](https://mcfcrag.streamlit.app/)**

> Unofficial project, not affiliated with the Premier League or Manchester City. Press reports say the Club has
> appealed and sanctions are still to be decided. AI answers can be wrong: check them against the cited pages.

## How it works

```mermaid
flowchart TD
    Q[Question] --> R{Whole case?}
    R -- yes --> O[Overview passages]
    R -- no --> W[Rewrite query]
    W --> D[FAISS semantic search]
    W --> B[BM25 keyword search]
    D --> F[Rank fusion]
    B --> F
    F --> C[Cross-encoder rerank]
    O --> L[Groq LLM]
    C --> L
    L --> A[Answer with citations]
```

- **Chunking:** paragraphs are never split, and one that runs over a page break is rejoined. Chunks are about 1,100
  characters, overlapping by a sentence or two, and carry appendix, page, paragraph range and section heading, so
  answers cite things like "Appendix 19, p.585, paras 11-12" (1,847 chunks).
- **Redactions:** black bars over text become `[REDACTED]` in the indexed text, so a redacted name does not read as a
  missing one.
- **Retrieval:** MiniLM embeddings and BM25, merged with reciprocal rank fusion, then reranked to the best 6. Each
  chunk is embedded in pieces (the model reads only 256 tokens) with its appendix title and section heading.
- **Grounding:** the decision's opening pages go with every question so false premises can be corrected, the
  best passages from the main decision sit beside appendix detail so other proceedings are not mistaken for this
  one, and citation numbers that match no source are removed.
- **Quota saving:** a repeated question is answered from cache for 24 hours (failures are not cached).
- **Resilience:** falls back to a smaller model when rate limited, and to raw passages if no model is available.

## Run locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Add `GROQ_API_KEY=...` to a `.env` file (git-ignored). `GEMINI_API_KEY` also works, and `GROQ_MODEL` /
`GEMINI_MODEL` override the model.

The PDF is not stored here. The app downloads the Premier League's published copy on first start, and the
committed embeddings in `prebuilt/` (vectors only, no text) skip the slow indexing step.

## Deploy on Streamlit Community Cloud

1. Create an app at [share.streamlit.io](https://share.streamlit.io) from this repo, main file `streamlit_app.py`.
2. Add the secret `GROQ_API_KEY = "your-key"`.

Visitors share your API quota; each browser session is limited to 20 questions.

A [scheduled workflow](.github/workflows/keep-awake.yml) visits the app every 6 hours so it does not sleep.
GitHub disables scheduled workflows after 60 days without repository activity. If you fork this, change `URL` in
[keep_awake.py](.github/scripts/keep_awake.py).

## Command line

```bash
python rag.py ingest                              # build the index
python rag.py ask "Which charges were proven?"
python rag.py prebuild                            # refresh prebuilt/ after changing the chunking
python app.py                                     # plain HTML chat at http://127.0.0.1:8000
```

## Tests

```bash
python -m unittest discover tests    # 28 offline tests
python rag.py eval                   # retrieval quality; needs the index and an API key
```

Latest retrieval eval on a small hand-written set: **9/10 hit@6, MRR 0.85**.

## Project layout

| Path | Purpose |
|---|---|
| `streamlit_app.py` | Chat UI |
| `rag.py` | Ingestion, retrieval, generation, eval |
| `app.py`, `static/` | Optional HTML chat |
| `eval.json`, `tests/` | Retrieval eval and unit tests |
| `prebuilt/` | Precomputed embeddings |

## License

[MIT](LICENSE). The decision itself is not part of this repository or its license.
