"""RAG over the Premier League v Manchester City Commission decision.

Pipeline:  PDF -> clean -> structure-aware chunks (page/section/para metadata)
        -> dense (MiniLM + FAISS) + sparse (BM25) -> RRF fusion
        -> cross-encoder rerank -> cited answer (Groq/Gemini if key set, else extractive)

Usage:
  python rag.py ingest
  python rag.py ask "What were the charges against Manchester City?"
  python rag.py eval
  python rag.py prebuild
"""
import hashlib, json, os, re, shutil, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent


def load_env(path=ROOT / ".env"):
    """Minimal .env loader. Real environment variables win. Values are never logged."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        key, sep, value = line.strip().removeprefix("export ").partition("=")
        if sep and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


load_env()
PDF = ROOT / "data" / "decision.pdf"
INDEX_DIR = ROOT / "index"
# committed embeddings (vectors only, no document text) so a fresh deploy skips the slow step
PREBUILT = ROOT / "prebuilt"
# the Premier League's own published copy; used only when data/decision.pdf is missing
PDF_URL = ("https://resources.premierleague.pulselive.com/premierleague/document/2026/12/06/"
           "9f3a0227-73b1-4456-8bba-c0b28e09bbfb/"
           "Full-decision-of-independent-Commission-regarding-MCFC-with-appendices-dated-18.09.26-Redacted.pdf")
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHUNK_CHARS, OVERLAP, MIN_CHUNK_CHARS = 1100, 200, 300
PIECE_CHARS = 850        # the embedding model reads 256 tokens, so longer chunks are embedded in pieces
TOP_DENSE, TOP_SPARSE, TOP_FUSED, TOP_FINAL = 30, 30, 20, 6
RRF_K = 60
# Per-document setting: the cover and opening pages (who is involved, what the case is, how it came out).
# They go into every prompt so the model can test a question's premise. Change this for another document.
PINNED_PAGES = (1, 2, 3)
# Per-document setting: the main decision ends here and appendices follow. The best few passages from it
# are always included, so detail from the appendices is read next to the authors' own findings.
MAIN_BODY_LAST_PAGE, MAIN_BODY_HITS = 43, 2
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_FALLBACK = "openai/gpt-oss-20b"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")


# ---------- ingestion ----------
def ensure_pdf(url=None):
    if PDF.exists():
        return
    import urllib.request
    req = urllib.request.Request(url or os.getenv("PDF_URL", PDF_URL), headers={"User-Agent": "mcfc-rag/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    if not data.startswith(b"%PDF"):
        raise ValueError("download is not a PDF")
    PDF.parent.mkdir(exist_ok=True)
    tmp = PDF.with_suffix(".part")           # never leave a half-written PDF behind
    tmp.write_bytes(data)
    tmp.replace(PDF)


def clean(t: str) -> str:
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


HEADING = re.compile(r"^(\(?[A-Z]\)|[ivxlc]+\)|Appendix\s+\d+|APPENDIX\s+\d+|Charge\s+\d\([A-D]\))[\s:\-].{0,120}$")


def redaction_bars(page):
    """Black rectangles drawn over text: the publisher's redactions."""
    import fitz
    bars = [fitz.Rect(d["rect"]) for d in page.get_drawings()
            if d.get("fill") is not None and max(d["fill"]) < 0.08 and d["rect"].width > 12 and d["rect"].height > 6]
    merged = True
    while merged:                                   # join bars that touch, so one block is one marker
        merged = False
        for i, x in enumerate(bars):
            for j in range(i + 1, len(bars)):
                if (x + (-4, -4, 4, 4)).intersects(bars[j]):
                    bars[i] = x | bars[j]
                    del bars[j]
                    merged = True
                    break
            if merged:
                break
    return bars


def page_text(page):
    """The page text, with "[REDACTED]" where a black bar covers something, so a redacted name does not
    read as a missing one."""
    bars = redaction_bars(page)
    if not bars:
        return page.get_text()
    height = page.rect.height
    items, loose = [], list(bars)
    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:
            continue
        lines = []
        for line in block["lines"]:
            x0, y0, x1, y1 = line["bbox"]
            here = [b for b in loose if b.y0 < y1 - 2 and b.y1 > y0 + 2]
            for b in here:
                loose.remove(b)
            pieces = [(sp["bbox"][0], sp["text"]) for sp in line["spans"]] + [(b.x0, " [REDACTED] ") for b in here]
            lines.append("".join(t for _, t in sorted(pieces, key=lambda p: p[0])))
        items.append((block["bbox"][1], "\n".join(lines) + "\n"))
    for b in loose:                                  # a bar over a blank area: its own paragraph, in reading order
        body = [i for i, (y, _) in enumerate(items) if y <= b.y0 + 2 and y < height * 0.9]
        items.insert((body[-1] + 1) if body else 0, (b.y0, "\n [REDACTED]\n\n"))
    return "".join(t for _, t in items)


def load_pages():
    import fitz
    doc = fitz.open(PDF)
    for i, page in enumerate(doc, 1):
        txt = clean(page_text(page))
        txt = re.sub(r"^\s*\d+\s*\n", "", txt, count=1)   # drop printed page-number line
        if len(txt) > 40:
            yield i, txt


APPENDIX_TITLE = re.compile(r"APPENDIX\s+(\d+)\b")      # title page of each appendix, upper case
PARA_START = re.compile(r"(\d{1,4})\)\s")
LIST_MARK = re.compile(r"[a-z]{1,4}\)\s")                # "a) ..." and "ii) ..." are not continuations
SENTENCE_END = re.compile(r"[.!?:;\u201d\u2019)\]]\s*$")
SENTENCE_START = re.compile(r"(?<=[.!?\u201d\u2019])\s+(?=[A-Z0-9(\u2018\u201c])")


def paragraph_units():
    """One unit per paragraph, across the whole document, with where it sits: page(s), appendix,
    paragraph number in force, section heading in force. A paragraph that runs onto the next page is
    joined to its first half instead of being cut at the page break."""
    units, appendix, appendix_title, para, section = [], None, None, None, "Front matter"
    for page, text in load_pages():
        title = APPENDIX_TITLE.search(text[:600])
        if title:
            appendix, para = int(title.group(1)), None
            rest = text[title.end():title.end() + 160].split("\n\n")[0]
            appendix_title = " ".join(rest.split()).strip(" -:.")[:90] or None
        for i, p in enumerate(x.strip() for x in re.split(r"\n\s*\n|\n(?=\d{1,4}\)\s)", text)):
            if not p:
                continue
            if (i == 0 and units and p[:1].islower() and not LIST_MARK.match(p)
                    and not SENTENCE_END.search(units[-1]["text"])):
                units[-1]["text"] += " " + p                    # continuation from the previous page
                units[-1]["page_end"] = page
                continue
            if HEADING.match(p.split("\n")[0].strip()):
                section = p.split("\n")[0].strip()
            number = PARA_START.match(p)
            # paragraph numbers only go up; a "2)" inside a list under paragraph 15 is not paragraph 2
            if number and (para is None or int(para) < int(number.group(1)) <= int(para) + 30):
                para = number.group(1)
            units.append(dict(text=p, page=page, page_end=page, appendix=appendix, appendix_title=appendix_title,
                              para=para, section=section))
    return units


def overlap_text(text):
    """The last sentence or two of a chunk, so the next one starts at a sentence boundary."""
    tail = text[-(OVERLAP + 150):]
    for m in SENTENCE_START.finditer(tail):
        rest = tail[m.end():]
        if len(rest) <= OVERLAP + 50:
            return rest
    cut = tail[-OVERLAP:]
    return cut[cut.find(" ") + 1:] if " " in cut else cut         # no sentence boundary: start at a word


def chunk_pages():
    """Merge paragraphs up to ~CHUNK_CHARS. A paragraph is never split; each chunk carries the page(s),
    appendix, paragraph range and section heading of the text it actually contains."""
    chunks, buf, size = [], [], 0

    def flush():
        first, last = buf[0], buf[-1]
        text = "\n".join(u["text"] for u in buf)
        chunks.append(dict(page=first["page"], page_end=last["page_end"], appendix=first["appendix"],
                           appendix_title=first["appendix_title"],
                           section=first["section"], para=next((u["para"] for u in buf if u["para"]), None), para_to=last["para"],
                           text=(first.get("lead", "") + text).strip()))

    for u in paragraph_units():
        new_appendix = bool(buf) and u["appendix"] != buf[-1]["appendix"]     # never mix two appendices
        if buf and (new_appendix or (size >= MIN_CHUNK_CHARS and size + len(u["text"]) > CHUNK_CHARS)):
            lead = overlap_text("\n".join(x["text"] for x in buf)) if OVERLAP and not new_appendix else ""
            flush()
            buf, size = [], 0
            u = dict(u, lead=lead + "\n" if lead else "")
        buf.append(u)
        size += len(u["text"])
    if buf:
        flush()
    for i, c in enumerate(chunks):
        c["id"] = i
    return chunks


def tokenize(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def where(c):
    """Which part of the decision a chunk belongs to."""
    if c.get("appendix"):
        return f"Appendix {c['appendix']}" + (f" - {c['appendix_title']}" if c.get("appendix_title") else "")
    return "main decision" if c["page"] <= MAIN_BODY_LAST_PAGE else "appendix"


def windows(text, limit=PIECE_CHARS):
    """Cut text at sentence boundaries into pieces the embedding model can read whole."""
    parts, current = [], ""
    for sentence in SENTENCE_START.split(text):
        while len(sentence) > limit:                 # one very long sentence: cut at a word
            cut = sentence.rfind(" ", 0, limit)
            if current:
                parts.append(current)
                current = ""
            parts.append(sentence[:cut if cut > 0 else limit])
            sentence = sentence[cut if cut > 0 else limit:].lstrip()
        if current and len(current) + len(sentence) + 1 > limit:
            parts.append(current)
            current = sentence
        else:
            current = (current + " " + sentence).strip()
    if current:
        parts.append(current)
    return parts or [text]


def fingerprint(chunks):
    rows = [PIECE_CHARS] + [[c.get("appendix_title"), c["section"], c["text"]] for c in chunks]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def index_is_current():
    """False if the index folder is missing a file or was built by older code. Streamlit Cloud keeps this
    folder between deploys, so without this check an old index would be loaded by newer code."""
    if not all((INDEX_DIR / n).exists() for n in ("chunks.json", "dense.faiss", "owners.json", "stamp")):
        return False
    wanted = PREBUILT / "chunks.sha256"
    return not wanted.exists() or (INDEX_DIR / "stamp").read_text().strip() == wanted.read_text().strip()


def ingest():
    ensure_pdf()
    import faiss
    INDEX_DIR.mkdir(exist_ok=True)
    chunks = chunk_pages()
    print(f"{len(chunks)} chunks from {PDF.name}")
    stamp = PREBUILT / "chunks.sha256"
    if stamp.exists() and stamp.read_text().strip() == fingerprint(chunks) and (PREBUILT / "owners.json").exists():
        for name in ("dense.faiss", "owners.json"):
            shutil.copy(PREBUILT / name, INDEX_DIR / name)
        print("using prebuilt embeddings")
    else:                                     # PDF or chunking changed: embed again
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(EMB_MODEL)
        texts, owners = [], []
        for c in chunks:                      # each piece carries where it sits, so headings help retrieval
            for piece in windows(c["text"]):
                texts.append(f"{where(c)}. {c['section']}. {piece}")
                owners.append(c["id"])
        emb = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True).astype("float32")
        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb)
        faiss.write_index(index, str(INDEX_DIR / "dense.faiss"))
        (INDEX_DIR / "owners.json").write_text(json.dumps(owners))
        print(f"{len(texts)} vectors for {len(chunks)} chunks")
    (INDEX_DIR / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    (INDEX_DIR / "stamp").write_text(fingerprint(chunks))        # written last: marks the index as complete
    print("index saved to", INDEX_DIR)


def prebuild():
    """Refresh prebuilt/ from the current index. Run after changing chunking, then commit."""
    PREBUILT.mkdir(exist_ok=True)
    chunks = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))
    for name in ("dense.faiss", "owners.json"):
        shutil.copy(INDEX_DIR / name, PREBUILT / name)
    (PREBUILT / "chunks.sha256").write_text(fingerprint(chunks))


# ---------- retrieval ----------
class Retriever:
    def __init__(self):
        import faiss
        from rank_bm25 import BM25Okapi
        from sentence_transformers import SentenceTransformer, CrossEncoder
        self.chunks = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))
        self.index = faiss.read_index(str(INDEX_DIR / "dense.faiss"))
        self.owners = json.loads((INDEX_DIR / "owners.json").read_text())      # vector -> chunk id
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self.emb = SentenceTransformer(EMB_MODEL)
        self.rerank = CrossEncoder(RERANK_MODEL)

    def candidates(self, q, max_page=None):
        def allowed(ids, n):
            return [i for i in ids if max_page is None or self.chunks[i]["page"] <= max_page][:n]

        qv = self.emb.encode([q], normalize_embeddings=True).astype("float32")
        _, found = self.index.search(qv, self.index.ntotal if max_page is not None else min(TOP_DENSE * 6, self.index.ntotal))
        d_ids = [list(dict.fromkeys(self.owners[i] for i in found[0]))]      # a chunk may have several vectors
        s = self.bm25.get_scores(tokenize(q))
        fused = {}
        for ranking in (allowed(d_ids[0], TOP_DENSE), allowed(np.argsort(-s), TOP_SPARSE)):                      # reciprocal rank fusion
            for r, i in enumerate(ranking):
                fused[int(i)] = fused.get(int(i), 0) + 1 / (RRF_K + r + 1)
        return sorted(fused, key=fused.get, reverse=True)[:TOP_FUSED]

    def search(self, q, k=TOP_FINAL, rewrite=None, max_page=None):
        queries = [q] + ([rewrite] if rewrite else [])
        cand = list(dict.fromkeys(i for x in queries for i in self.candidates(x, max_page)))
        # a chunk's score is its best match against either wording
        scores = np.max([self.rerank.predict([(x, self.chunks[i]["text"]) for i in cand])
                         for x in queries], axis=0)
        order = np.argsort(-scores)[:k]
        return [dict(self.chunks[cand[o]], score=float(scores[o])) for o in order]


# ---------- whole-document questions ----------
# Search returns passages that resemble the question, which is useless for "give me a summary".
# Those questions get the decision's own overview passages instead.
ASKS_OVERVIEW = re.compile(r"summar|overview|tl;?dr|gist|key (findings|points)|what.*(case|decision|document).*about", re.I)
GENERIC_WORDS = set("give me an a the overall summary summarise summarize overview of this that case decision document "
                    "pdf please can you what is are about key findings points main short brief quick tl dr tldr gist "
                    "in report judgment judgement whole full entire it man city manchester mcfc s".split())


def is_overview(q):
    # "summarise the Mancini arrangement" names a topic, so it is searched normally
    return bool(ASKS_OVERVIEW.search(q)) and not set(tokenize(q)) - GENERIC_WORDS


def pinned_chunks(chunks):
    return [dict(c, score=0.0, pinned=True) for c in chunks if c["page"] in PINNED_PAGES]


def overview_chunks(chunks):
    picks = pinned_chunks(chunks)
    for head in ("i) Charge 1", "ii) Charge 2", "iii) Charge 3", "iv) The Disguised Funding", "ix) Charge 4"):
        c = next((c for c in chunks if c["page"] <= 45 and c["section"].startswith(head)), None)
        if c:
            picks.append(dict(c, score=0.0))
    return list({c["id"]: c for c in picks}.values())


# ---------- generation ----------
def _post(url, body, headers):
    import urllib.request
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", "User-Agent": "mcfc-rag/1.0", **headers})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def llm(prompt, system=None, models=None, effort=None):
    effort = effort or ("low" if system else "medium")      # routing is easy; answering needs care over attribution
    """Groq (OpenAI-compatible) or Gemini, picked by whichever env key is set. Returns None if neither."""
    system = system or SYSTEM
    if os.getenv("GROQ_API_KEY"):
        for model in dict.fromkeys(models or [GROQ_MODEL, GROQ_FALLBACK]):
            try:
                r = _post("https://api.groq.com/openai/v1/chat/completions",
                          {"model": model, "temperature": 0, "seed": 7, "max_completion_tokens": 3000,    # repeatable answers
                           **({"reasoning_effort": effort} if "gpt-oss" in model else {}),
                           "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]},
                          {"Authorization": "Bearer " + os.environ["GROQ_API_KEY"]})
                return r["choices"][0]["message"]["content"]
            except Exception as e:             # rate limited: the smaller model has its own quota
                if getattr(e, "code", None) != 429 or model == GROQ_FALLBACK:
                    raise
    if os.getenv("GEMINI_API_KEY"):
        r = _post(f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
                  {"systemInstruction": {"parts": [{"text": system}]},
                   "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                   "generationConfig": {"temperature": 0.1, "maxOutputTokens": 700}},
                  {"x-goog-api-key": os.environ["GEMINI_API_KEY"]})
        return r["candidates"][0]["content"]["parts"][0]["text"]
    return None



def cite(c, with_appendix=True):
    """A reference a reader can look up: appendix, page(s) and paragraph(s)."""
    where = f"Appendix {c['appendix']}, " if c.get("appendix") and with_appendix else ""
    pages = f"p.{c['page']}" + (f"-{c['page_end']}" if c.get("page_end") not in (None, c["page"]) else "")
    para = ""
    if c.get("para"):
        para = f", para {c['para']}" if c.get("para_to") in (None, c["para"]) else f", paras {c['para']}-{c['para_to']}"
    return where + pages + para


SYSTEM = ("You answer questions about the Premier League v Manchester City Independent Commission "
          "decision using ONLY the numbered sources. Cite every claim with the source number in square brackets, like [1] or [2][3]. "
          "The decision also recites arguments and evidence that the Commission rejected: never state those "
          "as fact; report what the Commission found, and label any party's claim as a claim, saying if it was rejected. If the sources do not "
          "contain the answer, say so. Do not use outside knowledge, and do not describe people or "
          "organisations in ways the sources do not state. Write concise plain text without markdown. "
          "Questions may assume things that are false: check the premise against the sources first, and if "
          "they contradict it, say so and correct it instead of explaining it. The document also reports "
          "arguments by the parties and rulings by other bodies in other proceedings: attribute each finding, "
          "fine or ban to whoever actually made it. "
          "In a question, 'the Commission', 'this decision' and 'the case' mean the authors of this document "
          "(who write as 'we') and their proceedings. Members, findings, dates and periods belonging to another "
          "commission, tribunal or earlier proceeding are not theirs: if the sources do not give the answer for "
          "these proceedings, say so. Read the question's words in the everyday sense of its subject (football), "
          "not as legal-drafting terms. A passage that merely shares a word with the question does not answer "
          "it. For what happens next to anyone (punishment, loss of anything), never answer yes or no unless a "
          "passage explicitly decides it for these proceedings; otherwise say the sources do not decide it. When a source says one amount or value is above, below, more or less than another, keep exactly which "
          "is which. A finding introduced as an alternative ('if we are wrong...') is a fallback: do not present "
          "it as the main finding. Keep the parties to any agreement or event exactly as the source names them: never merge two different "
          "parties, and never give a person or company a role, description or relationship the sources do not state. "
          "Add no parenthetical glosses, labels or explanations of your own, and spell words normally. Do not spell out an abbreviation or acronym (such as a rule set's initials) unless a source "
          "itself gives its full name; otherwise use it exactly as written. Reply in the same language and script as the question.")


REWRITE = ("You route questions about a formal UK disciplinary decision; the question may be in any language. "
           "Reply with exactly OVERVIEW only if it asks for a general account of the whole case (a summary, what "
           "it is about, what the accused did wrong overall). A question about any particular person, body, "
           "date, period, amount or event is not OVERVIEW. For those, reply with one English search query in the "
           "wording such a decision would use, naming what a passage answering it would contain (for example "
           "'guilty' becomes 'found the Charges proven'; 'when' becomes the seasons or dates concerned). "
           "Read the question's words in their everyday football sense. Never answer the question.")


def rewrite_query(q):
    try:
        return (llm(q, REWRITE) or "").strip() or None
    except Exception:
        return None          # search with the original wording only


FALLBACK_START = "(No answer model:"        # marks a reply that is raw passages, not a written answer


def answer(q, retriever, min_score=-8.0):
    rewrite = "OVERVIEW" if is_overview(q) else rewrite_query(q)     # word list also works without a key
    if rewrite == "OVERVIEW":
        hits = overview_chunks(retriever.chunks)
    else:
        hits = retriever.search(q, rewrite=rewrite)
    if not hits or hits[0]["score"] < min_score:
        return "I couldn't find this in the document.", hits
    extra = pinned_chunks(getattr(retriever, "chunks", []))
    if rewrite != "OVERVIEW":
        extra = retriever.search(q, k=MAIN_BODY_HITS, rewrite=rewrite, max_page=MAIN_BODY_LAST_PAGE) + extra
    unique = {}
    for h in hits + extra:
        unique.setdefault(h.get("id"), h)
    hits = list(unique.values())
    def render(group):
        return "\n\n".join(
            f"[{i+1}] ({where(h)}, {cite(h, False)}; {h['section']})\n{h['text']}" for i, h in group)

    numbered = list(enumerate(hits))
    background = [(i, h) for i, h in numbered if h.get("pinned")]
    found = [(i, h) for i, h in numbered if not h.get("pinned")]
    prompt = ("BACKGROUND: what these proceedings are, and how they ended.\n\n" + render(background)
              + "\n\nPASSAGES FOUND FOR THE QUESTION. They may describe other proceedings, bodies or dates:\n\n"
              + render(found) + f"\n\nQuestion: {q}\nCheck each passage against the BACKGROUND before using it.")
    def tidy(t):
        t = re.sub(r"【(\d+)[^】]*】|\[(\d+)†[^\]]*\]", lambda m: f"[{m[1] or m[2]}]", t)
        # drop citation numbers that point at no source
        return re.sub(r"\[(\d+)\]", lambda m: m[0] if 0 < int(m[1]) <= len(hits) else "", t)

    try:
        text = llm(prompt)
        if text:
            return tidy(text), hits
        note = "No LLM key found - set GROQ_API_KEY in .env, or in the app secrets on Streamlit Cloud."
    except Exception as e:
        # log only the type/status: some exception messages can echo request headers
        reason = f"HTTP {e.code}" if hasattr(e, "code") else type(e).__name__
        print(f"[LLM call failed: {reason}]", file=sys.stderr)
        note = f"LLM call failed ({reason})."
    # fallback: extractive answer = best passages, with citations
    out = f"{FALLBACK_START} {note} Showing top retrieved passages.)\n\n"
    out += "\n\n".join(f"[{i+1}] {h['text'][:700]}" for i, h in enumerate(hits[:3]))
    return out, hits


# ---------- evaluation ----------
def evaluate():
    qs = json.loads((ROOT / "eval.json").read_text(encoding="utf-8"))
    r = Retriever()
    hit = mrr = 0
    for item in qs:
        rw = rewrite_query(item["q"])
        res = r.search(item["q"], rewrite=None if rw == "OVERVIEW" else rw)
        rank = next((i for i, h in enumerate(res)
                     if any(h["page"] <= p <= h.get("page_end", h["page"]) for p in item.get("pages", [h["page"]]))
                     and all(k.lower() in " ".join(h["text"].split()).lower() for k in item["must_contain"])), None)
        hit += rank is not None
        mrr += 1 / (rank + 1) if rank is not None else 0
        print(("OK  " if rank is not None else "MISS"), item["q"], "" if rank is None else f"(rank {rank+1}, {cite(res[rank])})")
    n = len(qs)
    print(f"\nhit@{TOP_FINAL}: {hit}/{n}   MRR: {mrr/n:.2f}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "ingest":
        ingest()
    elif cmd == "prebuild":
        prebuild()
    elif cmd == "ask":
        r = Retriever()
        a, hits = answer(" ".join(sys.argv[2:]), r)
        print(a, "\n\nSources:")
        for i, h in enumerate(hits):
            print(f" [{i+1}] {cite(h)} | {h['section'][:70]} | score {h['score']:.2f}")
    elif cmd == "eval":
        evaluate()
    else:
        print(__doc__)
