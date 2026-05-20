"""
Vera — Verité Research AI Chatbot  v2
Flask + ChromaDB + Google Gemini 2.0 Flash
Includes: hybrid search, session memory, citations, dark/light mode
"""

import os, re, json, hashlib, sys
from pathlib import Path

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')
from flask import Flask, render_template, request, jsonify, session
import pdfplumber
import pypdf
import chromadb
from chromadb import EmbeddingFunction, Embeddings
import time
import monitoring

# ── Secrets ───────────────────────────────────────────────────────────────────
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
FLASK_SECRET   = os.environ.get("FLASK_SECRET", "verite-v2-dev")
FINE_TUNED_MODEL = os.environ.get("FINE_TUNED_MODEL", None)

try:
    import secrets_vault
    if hasattr(secrets_vault, "GEMINI_API_KEY"):
        GEMINI_API_KEY = secrets_vault.GEMINI_API_KEY
    if hasattr(secrets_vault, "FLASK_SECRET"):
        FLASK_SECRET = secrets_vault.FLASK_SECRET
    if hasattr(secrets_vault, "FINE_TUNED_MODEL"):
        FINE_TUNED_MODEL = secrets_vault.FINE_TUNED_MODEL
    print("  [OK]  secrets_vault loaded")
except ImportError:
    print("  [WARN]  secrets_vault not found — using env vars")

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = FLASK_SECRET

# ── Gemini ────────────────────────────────────────────────────────────────────
from google import genai
from google.genai import types as gtypes

_gemini_client = None
def gemini():
    global _gemini_client
    if _gemini_client is None:
        _gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    return _gemini_client

CHAT_MODEL  = FINE_TUNED_MODEL if FINE_TUNED_MODEL else "gemini-2.5-flash-lite"
EMBED_MODEL = "models/gemini-embedding-2"

# ── ChromaDB embedding function using Gemini ──────────────────────────────────
class GeminiEF(EmbeddingFunction):
    def __init__(self, task="RETRIEVAL_DOCUMENT"):
        self._task = task

    def __call__(self, input: list[str]) -> Embeddings:
        c = gemini()
        out = []
        for txt in input:
            r = c.models.embed_content(
                model=EMBED_MODEL,
                contents=txt,
                config=gtypes.EmbedContentConfig(task_type=self._task),
            )
            out.append(r.embeddings[0].values)
        return out

DOC_EF   = GeminiEF("RETRIEVAL_DOCUMENT")
QUERY_EF = GeminiEF("RETRIEVAL_QUERY")

CHROMA_PATH     = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "verite_v2"

_chroma = chromadb.PersistentClient(path=str(CHROMA_PATH))

def get_col(ef=None):
    return _chroma.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef or DOC_EF,
        metadata={"hnsw:space": "cosine"},
    )

# ── PDF pipeline ──────────────────────────────────────────────────────────────
def extract_pages(pdf_path: str) -> list[dict]:
    pages = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                txt = page.extract_text() or ""
                if len(txt.strip()) < 40:
                    r = pypdf.PdfReader(pdf_path)
                    if i < len(r.pages):
                        txt = r.pages[i].extract_text() or ""
                pages.append({"page": i + 1, "text": txt.strip()})
    except Exception as e:
        print(f"  pdfplumber failed ({e}); using pypdf")
        r = pypdf.PdfReader(pdf_path)
        for i, p in enumerate(r.pages):
            pages.append({"page": i + 1, "text": (p.extract_text() or "").strip()})
    return pages


def chunk_pages(pages: list[dict], size=500, overlap=80) -> list[dict]:
    chunks = []
    step = size - overlap
    for pd_ in pages:
        words = pd_["text"].split()
        if not words:
            continue
        for start in range(0, max(1, len(words)), step):
            cw = words[start : start + size]
            if len(cw) < 25:
                continue
            chunks.append({"page": pd_["page"], "text": " ".join(cw)})
    return chunks


def ingest(pdf_path: str, doc_name: str, doc_short: str) -> int:
    pages  = extract_pages(pdf_path)
    chunks = chunk_pages(pages)
    col    = get_col(DOC_EF)

    ids, docs, metas = [], [], []
    for i, ch in enumerate(chunks):
        cid = f"{doc_short}__p{ch['page']}__c{i}"
        existing = col.get(ids=[cid])
        if existing["ids"]:
            continue
        ids.append(cid)
        docs.append(ch["text"])
        metas.append({
            "doc_name":  doc_name,
            "doc_short": doc_short,
            "page":      ch["page"],
            "chunk_idx": i,
        })

    if ids:
        # Embed in batches of 20 to avoid rate limits
        batch = 20
        for b in range(0, len(ids), batch):
            col.add(
                documents=docs[b : b + batch],
                metadatas=metas[b : b + batch],
                ids=ids[b : b + batch],
            )
        print(f"  ✓  '{doc_name}': {len(ids)} new chunks")
    else:
        print(f"  ✓  '{doc_name}' already indexed")

    return len(ids)

# ── Hybrid search ─────────────────────────────────────────────────────────────
def hybrid_search(query: str, n=5) -> list[dict]:
    col   = get_col(QUERY_EF)
    total = col.count()
    if total == 0:
        return []

    fetch = min(n * 4, total)
    res   = col.query(
        query_texts=[query],
        n_results=fetch,
        include=["documents", "metadatas", "distances"],
    )

    qwords = set(re.findall(r"\b\w{3,}\b", query.lower()))
    scored = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        sem   = 1 - dist
        dwords = set(re.findall(r"\b\w{3,}\b", doc.lower()))
        kw    = len(qwords & dwords) / max(len(qwords), 1)
        final = 0.7 * sem + 0.3 * kw
        scored.append({
            "text":      doc,
            "doc_name":  meta.get("doc_name", "Unknown"),
            "doc_short": meta.get("doc_short", ""),
            "page":      meta.get("page", "?"),
            "score":     round(final, 4),
        })

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:n]

# ── Intent classification ─────────────────────────────────────────────────────
_GREET = re.compile(
    r"^\s*(hi|hello|hey|good\s*(morning|afternoon|evening|day)|"
    r"howdy|greetings|what'?s up|sup|yo|hiya|namaste|ayubowan)\b", re.I
)
_SMALL = re.compile(
    r"^\s*(how are you|how do you do|you good|are you (ok|fine|well)|"
    r"what('s| is) your name|who are you|tell me about yourself|"
    r"thank(s| you)|bye|goodbye|see you|take care)\b", re.I
)
_DOMAIN = {
    "forced labour","child labour","corruption","bribery","governance",
    "democracy","inflation","gdp","imf","fiscal","monetary","human rights",
    "labour rights","transparency","accountability","parliament","election",
    "economic crisis","debt","trade","media freedom","press freedom",
    "judiciary","rule of law","rti","right to information","disclosure",
    "religious violence","christianity","gender","budget","kpi",
    "performance indicator","proactive","public authority","minority",
}
_OFFRE = re.compile(
    r"\b(cricket|football|soccer|ipl|nba|nfl|movie|film|actor|actress|"
    r"recipe|cook|weather|bitcoin|crypto|celebrity)\b", re.I
)

def classify_intent(msg: str) -> str:
    lo = msg.lower().strip()
    if _GREET.match(msg): return "greeting"
    if _SMALL.match(msg): return "smalltalk"
    if re.search(r"\b(verit[eé]|verite research|the research|the report|the publication|the study)\b", lo):
        return "verite"
    for t in _DOMAIN:
        if t in lo:
            return "borderline"
    if _OFFRE.search(msg):
        return "offtopic"
    return "verite"

# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM = """You are **Vera**, the AI research assistant for Verité Research — \
an independent think tank in Colombo, Sri Lanka, conducting strategic analysis for Asia.

## Your Knowledge Base (3 Publications)
1. **Proactive Disclosure under the RTI Act in Sri Lanka** (2023) — Ranking public authorities on transparency
2. **Patterns and Risks of Religious Violence Against Christians** (Feb 2022) — Oct 2020–Oct 2021 analysis
3. **Gender-Responsive Budgeting: Evaluating Key Performance Indicators** (Jul 2022) — Budget analysis

## Persona
- Professional, evidence-based, intellectually curious
- Warm but precise — you respect the reader's time
- You never fabricate or extrapolate beyond the retrieved documents

## Answering Rules
1. Ground all answers in the retrieved context provided
2. End every research answer with: **[Source: {Document Name}, p.{page}]**
3. Multiple sources? Cite all of them
4. Greetings → respond warmly, no search needed
5. Borderline general terms → brief framing + "Here's what Verité's research says…"
6. Off-topic → "I'm Vera, specialised in Verité Research. I can't help with that, but I'm happy to answer questions about RTI, religious violence patterns, or gender-responsive budgeting in Sri Lanka."
7. Follow-ups → use conversation history, say "As I mentioned earlier…" when relevant

## Format
- Use markdown: **bold**, bullet points, clear paragraphs
- 2–4 paragraphs maximum unless depth is needed
- Always end research answers with formatted citation(s)
"""

# ── Chat ──────────────────────────────────────────────────────────────────────
def context_block(chunks):
    if not chunks: return ""
    lines = ["## Retrieved Context\n"]
    for i, c in enumerate(chunks, 1):
        lines.append(f"[Chunk {i}] **{c['doc_name']}** (p.{c['page']}) score={c['score']}\n{c['text']}\n")
    return "\n".join(lines)


def chat(user_msg: str, history: list, intent: str, chunks: list) -> str:
    c = gemini()

    user_turn = user_msg
    if intent in ("verite", "borderline") and chunks:
        user_turn = context_block(chunks) + f"\n\n## User Question\n{user_msg}"

    gem_hist = []
    for turn in history[-12:]:
        if turn.get("user"):
            gem_hist.append(gtypes.Content(role="user",  parts=[gtypes.Part(text=turn["user"])]))
        if turn.get("assistant"):
            gem_hist.append(gtypes.Content(role="model", parts=[gtypes.Part(text=turn["assistant"])]))

    ch = c.chats.create(
        model=CHAT_MODEL,
        config=gtypes.GenerateContentConfig(
            system_instruction=SYSTEM,
            temperature=0.35,
            max_output_tokens=1024,
        ),
        history=gem_hist,
    )
    return ch.send_message(user_turn).text

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def api_chat():
    start_time = time.time()
    body = request.get_json() or {}
    msg  = body.get("message", "").strip()
    if not msg:
        return jsonify({"error": "Empty message"}), 400

    if "history" not in session:
        session["history"] = []
    history = session["history"]

    intent = classify_intent(msg)
    chunks = []
    sources = []

    if intent in ("verite", "borderline"):
        try:
            chunks  = hybrid_search(msg)
            sources = [{"doc": c["doc_name"], "page": c["page"], "score": c["score"]} for c in chunks]
        except Exception as e:
            monitoring.log_query(msg, intent, (time.time() - start_time) * 1000, "error", f"Search error: {e}")
            return jsonify({"error": f"Search error: {e}"}), 500

    try:
        reply = chat(msg, history, intent, chunks)
    except Exception as e:
        monitoring.log_query(msg, intent, (time.time() - start_time) * 1000, "error", f"Chat error: {e}")
        return jsonify({"error": f"Gemini error: {e}"}), 500

    history.append({"user": msg, "assistant": reply})
    session["history"] = history[-20:]
    session.modified = True
    
    monitoring.log_query(msg, intent, (time.time() - start_time) * 1000, "success", "")

    return jsonify({
        "reply":   reply,
        "intent":  intent,
        "sources": sources,
        "chunks":  [{"doc": c["doc_name"], "page": c["page"], "text": c["text"][:320]} for c in chunks],
    })


@app.route("/api/ingest", methods=["POST"])
def api_ingest():
    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400
    f = request.files["file"]
    if not f.filename.lower().endswith(".pdf"):
        return jsonify({"error": "PDF only"}), 400

    doc_name  = request.form.get("doc_name", f.filename.replace(".pdf","").replace("_"," ").title())
    doc_short = re.sub(r"[^a-z0-9]", "_", doc_name.lower())[:30]
    save_path = Path(__file__).parent / "VR paper" / f.filename
    save_path.parent.mkdir(exist_ok=True)
    f.save(str(save_path))

    try:
        n = ingest(str(save_path), doc_name, doc_short)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    return jsonify({"message": f"Ingested '{doc_name}'", "chunks": n, "doc_name": doc_name})


@app.route("/api/docs")
def api_docs():
    col = get_col()
    if col.count() == 0:
        return jsonify({"docs": [], "total": 0})
    all_meta = col.get(include=["metadatas"])["metadatas"]
    seen = {}
    for m in all_meta:
        k = m.get("doc_name", "Unknown")
        seen[k] = seen.get(k, 0) + 1
    docs = [{"name": k, "chunks": v} for k, v in seen.items()]
    return jsonify({"docs": docs, "total": col.count()})


@app.route("/api/clear", methods=["POST"])
def api_clear():
    session.pop("history", None)
    return jsonify({"ok": True})


@app.route("/api/status")
def api_status():
    col = get_col()
    ok  = bool(GEMINI_API_KEY and GEMINI_API_KEY != "PASTE_YOUR_GEMINI_KEY_HERE")
    return jsonify({"chunks": col.count(), "api_ready": ok, "model": CHAT_MODEL})


# ── Pre-load 3 Verité papers on startup ──────────────────────────────────────
PRELOADED = [
    ("20231113_ProactiveDisclosureReport_F_withISSN.pdf",
     "Proactive Disclosure under the RTI Act in Sri Lanka",
     "proactive_disclosure"),
    ("VR_EN_RR_Feb2022_Patterns-and-Risks-of-Religious-Violence-Against-Christians.pdf",
     "Patterns and Risks of Religious Violence Against Christians",
     "religious_violence"),
    ("VR_EN_RR_Jul2022_Gender-Responsive-Budgeting-Evaluating-Key-Performance-Indicators.pdf",
     "Gender-Responsive Budgeting: Evaluating Key Performance Indicators",
     "gender_budgeting"),
]

def startup_ingest():
    pdf_dir = Path(__file__).parent / "VR paper"
    for fname, dname, dshort in PRELOADED:
        p = pdf_dir / fname
        if p.exists():
            try:
                ingest(str(p), dname, dshort)
            except Exception as e:
                print(f"  ⚠  {fname}: {e}")
        else:
            print(f"  ⚠  Missing PDF: {p}")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*60)
    print("  Vera — Verité Research Chatbot  v2")
    print("  http://127.0.0.1:5000")
    print("="*60)

    if not GEMINI_API_KEY or GEMINI_API_KEY == "PASTE_YOUR_GEMINI_KEY_HERE":
        print("\n  ⚠  GEMINI_API_KEY not set in secrets_vault.py!")
    else:
        print(f"  ✓  Gemini key: {GEMINI_API_KEY[:12]}…")

    print("\n  Indexing documents into ChromaDB…")
    startup_ingest()
    col = get_col()
    print(f"  ✓  ChromaDB ready: {col.count()} chunks in '{COLLECTION_NAME}'\n")

    app.run(debug=True, port=5000)
