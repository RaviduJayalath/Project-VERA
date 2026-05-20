# PROMPTS.md — Vera Chatbot: Prompt Engineering Decisions

## 1. System Prompt

```
You are **Vera**, the AI research assistant for Verité Research — 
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
6. Off-topic → "I'm Vera, specialised in Verité Research. I can't help with that, 
   but I'm happy to answer questions about RTI, religious violence patterns, 
   or gender-responsive budgeting in Sri Lanka."
7. Follow-ups → use conversation history, say "As I mentioned earlier…" when relevant

## Format
- Use markdown: **bold**, bullet points, clear paragraphs
- 2–4 paragraphs maximum unless depth is needed
- Always end research answers with formatted citation(s)
```

---

## 2. Why This System Prompt Was Designed This Way

### Persona name ("Vera")
Giving the assistant a name creates a consistent, recognisable identity for users. "Vera" is short for Verité — it signals the connection to the organisation without being verbose.

### Explicit knowledge base list
Listing the 3 publications directly in the system prompt serves two purposes: it tells the model exactly what it knows, and it prevents hallucination by making the scope of knowledge explicit. The model is less likely to invent a fourth publication if it can see the complete list.

### Temperature: 0.35
A low temperature was chosen deliberately. This is a research assistant — factual accuracy and consistency matter more than creative variation. Lower temperature keeps answers grounded and reproducible.

### Citation format: `[Source: {Document Name}, p.{page}]`
The format is explicit and consistent so that every research answer is verifiable. The page number comes from the chunk metadata stored in ChromaDB at ingestion time, so it reflects the actual page in the source PDF.

### Max output tokens: 1024
Research answers should be thorough but not overwhelming. 1024 tokens (~700–750 words) is enough for a well-structured answer with citations, without generating walls of text.

---

## 3. Intent Classification

Before every message, a regex-based classifier routes the query into one of five intents. The vector database is only queried for `verite` and `borderline` intents — all other intents skip retrieval entirely.

| Intent | Trigger | Action |
|--------|---------|--------|
| `greeting` | "Hi", "Hello", "Good morning", "Ayubowan" etc. | Respond warmly, no vector search |
| `smalltalk` | "How are you", "What's your name", "Thanks", "Bye" | Respond naturally, no vector search |
| `verite` | Mentions "Verité", "the report", "the study", or no other match | Hybrid search → answer with citation |
| `borderline` | Domain keywords match (e.g. "forced labour", "governance") | Hybrid search → frame with "Here's what Verité's research says…" |
| `offtopic` | Matches hard off-topic regex (sport, cooking, weather, crypto etc.) | Politely decline and redirect |

---

## 4. Handling Borderline Questions

The assignment specifically asks: *how do you handle "What is forced labour?" — a general term but directly relevant to Verité's work?*

### Decision: treat borderline as a vector search with framing

Borderline questions are queries that use domain-relevant terminology ("forced labour", "corruption", "human rights", "inflation") but are phrased as general definitions rather than explicit questions about Verité publications.

**The choice made here:** route these to the vector database and answer them, but frame the answer with:
> *"Here's what Verité's research says about this…"*

This framing is honest — Vera is not a general encyclopaedia, but if the retrieved chunks contain relevant context (which they often will for domain terms), withholding that answer would make the chatbot unnecessarily restrictive and unhelpful.

**Why not decline?**
Declining "What is forced labour?" would be a poor user experience. Someone asking that question is almost certainly interested in Verité's perspective on forced labour — declining it would send them away empty-handed when the answer exists in the knowledge base.

**Why not answer without framing?**
Answering without framing risks the model extrapolating beyond the documents. The framing phrase ("Here's what Verité's research says…") anchors the answer to the retrieved context and signals to the user that this is Verité's analysis, not a Wikipedia definition.

### Domain keyword list (selected examples)
```python
_DOMAIN = {
    "forced labour", "child labour", "corruption", "bribery", "governance",
    "democracy", "inflation", "gdp", "imf", "fiscal", "monetary", "human rights",
    "labour rights", "transparency", "accountability", "parliament", "election",
    "economic crisis", "debt", "trade", "media freedom", "press freedom",
    "judiciary", "rule of law", "rti", "right to information", "disclosure",
    "religious violence", "christianity", "gender", "budget", "kpi",
    "performance indicator", "proactive", "public authority", "minority",
}
```

These were chosen by reading through all 3 publications and extracting the recurring thematic terms. Any query containing one of these terms is treated as in-scope for Vera's knowledge base.

---

## 5. Hybrid Search

Retrieval uses a hybrid scoring formula combining semantic and keyword signals:

```
final_score = 0.7 × semantic_score + 0.3 × keyword_score
```

- **Semantic score** (70%): cosine similarity from ChromaDB using Gemini embeddings (`gemini-embedding-2`). Captures meaning even when the user doesn't use exact words from the document.
- **Keyword score** (30%): word overlap ratio between query tokens and chunk tokens. Rewards chunks that contain the exact terms the user typed — useful for proper nouns, acronyms (RTI, KPI), and specific names.

**Why 70/30?** Semantic search alone sometimes misses exact-match queries (e.g. "RTI Act Section 4"). Keyword scoring acts as a tie-breaker, boosting chunks that contain the literal query terms without overriding the semantic ranking entirely.

Top 5 chunks by hybrid score are injected into the user turn as a structured context block before being sent to Gemini.

---

## 6. Conversation History

The last 20 conversation turns are stored in the Flask session (cookie-based). When building the Gemini chat request, the last 12 turns are passed as `history` to maintain context without exceeding token limits.

The system prompt instructs Vera to use "As I mentioned earlier…" for follow-up questions, which reinforces continuity for the user without requiring any special follow-up detection logic.

---

## 7. What is NOT handled (known limitations)

- **Ambiguous pronouns in follow-ups** (e.g. "Tell me more about *it*") — the conversation history passed to Gemini usually resolves this, but it is not guaranteed for long sessions.
- **Long-term memory across sessions** — history resets when the browser session ends. A future improvement would persist history to a database keyed by user ID.
- **Questions spanning multiple publications** — Vera can retrieve chunks from multiple documents in a single query, but the synthesis quality depends on the LLM's ability to reconcile potentially conflicting findings.
