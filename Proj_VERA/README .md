# Vera — Verité Research AI Chatbot

Vera is an AI-powered research assistant that answers questions about Verité Research publications. It uses a vector database (ChromaDB) for semantic search, Google Gemini for language generation, and Flask for the web interface.

\---

## Features

* Answers questions grounded in 3 Verité Research publications
* Hybrid search (70% semantic + 30% keyword)
* Cites source document and page number with every answer
* Maintains conversation history within a session
* Handles greetings, small talk, borderline, and off-topic questions gracefully
* Query monitoring via SQLite

\---

## Publications Used

|Title|Year|URL|
|-|-|-|
|Proactive Disclosure under the RTI Act in Sri Lanka|2023|https://www.veriteresearch.org/publication/proactive-disclosure-under-the-rti-act-in-sri-lanka/|
|Patterns and Risks of Religious Violence Against Christians|2022|https://www.veriteresearch.org/publication/patterns-and-risks-of-religious-violence-against-christians/|
|Gender-Responsive Budgeting: Evaluating Key Performance Indicators|2022|https://www.veriteresearch.org/publication/gender-responsive-budgeting-evaluating-key-performance-indicators/|

> PDFs are not committed to this repository. Download them from the links above and place them in the `VR paper/` folder (see setup instructions).

\---

## Prerequisites

* Python 3.10 or higher
* A [Google Gemini API key](https://aistudio.google.com/app/apikey)
* pip

\---

## Setup

### 1\. Clone the repository

```bash
git clone https://github.com/your-username/vera-chatbot.git
cd vera-chatbot
```

### 2\. Install dependencies

```bash
pip install -r requirements.txt
```

### 3\. Configure environment variables

Copy the example env file and fill in your values:

```bash
cp .env.example .env
```

Open `.env` and set:

```
GEMINI\_API\_KEY=your\_gemini\_api\_key\_here

```

### 4\. Add the Verité Research PDFs

Create a folder called `VR paper` in the project root and place the 3 PDFs inside with these exact filenames:

```
VR paper/
├── 20231113\_ProactiveDisclosureReport\_F\_withISSN.pdf
├── VR\_EN\_RR\_Feb2022\_Patterns-and-Risks-of-Religious-Violence-Against-Christians.pdf
└── VR\_EN\_RR\_Jul2022\_Gender-Responsive-Budgeting-Evaluating-Key-Performance-Indicators.pdf
```

Download the PDFs from the publication URLs in the table above.

### 5\. Run the app

```bash
python app.py
```

On first run, Vera will automatically index all 3 PDFs into ChromaDB. You will see output like:

```
============================================================
  Vera — Verité Research Chatbot  v2
  http://127.0.0.1:5000
============================================================
  ✓  Gemini key: AIzaSyABC123…
  Indexing documents into ChromaDB…
  ✓  'Proactive Disclosure under the RTI Act in Sri Lanka': 142 new chunks
  ✓  'Patterns and Risks of Religious Violence Against Christians': 118 new chunks
  ✓  'Gender-Responsive Budgeting: Evaluating Key Performance Indicators': 97 new chunks
  ✓  ChromaDB ready: 357 chunks in 'verite\_v2'
```

### 6\. Open in your browser

```
http://127.0.0.1:5000
```

\---

## Project Structure

```
vera-chatbot/
├── app.py                  # Main Flask app — routes, retrieval, chat logic
├── data\_prep.py            # Generates fine-tuning dataset (fine\_tuning\_data.jsonl)
├── monitoring.py           # SQLite query logger
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
├── VR paper/               # Place the 3 Verité PDFs here (not committed)
├── chroma\_db/              # Auto-created by ChromaDB on first run (not committed)
├── vera\_logs.db            # Auto-created query log (not committed)
└── templates/
    └── index.html          # Web UI
```

\---

## Sample Questions

|Question|Intent|
|-|-|
|Hi|Greeting|
|Which ministry ranked lowest in proactive disclosure?|Verité content|
|What types of religious violence were recorded?|Verité content|
|Can you say more about that?|Follow-up|
|Who won the cricket World Cup?|Off-topic (declined)|

\---

## Environment Variables

|Variable|Required|Description|
|-|-|-|
|`GEMINI\_API\_KEY`|Yes|Your Google Gemini API key|



\---

