# 💻 Codebase Q&A Agent

Point it at any public GitHub repo. Ask anything in plain English. Get answers with exact file paths and line numbers — powered by GPT-4o and ChromaDB.

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red)
![OpenAI](https://img.shields.io/badge/GPT--4o-powered-green)
![ChromaDB](https://img.shields.io/badge/ChromaDB-RAG-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## What it does

- **Indexes any public GitHub repo** — walks the file tree, fetches all code and docs, chunks and embeds them into ChromaDB
- **Answers questions in plain English** — "How does authentication work?", "What calls this function?", "What would break if I changed X?"
- **Cites sources** — every answer references exact file paths and line numbers
- **Multi-turn conversation** — ask follow-ups, the agent remembers context
- **Suggests follow-up questions** — automatically surfaces what to ask next
- **Persists the index** — same repo won't be re-fetched or re-embedded on reload

---

## Architecture

```
GitHub URL
    │
    ▼
┌─────────────────────────────────────────────────┐
│              GitHub Fetcher                     │
│  Walks file tree via REST API · fetches content │
│  Filters: extensions · size · skip dirs         │
└──────────────────┬──────────────────────────────┘
                   │ list[RepoFile]
                   ▼
┌─────────────────────────────────────────────────┐
│              Chunker + Embedder                 │
│  Splits files into overlapping chunks           │
│  Embeds with text-embedding-3-small             │
│  Stores in ChromaDB (persistent)                │
└──────────────────┬──────────────────────────────┘
                   │ vector index
                   ▼
User Question ──▶ Semantic Retrieval (top-8 chunks)
                   │
                   ▼
              GPT-4o (RAG)
              Answer + Citations + Follow-ups
                   │
                   ▼
            Streamlit Chat UI
```

---

## Quickstart

### 1. Clone and install

```bash
git clone https://github.com/AkyuzAI/codebase-qa
cd codebase-qa
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Set up API keys

```bash
cp .env.example .env
# Add OPENAI_API_KEY (required)
# Add GITHUB_TOKEN (optional but recommended — raises rate limit from 60 to 5000 req/hr)
```

### 3. Run

```bash
streamlit run app.py
```

---

## Example questions

| Question | What it demonstrates |
|---|---|
| "How does authentication work?" | Architecture understanding |
| "What calls the predict() function?" | Dependency tracing |
| "What would break if I removed X?" | Impact analysis |
| "Explain the data flow end to end" | System comprehension |
| "Where is the database schema defined?" | Navigation |
| "What does the main entry point do?" | Orientation |

---

## Design decisions

- **Overlapping chunks** — 80-line overlap between chunks prevents answers being cut off at chunk boundaries
- **File tree in context** — the full file tree is passed alongside retrieved chunks so GPT-4o can reason about structure even for files not retrieved
- **Multi-turn history** — last 3 turns of conversation kept in context for follow-up questions
- **Persistent ChromaDB** — repos are indexed once and cached to disk; repeat visits are instant
- **text-embedding-3-small** — best cost/quality ratio for code embeddings; 8x cheaper than large with minimal quality loss
- **GitHub API (no clone)** — no git installed required, works in any environment

---

## Deploy to Streamlit Cloud

1. Push to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo, add secrets: `OPENAI_API_KEY` and optionally `GITHUB_TOKEN`
4. Deploy — public URL instantly

---

## Extending

- **Add file upload** — let users upload a zip of a private repo
- **Add diff analysis** — "What changed between these two commits?"
- **Add test generation** — "Write tests for this function"
- **Add refactor suggestions** — "How would you improve this module?"
- **Expose as MCP tool** — so an LLM agent can query codebases autonomously

---

Built by [Dylan Akyuz](https://github.com/AkyuzAI)
