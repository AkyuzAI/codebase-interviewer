"""
Codebase Q&A Agent — Streamlit UI
Run with: streamlit run app.py
"""

import streamlit as st
import time, json
from utils.github_fetcher import (
    parse_github_url, get_repo_metadata,
    fetch_repo_files, build_file_tree_string,
)
from utils.vector_store import CodebaseIndex
from agent.qa_agent import CodebaseQAAgent

# ── Page config ───────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Codebase Q&A",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
  #MainMenu, footer, header { visibility: hidden; }
  code, pre { font-family: 'JetBrains Mono', monospace !important; }

  /* Hero */
  .hero { text-align:center; padding: 2rem 0 1rem; }
  .hero h1 { font-size:2.4rem; font-weight:700; letter-spacing:-1px; }
  .hero p  { color:#888; font-size:1rem; }

  /* Repo card */
  .repo-card {
    background: #16161e;
    border: 1px solid #2a2a3a;
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin-bottom: 1rem;
  }
  .repo-card h3 { margin:0 0 4px; font-size:1rem; color:#e0e0f0; }
  .repo-card p  { margin:0; font-size:0.85rem; color:#888; }

  /* Stat pills */
  .stat { display:inline-block; background:#1e1e2e; border:1px solid #2a2a3a;
          border-radius:999px; padding:2px 10px; font-size:0.78rem;
          color:#aaa; margin-right:6px; }

  /* Source chip */
  .source-chip {
    display:inline-block; background:#1a1a2e; border:1px solid #7c6af7;
    border-radius:6px; padding:2px 8px; font-size:0.75rem;
    color:#7c6af7; margin:2px; font-family:'JetBrains Mono',monospace;
  }

  /* Chat messages */
  .msg-user {
    background:#1e1e2e; border:1px solid #2a2a3a; border-radius:12px;
    padding:0.75rem 1rem; margin:0.5rem 0; font-size:0.95rem;
  }
  .msg-assistant {
    background:#16161e; border:1px solid #2a2a3a; border-radius:12px;
    padding:0.75rem 1rem; margin:0.5rem 0;
  }

  /* Follow-up buttons */
  .followup-row { display:flex; flex-wrap:wrap; gap:8px; margin-top:10px; }

  /* History item */
  .hist-item {
    background:#16161e; border:1px solid #222; border-radius:8px;
    padding:6px 10px; font-size:0.82rem; color:#aaa;
    cursor:pointer; margin-bottom:4px;
  }
  .hist-item:hover { border-color:#7c6af7; color:#e0e0f0; }

  /* Divider */
  hr { border-color:#1e1e2e !important; }

  /* Index progress */
  .index-status { font-size:0.85rem; color:#888; font-family:'JetBrains Mono',monospace; }
</style>
""", unsafe_allow_html=True)


# ── Session state defaults ────────────────────────────────────────────────

def _init_state():
    defaults = {
        "repo_loaded":   False,
        "repo_meta":     {},
        "file_tree":     "",
        "index":         None,
        "agent":         None,
        "chat_history":  [],    # list of {role, content, sources, follow_ups}
        "current_repo":  "",
        "file_count":    0,
        "chunk_count":   0,
        "suggested_q":   None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ── Sidebar ───────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### 💻 Codebase Q&A")
    st.markdown("---")

    # Repo input
    st.markdown("#### 📦 Load a Repository")
    repo_input = st.text_input(
        "GitHub URL or owner/repo",
        placeholder="e.g. openai/openai-python",
        label_visibility="collapsed",
    )

    col1, col2 = st.columns(2)
    with col1:
        load_btn = st.button("Load Repo", type="primary", use_container_width=True)
    with col2:
        clear_btn = st.button("Clear", use_container_width=True)

    # Example repos
    st.markdown("#### 🧪 Try an example")
    examples = {
        "FastAPI":          "tiangolo/fastapi",
        "Langchain":        "langchain-ai/langchain",
        "Streamlit":        "streamlit/streamlit",
        "Your FedBid":      "AkyuzAI/fedbid-contract-award-predictor",
        "Pydantic":         "pydantic/pydantic",
    }
    for label, repo in examples.items():
        if st.button(label, use_container_width=True):
            st.session_state["_example_input"] = repo
            st.rerun()

    # Apply example selection
    if "_example_input" in st.session_state:
        repo_input = st.session_state.pop("_example_input")
        load_btn   = True

    st.markdown("---")

    # Repo stats (when loaded)
    if st.session_state["repo_loaded"]:
        meta = st.session_state["repo_meta"]
        st.markdown(f"#### 📊 {meta.get('full_name', '')}")
        st.markdown(
            f"<span class='stat'>⭐ {meta.get('stars',0):,}</span>"
            f"<span class='stat'>🍴 {meta.get('forks',0):,}</span>"
            f"<span class='stat'>📄 {st.session_state['file_count']} files</span>"
            f"<span class='stat'>🧩 {st.session_state['chunk_count']} chunks</span>",
            unsafe_allow_html=True,
        )
        if meta.get("topics"):
            st.caption("Topics: " + ", ".join(meta["topics"][:6]))

        st.markdown("---")

        # Chat history
        if st.session_state["chat_history"]:
            st.markdown("#### 🕐 This session")
            user_msgs = [m for m in st.session_state["chat_history"] if m["role"] == "user"]
            for i, msg in enumerate(user_msgs[-8:]):
                preview = msg["content"][:45] + ("…" if len(msg["content"]) > 45 else "")
                if st.button(f"💬 {preview}", key=f"hist_{i}", use_container_width=True):
                    st.session_state["suggested_q"] = msg["content"]
                    st.rerun()

            if st.button("🗑️ Clear chat", use_container_width=True):
                st.session_state["chat_history"] = []
                if st.session_state["agent"]:
                    st.session_state["agent"].clear_history()
                st.rerun()

    st.markdown("---")
    st.markdown(
        "<small style='color:#555'>Built by Dylan Akyuz · "
        "[GitHub](https://github.com/AkyuzAI) · "
        "GPT-4o + ChromaDB</small>",
        unsafe_allow_html=True,
    )


# ── Clear button ──────────────────────────────────────────────────────────

if clear_btn:
    for k in ["repo_loaded","repo_meta","file_tree","index","agent",
              "chat_history","current_repo","file_count","chunk_count"]:
        st.session_state[k] = None if k in ["index","agent"] else (
            False if k == "repo_loaded" else
            {} if k == "repo_meta" else
            [] if k == "chat_history" else
            "" if k in ["file_tree","current_repo"] else 0
        )
    st.rerun()


# ── Load repo ─────────────────────────────────────────────────────────────

if load_btn and repo_input.strip():
    repo_str = repo_input.strip()

    # Don't re-index if same repo already loaded
    if repo_str == st.session_state["current_repo"] and st.session_state["repo_loaded"]:
        st.toast("Repo already loaded!", icon="✅")
    else:
        try:
            owner, repo = parse_github_url(repo_str)
        except ValueError as e:
            st.error(str(e))
            st.stop()

        with st.status(f"🔄 Loading **{owner}/{repo}**...", expanded=True) as s:

            # Metadata
            st.write("📋 Fetching repo metadata...")
            try:
                meta = get_repo_metadata(owner, repo)
            except Exception as e:
                st.error(f"Could not fetch repo: {e}")
                st.stop()

            branch = meta["default_branch"]
            st.write(f"🌿 Default branch: `{branch}` · ⭐ {meta['stars']:,} stars")

            # Check if already indexed
            index = CodebaseIndex(owner, repo)
            already_indexed = index.is_indexed()

            if already_indexed:
                st.write(f"⚡ Already indexed ({index.stats()['chunks']} chunks) — skipping fetch.")
                files = []
                file_tree = "(loaded from cache)"
                file_count = index.stats()["chunks"] // 5   # rough estimate
            else:
                # Fetch files
                progress_placeholder = st.empty()
                files_fetched = []

                def on_file_progress(current, total, path):
                    files_fetched.append(path)
                    progress_placeholder.markdown(
                        f"<div class='index-status'>📁 Fetching ({current}/{total}): {path}</div>",
                        unsafe_allow_html=True,
                    )

                st.write("📥 Fetching repository files...")
                try:
                    files = fetch_repo_files(owner, repo, branch, on_progress=on_file_progress)
                except Exception as e:
                    st.error(f"Failed to fetch files: {e}")
                    st.stop()

                progress_placeholder.empty()
                file_count = len(files)
                st.write(f"✅ Fetched **{file_count} files**")

                # Build file tree
                file_tree = build_file_tree_string(files)

                # Index into ChromaDB
                st.write("🧠 Embedding and indexing into ChromaDB...")
                embed_placeholder = st.empty()

                def on_embed_progress(current, total):
                    pct = int(current / total * 100)
                    embed_placeholder.progress(pct / 100, f"Indexing chunks: {current}/{total}")

                chunk_count = index.index_files(files, on_progress=on_embed_progress)
                embed_placeholder.empty()
                st.write(f"✅ Indexed **{chunk_count} chunks**")

            # Build agent
            agent = CodebaseQAAgent(
                index     = index,
                repo_name = f"{owner}/{repo}",
                file_tree = file_tree if not already_indexed else "",
            )

            # Save to session
            st.session_state.update({
                "repo_loaded":  True,
                "repo_meta":    meta,
                "file_tree":    file_tree,
                "index":        index,
                "agent":        agent,
                "current_repo": repo_str,
                "file_count":   file_count if not already_indexed else index.stats()["chunks"] // 5,
                "chunk_count":  index.stats()["chunks"],
                "chat_history": [],
            })

            s.update(label=f"✅ {owner}/{repo} ready!", state="complete")


# ── Main area ─────────────────────────────────────────────────────────────

if not st.session_state["repo_loaded"]:
    # Landing state
    st.markdown("""
    <div class="hero">
      <h1>💻 Codebase Q&A</h1>
      <p>Point it at any public GitHub repo. Ask anything in plain English.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="repo-card">
          <h3>🔍 Understand any codebase</h3>
          <p>Ask how authentication works, how data flows, what a function does — without reading every file.</p>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="repo-card">
          <h3>⚡ Instant semantic search</h3>
          <p>Files are chunked, embedded, and stored in ChromaDB. Relevant code is retrieved per question.</p>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="repo-card">
          <h3>🧠 GPT-4o with citations</h3>
          <p>Every answer references exact file paths and line numbers. No hallucinations about the code.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div style='text-align:center; color:#555; margin-top:2rem; font-size:0.9rem'>
      Enter a GitHub URL in the sidebar to get started.
    </div>
    """, unsafe_allow_html=True)

else:
    # ── Repo loaded — show chat interface ─────────────────────────────────
    meta  = st.session_state["repo_meta"]
    agent: CodebaseQAAgent = st.session_state["agent"]

    # Repo header
    st.markdown(
        f"<div class='repo-card'>"
        f"<h3>📦 <a href='{meta.get('url','')}' target='_blank' style='color:#e0e0f0;text-decoration:none'>"
        f"{meta.get('full_name','')}</a></h3>"
        f"<p>{meta.get('description','')}</p>"
        f"<div style='margin-top:6px'>"
        f"<span class='stat'>🗣️ {meta.get('language','')}</span>"
        f"<span class='stat'>⭐ {meta.get('stars',0):,}</span>"
        f"<span class='stat'>📄 {st.session_state['file_count']} files indexed</span>"
        f"<span class='stat'>🧩 {st.session_state['chunk_count']} chunks</span>"
        f"</div></div>",
        unsafe_allow_html=True,
    )

    # Starter questions if no chat yet
    if not st.session_state["chat_history"]:
        st.markdown("#### 💡 Try asking...")
        starter_cols = st.columns(2)
        starters = [
            "How does the authentication system work?",
            "What is the overall architecture of this project?",
            "What would break if I changed the main entry point?",
            "How does data flow from the API to the database?",
            "What are the key dependencies and why are they used?",
            "Explain the folder structure and what each part does.",
        ]
        for i, q in enumerate(starters):
            with starter_cols[i % 2]:
                if st.button(q, key=f"starter_{i}", use_container_width=True):
                    st.session_state["suggested_q"] = q
                    st.rerun()
        st.markdown("---")

    # ── Chat history display ──────────────────────────────────────────────
    for i, msg in enumerate(st.session_state["chat_history"]):
        if msg["role"] == "user":
            st.markdown(
                f"<div class='msg-user'>👤 <strong>You</strong><br>{msg['content']}</div>",
                unsafe_allow_html=True,
            )
        else:
            # Assistant message
            with st.container():
                st.markdown("🤖 **Assistant**")
                st.markdown(msg["content"])

                # Sources
                if msg.get("sources"):
                    with st.expander(f"📎 {len(msg['sources'])} source chunks used", expanded=False):
                        for src in msg["sources"]:
                            rel_pct = int(src["relevance"] * 100)
                            rel_bar = "█" * (rel_pct // 10) + "░" * (10 - rel_pct // 10)
                            st.markdown(
                                f"<span class='source-chip'>{src['path']}</span> "
                                f"<small style='color:#555'>lines {src['start_line']}–{src['end_line']} · "
                                f"relevance: {rel_bar} {rel_pct}%</small>",
                                unsafe_allow_html=True,
                            )
                            with st.expander(f"View chunk: {src['path']}", expanded=False):
                                lang = src.get("language", "").lower()
                                st.code(src["content"], language=lang or "text")

                # Follow-up suggestions
                if msg.get("follow_ups"):
                    st.markdown("<small style='color:#555'>Suggested follow-ups:</small>", unsafe_allow_html=True)
                    fu_cols = st.columns(len(msg["follow_ups"]))
                    for j, fu in enumerate(msg["follow_ups"]):
                        with fu_cols[j]:
                            if st.button(fu, key=f"fu_{i}_{j}", use_container_width=True):
                                st.session_state["suggested_q"] = fu
                                st.rerun()

            st.markdown("<hr>", unsafe_allow_html=True)

    # ── Question input ────────────────────────────────────────────────────
    pre_fill = st.session_state.pop("suggested_q", None) or ""

    with st.form("question_form", clear_on_submit=True):
        q_col, btn_col = st.columns([6, 1])
        with q_col:
            question = st.text_input(
                "Ask a question",
                value=pre_fill,
                placeholder="e.g. How does authentication work? What calls the predict() function?",
                label_visibility="collapsed",
            )
        with btn_col:
            submit = st.form_submit_button("Ask →", type="primary", use_container_width=True)

    if submit and question.strip():
        # Add user message to history
        st.session_state["chat_history"].append({
            "role":    "user",
            "content": question.strip(),
        })

        # Stream-style loading
        with st.spinner("🔍 Searching codebase and generating answer..."):
            try:
                result = agent.ask(question.strip())
            except Exception as e:
                st.error(f"Error: {e}")
                st.stop()

        # Add assistant message
        st.session_state["chat_history"].append({
            "role":       "assistant",
            "content":    result["answer"],
            "sources":    result["sources"],
            "follow_ups": result["follow_ups"],
        })

        st.rerun()

    # File tree expander
    if st.session_state.get("file_tree") and st.session_state["file_tree"] != "(loaded from cache)":
        with st.expander("🗂️ Full file tree"):
            st.code(st.session_state["file_tree"], language="text")
