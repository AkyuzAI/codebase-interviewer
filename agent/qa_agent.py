"""
QA Agent — the brain.
Retrieves relevant code chunks from the vector store,
then uses GPT-4o to answer the question with citations.
"""

from __future__ import annotations
import json, os
from openai import OpenAI
from dotenv import load_dotenv

from utils.vector_store import CodebaseIndex
from agent.prompts import QA_SYSTEM, QA_USER, FOLLOWUP_SYSTEM, TITLE_SYSTEM

load_dotenv()

MODEL = "gpt-4o"


class CodebaseQAAgent:

    def __init__(self, index: CodebaseIndex, repo_name: str, file_tree: str):
        self.client    = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.index     = index
        self.repo_name = repo_name
        self.file_tree = file_tree
        self.history: list[dict] = []   # full conversation for multi-turn

    def ask(self, question: str) -> dict:
        """
        Answer a question about the codebase.
        Returns {answer, sources, follow_ups}.
        """
        # 1. Retrieve relevant chunks
        chunks = self.index.query(question, top_k=8)

        if not chunks:
            return {
                "answer":     "No relevant code found. Try rephrasing or check that the repo is indexed.",
                "sources":    [],
                "follow_ups": [],
                "chunks":     [],
            }

        # 2. Format chunks for the prompt
        chunks_text = _format_chunks(chunks)

        # 3. Build messages (multi-turn aware)
        user_msg = QA_USER.format(
            repo      = self.repo_name,
            chunks    = chunks_text,
            file_tree = self.file_tree[:3000],   # trim tree if massive
            question  = question,
        )

        messages = [
            {"role": "system", "content": QA_SYSTEM},
            *self.history[-6:],   # last 3 turns for context
            {"role": "user", "content": user_msg},
        ]

        # 4. Get answer
        response = self.client.chat.completions.create(
            model       = MODEL,
            messages    = messages,
            temperature = 0.2,
        )
        answer = response.choices[0].message.content

        # 5. Store in history
        self.history.append({"role": "user",      "content": question})
        self.history.append({"role": "assistant",  "content": answer})

        # 6. Generate follow-up suggestions (non-blocking, best effort)
        follow_ups = self._suggest_followups(question, answer)

        return {
            "answer":     answer,
            "sources":    chunks,
            "follow_ups": follow_ups,
            "chunks":     chunks,
        }

    def _suggest_followups(self, question: str, answer: str) -> list[str]:
        try:
            resp = self.client.chat.completions.create(
                model    = MODEL,
                messages = [
                    {"role": "system", "content": FOLLOWUP_SYSTEM},
                    {"role": "user",   "content": f"Question: {question}\nAnswer summary: {answer[:500]}"},
                ],
                temperature = 0.7,
                max_tokens  = 200,
            )
            raw = resp.choices[0].message.content.strip()
            return json.loads(raw)
        except Exception:
            return []

    def generate_title(self, question: str) -> str:
        try:
            resp = self.client.chat.completions.create(
                model    = MODEL,
                messages = [
                    {"role": "system", "content": TITLE_SYSTEM},
                    {"role": "user",   "content": question},
                ],
                max_tokens  = 20,
                temperature = 0.3,
            )
            return resp.choices[0].message.content.strip()
        except Exception:
            return question[:40]

    def clear_history(self):
        self.history = []


def _format_chunks(chunks: list[dict]) -> str:
    """Format retrieved chunks into a readable block for the LLM."""
    parts = []
    for i, c in enumerate(chunks, 1):
        relevance_bar = "█" * int(c["relevance"] * 10)
        parts.append(
            f"--- Chunk {i} | {c['path']} (lines {c['start_line']}–{c['end_line']}) "
            f"| relevance: {c['relevance']:.2f} {relevance_bar} ---\n"
            f"{c['content']}"
        )
    return "\n\n".join(parts)
