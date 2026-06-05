"""
GitHub fetcher.
Uses the GitHub REST API (no git clone needed) to walk the file tree
and pull file contents. Respects rate limits, skips binaries.
"""

from __future__ import annotations
import os, base64, time, re
from dataclasses import dataclass
import requests
from tenacity import retry, stop_after_attempt, wait_exponential
from dotenv import load_dotenv

load_dotenv()

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")

# File extensions we care about — skip binaries, images, lock files
ALLOWED_EXTENSIONS = {
    # Code
    ".py", ".js", ".ts", ".jsx", ".tsx", ".go", ".rs", ".java",
    ".c", ".cpp", ".h", ".hpp", ".cs", ".rb", ".php", ".swift",
    ".kt", ".scala", ".r", ".jl", ".lua", ".ex", ".exs", ".clj",
    # Web
    ".html", ".css", ".scss", ".sass", ".vue", ".svelte",
    # Data / config
    ".json", ".yaml", ".yml", ".toml", ".ini", ".env.example",
    ".xml", ".graphql", ".proto",
    # Docs
    ".md", ".mdx", ".rst", ".txt",
    # Shell
    ".sh", ".bash", ".zsh", ".fish", ".ps1",
    # DB
    ".sql",
}

SKIP_DIRS = {
    "node_modules", ".git", "__pycache__", ".venv", "venv",
    "env", "dist", "build", ".next", ".nuxt", "coverage",
    ".pytest_cache", ".mypy_cache", "vendor", "target",
}

MAX_FILE_SIZE_BYTES = 100_000   # skip files > 100KB
MAX_FILES           = 300       # index at most 300 files per repo


@dataclass
class RepoFile:
    path:     str
    content:  str
    language: str   # inferred from extension
    size:     int


def _headers() -> dict:
    h = {"Accept": "application/vnd.github.v3+json"}
    if GITHUB_TOKEN:
        h["Authorization"] = f"token {GITHUB_TOKEN}"
    return h


def parse_github_url(url: str) -> tuple[str, str]:
    """
    Extract (owner, repo) from any GitHub URL format.
    e.g. https://github.com/owner/repo  or  owner/repo
    """
    url = url.strip().rstrip("/")
    # Full URL
    m = re.match(r"https?://github\.com/([^/]+)/([^/]+)", url)
    if m:
        return m.group(1), m.group(2).replace(".git", "")
    # Short form owner/repo
    m = re.match(r"([^/]+)/([^/]+)", url)
    if m:
        return m.group(1), m.group(2)
    raise ValueError(f"Cannot parse GitHub URL: {url}")


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=6))
def _api_get(url: str) -> dict | list:
    resp = requests.get(url, headers=_headers(), timeout=15)
    if resp.status_code == 403:
        # Rate limited
        reset = int(resp.headers.get("X-RateLimit-Reset", time.time() + 60))
        wait  = max(reset - time.time(), 1)
        raise RuntimeError(f"GitHub rate limited. Resets in {int(wait)}s. Add GITHUB_TOKEN to .env for higher limits.")
    resp.raise_for_status()
    return resp.json()


def get_repo_metadata(owner: str, repo: str) -> dict:
    """Return basic repo info — name, description, language, stars, topics."""
    data = _api_get(f"https://api.github.com/repos/{owner}/{repo}")
    return {
        "full_name":    data.get("full_name", f"{owner}/{repo}"),
        "description":  data.get("description") or "No description provided.",
        "language":     data.get("language") or "Unknown",
        "stars":        data.get("stargazers_count", 0),
        "forks":        data.get("forks_count", 0),
        "topics":       data.get("topics", []),
        "default_branch": data.get("default_branch", "main"),
        "url":          data.get("html_url", ""),
    }


def _ext_to_language(ext: str) -> str:
    mapping = {
        ".py": "Python", ".js": "JavaScript", ".ts": "TypeScript",
        ".jsx": "React", ".tsx": "React/TS", ".go": "Go",
        ".rs": "Rust", ".java": "Java", ".c": "C", ".cpp": "C++",
        ".cs": "C#", ".rb": "Ruby", ".php": "PHP", ".swift": "Swift",
        ".kt": "Kotlin", ".md": "Markdown", ".yaml": "YAML",
        ".yml": "YAML", ".json": "JSON", ".toml": "TOML",
        ".sql": "SQL", ".sh": "Shell", ".html": "HTML", ".css": "CSS",
        ".vue": "Vue", ".svelte": "Svelte",
    }
    return mapping.get(ext, "Text")


def fetch_repo_files(
    owner: str,
    repo: str,
    branch: str = "main",
    on_progress: callable | None = None,
) -> list[RepoFile]:
    """
    Walk the repo tree and fetch all relevant file contents.
    Returns list of RepoFile objects.
    on_progress(current, total, path) called for UI updates.
    """
    # Get the full recursive tree
    tree_url = f"https://api.github.com/repos/{owner}/{repo}/git/trees/{branch}?recursive=1"
    try:
        tree_data = _api_get(tree_url)
    except Exception:
        # Try 'master' if 'main' fails
        tree_url = f"https://api.github.com/repos/{owner}/{repo}/git/trees/master?recursive=1"
        tree_data = _api_get(tree_url)

    all_items = tree_data.get("tree", [])

    # Filter to files we want
    candidates = []
    for item in all_items:
        if item.get("type") != "blob":
            continue
        path = item.get("path", "")
        # Skip dirs
        parts = path.split("/")
        if any(p in SKIP_DIRS for p in parts):
            continue
        # Check extension
        ext = os.path.splitext(path)[1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            continue
        # Skip large files
        if item.get("size", 0) > MAX_FILE_SIZE_BYTES:
            continue
        candidates.append(path)

    candidates = candidates[:MAX_FILES]
    files: list[RepoFile] = []

    for i, path in enumerate(candidates):
        if on_progress:
            on_progress(i + 1, len(candidates), path)

        try:
            content_url = f"https://api.github.com/repos/{owner}/{repo}/contents/{path}"
            data = _api_get(content_url)
            if isinstance(data, list):
                continue   # directory
            encoded = data.get("content", "")
            if not encoded:
                continue
            raw = base64.b64decode(encoded).decode("utf-8", errors="replace")
            ext = os.path.splitext(path)[1].lower()
            files.append(RepoFile(
                path=path,
                content=raw,
                language=_ext_to_language(ext),
                size=len(raw),
            ))
        except Exception:
            continue   # skip files that fail

    return files


def build_file_tree_string(files: list[RepoFile]) -> str:
    """Return a readable directory tree string for the LLM."""
    paths = sorted(f.path for f in files)
    lines = []
    for path in paths:
        depth = path.count("/")
        name  = path.split("/")[-1]
        lines.append("  " * depth + ("└─ " if depth > 0 else "") + name)
    return "\n".join(lines)
