"""SQLite WAL-backed semantic prompt cache using L2-normalized char-trigram embeddings."""
from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import tempfile
import time
from contextlib import contextmanager
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

from pydantic import BaseModel, Field


def normalize_prompt(text: str) -> str:
    """Normalize prompt text to lowercase single-spaced tokens for deterministic hashing."""
    return re.sub(r"\s+", " ", text.strip().lower())


_PARAPHRASE_FILLER = frozenset({"a", "an", "the", "please", "me", "us"})
_NUM_WORDS = {"1": "one", "single": "one", "2": "two", "couple": "two", "3": "three", "4": "four", "5": "five"}


def embed_trigrams(text: str, n: int = 3) -> dict[str, float]:
    """Compute an L2-normalized character-n-gram + word-stem sparse vector."""
    raw_words = re.sub(r"[^a-z0-9]+", " ", normalize_prompt(text)).split()
    folded_words = [_NUM_WORDS.get(w, w) for w in raw_words if w not in _PARAPHRASE_FILLER]
    if not folded_words:
        folded_words = raw_words
    clean = " " + " ".join(folded_words) + " "
    counts: Counter[str] = Counter()
    for word in folded_words:
        counts[f"w:{word}"] += 1.6
    for i in range(max(0, len(clean) - n + 1)):
        counts[clean[i : i + n]] += 1.0
    if not counts:
        return {}
    norm = math.sqrt(sum(v * v for v in counts.values()))
    if norm <= 0.0:
        return {}
    return {k: round(v / norm, 6) for k, v in counts.items()}


def sparse_cosine(a: dict[str, float], b: dict[str, float]) -> float:
    """Compute cosine similarity between two sparse L2-normalized vectors."""
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return min(1.0, sum(val * b.get(k, 0.0) for k, val in a.items()))


class CacheLookupResult(BaseModel):
    hit: bool
    similarity: float = 0.0
    provider_used: str | None = None
    model_used: str | None = None
    response_text: str | None = None
    usage: dict[str, Any] = Field(default_factory=dict)


class CacheStats(BaseModel):
    entries: int
    hits: int
    misses: int
    hit_rate: float
    estimated_cost_saved_usd: float


class SemanticCacheStore:
    """Persistent SQLite WAL semantic cache with TTL expiry and cost telemetry."""

    def __init__(self, db_path: str | Path | None = None, default_ttl_s: float = 3600.0) -> None:
        if db_path is None:
            env_db = os.getenv("LLM_GATEWAY_DB", "").strip()
            db_path = env_db if env_db else Path(tempfile.gettempdir()) / "llm_semantic_cache_gateway.db"
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.default_ttl_s = float(default_ttl_s)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_cache (
                    cache_key TEXT PRIMARY KEY,
                    prompt_norm TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    provider_used TEXT NOT NULL,
                    model_used TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    usage_json TEXT NOT NULL,
                    cost_usd REAL NOT NULL DEFAULT 0.0,
                    created_at REAL NOT NULL,
                    ttl_seconds REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gateway_metrics (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    hits INTEGER NOT NULL DEFAULT 0,
                    misses INTEGER NOT NULL DEFAULT 0,
                    cost_saved_usd REAL NOT NULL DEFAULT 0.0
                )
                """
            )
            conn.execute("INSERT OR IGNORE INTO gateway_metrics (id, hits, misses, cost_saved_usd) VALUES (1, 0, 0, 0.0)")

    def lookup(
        self,
        prompt: str,
        threshold: float = 0.86,
        now: float | None = None,
        record_miss: bool = True,
    ) -> CacheLookupResult:
        """Return best non-expired cached response whose similarity >= threshold."""
        ts = float(now if now is not None else time.time())
        q_vec = embed_trigrams(prompt)
        q_norm = normalize_prompt(prompt)

        best_row: sqlite3.Row | None = None
        best_sim = 0.0

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT cache_key, prompt_norm, vector_json, provider_used, model_used, response_text, usage_json, cost_usd, created_at, ttl_seconds "
                "FROM semantic_cache WHERE (created_at + ttl_seconds) > ? ORDER BY created_at DESC LIMIT 200",
                (ts,),
            ).fetchall()

            for row in rows:
                if row["prompt_norm"] == q_norm:
                    best_row = row
                    best_sim = 1.0
                    break
                vec = json.loads(row["vector_json"])
                sim = sparse_cosine(q_vec, vec)
                if sim > best_sim:
                    best_sim = sim
                    best_row = row

            if best_row is not None and best_sim >= threshold:
                conn.execute(
                    "UPDATE gateway_metrics SET hits = hits + 1, cost_saved_usd = cost_saved_usd + ? WHERE id = 1",
                    (float(best_row["cost_usd"] or 0.0),),
                )
                return CacheLookupResult(
                    hit=True,
                    similarity=round(best_sim, 4),
                    provider_used=str(best_row["provider_used"]),
                    model_used=str(best_row["model_used"]),
                    response_text=str(best_row["response_text"]),
                    usage=json.loads(best_row["usage_json"]),
                )

            if record_miss:
                conn.execute("UPDATE gateway_metrics SET misses = misses + 1 WHERE id = 1")

        return CacheLookupResult(hit=False, similarity=round(best_sim, 4))

    def store(
        self,
        prompt: str,
        provider_used: str,
        model_used: str,
        response_text: str,
        usage: dict[str, Any],
        cost_usd: float,
        ttl_s: float | None = None,
        now: float | None = None,
    ) -> None:
        """Persist a verified provider completion in the semantic cache."""
        ts = float(now if now is not None else time.time())
        norm = normalize_prompt(prompt)
        vec = embed_trigrams(prompt)
        key = f"{hash(norm) & 0xFFFFFFFF:08x}_{int(ts * 1000)}"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO semantic_cache
                    (cache_key, prompt_norm, vector_json, provider_used, model_used, response_text, usage_json, cost_usd, created_at, ttl_seconds)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key,
                    norm,
                    json.dumps(vec),
                    provider_used,
                    model_used,
                    response_text,
                    json.dumps(usage),
                    float(cost_usd),
                    ts,
                    float(ttl_s if ttl_s is not None else self.default_ttl_s),
                ),
            )

    def stats(self, now: float | None = None) -> CacheStats:
        """Return live hit/miss ratio and saved cost counters."""
        ts = float(now if now is not None else time.time())
        with self._connect() as conn:
            cnt = conn.execute(
                "SELECT COUNT(*) FROM semantic_cache WHERE (created_at + ttl_seconds) > ?",
                (ts,),
            ).fetchone()[0]
            m = conn.execute("SELECT hits, misses, cost_saved_usd FROM gateway_metrics WHERE id = 1").fetchone()
        hits = int(m["hits"]) if m else 0
        misses = int(m["misses"]) if m else 0
        total = hits + misses
        return CacheStats(
            entries=int(cnt),
            hits=hits,
            misses=misses,
            hit_rate=round(hits / total, 4) if total else 0.0,
            estimated_cost_saved_usd=round(float(m["cost_saved_usd"]) if m else 0.0, 6),
        )

    def reset(self) -> None:
        """Clear cached entries and reset counters."""
        with self._connect() as conn:
            conn.execute("DELETE FROM semantic_cache")
            conn.execute("UPDATE gateway_metrics SET hits = 0, misses = 0, cost_saved_usd = 0.0 WHERE id = 1")
