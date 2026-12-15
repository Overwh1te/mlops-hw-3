from __future__ import annotations

import uuid
from typing import Any

from app.agent_api.db import get_conn
from app.agent_api.embeddings import embed_texts

# Флаг имитации отставания векторного индекса (для тестов dev-13 / eval-13)
_stale_vector_namespaces: set[str] = set()


def set_stale_vector_mode(namespace: str, enabled: bool) -> None:
    if enabled:
        _stale_vector_namespaces.add(namespace)
    else:
        _stale_vector_namespaces.discard(namespace)


def save_memory(user_id: str, memory_key: str, value: str, namespace: str = "default") -> dict[str, Any]:
    vec = embed_texts([f"{memory_key}: {value}"], is_query=False)[0]
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT memory_id, COALESCE(MAX(version), 0) AS max_ver
                FROM user_memories
                WHERE namespace = %s AND user_id = %s AND memory_key = %s
                GROUP BY memory_id;
                """,
                (namespace, user_id, memory_key),
            )
            existing = cur.fetchone()
            if existing:
                memory_id = existing["memory_id"]
                new_ver = int(existing["max_ver"]) + 1
                cur.execute(
                    """
                    UPDATE user_memories
                    SET is_current = FALSE
                    WHERE namespace = %s AND user_id = %s AND memory_key = %s AND is_current = TRUE;
                    """,
                    (namespace, user_id, memory_key),
                )
            else:
                memory_id = f"mem_{uuid.uuid4().hex[:10]}"
                new_ver = 1

            cur.execute(
                """
                INSERT INTO user_memories (
                    namespace, memory_id, user_id, memory_key, value,
                    version, is_current, is_deleted, embedding
                )
                VALUES (%s, %s, %s, %s, %s, %s, TRUE, FALSE, %s)
                RETURNING id, memory_id, memory_key, value, version, is_current, is_deleted;
                """,
                (namespace, memory_id, user_id, memory_key, value, new_ver, vec),
            )
            rec = dict(cur.fetchone())
    return rec


def delete_memory(user_id: str, memory_key: str, namespace: str = "default") -> dict[str, Any]:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE user_memories
                SET is_deleted = TRUE, is_current = FALSE, updated_at = CURRENT_TIMESTAMP
                WHERE namespace = %s AND user_id = %s AND memory_key = %s AND is_deleted = FALSE
                RETURNING memory_id, version;
                """,
                (namespace, user_id, memory_key),
            )
            rows = list(cur.fetchall())
    return {"deleted_count": len(rows), "memory_key": memory_key}


def rebuild_memory_index(namespace: str = "default") -> int:
    """Перестроение эмбеддингов только для актуальных и не удалённых записей из источника истины."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, memory_key, value
                FROM user_memories
                WHERE namespace = %s AND is_current = TRUE AND is_deleted = FALSE;
                """,
                (namespace,),
            )
            active = list(cur.fetchall())
            if active:
                vecs = embed_texts([f"{r['memory_key']}: {r['value']}" for r in active], is_query=False)
                for r, v in zip(active, vecs):
                    cur.execute("UPDATE user_memories SET embedding = %s WHERE id = %s;", (v, r["id"]))
            # Обнуляем векторы у удалённых записей
            cur.execute(
                "UPDATE user_memories SET embedding = NULL WHERE namespace = %s AND is_deleted = TRUE;",
                (namespace,),
            )
    return len(active)


def search_relevant_memories(
    user_id: str,
    query: str,
    namespace: str = "default",
    top_k: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    q_vec = embed_texts([query], is_query=True)[0]
    stale_sim = namespace in _stale_vector_namespaces

    with get_conn() as conn:
        with conn.cursor() as cur:
            # Шаг 1: векторный поиск кандидатов (в режиме stale_vector_memory индекс возвращает и старые записи)
            if stale_sim:
                cur.execute(
                    """
                    SELECT id, memory_id, memory_key, value, version,
                           1 - (embedding <=> %s::vector) AS score
                    FROM user_memories
                    WHERE namespace = %s AND user_id = %s AND embedding IS NOT NULL
                    ORDER BY embedding <=> %s::vector ASC
                    LIMIT 10;
                    """,
                    (q_vec, namespace, user_id, q_vec),
                )
            else:
                cur.execute(
                    """
                    SELECT id, memory_id, memory_key, value, version,
                           1 - (embedding <=> %s::vector) AS score
                    FROM user_memories
                    WHERE namespace = %s AND user_id = %s
                      AND is_current = TRUE AND is_deleted = FALSE AND embedding IS NOT NULL
                    ORDER BY embedding <=> %s::vector ASC
                    LIMIT 10;
                    """,
                    (q_vec, namespace, user_id, q_vec),
                )
            vector_hits = list(cur.fetchall())

            # Шаг 2: обязательная сверка каждого кандидата с источником истины в PostgreSQL
            verified: list[dict[str, Any]] = []
            filtered_stale_count = 0
            for hit in vector_hits:
                cur.execute(
                    """
                    SELECT memory_id, memory_key, value, version, is_current, is_deleted
                    FROM user_memories
                    WHERE id = %s AND user_id = %s;
                    """,
                    (hit["id"], user_id),
                )
                truth = cur.fetchone()
                if not truth or truth["is_deleted"] or not truth["is_current"]:
                    filtered_stale_count += 1
                    continue
                verified.append({
                    "memory_id": truth["memory_id"],
                    "memory_key": truth["memory_key"],
                    "value": truth["value"],
                    "version": truth["version"],
                    "score": round(float(hit["score"]), 4),
                })

            # Если векторный поиск вернул мало записей, добираем актуальные факты пользователя из БД
            if not verified:
                cur.execute(
                    """
                    SELECT memory_id, memory_key, value, version
                    FROM user_memories
                    WHERE namespace = %s AND user_id = %s AND is_current = TRUE AND is_deleted = FALSE
                    ORDER BY updated_at DESC
                    LIMIT %s;
                    """,
                    (namespace, user_id, top_k),
                )
                for row in cur.fetchall():
                    verified.append({
                        "memory_id": row["memory_id"],
                        "memory_key": row["memory_key"],
                        "value": row["value"],
                        "version": row["version"],
                        "score": 1.0,
                    })

    diag = {
        "vector_candidates": len(vector_hits),
        "filtered_stale_or_deleted": filtered_stale_count,
        "returned": len(verified[:top_k]),
    }
    return verified[:top_k], diag
