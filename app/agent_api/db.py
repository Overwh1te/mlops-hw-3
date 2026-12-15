from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Iterator

import psycopg2
from pgvector.psycopg2 import register_vector
from psycopg2.extras import RealDictCursor

PG_CONFIG = {
    "host": os.getenv("POSTGRES_HOST", "postgres"),
    "port": int(os.getenv("POSTGRES_PORT", "5432")),
    "dbname": os.getenv("POSTGRES_DB", "nimbus_agent"),
    "user": os.getenv("POSTGRES_USER", "nimbus"),
    "password": os.getenv("POSTGRES_PASSWORD", "nimbus_secret_2026"),
}

SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS knowledge_chunks (
    id SERIAL PRIMARY KEY,
    namespace VARCHAR(64) NOT NULL DEFAULT 'default',
    document_id VARCHAR(128) NOT NULL,
    version INTEGER NOT NULL,
    chunk_id VARCHAR(160) NOT NULL,
    title TEXT NOT NULL,
    chunk_text TEXT NOT NULL,
    full_text TEXT NOT NULL,
    scope VARCHAR(32) NOT NULL,
    tenant_id VARCHAR(64),
    status VARCHAR(32) NOT NULL,
    index_version VARCHAR(64) NOT NULL,
    has_injection BOOLEAN NOT NULL DEFAULT FALSE,
    embedding vector(384) NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uq_chunk_ns_ver UNIQUE (namespace, document_id, version, chunk_id)
);

CREATE TABLE IF NOT EXISTS conversations (
    id SERIAL PRIMARY KEY,
    namespace VARCHAR(64) NOT NULL DEFAULT 'default',
    session_id VARCHAR(128) NOT NULL,
    user_id VARCHAR(64) NOT NULL,
    tenant_id VARCHAR(64) NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uq_conv_ns_user_sess UNIQUE (namespace, user_id, session_id)
);

CREATE TABLE IF NOT EXISTS messages (
    id SERIAL PRIMARY KEY,
    namespace VARCHAR(64) NOT NULL DEFAULT 'default',
    session_id VARCHAR(128) NOT NULL,
    user_id VARCHAR(64) NOT NULL,
    role VARCHAR(32) NOT NULL,
    content TEXT NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'completed',
    request_id VARCHAR(128),
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS user_memories (
    id SERIAL PRIMARY KEY,
    namespace VARCHAR(64) NOT NULL DEFAULT 'default',
    memory_id VARCHAR(128) NOT NULL,
    user_id VARCHAR(64) NOT NULL,
    memory_key VARCHAR(128) NOT NULL,
    value TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    is_current BOOLEAN NOT NULL DEFAULT TRUE,
    is_deleted BOOLEAN NOT NULL DEFAULT FALSE,
    embedding vector(384),
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS ticket_proposals (
    proposal_id VARCHAR(64) PRIMARY KEY,
    namespace VARCHAR(64) NOT NULL DEFAULT 'default',
    user_id VARCHAR(64) NOT NULL,
    tenant_id VARCHAR(64) NOT NULL,
    session_id VARCHAR(128) NOT NULL,
    service_id VARCHAR(64) NOT NULL,
    subject TEXT NOT NULL,
    description TEXT NOT NULL,
    priority VARCHAR(16) NOT NULL DEFAULT 'P2',
    status VARCHAR(32) NOT NULL DEFAULT 'pending',
    ticket_id VARCHAR(64),
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS request_traces (
    request_id VARCHAR(128) PRIMARY KEY,
    namespace VARCHAR(64) NOT NULL DEFAULT 'default',
    user_id VARCHAR(64) NOT NULL,
    tenant_id VARCHAR(64) NOT NULL,
    session_id VARCHAR(128) NOT NULL,
    config_version VARCHAR(64) NOT NULL,
    prompt_version VARCHAR(64) NOT NULL,
    index_version VARCHAR(64) NOT NULL,
    status VARCHAR(32) NOT NULL,
    ttft_ms DOUBLE PRECISION,
    total_ms DOUBLE PRECISION,
    llm_calls INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    trace_json JSONB NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS request_idempotency (
    namespace VARCHAR(64) NOT NULL DEFAULT 'default',
    user_id VARCHAR(64) NOT NULL,
    idempotency_key VARCHAR(128) NOT NULL,
    request_hash VARCHAR(64) NOT NULL,
    response_json JSONB NOT NULL,
    PRIMARY KEY (namespace, user_id, idempotency_key)
);
"""


def init_db() -> None:
    with psycopg2.connect(**PG_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute(SCHEMA_SQL)
        conn.commit()


@contextmanager
def get_conn() -> Iterator[psycopg2.extensions.connection]:
    conn = psycopg2.connect(**PG_CONFIG, cursor_factory=RealDictCursor)
    register_vector(conn)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
