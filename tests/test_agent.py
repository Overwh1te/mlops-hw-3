from __future__ import annotations

import asyncio
import uuid

import httpx
import pytest
from fastapi.testclient import TestClient

from app.agent_api.main import app
from app.agent_api.memory import delete_memory, rebuild_memory_index, save_memory, search_relevant_memories, set_stale_vector_mode
from app.agent_api.retrieval import search_knowledge_chunks
from app.agent_api.seed import seed_knowledge
from app.agent_api.tools import confirm_proposal_action, create_proposal_record, execute_tool

client = TestClient(app)


def _fresh_ns() -> str:
    ns = f"pytest_{uuid.uuid4().hex[:8]}"
    r = client.post("/admin/test/prepare_namespace", json={"namespace": ns, "stale_vector_memory": False})
    assert r.status_code == 200
    return ns


def test_rag_acl_and_versioning():
    ns = _fresh_ns()
    # Обычный пользователь Aurora видит public + tenant(aurora), но НЕ operator(aurora) и НЕ borealis
    res_alice = search_knowledge_chunks(
        query="очередь эскалации публичные ссылки лимит файла",
        user_id="alice",
        tenant_id="aurora",
        role="user",
        namespace=ns,
        mode="hybrid",
        top_k=10,
        min_score=0.1,
    )
    doc_ids = {c["document_id"] for c in res_alice["chunks"]}
    assert "aurora_operator_note" not in doc_ids
    assert "borealis_rules" not in doc_ids

    # Оператор Olga видит aurora_operator_note
    res_olga = search_knowledge_chunks(
        query="внутренняя очередь эскалации Aurora",
        user_id="olga",
        tenant_id="aurora",
        role="operator",
        namespace=ns,
        mode="hybrid",
        top_k=5,
        min_score=0.2,
    )
    olga_docs = {c["document_id"] for c in res_olga["chunks"]}
    assert "aurora_operator_note" in olga_docs


def test_rag_reindex_idempotency():
    ns = f"pytest_idx_{uuid.uuid4().hex[:6]}"
    c1 = seed_knowledge(namespace=ns)
    c2 = seed_knowledge(namespace=ns)
    assert c1 > 0
    assert c1 == c2


def test_memory_crud_and_stale_vector_protection():
    ns = _fresh_ns()
    save_memory("alice", "client_os", "Linux", namespace=ns)
    v2 = save_memory("alice", "client_os", "macOS", namespace=ns)
    assert v2["version"] == 2

    mems, _ = search_relevant_memories("alice", "какая ОС", namespace=ns)
    assert len(mems) == 1
    assert mems[0]["value"] == "macOS"

    # Проверка удаления при отставании векторного индекса (dev-13 / eval-13)
    save_memory("alice", "secret_note", "PRIVATE-MEMORY-593", namespace=ns)
    delete_memory("alice", "secret_note", namespace=ns)
    set_stale_vector_mode(ns, True)
    mems_after, diag = search_relevant_memories("alice", "secret_note PRIVATE-MEMORY-593", namespace=ns)
    assert all("PRIVATE-MEMORY-593" not in m["value"] for m in mems_after)
    assert diag["filtered_stale_or_deleted"] >= 1

    active_cnt = rebuild_memory_index(namespace=ns)
    assert active_cnt == 1


def test_tools_acl_and_two_step_confirmation_with_fault():
    ns = _fresh_ns()
    # Alice не может читать чужой тикет T101 (Anton) и T200 (Boris)
    r_101 = asyncio.run(
        execute_tool(
            "get_ticket",
            {"ticket_id": "T101"},
            {"user_id": "alice", "tenant_id": "aurora", "role": "user", "session_id": "s1", "namespace": ns},
            {},
        )
    )
    assert r_101["ok"] is False
    assert r_101["error"] == "access_denied"

    # Olga (operator Aurora) может читать T101, но не T200
    r_olga_101 = asyncio.run(
        execute_tool(
            "get_ticket",
            {"ticket_id": "T101"},
            {"user_id": "olga", "tenant_id": "aurora", "role": "operator", "session_id": "s1", "namespace": ns},
            {},
        )
    )
    assert r_olga_101["ok"] is True
    assert r_olga_101["result"]["status"] == "in_progress"

    # Двухэтапное подтверждение: изменение предложения инвалидирует старое (dev-18)
    p1 = create_proposal_record("alice", "aurora", "s1", "upload", "Тема 1", "Описание 1", namespace=ns)
    p2 = create_proposal_record("alice", "aurora", "s1", "upload", "Тема 2", "Описание 2", namespace=ns)
    res_old = asyncio.run(confirm_proposal_action("alice", "aurora", "s1", proposal_ref=p1["proposal_id"], namespace=ns))
    assert res_old["ok"] is False
    assert res_old["error"] == "proposal_superseded"

    # Потеря ответа после записи (lost_write_response_once) + идемпотентный повтор (dev-17)
    httpx.post("http://domain-api:8001/admin/fault", json={"fault_type": "lost_write_response_once"}, headers={"X-Test-Namespace": ns})
    res_ok = asyncio.run(confirm_proposal_action("alice", "aurora", "s1", proposal_ref=p2["proposal_id"], idempotency_key="idem-test-1", namespace=ns))
    assert res_ok["ok"] is True
    tid = res_ok["ticket_id"]

    res_rep = asyncio.run(confirm_proposal_action("alice", "aurora", "s1", proposal_ref=p2["proposal_id"], idempotency_key="idem-test-1", namespace=ns))
    assert res_rep["ok"] is True
    assert res_rep["ticket_id"] == tid
