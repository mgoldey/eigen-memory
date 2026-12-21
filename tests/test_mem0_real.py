"""The plugin against the real mem0 library (skipped unless `uv sync --extra mem0`).

Only the models are faked: mem0's own Memory, local Qdrant vector store,
metadata filtering, raw (infer=False) adds, updates and expiry are real, so
this catches drift between the plugin and mem0's actual API.
"""

import os

import pytest

pytest.importorskip("mem0")
pytest.importorskip("qdrant_client")

from test_mem0_plugin import _Embedder, _LLM, _stream, DIM  # noqa: E402

from src.eigen_memory_agent.mem0_plugin import EigenMemory  # noqa: E402


@pytest.fixture
def mem(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "unused")  # default embedder ctor
    monkeypatch.setenv("MEM0_TELEMETRY", "False")
    from mem0 import Memory
    m = Memory.from_config({
        "vector_store": {"provider": "qdrant", "config": {
            "path": str(tmp_path / "qdrant"), "on_disk": False,
            "collection_name": "eigen_test", "embedding_model_dims": DIM}},
        "history_db_path": str(tmp_path / "history.db"),
    })
    m.embedding_model, m.llm = _Embedder(), _LLM()
    return m


def test_rule_shift_round_trip_through_real_mem0(mem):
    eigen = EigenMemory(mem, user_id="u", labels=["FILE", "ESCALATE"])
    rule = "RULE: reports -> ESCALATE, requests -> FILE"
    assert _stream(eigen) == [rule]

    # A plain mem0 search finds the axiom like any other memory.
    hits = mem.search("report printer",
                      filters={"user_id": "u", "eigen_kind": "axiom"})["results"]
    assert [h["memory"] for h in hits] == [rule]
    assert rule in eigen.context("report #999: printer on floor 3")

    # Retirement hides it from search/get_all but keeps the row.
    (axiom_id, _), = eigen.store.active()
    eigen.store.retire(axiom_id)
    assert eigen.axioms() == []
    kept = mem.get_all(filters={"user_id": "u", "eigen_kind": "axiom"},
                       show_expired=True)["results"]
    assert len(kept) == 1 and kept[0]["metadata"]["retired"] is True
