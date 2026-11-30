"""The mem0 companion layer (src/eigen_memory_agent/mem0_plugin.py).

FakeMem0 mirrors the parts of mem0 2.2's ``Memory`` the plugin touches, with
the same return shapes ({"results": [...]}, metadata promoted under
"metadata", expired rows hidden from get_all/search). The real library is
exercised separately in test_mem0_real.py when mem0ai is installed.
"""

import datetime as dt
import hashlib
import uuid

import numpy as np
import pytest

from src.eigen_memory_agent.mem0_plugin import EigenMemory, Mem0AxiomStore, KIND

DIM = 32


def _embed(text):
    """Deterministic embedding: a topic axis plus hashed noise, so 'report'
    and 'request' inputs separate along one direction (C1 holds)."""
    seed = int(hashlib.md5(text.encode()).hexdigest()[:8], 16)
    v = np.random.default_rng(seed).standard_normal(DIM) * 0.3
    v[0] += 2.0 if "report" in text else -2.0
    return v.tolist()


class _Embedder:
    def embed(self, text, memory_action=None):
        return _embed(text)


class _LLM:
    """Crystallizes 'reports -> ESCALATE'; validates by applying that rule."""

    def __init__(self):
        self.calls = 0

    def generate_response(self, messages, **kw):
        self.calls += 1
        content = messages[-1]["content"]
        if content.rstrip().endswith("Answer:"):
            x = content.rsplit("Input:", 1)[1]
            return "ESCALATE" if "report" in x else "FILE"
        return "<thought>side A are reports</thought>\nRULE: reports -> ESCALATE, requests -> FILE"


class FakeMem0:
    def __init__(self):
        self.rows = {}
        self.embedding_model = _Embedder()
        self.llm = _LLM()

    def _visible(self, filters):
        today = dt.date.today()
        for r in self.rows.values():
            md = r["metadata"]
            exp = md.get("expiration_date")
            if exp and dt.date.fromisoformat(exp) < today:
                continue
            if all(r["scope"].get(k) == v if k in ("user_id", "agent_id", "run_id")
                   else md.get(k) == v for k, v in filters.items()):
                yield r

    def add(self, messages, *, user_id=None, agent_id=None, run_id=None,
            metadata=None, infer=True, **kw):
        assert infer is False, "the plugin must never run mem0's fact extraction"
        mid = str(uuid.uuid4())
        scope = {k: v for k, v in (("user_id", user_id), ("agent_id", agent_id),
                                   ("run_id", run_id)) if v}
        assert scope, "mem0 requires a scope"
        self.rows[mid] = {"id": mid, "memory": messages, "scope": scope,
                          "metadata": dict(metadata or {}),
                          "vec": np.array(_embed(messages))}
        return {"results": [{"id": mid, "memory": messages, "event": "ADD"}]}

    def get_all(self, *, filters=None, top_k=20, **kw):
        return {"results": [{"id": r["id"], "memory": r["memory"],
                             "metadata": dict(r["metadata"])}
                            for r in list(self._visible(filters))[:top_k]]}

    def search(self, query, *, top_k=20, filters=None, threshold=0.1, **kw):
        q = np.array(_embed(query))
        rows = list(self._visible(filters))
        rows.sort(key=lambda r: -float(q @ r["vec"]))
        return {"results": [{"id": r["id"], "memory": r["memory"],
                             "metadata": dict(r["metadata"])} for r in rows[:top_k]]}

    def update(self, memory_id, text=None, metadata=None, expiration_date=None):
        md = self.rows[memory_id]["metadata"]
        md.update(metadata or {})
        if expiration_date is not None:
            md["expiration_date"] = expiration_date
        return {"message": "Memory updated successfully!"}


def test_scope_is_required():
    with pytest.raises(ValueError):
        EigenMemory(FakeMem0())


def test_store_contract_and_retirement_hides_but_keeps():
    mem = FakeMem0()
    store = Mem0AxiomStore(mem, {"user_id": "u"})
    a = store.insert("RULE: a", np.ones(DIM) / np.sqrt(DIM), 2.0)
    b = store.insert("RULE: b", np.eye(DIM)[1], 1.0)
    assert {t for _, t in store.active()} == {"RULE: a", "RULE: b"}
    assert len(store.injectable()) == 2

    store.retire(a)
    assert [t for _, t in store.active()] == ["RULE: b"]
    # Kept as the audit record, flagged, and expired so mem0 hides it.
    assert mem.rows[a]["metadata"]["retired"] is True
    assert mem.rows[a]["metadata"]["expiration_date"] < dt.date.today().isoformat()


def test_axioms_are_scoped_per_user():
    mem = FakeMem0()
    Mem0AxiomStore(mem, {"user_id": "alice"}).insert("RULE: a", np.ones(DIM), 1.0)
    assert Mem0AxiomStore(mem, {"user_id": "bob"}).active() == []


def _stream(eigen, n_pre=60, n_post=80, seed=0):
    """Pre-change: reports -> FILE. Post-change: reports -> ESCALATE (a new
    label), while the agent keeps predicting the old rule.

    80 post-change trials, not 60: shift_v4 waits 40 post-change trials before
    writing and needs two consecutive stable checks, so a 60-trial tail leaves
    a single eligible check -- the same starvation that kept two of the five
    Rule-Shift seeds silent."""
    rng = np.random.default_rng(seed)
    written = []
    for i in range(n_pre + n_post):
        kind = "report" if rng.random() < 0.5 else "request"
        x = f"{kind} #{i}: printer on floor {rng.integers(1, 9)}"
        actual = "ESCALATE" if (i >= n_pre and kind == "report") else "FILE"
        written += eigen.record(x, prediction="FILE", actual=actual)
    return written


def test_rule_shift_writes_validated_axiom_into_mem0():
    mem = FakeMem0()
    eigen = EigenMemory(mem, user_id="u", labels=["FILE", "ESCALATE"])
    written = _stream(eigen)

    assert written == ["RULE: reports -> ESCALATE, requests -> FILE"]
    axioms = [r for r in mem.rows.values() if r["metadata"].get(KIND) == "axiom"]
    assert len(axioms) == 1 and axioms[0]["scope"] == {"user_id": "u"}
    assert eigen.kernel.outcome_change_reason == "unseen label 'ESCALATE'"
    # Episodes went in as raw mem0 memories too.
    assert sum(r["metadata"].get(KIND) == "episode" for r in mem.rows.values()) == 140

    # The rule is now served for prompts, next to retrieved episodes.
    ctx = eigen.context("report #999: printer on floor 3")
    assert "Similar past events:" in ctx
    assert "RULE: reports -> ESCALATE" in ctx
    assert eigen.axioms() == written


def test_no_change_no_axiom():
    """A stable stream must write nothing: the gate stays shut."""
    mem = FakeMem0()
    eigen = EigenMemory(mem, user_id="u", labels=["FILE", "ESCALATE"])
    rng = np.random.default_rng(1)
    for i in range(120):
        kind = "report" if rng.random() < 0.5 else "request"
        ok = rng.random() < 0.8
        eigen.record(f"{kind} #{i}", prediction="FILE" if ok else "ESCALATE",
                     actual="FILE")
    assert eigen.axioms() == []
    assert mem.llm.calls == 0


def test_raw_prediction_is_parsed_to_a_label():
    mem = FakeMem0()
    eigen = EigenMemory(mem, user_id="u", labels=["FILE", "ESCALATE"])
    eigen.record("request #1", prediction="<thought>hmm</thought>\nFILE",
                 actual="FILE")
    ep = next(iter(mem.rows.values()))["metadata"]
    assert ep["prediction"] == "FILE" and ep["was_correct"] is True
