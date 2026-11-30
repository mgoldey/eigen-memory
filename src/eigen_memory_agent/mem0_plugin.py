"""Eigen-memory as a companion layer for mem0.

mem0 (``pip install mem0ai``) stores and retrieves *facts*. It has no notion of
whether the agent was right, so it cannot notice that the agent keeps getting
one kind of input wrong. Eigen-memory adds exactly that: feed it outcomes, and
when the failures develop structure it writes a short English rule (an
"axiom"), validates it against recent trials, stores it **as an ordinary mem0
memory**, and retires it when it stops holding.

mem0 has no third-party plugin registry (its providers are registered in
internal factories), so this is a wrapper that takes a ``mem0.Memory`` and
borrows its embedder, LLM and vector store::

    from mem0 import Memory
    from eigen_memory_agent.mem0_plugin import EigenMemory

    mem = Memory.from_config({...})            # any mem0 configuration
    eigen = EigenMemory(mem, user_id="alice", labels=["BUG", "FEATURE", "QUESTION"])

    ctx = eigen.context(ticket_text)           # episodes + live axioms, for the prompt
    pred = my_llm(ctx, ticket_text)
    new_axioms = eigen.record(ticket_text, prediction=pred, actual=true_label)

Where things live in mem0 (all scoped by user_id / agent_id / run_id):

- **episodes**: raw memories, ``metadata={"eigen_kind": "episode", ...}``
- **axioms**: raw memories, ``metadata={"eigen_kind": "axiom",
  "eigen_direction": <json list>, "strength": float, "retired": bool}``.
  A plain ``mem.search(...)`` therefore surfaces live axioms alongside facts.
  Retiring sets ``retired`` and an expiration date of yesterday, so mem0 hides
  the row from search/get_all by default but keeps it as the audit record.

Scope of the current kernel (be honest about it):

- Outcomes are **labels** compared by equality: classification, routing,
  triage. Validation asks the LLM to apply a rule and answer with one label.
  Free-text outcomes need a pluggable judge; not implemented yet.
- The caller supplies ground truth. Eigen-memory learns nothing without it.
- Kernel state (contrast buffers, change detector) is in-process; axioms
  persist in mem0, the evidence that produced them does not.
"""

from __future__ import annotations

import datetime as _dt
import json
from typing import Any, Optional

import numpy as np

from .memory_kernel import EigenMemoryKernel, KernelConfig
from .parsing import clean_prediction

KIND = "eigen_kind"


def _results(resp):
    """mem0 returns {"results": [...]} (v1.1+) or a bare list (older)."""
    if isinstance(resp, dict):
        return resp.get("results", [])
    return list(resp or [])


class Mem0AxiomStore:
    """Axiom store (see memory_kernel.as_axiom_store) backed by a mem0 Memory."""

    def __init__(self, memory, scope: dict):
        self.memory = memory
        self.scope = dict(scope)

    def _axiom_rows(self):
        resp = self.memory.get_all(filters={**self.scope, KIND: "axiom"}, top_k=1000)
        # Filter again in Python: not every mem0 vector store honours
        # metadata filters, and an episode must never be injected as a rule.
        rows = []
        for r in _results(resp):
            md = r.get("metadata") or {}
            if md.get(KIND) == "axiom" and not md.get("retired", False):
                rows.append((r["id"], r["memory"], md))
        return rows

    def insert(self, axiom, direction, strength):
        resp = self.memory.add(
            axiom,
            infer=False,  # store the validated rule verbatim; no fact extraction
            metadata={
                KIND: "axiom",
                # JSON string: several mem0 vector stores (e.g. Chroma) only
                # accept scalar metadata values.
                "eigen_direction": json.dumps(
                    [round(float(x), 6) for x in np.asarray(direction)]),
                "strength": float(strength),
                "retired": False,
            },
            **self.scope,
        )
        res = _results(resp)
        return res[0]["id"] if res else None

    def active(self):
        return [(i, text) for i, text, _ in self._axiom_rows()]

    def injectable(self):
        return [(text, md["eigen_direction"]) for _, text, md in self._axiom_rows()
                if md.get("eigen_direction")]

    def retire(self, axiom_id):
        yesterday = (_dt.date.today() - _dt.timedelta(days=1)).isoformat()
        self.memory.update(
            axiom_id,
            metadata={"retired": True,
                      "retired_at": _dt.datetime.now(_dt.timezone.utc).isoformat()},
            expiration_date=yesterday,
        )


def mem0_chat(memory):
    """Adapt mem0's configured LLM to the kernel's chat(messages, max_tokens).

    mem0 fixes max_tokens / temperature in its LLM config, so the per-call
    budget is advisory here. Configure a low temperature for reproducibility.
    """
    def chat(messages, max_tokens):
        out = memory.llm.generate_response(messages=messages)
        if isinstance(out, dict):  # tool-calling providers return a dict
            out = out.get("content") or ""
        return out
    return chat


class EigenMemory:
    """Outcome-driven rule memory layered on a mem0 ``Memory``.

    Args:
        memory: a ``mem0.Memory`` (or anything with its add/search/get_all/
            update methods plus ``embedding_model`` and ``llm`` attributes).
        user_id / agent_id / run_id: mem0 scope; at least one is required.
        labels: the closed label set outcomes are drawn from. If omitted, it
            is inferred from the outcomes seen so far.
        config: a KernelConfig. Defaults to ``KernelConfig.shift_v4()``, the
            only configuration with a positive result in this repo (outcome-
            stream change detection, validation, retirement); it uses the
            embedding-mean contrast, so no nearest-neighbour vectors are needed.
        check_every: run consolidation every N recorded outcomes (the
            experiments used batches of 10).
        retrieval_k: episodes shown by ``context()``.
        top_k_axioms: axioms shown by ``context()``.
        chat: override the LLM used for crystallization/validation
            (``chat(messages, max_tokens) -> str``); defaults to mem0's LLM.
    """

    def __init__(self, memory, *, user_id: Optional[str] = None,
                 agent_id: Optional[str] = None, run_id: Optional[str] = None,
                 labels: Optional[list] = None,
                 config: Optional[KernelConfig] = None, check_every: int = 10,
                 retrieval_k: int = 3, top_k_axioms: int = 2, chat=None):
        scope = {k: v for k, v in
                 (("user_id", user_id), ("agent_id", agent_id), ("run_id", run_id))
                 if v}
        if not scope:
            raise ValueError("EigenMemory needs at least one of user_id, "
                             "agent_id, run_id (mem0 scopes every memory)")
        self.memory = memory
        self.scope = scope
        self.labels = labels
        self.check_every = check_every
        self.retrieval_k = retrieval_k
        self.top_k_axioms = top_k_axioms
        config = config or KernelConfig.shift_v4()
        if labels is not None and config.labels is None:
            from dataclasses import replace
            config = replace(config, labels=list(labels))
        self.store = Mem0AxiomStore(memory, scope)
        self.kernel = EigenMemoryKernel(self.store, chat or mem0_chat(memory),
                                        config=config)
        self._n = 0

    # ------------------------------------------------------------ helpers

    def _embed(self, text):
        return np.asarray(self.memory.embedding_model.embed(text, "add"), dtype=float)

    def _episodes(self, query, k):
        resp = self.memory.search(query, filters={**self.scope, KIND: "episode"},
                                  top_k=k, threshold=0.0)
        return [r for r in _results(resp)
                if (r.get("metadata") or {}).get(KIND) == "episode"][:k]

    # ------------------------------------------------------------ public API

    def axioms(self, query: Optional[str] = None,
               top_k: Optional[int] = None) -> list:
        """Live axioms. With a query, the top_k most relevant to it (ranked by
        |projection| onto each axiom's failure axis); without one, all of them."""
        if query is None:
            return [text for _, text in self.store.active()]
        return self.kernel.select_axioms(self._embed(query),
                                         top_k or self.top_k_axioms)

    def context(self, query: str) -> str:
        """A prompt block: similar past episodes plus the relevant live axioms."""
        lines = []
        eps = self._episodes(query, self.retrieval_k)
        if eps:
            lines.append("Similar past events:")
            for r in eps:
                md = r.get("metadata") or {}
                lines.append(f"- Input: {r['memory']} -> Result: {md.get('actual')}")
        rules = self.axioms(query)
        if rules:
            lines.append("Rules learned from past mistakes:")
            lines.extend(f"- {a}" for a in rules)
        return "\n".join(lines)

    def record(self, input: str, prediction: Any, actual: Any,
               *, correct: Optional[bool] = None) -> list:
        """Record one outcome; returns axioms written by this call (usually []).

        ``prediction`` may be a raw model reply: if ``labels`` is known it is
        parsed to a label (last line / last label mention). ``correct``
        overrides the equality check.
        """
        actual = str(actual)
        pred = str(prediction)
        labels = self.labels or self.kernel.labels
        if labels:
            pred = clean_prediction(pred, list(labels))
        was_correct = (pred == actual) if correct is None else bool(correct)

        embedding = self._embed(input)
        if self.kernel.contrast_on == "residual":
            # Residual mode needs the nearest stored episode's vector. mem0's
            # search returns text, not vectors, so re-embed the neighbour.
            eps = self._episodes(input, 1)
            residual = embedding - self._embed(eps[0]["memory"]) if eps else None
        else:
            residual = embedding  # unused by the embedding-mean contrast

        self.memory.add(
            input, infer=False,
            metadata={KIND: "episode", "actual": actual, "prediction": pred,
                      "was_correct": was_correct},
            **self.scope,
        )
        if residual is not None:
            self.kernel.observe(embedding=embedding, residual=residual,
                                was_correct=was_correct, context_input=input,
                                prediction=pred, actual=actual)
        self._n += 1
        if self._n % self.check_every == 0:
            return self.consolidate()
        return []

    def consolidate(self) -> list:
        """Retire stale axioms, then try to crystallize one. Returns new axioms."""
        self.kernel.new_axioms.clear()
        self.kernel.revalidate_axioms()
        self.kernel.check_and_crystallize()
        new = list(self.kernel.new_axioms)
        self.kernel.new_axioms.clear()
        return new
