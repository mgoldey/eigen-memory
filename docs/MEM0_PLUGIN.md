# Eigen-memory as a mem0 plugin

> **Status:** first cut. The kernel now runs on top of a `mem0.Memory`, and a
> real-library test passes against mem0 2.2.1. The kernel has only been
> validated on label-valued outcomes. Read the scope section below before
> pointing it at anything else.

## Why mem0

mem0 is a fact store: it extracts, embeds, searches and updates memories. It
never learns whether the agent got anything right. Eigen-memory does the
opposite job. It watches outcomes, notices when the failures have structure,
and writes that structure down as one English rule. The two fit together
cleanly:

| | mem0 | eigen-memory |
|---|---|---|
| Input | conversation / facts | (input, prediction, actual) outcomes |
| Writes | extracted facts | validated rules ("axioms") |
| When | every `add` | only when the outcome stream changes and a rule beats the recent hit rate |
| Forgets | update/delete by LLM judgement | retires a rule that loses to the agent's recent baseline |

## How it plugs in

mem0 has no third-party plugin registry, because its providers live in
internal factories. So the integration is a wrapper that borrows a `Memory`
instance's embedder, LLM and vector store:

```python
from mem0 import Memory
from eigen_memory_agent.mem0_plugin import EigenMemory

mem = Memory.from_config({...})                       # your existing mem0 setup
eigen = EigenMemory(mem, user_id="alice", labels=["BUG", "FEATURE", "QUESTION"])

prompt_ctx = eigen.context(ticket)                    # episodes + live rules
pred = my_llm(prompt_ctx, ticket)
eigen.record(ticket, prediction=pred, actual=label)   # -> [new axioms], usually []
```

Install with `uv sync --extra mem0` or `pip install "eigen-memory-agent[mem0]"`.

**Storage.** Everything lives in mem0, scoped by `user_id`, `agent_id` and
`run_id`:

- An **episode** is a raw memory (`infer=False`) with
  `metadata.eigen_kind = "episode"` plus the actual label, the prediction and
  correctness.
- An **axiom** is a raw memory with `metadata.eigen_kind = "axiom"`, its
  failure axis (`eigen_direction`, a JSON string so scalar-only stores such
  as Chroma accept it), `strength` and `retired`. A plain `mem.search()`
  returns live axioms next to ordinary facts.
- **Retirement** sets `retired=True` and an expiration date of yesterday. mem0
  then hides the row from `search` and `get_all`, but `show_expired=True`
  still returns it as the audit record of what the agent used to believe.

**Kernel seams** (`memory_kernel.py`). This PR adds them so the kernel no
longer imports or assumes Postgres or OpenAI:

- `as_axiom_store(obj)` accepts a DB-API connection, which it wraps in
  `SQLAxiomStore`. That class runs the exact SQL the kernel used before, so
  the experiments are unchanged. It also accepts `InMemoryAxiomStore`,
  `Mem0AxiomStore`, or any object with `insert`, `active`, `injectable` and
  `retire`.
- `as_chat(client)` accepts an OpenAI-compatible client, with the same call
  arguments as before, or any `chat(messages, max_tokens) -> str` callable.
  `mem0_chat(memory)` adapts mem0's configured LLM.
- `EigenMemoryKernel.select_axioms(query_embedding, top_k)` ranks live axioms
  from whatever store is attached.

**Default config.** `KernelConfig.shift_v4()` is the only configuration with
a positive result in this repo. It uses outcome-stream change detection,
validation, retirement and the embedding-mean contrast. The embedding-mean
contrast needs only query embeddings, which matters because mem0's `search`
returns text, not vectors. Residual mode also works: the plugin re-embeds the
nearest episode, which costs one extra embedding call per record.

## Scope

- **Outcomes are labels compared by equality.** That covers classification,
  routing, triage, and preference choices over a closed set. Validation asks
  the LLM to apply the rule and answer with one label, with a per-class veto
  and a chance floor. Free-text outcomes need a pluggable judge,
  `judge(rule, input, expected) -> bool`, which does not exist yet.
- **The caller supplies ground truth.** Without `actual`, there is nothing to
  learn from.
- **Kernel state is in-process.** That state is the contrast buffers, the
  change detector and the consumed axes. Axioms persist in mem0, but a
  restarted process starts its detector cold. `state_dict()` and
  `load_state_dict()` are on the roadmap.
- **Surprise and logprobs are not used.** The kernel keys on correctness, so
  the plugin works with mem0 LLM providers that expose no logprobs.

## Repo quality review (input to this PR)

An independent review scored the repo out of 5:

| Dimension | Score |
|---|---|
| Architecture | 3 |
| Correctness risk | 2 |
| Tests | 3 |
| Packaging | 2 |
| Docs honesty | 4 |
| Research rigor | 2.5 |

The review found two bugs. Both are verified and fixed here, with regression
tests:

1. **The outcome trigger's accuracy-decay e-process was dead.** The hit count
   froze after burn-in while the trial count kept growing, so the null rate
   `p0` decayed toward 0 and every success cost the bettor heavily.
   - Before: a 0.7 → 0.3 accuracy drop was detected on 0/200 simulated
     streams.
   - After: it is detected on 189/200 streams within 120 trials.
   - Both versions had 0/200 pre-change false fires.
   - On the Rule-Shift seeds, every detection had come from the unseen-label
     tripwire.
   - The committed v4 results were produced with the dead path. The fix can
     only change them if the e-process would have fired before the new label
     appeared. Re-running the five seeds requires the Ollama stack and is not
     done here.
2. **A failed validation call crashed the run.** The code formatted
   `acc=None` with `:.2f`.

Open findings that this PR does not fix:

- **Injection has no relevance threshold.** The top-2 axioms by |projection|
  are always injected (`agent.py`), and `EigenMemory.context()` inherits this.
- **The perceptual-surprise entropy reads the wrong token.** It uses the first
  token of a CoT reply (`<thought>`), not the label. It only gates episode
  writes in `agent.py`; the plugin does not use it.
- **The sequential spectral gate multiplies e-values from overlapping
  windows.** Ville's guarantee does not strictly hold for them. This affects
  the non-default `sequential_gate=True` path only.
- **Retirement has no margin.** It compares on a 10-item tail.
- **Rigor.** The +0.242 recomputes correctly from the committed JSON. However:
  - The per-seed effect is bimodal: +0.41, +0.41, +0.44, +0.03, −0.09.
  - Detection relied on a shift that introduces a new label.
  - Parse-fallback rates differ by arm, from 0.48–0.76 for the RAG arms to
    0.36–0.58 for Eigen, and that is uncontrolled.
- **Packaging.**
  - `src/config.py`, `src/dataset.py` and `src/paths.py` sit outside the
    wheel, and tests import through `src.` with a path hack.
  - An installed wheel silently ignores `.env`.
  - `psycopg2`, `openai` and `matplotlib` are hard dependencies. The plugin
    path needs none of them at import time, but pip still installs them.

## Roadmap

1. `state_dict()` and `load_state_dict()` for kernel state, persisted per
   scope, for example as a mem0 memory of kind `eigen_state`.
2. A pluggable validation judge for free-text outcomes.
3. A relevance threshold on axiom injection.
4. Move `psycopg2`, `openai` and `matplotlib` into `[experiments]` extras.
   Move `config`, `paths` and `dataset` into the package. Replace `print`
   with `logging`.
5. Held-out evaluation, with seeds and a task not used for tuning, including
   a label-*permuting* shift that only the (now working) e-process can catch.
