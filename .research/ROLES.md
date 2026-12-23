# Research roles and autonomous-cycle gates

Status: adopted 23 Dec 2026 for BEACON-XAI. Authority for submission, authorship, signature, funding and external communication stays with the human Sponsor/Author. Agents never act in the Sponsor's name.

## Roles

- **Sponsor/Author (human)** — sole authority for submission, signature, authorship, funding and external communication.
- **Lab Director** — priorities, go/no-go, protocol blocks, merges, final handoff. In this workspace: the main session/orchestrator.
- **Research Scientist** — hypothesis, architecture, plan with Requirements / Assumptions / Facts and a falsifiable decision rule. Output: `PLAN.md` + ledger hypotheses.
- **Data Steward** — datasets, licenses, checksums, splits, concept dictionary, `config_locked.json` + SHA-256. Output: `.research/config_locked.json` + `.research/config_locked.sha256`.
- **Experiment Engineer** — deterministic scripts, seeds, resume, per-arm outputs, logs. Output: `scripts/run_*.py`, `artifacts/...`.
- **Evaluator / Biostatistician** — paired/balanced CIs, calibration, concept R², sufficiency vs random, honest negative-result tables. Output: reports + audit benchmark.
- **Independent Reviewer / Red Team (Codex, read-only)** — checks confounds, leakage, inflated claims, protocol compliance; writes only in `.research/reviews/`; never edits code or runs locked tests.
- **Librarian** — maintains `.research/CLAIMS.md`, `.research/STATE.md`, `.research/SOURCES.md`, reports and statuses `VERIFIED / EXPLORATORY / NEGATIVE / BLOCKED`.
- **Hookkeeper** — `factory.py` + git hooks: guard/check, lock hashes, no raw data, syntax/size checks. In this repo: `scripts/harness_squared.py validate` + `.research/config_locked.sha256` checks + `pytest`.

## Autonomous-cycle gates

```
Director -> Scientist plan -> Data Steward lock -> Engineer run -> Evaluator verify
-> Reviewer (Codex read-only) -> Librarian claims -> Hookkeeper check/commit -> Director/Sponsor decision
```

Gate evidence in this repo:

1. **Director** — main session sets priority and go/no-go; Sponsor alone approves submission/external communication.
2. **Scientist plan** — requirements/assumptions/facts and falsifiable criterion in protocol; no TEST before freeze.
3. **Data Steward lock** — frozen config/reference/protocol hashes recorded in `.research/config_locked.json` and `.research/config_locked.sha256`; datasets unburned checked in `artifacts/burned_tests.md`.
4. **Engineer run** — deterministic script + seeds; one-shot TEST only after clean committed freeze.
5. **Evaluator verify** — report JSON, paired/balanced criteria, honest negative table, audit benchmark.
6. **Reviewer** — read-only `.research/reviews/*.md`; verdict PASS/CONDITIONAL/FAIL.
7. **Librarian** — update `.research/CLAIMS.md`, `.research/STATE.md`, `.research/SOURCES.md`; statuses VERIFIED/EXPLORATORY/NEGATIVE/BLOCKED.
8. **Hookkeeper** — `harness_squared.py validate` + lock-hash test + syntax/size + `pytest`; commit.
9. **Director/Sponsor decision** — merge/handoff/submission only by human Sponsor.

- **Dreamer / Inventor (Research Scientist — literature-grounded idea generation)** — receives an assigned literature pack and the current BEACON-XAI evidence; can read repo artifacts, search/consult public literature when web tools are available, think, generate and critique ideas, rank them, and iterate after experiment feedback. Proposes one global or minimal improvement strictly inside the current research line (counterfactual interval cards, verification/selective issuance, time-series XAI). Must state: relation to the last-line results, falsifiable decision rule, minimal TRAIN-only experiment, expected Q1 contribution (novelty/rigor/relevance), risks and compute cost. May examine cross-field combinations (e.g., fuzzy logic, Kolmogorov–Arnold networks, conformal risk control) critically, but must not drift to unrelated topics, invent references, or act as Sponsor. Output feeds Scientist plan -> Engineer/Evaluator -> Reviewer; Dreamer never opens TEST or edits locked artifacts.

- **Idea Analyst (Research Scientist — idea triage / critique)** — receives Dreamer's ideas and the current evidence; checks alignment with the last-line results, factual/evidence grounding, novelty, feasibility (can it be tested on saved TRAIN artifacts or needs new data/compute?), falsifiability, overlap/duplication with already-run audits, citation verification (no invented refs), risks and Q1 value; ranks/filters ideas, rejects gimmicks, and recommends the next minimal experiment to the Scientist/Director. Read-only; writes `.research/IDEAS_ANALYSIS.md` (and may annotate `.research/reviews/` only if acting as reviewer). Never opens TEST or edits locked artifacts.
