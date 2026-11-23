# 04 — Agent onboarding, safe Git synchronization and runtime boundaries

## Not just Git storage: three levels of adoption

**Level 1: persist** the documents on Git. This is archival only.

**Level 2: distribute** identical governance documents to the three actual working branches/workspaces. Each branch must incorporate its own document-only commit/PR. A PR branch that has not been merged is **not** active guidance in a running research workspace.

**Level 3: enforce readback** at **every new agent session or safe cycle boundary**, not in the middle of an executing slot. Agent reads full charter plus track files and reports `governance_readback`. Stronger enforcement requires a test/launcher check that rejects execution when the required governance version/path is missing. An `AGENTS.md` file alone is an instruction, **not a technical guarantee** that a running autonomous process rereads updated files.

## Why AGENTS.md

Root `AGENTS.md` is a shared discovery entry point for OpenAI Codex and Google Antigravity *when the repository is the active workspace*. Project agents launched elsewhere may not see it. Keep AGENTS.md short and put authoritative evidence in the longer docs linked by it. Avoid duplicating full policy across multiple agent-specific files.

Official instructions at time of preparation: `https://learn.chatgpt.com/docs/agent-configuration/agents-md` and `https://antigravity.google/docs/rules-workflows/`. Verify version and actual workspace configuration before relying on automatic read behavior.

## Protected operational state

Before any code change, discover **actual live** state from official source(s): branch, HEAD, current cycle, leases, outstanding Director/Executor jobs, `UNKNOWN_OUTCOME` dispatches, current memory revision, task status and whether `WAIT_RESOURCE` is active. No speculative retries. In particular do not force requeue protected E0/Cycle 15, re-use confirmation seeds, overwrite or reclassify scientific holds, or replace verified remote run receipts with assumptions.

Git operations must not rewrite ongoing research history. Docs release process uses **new branches based on each track's remote HEAD** and produces PRs. Apply PRs only when each track's maintainer/agent confirms a safe checkout boundary; never force-push running branch. If origin branch advanced, refresh PR base and review conflicts. Never override existing nonidentical AGENTS.md or governance file automatically.

## Required readback (copyable)

```
governance_readback:
  repo_root: <actual absolute path>
  branch: <actual branch>
  head: <sha>
  charter: docs/RESEARCH_CONSTITUTION.md @ <hash or commit>
  guidance: docs/governance/README.md @ WDG-GOV-2026-11-23-v1
  role_file: docs/governance/tracks/<actual role>.md
  research_state: <VERIFIED current state>
  protected_assets: <active slot, seeds, holds, unknown outcome if relevant>
  experiment_origin: <Core-generated / External researcher / Human prior / Evaluator>
  next_scientific_falsifier: <exact refutable statement>
```

If missing docs, mismatched branches or inaccessible workspace: stop speculative scientific claims, mark `GOVERNANCE_MISSING` and report remediation. Follow explicit user instruction and actual technical controls above companion suggestions.

## How to promote without cross-contamination

1. Documentation is authoritative for **science intent**, not a control-plane configuration file.
2. Track-specific hypotheses, code, seeds and evaluation results remain isolated.
3. Share evidence summaries or independently replicated failure cases by explicit tagged transfer, never silently copy discovered answers into a Cold-Start Core.
4. Integrate proven **mechanisms** into a new Core when beneficial, not necessarily all existing source trees; preserve independent frozen baselines for ablation.
5. Use Git/Drive hashes and matched manifest to identify the same governance revision across workspaces.

## One source of truth for operational status

The only valid live status is the current authority-defined canonical runtime state/ledger and its verified mirrors. Git README and these governance docs are not live status. Do not create another `status.md` that can diverge. If multiple files named STATUS exist, report their origin/authority/time and reconcile rather than guessing.
