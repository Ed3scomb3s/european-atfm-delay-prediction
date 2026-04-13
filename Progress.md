# Progress Log

> **Purpose:** Running record of every piece of work done on the European Airport Next-Day Delay Prediction project. Read top-to-bottom to see the latest state; scroll down for full history. Tied directly to the phases in `@PROJECT_PLAN.md`.

---

## How to write an entry

Every work session adds at least one entry. Use the template below verbatim — same fields, same order, every time. Newest entries go **at the top** of the `## Entries` section.

### Template

```markdown
### YYYY-MM-DD — Phase X.Y — <short title>

- **Status:** in progress | done | blocked
- **What I did:** 1–3 sentences in plain English. No code dumps.
- **Files touched:** @path/to/file1, @path/to/file2
- **Verifications passed:** which checklist items from `@PROJECT_PLAN.md` were ticked off (or "none yet" / "n/a")
- **Next:** the very next concrete step
- **Notes / blockers:** anything surprising, decisions made, or "—" if nothing
```

### Field rules

- **Date** — always `YYYY-MM-DD`, the date you did the work, not the date of the phase.
- **Phase** — must match a phase or sub-phase in `@PROJECT_PLAN.md` (e.g. *Phase 3.4*). If your work doesn't map to a phase, you're either off-plan or the plan needs updating — fix that first.
- **Status** — exactly one of `in progress`, `done`, `blocked`. No other values.
- **What I did** — three sentences max. Plain English. Not "refactored the parser" but "Cleaned the EUROCONTROL CSVs and joined them onto the calendar grid; got 58 400 rows as expected."
- **Files touched** — every file you created, edited, or generated, written with the `@` prefix. If you produced a parquet, list it. If you only read a file, don't list it.
- **Verifications passed** — name the checklist items you confirmed (e.g. *"Phase 3 lag/rolling shift check passed for EDDF on 2023-06-15"*). If none, write `none yet`.
- **Next** — one sentence. The literal next thing you'll do.
- **Notes / blockers** — write `—` if nothing. Otherwise, the surprise, the decision, the unexpected count, the API quirk.

### Don'ts

- Don't delete or rewrite past entries. If something turned out wrong, add a new entry that says so.
- Don't batch a whole week into one mega-entry — split by session/task.
- Don't paste code, stack traces, or long output here. Link the file with `@` instead.
- Don't forget to flip `in progress` → `done` when you actually finish (it's easy to leave entries stuck at `in progress`).

---

## Entries

<!-- Newest entries go directly below this line. -->

### 2026-04-13 — Phase 0.0 — Project plan and progress log created

- **Status:** done
- **What I did:** Read the proposal, drafted the full execution plan covering Phases 0–11 with verifications and a definition-of-done, and set up this progress log with its template.
- **Files touched:** @PROJECT_PLAN.md, @Progress.md, @Proposal_Hybrid_Model.docx.md
- **Verifications passed:** n/a (planning step, no code yet)
- **Next:** Phase 0.1 — create the repo folder scaffold and initialise git.
- **Notes / blockers:** —
