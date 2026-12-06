# dashboard

A local, live view of the harness's run folders. It reads `../out/` directly, and when the harness or the agent
rewrites a file, the open page refreshes itself.

```bash
cd dashboard && npm ci && npm run dev        # http://localhost:5174
BMON_OUT=../out/live BMON_RUN=. npm run dev       # another out folder; BMON_REGISTRY for another registry
```

It scans `out/` up to three levels deep for folders that hold a `leaderboards.json`. Each parent folder is a run
(`out/live`, `out/final_results/harness`, ...), and a run picker appears when there is more than one.

## Views

- **Leaderboard**: one ranked list per version, split, metric and protocol, since those are never mixed. Subset,
  Backbone and Setup are filters.
  - With Subset = All, a method shows its official overall score, or else the mean of its subcategories, but only
    if it has all of them.
  - Bar colors: gray is the benchmark's own paper, blue is a new method, orange is a re-run. Hatched bars are
    unsure.
  - `≠` marks a conflict: another score for the same method and setting. `✓` marks a row someone accepted, and `✎`
    a renamed one. Teal means the agent decided it. Hover for the reason.
- **Agent report**: what the last `bmon-agent` run changed (new papers and claims, leader changes, review counts,
  registry suggestions, cost). It reads `report.json`.
- **Review**: four lists.
  - **To review**: unsure and conflict rows nobody has decided.
  - **Agent decided**: the agent's decisions, which are already on the boards. Accept or Reject records your own
    decision, and the agent never overwrites it. Undo sends the row back to the queue.
  - **You decided**: your decisions.
  - **Refuted**: claims the verifier refuted, which you can overturn.

## How decisions reach the boards

Decisions go to `out/<run>/<benchmark>/reviews.json` with `by: "human"`. The server then runs the harness's rerank
(`bmon --rerank`, using `../.venv`). That's the same `reviews.apply` the agent uses, so the page always
shows the harness's own ranking with every decision applied. `claims.jsonl` is never edited.

## Code

Vite + React + TypeScript. [server/bmonData.ts](server/bmonData.ts) is a Vite plugin that serves `/api/index`,
`/api/bench?id=` and `POST /api/review?id=`, and pushes a `bmon:update` event when a watched file changes.
[src/types.ts](src/types.ts) mirrors the harness's file formats.
