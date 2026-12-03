# Roam Semantic Index — Design Plan

Status: **plan** (no implementation yet). Decision log at the bottom.

A fully local semantic-search index over the SCFH Roam graph: fetch clear-text
content through the Roam Local API, embed it with a locally hosted model, store
vectors in a single SQLite file, and answer meaning-based queries through a
small MCP server (plus a CLI). Nothing about the graph's content ever leaves
the machine.

## Why

Keyword search (Roam's own, or the Roam MCP `search` tool) finds exact words,
not ideas. Roam ships an opt-in server-side embeddings feature (surfaced as the
Roam MCP `semantic_search` tool), but enabling it means Roam's servers compute
embeddings over the decrypted graph — unacceptable for SCFH, whose content is
encrypted precisely so it never leaves the author's control. **The privacy
constraint is the project's founding requirement, not a preference**: every
component must run locally, and the design must make that verifiable.

## Constraints

1. **No graph content to any external host, ever.** No cloud embedding APIs,
   no hosted vector databases, no telemetry carrying content. The only network
   egress permitted is one-time model *downloads* (which upload nothing).
2. **Roam Desktop is the only clear-text doorway.** For an encrypted graph,
   content is only readable through the Local API proxied by the running
   desktop client (guffin's `docs/roam-local-api.md`). The indexer therefore runs on
   the machine running Roam Desktop, like guffin's own commands.
3. **Results must link back to Roam.** Every hit carries the block `uid`, so a
   result is one click/`((ref))` away from its live context.
4. **Not part of guffin.** Guffin's charter is exporting pages to documents; a
   persistent vector index is a different concern with a different lifecycle.
   The indexer is a **sibling project** that depends on guffin as a library
   (its `roam/` sub-package: `local_api.py`, transitively `primitives.py`),
   the same relationship `guffin-companion` has to the server.

## Architecture

```
Roam Desktop ──(Local API, localhost HTTP)──► fetch ──► normalize ──► embed ──► store
                                                                        ▲          │
                                                          Ollama (localhost)   SQLite (FTS5 + vector blobs)
                                                                                   │
                                              MCP server (stdio) ◄── query ◄───────┘
                                              CLI (roam-semantic-search search)
```

### Fetch

A **full-graph pull**, not guffin's per-page tree fetch: every entity carrying
a `:block/uid` (pages and blocks alike), pulled with the same aliased pattern
guffin uses (guffin's `docs/roam-querying.md`, *Stripping makes distinct attributes
collide*), which includes the `:create/time`/`:edit/time` bookkeeping for
incrementality:

```datalog
[:find (pull ?e [* [:block/view-type :as "block-view-type"]
                   [:children/view-type :as "children-view-type"]])
 :where [?e :block/uid]]
```

Reuses `guffin.roam.local_api.ApiEndpoint.invoke_action` unchanged. A refresh
runs this same full pull — at ~1 s there is nothing worth narrowing (the
`[(> ?t ?since)]` predicate was validated in Phase 0 but ultimately not used;
see the decision log) — and detects deletions by diffing the fetched uid set
against the store's.

### Normalize

What gets embedded is not the raw block string:

- **Breadcrumb context.** A lone Roam block is often meaningless out of
  context ("Yes, but only for headings"). Each block embeds as
  `page title › ancestor · ancestor · … › block text`, giving the vector the
  context a human reads from the outline. Ancestor texts are truncated to keep
  the breadcrumb a prefix, not the payload.
- **Markup cleanup.** `[[...]]`/`#tags` keep their inner text; `((uid))` block
  refs resolve to their target's text (the fetch has every block, so
  resolution is a local map lookup); `{{[[TODO]]}}`-style directives and
  styling delimiters are stripped. This is a light regex pass, not guffin's
  full transcription pipeline — embedding models don't need Pandoc fidelity.
- **Skip list.** Blocks that would only pollute the index: empty/whitespace,
  pure-markup blocks (a lone image/embed/table marker), `roam/js` + `roam/css`
  pages and their subtrees, and (configurable) daily-note pages.

### Embed

A **locally hosted model via Ollama** (default `nomic-embed-text`). Ollama is
preferred over in-process `sentence-transformers` because it is a separate,
observable process — its network behaviour can be independently verified
(Little Snitch / `lsof`) — and models swap without touching the indexer's
Python environment. The model name and its vector dimension are recorded in
the index's metadata table; a model change invalidates the index and forces a
full rebuild (embeddings from different models are not comparable).

### Store

One plain SQLite database file — **no extension** (see the decision log: the host
Python's `sqlite3` is built without loadable-extension support, so `sqlite-vec` was
dropped for brute-force KNN over float32 blobs, which at ~10k vectors costs
single-digit milliseconds via one numpy matrix product):

| Table | Contents |
|---|---|
| `records` | `uid` (PK), page title, breadcrumb, normalized text, embed input, content hash, `edited_at`, `is_page`, embedding (float32 blob) |
| `records_fts` | FTS5 over the normalized text + breadcrumb — the keyword half of hybrid search |
| `meta` | embedding model + dimension, graph name, build timestamp, record count |

No server process for the store; the DB file lives under
`~/.cache/roam-semantic-search/<graph>.db` (configurable).

- **Content hash short-circuit:** `edit/time` moves on bookkeeping-only
  changes (guffin's `TRANSIENT_RAW_KEYS` lesson), so re-embedding is gated on
  the hash of the *normalized text*, not the timestamp — the timestamp only
  selects candidates; the hash decides whether the (comparatively expensive)
  embedding call happens.

### Query

**Hybrid retrieval:** vector KNN and FTS5/BM25 run side by side, fused with
reciprocal rank fusion. Pure-vector search is famously weak on exact names and
identifiers (the things an author actually remembers); BM25 is weak on
paraphrase. RRF needs no tuned weights and degrades gracefully to whichever
side has signal.

Two front ends over one query function:

- **MCP server (primary):** stdio, built on the official `mcp` Python SDK.
  One tool, `semantic_search(query, k, scope)`, returning ranked hits — uid,
  page, breadcrumb, text, score — mirroring the Roam MCP tool's shape so an
  agent session uses it the same way. Registered in Claude Code as a local
  stdio server.
- **CLI:** `roam-semantic-search build` (full), `roam-semantic-search refresh` (incremental),
  `roam-semantic-search search "..."` (human-readable ranked output).

### Refresh

On-demand (`roam-semantic-search refresh`), not daemonized, at least initially: the
incremental pass — full fetch + normalize, content-hash diff, re-embed only
changed records, delete vanished uids — takes seconds, and the MCP server can surface
index staleness (`last refresh: N days ago`) in its results rather than
pretending to be live. A scheduled refresh (launchd) is a later convenience,
not architecture.

## Project skeleton

Sibling repo **`roam-semantic-search`**, guffin conventions
inherited (Python 3.14, src layout, pyright strict, `@validate_call`,
`regex`-not-`re`, Black/Ruff at 120):

```
roam-semantic-search/
├── pyproject.toml            # deps: guffin (editable path), sqlite-vec, mcp, httpx, typer
├── src/roam_semantic_search/
│   ├── fetch.py              # full + incremental Local API pulls (thin over guffin.roam)
│   ├── normalize.py          # breadcrumb assembly, markup cleanup, skip rules
│   ├── embed.py              # Ollama client (localhost only), model/dim handshake
│   ├── store.py              # SQLite + sqlite-vec + FTS5 schema and upserts
│   ├── query.py              # hybrid retrieval + RRF (pure; no MCP/CLI deps)
│   ├── graph_registry.py     # Roam's connected graphs: nickname → name, port, token
│   ├── mcp_server.py         # stdio MCP front end
│   └── cli.py                # typer front end (graphs / build / refresh / search / stats)
└── tests/
```

## Phases

- **Phase 0 — spike: DONE 2026-08-04** (`spike/phase0_full_graph_pull.py`;
  results below). Full-graph pull against SCFH; measure block count, payload
  size, wall time. Validates the one genuinely unmeasured assumption (Local
  API behaviour on a whole-graph query) before anything is built on it.
- **Phase 1 — index + CLI search: DONE 2026-08-04.** fetch → normalize → embed
  → store, plus `search`; full rebuilds only. Usable end-to-end. Live SCFH
  build: 9,965 entities → 7,775 records (768-dim, `nomic-embed-text`) in
  ~100 s; the store is ~30 MB at `~/.cache/roam-semantic-search/SCFH.db`.
  Full check pipeline green (pyright strict, ruff, black, 31 tests).
- **Phase 2 — incremental refresh: DONE 2026-08-04.** The `refresh` command:
  full fetch + normalize (~1 s), content-hash diff against the store, re-embed
  and upsert only changed/new records, delete vanished uids, stamp
  `refreshed_at` + `record_count` into the meta. A no-op refresh of live SCFH
  answers in 1.7 s (0 re-embedded, 7,775 unchanged). Timestamp candidate
  selection was dropped entirely — see the decision log.
- **Phase 3 — MCP server: DONE 2026-08-05.** `mcp_server.py` (official `mcp`
  SDK 2.0, `MCPServer`, stdio; entry point `roam-semantic-search-mcp`).
  Three tools: `semantic_search` (hits + index meta, so callers can judge
  staleness), `refresh_index`, `index_stats`. Registered in Claude Code at user
  scope. The live test also exercised the refresh changed-path for real: 4
  re-embedded, 4 deleted, 7,771 unchanged after a day's edits. *Superseded
  2026-08-07 by the multi-graph work below: the server was configured by env
  vars (`GUFFIN_ROAM_GRAPH_NAME` / `ROAM_SEMANTIC_SEARCH_DB`) and served exactly
  one graph; it now reads Roam's registry and requires a `graph` argument.*
- **Phase 4a — additional graphs: DONE 2026-08-07.** New `graph_registry.py`
  resolves a nickname through Roam's own config files to a canonical name,
  the shared Local API port, and that graph's token. Every MCP tool takes a
  required `graph`; the CLI's `--graph` accepts a nickname or canonical name and
  derives port and token from it, leaving `--port`/`--token` as overrides. Added
  `list_indexes` (MCP) and `graphs` (CLI) so callers can discover the legal
  values. See the decision log for the three findings that shaped it, and for
  why offline graphs are excluded.
- **Phase 4b — scheduled refresh (brain): DONE 2026-08-07.** LaunchAgent
  `dev.roam-semantic-search.refresh-brain` (`~/Library/LaunchAgents/`), hourly
  (`StartInterval` 3600) plus on load: runs `refresh --graph brain`, logging to
  `~/Library/Logs/roam-semantic-search/refresh-brain.log`. No env in the plist —
  credentials resolve from Roam's registry (Phase 4a), which is what makes the
  agent this small. No `KeepAlive`: a run without Roam Desktop or Ollama fails
  cleanly and the next interval catches up. A sibling agent
  `dev.roam-semantic-search.refresh-scfh` (added later the same day) refreshes
  SCFH on the same hourly cadence, keeping the two indexes' staleness bounds in
  parity.
- **Phase 4c — don't wake a closed graph: DONE 2026-08-31.** Both agents now
  pass `--require-open-window`. The Local API is addressed per graph
  (`/api/<name>`), so a request naming a graph Roam Desktop has no window open
  on makes Roam *open* one — for SCFH, an encrypted graph, an unlock prompt
  awaiting a human. SCFH had been closed since 2026-08-29, so the hourly agent
  had raised 88 consecutive prompts, each run then failing with a Local API 500
  and hanging for tens of seconds. `graph_windows.py` reads Roam's own record of
  its open windows (`user-config.edn`, an EDN file listing each window's
  `#/app/<graph>` URL) straight off disk, so the check cannot itself provoke the
  prompt it is avoiding; the run skips with exit 0 and the next interval
  retries. `WindowState.UNKNOWN` is kept distinct from `CLOSED`, but both skip:
  the flag's promise is that a gated run never provokes a prompt, so only a
  confirmed-open window satisfies it. The same gate is available to the MCP
  server's automatic pre-search refresh via
  `ROAM_SEMANTIC_SEARCH_REQUIRE_OPEN_WINDOW` (outcome `window-closed`); the
  explicit `refresh_index` tool is deliberately never gated.
- **Phase 4d — the open-window gate was not sufficient; SCFH's agent retired:
  DONE 2026-09-07.** Phase 4c rested on a premise that is false: that a graph named in
  `:roam/windows` can be served. It cannot be relied on for two independent reasons. The
  file is a *restore* list — Roam writes it when the window set changes and then carries
  it across a relaunch — so a listing outlives the session that created it; and it records
  only that a **window** exists, never whether the encrypted graph behind one is
  **unlocked**, which is the fact that actually decides whether the Local API can serve it
  (a relaunch re-locks the graph while faithfully restoring its window). Observed: the gate
  skipped 27 runs correctly, then SCFH was opened on 2026-09-05 21:02 and entered the list;
  Roam relaunched 2026-09-06 08:34 without rewriting the file; from then on every hourly
  run read `SCFH -> open`, issued the request, and raised the unlock prompt the gate
  existed to prevent — 93 failures. Since no filesystem-observable fact distinguishes a
  servable graph from a locked one, and the request itself is the only test, **a scheduled
  refresh of a habitually-locked graph cannot be made prompt-free**. The
  `dev.roam-semantic-search.refresh-scfh` agent was therefore unloaded and its plist
  deleted (reconstructible from its `refresh-brain` sibling: same plist, `--graph scfh`,
  own log path); SCFH's index is now refreshed on demand — the MCP server's pre-search
  auto-refresh when a search finds it stale, or an explicit `refresh` / `refresh_index`.
  The gate itself is kept and its documentation corrected to claim only what it proves: an
  unlisted graph is certainly unservable (skipping is always right), a listed one merely
  might be servable. `brain`/hippo keeps its hourly agent, the graph being habitually open.
- **Scheduled refresh retired for brain too: 2026-09-24.** The same failure reached hippo:
  Roam relaunched 2026-09-24 05:18 with hippo's window in the restore list, and every hourly
  run from then on read `hippo -> open`, issued the request, and had Roam raise the hippo
  window (HTTP 500 "Promise error", six failures) — the periodic pop-up Joe noticed. Rule
  set by Joe the same day: **hippo's index is refreshed only when hippo is already open in a
  Roam window, and a refresh must never make Roam open one**; stale `brain` results are
  expected whenever hippo isn't open. Since the restore-list gate cannot tell a loaded,
  unlocked graph from a restored-but-locked window, and no permission-free live signal
  exists (`osascript` window titles need Accessibility), the only unattended caller was
  removed: `dev.roam-semantic-search.refresh-brain` unloaded via `launchctl bootout`, its
  plist moved to `~/.local/share/roam-semantic-search/refresh-brain.plist.disabled-20260924`
  for reference. Both graphs now refresh on demand only — the MCP server's pre-search
  auto-refresh (still gated by `ROAM_SEMANTIC_SEARCH_REQUIRE_OPEN_WINDOW=1` in
  `~/.claude.json`, so an unlisted graph is never touched) or an explicit `refresh` /
  `refresh_index` — which happen only while the user is present to see why a listed window
  came forward. No launchd agent remains.
- **Phase 4 (optional, demand-driven):** result reranking.
- **Phase 5 — PDF attachment text: PLANNED 2026-11-13; 5a (measurement), 5b
  (extraction), and 5c (records and search) DONE 2026-11-13; 5d (budgets) and 5e (OCR)
  DONE 2026-11-14.** Index the text inside attached PDFs — about 1,400 in
  hippo, most of them encrypted. Measurements, design, the 5a–5e sub-phases, and 5a's
  results are in *PDF attachments* below.
- **Phase 6 — image attachment text: PLANNED 2026-11-14; 6a (SVG text), 6b (raster
  measurement), and 6c (raster OCR) DONE 2026-11-14.** Index the text inside
  attached images: SVGs first (6a — their text is in the XML, no OCR needed), then,
  only if a measurement justifies it, raster images by OCR (6b measure, 6c build).
  Measurements, design, and sub-phases are in *Image attachments* below.
- **Phase 7 — image captions: PLANNED 2026-12-02; 7a (measure) DONE 2026-12-02 on
  hippo, SCFH deferred; 7b (build) DONE 2026-12-02; 7c (backfill) DONE
  2026-12-03.** Add to each raster image's record a short description of what
  it shows, written by a local vision model, so a photo with no text is findable by its
  subject and a screenshot by its kind. Planned around Apple's on-device Foundation Model
  (`fm`, macOS 27); 7a found that captions more than double how often a search finds its
  image, from either model, and do not crowd results even with every image captioned,
  but Joe rated Apple's generic or wrong and qwen3-vl's (Ollama) useful, so 7b built
  captioning on qwen3-vl through Ollama. 7c captioned 1,386 of hippo's 1,388 images and
  356 of SCFH's 357, and Joe's image searches on hippo now find 12 of 20 targets, up
  from 6. The feasibility test,
  design, sub-phases, and 7a's and 7c's results are in *Image captions* below.
- **Phase 8 — Apple Photos library: PLANNED 2026-12-03; 8a (measure) next.** Index the
  local Photos library with Phase 7's machinery,
  adding what Roam's images lack: who is in a photo, where, and when. Measurements,
  design, and sub-phases are in *Apple Photos* below.

## Phase 0 results (2026-08-04, live SCFH)

Spike script: `spike/phase0_full_graph_pull.py` (run with guffin's venv).

| Measurement | Result |
|---|---|
| Full-graph pull (aliased `[*]` over every `:block/uid` entity) | **0.91 s**, ~4.5 MB re-serialized JSON |
| Entities | 9,965 — 633 pages, 9,315 blocks, 17 other |
| Text content | ~1.92 M chars; 70 empty-string blocks |
| Uid-only sweep (deletion detection) | 0.04 s |
| `[(> ?t ?since)]` edit-time candidates (7 days) | 0.02 s, 272 hits — the predicate works through the Local API |

Findings beyond the raw numbers:

- **Every design assumption holds with huge margin.** A full pull is
  sub-second, so even the fallback posture — full rebuild candidate scan on
  every refresh — is cheap; incrementality only has to save embedding calls,
  which the content-hash gate already does.
- **`:edit/time` alone cannot select candidates.** Coverage on SCFH:
  `:create/time` on 9,949 of 9,965 entities, `:edit/time` on only **638** —
  a block created and never re-edited carries no `:edit/time` datom. The
  incremental selector must take candidates where *either* timestamp exceeds
  the watermark (client-side union of two simple queries is fine at these
  sizes). The 11 entities carrying neither are system entities (e.g.
  graph-token records) — skip-list material regardless.
- **~2 M chars ≈ a few thousand embed calls** (block-level chunks): a full
  index build is minutes of local Ollama work, not hours.

## PDF attachments (Phase 5 plan, 2026-11-13)

The index holds no PDF content today. A PDF sits in a block as `{{[[pdf]]: <url>}}` (or
the older bare `{{pdf: <url>}}`); the full-graph pull carries only that markup, never the
file, and normalize's widget pass strips it. A block holding nothing but a PDF therefore
yields no record, and a PDF is findable only through the text around it — its block's
own words, its children, its ancestors, its page title and tags.

### Measured (2026-11-13, live hippo)

Datalog over `:block/string` with `clojure.string/includes?`, parsed with guffin's
`PDF_EMBED_RE`:

| Measurement | Result |
|---|---|
| Blocks embedding `{{[[pdf]]: …}}` | 1,388 — 1,382 distinct URLs among the 1,385 guffin parses |
| Blocks embedding `{{pdf: …}}` | 22 — unencrypted, under the graph's older `joesbrain` storage path |
| Encrypted (`.pdf.enc`) | 1,285 of those 1,382 URLs |
| On daily-note pages | 988 of 1,385 |
| Daily-note PDFs by year | 2022: 130 · 2023: 196 · 2024: 149 · 2025: 186 · 2026 (to Nov 13): 270 |
| Heaviest standing pages | Portugal 2026 (37), 2024 tax (30), Thailand 2025 (27), 2025 tax (24) |
| Missed by `PDF_EMBED_RE` | 3 (`JAhyOK80q`, `BT-cJ9znD`, `xY5Q9jDbo`): upload names carrying `'`, `(`, `)` or `!`, which the `object_path` class `[\w%.-]+` of guffin's `FIREBASE_STORAGE_URL_PATTERN` rejects |

Not measured: SCFH (not open in Roam that day; the query would have made Roam open it),
and for every graph the file sizes, page counts, text-layer yield, and password
protection — Phase 5a's job.

### Design

- **Fetch.** guffin's `LocalApiGraphSource.fetch_file` — the Local API `file.get`
  action, which returns an encrypted graph's assets decrypted. Never with a `cache_dir`:
  no decrypted PDF bytes are written to disk. A file fetch is a Local API request like
  the graph pull, so it runs only inside a build or refresh that already reached the
  graph, under the same open-window gate.
- **Text cache.** Extraction results keyed by the SHA-256 of the URL. A Firebase Storage
  URL names one immutable upload, so an entry never goes stale. It lives in its own
  SQLite file, `~/.cache/roam-semantic-search/<graph>.pdf-text.db`, because
  `write_store` deletes and recreates the store on every `build`, and a rebuild must not
  refetch ~1,400 files. Per entry: status (`ok` / `no-text` / `password` /
  `fetch-failed` / `parse-failed`), per-page text, page count, upload name
  (`recovered_upload_name`), extractor version, extracted-at. Bumping the extractor
  version re-extracts.
- **Extract.** pypdfium2 (Apache-2.0 / BSD-3), text layer only in the first cut.
  PyMuPDF is ruled out: AGPL, against this repo's MIT. *5e* adds OCR of pages without a
  text layer: macOS Vision through `pyobjc-framework-Vision` (MIT), on-device.
- **Records.** One record per chunk: a PDF page, split past ~2,000 chars with a small
  overlap. Embed input: `breadcrumb › block text › PDF "<upload name>" p. N | <chunk>`.
  Chunk text does **not** fold into ancestors' `descendant_text` — it would swamp every
  ancestor and page record and overrun `EMBED_INPUT_MAX_CHARS`.
- **Schema v3.** `records` gains a `record_id` primary key: the Roam uid for page and
  block records, `<uid>/pdf/<urlhash8>/<page>.<chunk>` for chunks. `uid` stays the host
  block's Roam uid (Constraint 3: every hit one `((uid))` away), joined by `kind` and
  `pdf_page` columns; the FTS mirror keys by `record_id`. The refresh diff keys by
  `record_id` and is otherwise unchanged — content-hash selection covers chunks as-is.
  *As built (5c):* no rebuild. A v2 record is a page or block record whose
  `record_id` is its uid, so `store.upgrade_store` migrates a v2 store in place — rows
  and FTS entries copied, embeddings kept, in one immediate transaction — and needs
  neither Roam Desktop nor Ollama. Refresh and search both run it first, so SCFH's
  index upgrades the next time it is touched, even while the graph stays closed.
- **Module placement.** `normalize.py` stays pure. A new `pdf_text.py` finds PDF embeds
  in the pulled rows, consults the cache, and fetches and extracts the misses; a pure
  `pdf_chunk_records(rows, texts)` turns cached texts into `IndexRecord`s. *As built:*
  `pdf_chunk_records` lives in `normalize.py` beside the breadcrumb machinery it reuses,
  and in 5c `build` / `refresh` only *read* the cache. Since 5d they also fetch what the
  cache lacks, within a budget (*Refresh budget*), filtered by
  `normalize.indexable_pdf_embeds` so a `--no-daily-notes` index spends no budget on PDFs
  it would not index.
- **Query.** Collapse to the best chunk per (host uid, PDF) before taking the top *k*,
  so one long PDF cannot fill the results. `SearchHit` and the MCP response gain
  `kind`, `pdf_name`, `pdf_page`. Each leg's candidate pool widens to
  `max(10k, 200)` (from `max(4k, 50)`), so the collapse still leaves *k* distinct hits
  when one PDF's chunks crowd the top of a ranking.
- **Refresh budget.** The pre-search auto-refresh must stay quick: it fetches at most N
  new PDFs or T seconds' worth, and `RefreshSummary` and the MCP `refresh` field report
  `pdf_pending`. A new `extract-pdfs --graph` command (and `build`) works the backlog.
  *As built (5d):* a `PdfFetchBudget` bounds PDFs, bytes, and seconds, checked before each
  fetch; `refresh_store` takes it plus `max_pdf_embeds`, which caps PDF chunk embeddings
  (page and block records are never deferred — an edit always lands; deferred chunks
  stay due and a later refresh embeds them). Every refresh the MCP server runs, automatic
  or `refresh_index`, uses the interactive budget — 10 PDFs, 50 MB, 15 s, 250 chunk
  embeddings — and `AutoRefresh.summary` carries `pdf_pending_count` and
  `embed_deferred_count`. The CLI's `build`, `refresh`, and `extract-pdfs` default to a
  500 MB byte budget per run (`--max-pdfs`, `--max-pdf-mb`; `refresh` also
  `--max-pdf-embeds`). A PDF fetch that fails mid-refresh — Roam gone, five failures in a
  row — is reported as `pdf_error`, and the refresh goes on with the cached text.
- **Failure posture.** A bad PDF never fails a refresh: its status is cached and decides
  when it comes back. `password` never does (an upload never changes); `fetch-failed`
  only with `--retry-failed`; `parse-failed` with `--retry-failed` or a newer extractor;
  `ok` / `no-text` with a newer extractor alone. A run of five fetch failures in a row is
  different in kind — the graph is failing (closed, or locked mid-run), not its files —
  so it aborts the run *without* caching that run, leaving those PDFs to be retried.
- **Privacy.** Fully local, like everything else. The new exposure is the text cache:
  decrypted text of tax, medical, and estate documents at rest. It is the same class as
  the store, which already holds decrypted block text — and both stores are `0644`
  today. Create the text cache `0600`, and tighten the stores to match. *Done in 5b
  (cache) and 5c (stores).* OCR (5e) keeps the posture: Vision runs on-device, a
  separate framework whose network behaviour can be checked like Ollama's, and a page
  reaches it as PNG bytes rendered in memory — no image is written to disk.
- **Daily notes.** PDF chunks follow `--no-daily-notes` like their host blocks.

### Sub-phases

- **5a — measure (spike): DONE 2026-11-13 for hippo** (results below). Fetch every PDF
  into memory only; record bytes, fetch time, pages, text-layer yield, and the
  password-protected count. Decides whether OCR belongs in the first cut and what a first
  build costs. SCFH is still to be measured, the next time it is open.
- **5b — extraction: DONE 2026-11-13.** guffin's `FIREBASE_STORAGE_URL_PATTERN` now
  admits the characters `encodeURIComponent` leaves literal (`!~*'()`), so all 1,411
  hippo embeds parse. `pdf_text.py` (embed discovery, pypdfium2 extraction, the
  owner-only text cache) and `extract-pdfs`; tests over generated fixture PDFs plus a
  qpdf-encrypted one. Live on hippo, 1,246 of 1,408 PDFs were cached (1,085 `ok`, 144
  `no-text`, 16 `password`, 1 `fetch-failed`; a 15 MB cache file) before **Roam Desktop
  crashed mid-run** — 18:34, `EXC_BREAKPOINT` in V8 string creation on Electron's main
  thread, in a process up for 7 days. The run had moved ~1.3 GB through `file.get`, on top
  of 5a's ~1.5 GB through the same process an hour earlier, and the largest PDF still
  pending is 84.6 MB. Cause unconfirmed; plausibly the main process building a ~110 MB
  base64 string under accumulated memory pressure. The cache kept every completed entry,
  as designed. After a Roam relaunch, one resumed `--limit 200` run (21:49; the option is `--max-pdfs` since 5d) fetched the
  remaining 162 in 121 s without incident, the 84.6 MB PDF included — so the file alone
  is not the trigger, and accumulated state in a long-lived process is the likelier one.
  The finished cache matches 5a exactly: 1,408 PDFs — 1,233 `ok`, 157 `no-text`, 17
  `password`, 1 `fetch-failed` — in a 16 MB file.
- **5c — records and search: DONE 2026-11-13.** Chunk records (`normalize.pdf_chunk_records`),
  schema v3 with the in-place v2 upgrade instead of a rebuild, the best-chunk collapse
  and wider candidate pools, and `kind` / `pdf_name` / `pdf_page` on CLI and MCP hits;
  `build` and `refresh` take `--pdfs/--no-pdfs` and `--pdf-cache` (now `extract-pdfs`'
  spelling too). Stores are created owner-only and an older world-readable store is
  tightened on its next refresh or search, since a store now holds PDF text as well. Live
  on hippo, one `refresh` upgraded the store and embedded **11,451 chunks in 648 s**
  (25,612 records; the store grew from 70 to 180 MB). That is more than 5a's projected
  10,433, because cutting at a word boundary in the chunk's second half yields shorter
  chunks than 5a's character arithmetic assumed. A search, query embedding included,
  answers in ~120 ms. Spot checks found the right PDF passage for an appliance-manual
  question, a hotel booking, and tax forms, one hit per PDF alongside block hits.
- **5d — refresh budget: DONE 2026-11-14.** The per-refresh fetch cap and `pdf_pending`
  reporting — and, since 5c, a cap on chunk *embeddings* per auto-refresh: after an
  `extract-pdfs` run adds many PDFs, the next pre-search refresh would otherwise embed
  every new chunk before answering (hippo's ~10,400 take ~10 minutes). Built as described
  under *Refresh budget*. Live on hippo: with nothing pending, a refresh under the
  interactive budget took 3.2 s. Against scratch copies of the store and cache with 30
  PDFs removed, one refresh fetched 10 (8.3 MB) and reported 20 pending in 15.7 s; a
  second fetched 10 more and, under a 5-chunk embed cap, embedded 5 and deferred 19.
- **5e — OCR, following 5c: DONE 2026-11-14.** macOS Vision, on-device, for pages without
  a text layer; an extractor-version bump re-extracts just those entries. 5a settled the
  "only if": 157 PDFs are fully scanned and unfindable without it. *As built:* not an
  extractor-version bump, which would have refetched every PDF, but an OCR version of
  its own. The cache (schema v2, migrated in place) records which `OCR_VERSION` read
  each PDF's blank pages, and a run with OCR on refetches exactly the cached PDFs that
  still have blank pages no current OCR has read — a page OCR could not read either
  stays blank, and its PDF does not come back. A page renders at 216 dpi (longest side
  capped at 4,000 px), goes to Vision's accurate recognizer as in-memory PNG bytes, and
  its lines are ordered top to bottom, then left to right. OCR is opt-in per run because
  it costs about a second a page: the CLI's `build`, `refresh`, and `extract-pdfs` do it
  by default (`--ocr/--no-ocr`), and the MCP server's refreshes never do. Tests cover it
  on a committed image-only fixture (`tests/fixtures/scanned.pdf`, made with `sips`).
  Live on hippo, two `extract-pdfs` runs under the 500 MB default read all 246 PDFs with
  blank pages: 145 (506 MB, 442 pages by OCR, 487 s), then the last 101 (370 MB, 548
  pages, 543 s). Every one now has text — no `no-text` PDF remains — and 990 of the
  1,140 blank pages were readable; Roam Desktop stayed up through the 876 MB. One
  `refresh` then embedded the 1,466 new passages in 91 s (27,079 records). Paraphrased
  queries found a scanned church giving letter, two scanned wills, and a scanned
  immunization form first. A PDF embedded in two blocks surfaces once per block — by
  design, since each block is its own citation.

### Phase 5a results (2026-11-13, live hippo)

Spike script: `spike/phase5a_pdf_measure.py` (project venv; resumable; refuses to run
unless the window-restore list names the graph). The full-graph pull found 1,411 blocks
embedding a PDF, 1,408 distinct URLs.

| Measurement | Result |
|---|---|
| PDFs | 1,408 — 1,288 encrypted, 1,002 on daily-note pages |
| Outcome | 1,233 with text · 157 no text layer · 17 password-protected · 1 fetch failed |
| Pages | 9,068; **7,928 (87%) with a text layer**; median 2 per PDF, p90 11, max 338 |
| Decrypted size | 1.51 GB; median 0.19 MB, p90 1.94 MB, max 117.9 MB |
| `file.get` fetch | **1,026 s total (~17 min)**; median 0.55 s, p90 0.99 s, max 27.1 s; ~1.5 MB/s |
| pypdfium2 extraction | 26.6 s total; median 0.01 s |
| Text-layer chars | 11.34 M |
| Projected chunk records | **10,433** (2,000-char chunks, 200-char overlap) |

Findings beyond the raw numbers:

- **OCR is not a prerequisite, but not optional for coverage.** 1,140 pages carry no
  text layer: 957 across the 157 fully scanned PDFs (101 of them on daily notes), 183 in
  89 partly scanned ones. A text-layer-only first cut covers 87% of pages and leaves
  11% of PDFs unfindable, so 5e follows 5c rather than waiting on demand.
- **Chunks concentrate in a few large PDFs.** The 10 largest yield 25% of all chunks,
  the top 50 yield 52%; the longest (338 pages) alone yields 542. The best-chunk-per-PDF
  collapse is required, not a refinement.
- **Index growth is as predicted:** hippo goes from 14,162 to ~24,600 records, and the
  search-time matrix from ~44 MB to ~75 MB.
- **The refresh budget matters only for the first build.** Daily-note PDFs arrive at
  under one a day in 2026, at ~0.5 s each; the ~17-minute backlog is a one-off for
  `build` / `extract-pdfs`.
- **guffin's pattern is the only obstacle for the three odd upload names.** `file.get`
  served all three (`ok`), and pydantic's `HttpUrl` left every one of the 1,408 URLs
  unchanged.
- **The one fetch failure** (`Ahg2ca1kK`) is a Local API 500, "Unable to get file
  metadata" — most likely an upload that no longer exists; `fetch-failed` covers it.
- **Password protection is terminal.** All 17 report PDFium's "Incorrect password";
  `password` is a final status, not a retry candidate.

### Risks

- **`file.get` can crash Roam Desktop** (5b's live run). Each fetch hands the whole file
  to Roam's Electron main process as one base64 string. The crash followed ~2.8 GB of such
  traffic through a week-old process, while a fresh process then served the largest
  pending file without trouble, so volume per process looks like the trigger rather than
  any one file. Until the cause is known, work a backlog in batches, ideally soon after a
  Roam relaunch. *5d:* every fetching command now caps bytes per run — 500 MB from the
  CLI, 50 MB from the MCP server — so batching is the default rather than advice.
- **Search-time matrix load.** Every search loads the whole embedding matrix — hippo's
  is ~44 MB at 14,162 records today; 5a's 10,433 chunks would take it to ~75 MB. If
  that shows in search latency, keep the matrix resident in the MCP server between
  searches.
- **Embedding time** is now the largest unmeasured cost (5a measured fetching). Chunks
  average ~1,100 chars, far longer than a block, so records/s understates it; scaling
  SCFH's Phase 1 build (~1.9 M chars in ~100 s) puts 11.3 M chars on the order of ten
  minutes.

## Image attachments (Phase 6 plan, 2026-11-14)

The index holds no text from attached images. An image embeds as `![alt](<url>)`, and
normalize keeps only the alt text, so an image with empty alt text — the common case —
leaves its block with no text and no record; a bare Firebase URL in a block is indexed
as the URL string itself. No image file is fetched, and Phase 5's OCR runs on PDF pages
only.

### Measured (2026-11-14, live hippo and SCFH)

Every file was fetched decrypted into memory and discarded; only counts were kept.

| Measurement | Result |
|---|---|
| SVG uploads | hippo none; SCFH 9 distinct, in 10 blocks — 8 image embeds with empty alt text (no record today), 2 bare URLs (indexed as URL text) |
| SVG fetches | 8 of 9; the ninth failed in Roam (`file.get` 500, "Failed to fetch") |
| SVG structure | all 8 carry real `<text>` elements (4–52 each, some with `<tspan>`), most a `<title>` and `<desc>`; none outline their text, none use `<foreignObject>` |
| SVG text | 184–2,937 chars each, ~10,000 in all; 5–23 KB per file |
| Raster images embedded | hippo 1,354 (742 JPEG, 357 PNG, 246 JPG, 9 other); SCFH 352 (146 JPEG, 104 JPG, 91 PNG, 11 other) |

### Design (6a — SVG text)

- **Discover.** Any Firebase Storage URL in a block whose object path ends `.svg` or
  `.svg.enc` — as an image embed or bare. Fetched like a PDF (decrypting `file.get`,
  in memory only), under the same `PdfFetchBudget`.
- **Cache.** The PDF text cache becomes an attachment text cache: schema v3, migrated
  in place, adds a `media` column (`pdf` / `svg`); the file keeps its name.
- **Extract.** Parse the XML with the standard library (`xml.etree.ElementTree`; it
  resolves no external entities, and the expat bundled with Python 3.14 guards against
  entity-expansion bombs). Collect, in document order, the text of `<title>`, `<desc>`,
  `<text>` (with its `<tspan>` / `<textPath>`), and `<foreignObject>` — the last for
  Mermaid and draw.io exports, which put labels there — skipping `<style>`, `<script>`,
  and `<metadata>`. Cleaned like a PDF page and kept as a one-page document; no text is
  `no-text`, unparseable XML `parse-failed`. Outlined-text SVGs would need rasterizing
  for OCR; none of SCFH's do, so that stays out of scope.
- **Records.** A new `RecordKind.IMAGE` ("image") with record ids
  `<uid>/img/<key8>/1.<chunk>`; embed input is the host block's breadcrumb, then
  `SVG "<upload name>"`, then the text. Search collapses to one hit per image, as per PDF.
- **Hit fields.** Hits gain a general `attachment_name` (and `attachment_page`, PDFs
  only); `pdf_name` / `pdf_page` stay as duplicates so no consumer breaks.
- **Bare URLs.** Normalize strips bare Firebase Storage URLs from block text, so the two
  URL-only blocks stop embedding a URL string — and an access token stops reaching the
  index's text.
- **Cost.** Nine fetches (~60 KB) and about ten records — within the interactive budget.

### Sub-phases

- **6a — SVG text: DONE 2026-11-14.** As designed above; tests over fixture SVGs (plain
  `<text>`, `<tspan>`, `<foreignObject>`, no text, malformed); live on SCFH. *As built:*
  SVGs ride the PDF pipeline under its existing names — `pdf_text.svg_embeds` and
  `extracted_svg_text`, a `Media` value on embeds and cache entries, the cache's schema
  v3 adding `media` (migrated in place), `extract-pdfs` fetching SVGs too — while
  normalize's `attachment_records` and `indexable_attachment_embeds` replace the
  PDF-only names. An SVG cache entry never counts as due for OCR. A test pins that an
  external entity in an SVG is not resolved. Live on SCFH: 8 of the 9 SVGs cached
  (~10,400 chars; the ninth again `fetch-failed` in Roam), yielding 12 image records;
  the refresh embedded 51 records and removed 19 — blocks that held nothing but a bare
  Firebase URL. hippo's refresh removed 103 such blocks. Queries about the
  stored-program-computer diagram and the programmer–AI triangle found the SVGs' own
  text, as `image` hits on the blocks that carry them.
- **6b — measure raster OCR: DONE 2026-11-14** (results below). A sample of ~50 images
  per graph: how many carry readable text, bytes per image, OCR time. Photos often carry
  none, and hippo's 1,354 images could be gigabytes through `file.get` (the 5b crash
  risk).
- **6c — raster OCR, only if 6b justifies it.** Reuse `ocr.py`'s Vision path on the
  image itself, with a recognition-confidence threshold so photos do not index junk,
  under the existing byte budgets. *6b justifies it for hippo* (below); the junk filter
  must be word-likeness, not confidence alone. *DONE 2026-11-14, as built:*
  `pdf_text.raster_embeds` finds any Firebase upload with a raster extension (PNG, JPEG,
  WebP, GIF, HEIC, AVIF, TIFF; embedded, linked, or bare) as `Media.RASTER`;
  `ocr.readable_image_text` runs Vision on the image's own bytes, drops lines below
  confidence 0.5, and keeps the rest only when `word_likeness` — the share of 3+-letter
  tokens in `/usr/share/dict/words` — reaches 0.5 (that list, web2, lacks many inflected
  forms, so it understates real text; 6b calibrated the 0.5 against it). A raster image
  is fetched only by a run with OCR on — the CLI's default, never the MCP server's —
  and comes back only for a newer `OCR_VERSION`; its text is an `image` record labelled
  `Image "<upload name>"`. *Live, after a Roam relaunch:* hippo's 1,355 raster uploads
  took two budgeted runs (500 MB + 352 MB, 735 s + 494 s): 798 carry readable text, 556
  none, and one `fetch-failed` ("Unable to get file metadata") — against 6b's projection
  of ~680 worded images, ~0.87 GB, and ~22 min. SCFH's 353 (183 MB): 73 with text, 279
  none, one failed. That failure is the run's lesson: one `file.get` hung for 3,600 s
  until Roam answered "Response timeout", so SCFH's run took 64 min where its other 352
  images took about 4. The fetch budget's `max_seconds` is checked only between fetches,
  and guffin's `invoke_action` set no client timeout, so a stuck fetch was bounded only by
  Roam's hour (fixed the same day: decision log, "Every fetch has a timeout"). Roam
  Desktop stayed up through ~1.04 GB of `file.get`. The refreshes
  embedded 906 image records for hippo (41 s; long screenshots chunk) and 78 for SCFH
  (4 s). The junk filter held: of the 871 images kept, about 20 carry two or fewer
  dictionary words, and nearly all of those are real labels — part numbers,
  measurements, a product name, "Shoggoth (Artificial Intelligence)"; outright noise
  (a Midjourney hedge maze read as `all/c1 Hlel008 …`) is a case or two, so the gate
  stays as built rather than costing the short labels. Searches found what only the
  pixels held: "MacBook Air 15-inch" ranked four screenshots and photos of About-This-Mac
  and order pages first through fourth; "health care proxy and living trust paperwork"
  ranked a photo of a labelled folder second, between two scanned PDFs; and on SCFH a
  screenshot's caption ranked second for "shoggoth monster meme about AI".

### Phase 6b results (2026-11-14, live hippo and SCFH)

Spike script: `spike/phase6b_image_ocr_measure.py` (project venv; resumable; in-memory
fetches; Vision on the image bytes, no rendering; `--assume-open` skips the window-list
check, which lagged SCFH). An evenly spaced sample of 50 embedded raster images per
graph. An image "has words" when Vision recognizes at least 20 non-whitespace chars at
confidence ≥ 0.5 *and* at least half of its alphabetic tokens (3+ letters) are in the
system word list (`/usr/share/dict/words`); text failing only the second test is
"noise".

| Measurement | hippo (1,354 images) | SCFH (352 images) |
|---|---|---|
| Words / noise / no text | 25 / 2 / 23 (50% / 4% / 46%) | 8 / 5 / 37 (16% / 10% / 74%) |
| Text in a "words" image | median 975 chars (p10 59), word-likeness 0.77 | median 68 chars (p10 39), word-likeness 0.79 |
| Size | median 0.32 MB, p90 1.68, max 3.60 | median 0.23 MB, p90 0.83, max 1.86 |
| Fetch / OCR | median 0.60 s / 0.20 s | median 0.55 s / 0.09 s |
| Whole graph, projected | ~0.87 GB, ~22 min, ~680 images with words | ~0.12 GB, ~4 min, ~56 images with words |

No fetch or OCR failed in either sample.

Findings:

- **hippo justifies 6c; SCFH comes along cheaply.** Half of hippo's images are
  screenshots and scanned documents carrying page-length text (median ~1,000 chars) —
  roughly 680 images now unfindable but by their surroundings. SCFH's are mostly the
  book's illustrations; its ~56 worded images carry short labels, but at 0.12 GB and four
  minutes there is no reason to exclude them.
- **Confidence does not separate noise; word-likeness does.** Noise images reached
  mean confidence 0.6–1.0 — Vision is confidently wrong on textures and scenes — but
  their word-likeness was 0.0–0.4, against 0.5–0.9 for real text. 6c should gate on
  word-likeness (with a confidence floor per line), which on macOS can use the same
  system word list.
- **Cost is fetch, not OCR.** Vision on the raw bytes takes a fraction of a second
  (median 0.1–0.2 s), so a full pass is the ~1 GB of fetches — two 500 MB budgeted runs.
- **Mind the per-process crash risk.** This Roam Desktop process has moved ~1.5–2 GB
  since its relaunch; another ~1 GB approaches the ~2.8 GB at which the 5b run crashed
  it. Relaunch Roam before 6c's bulk pass.

6a stands on its own: if raster images are not worth it, 6b and 6c are skipped.

## Image captions (Phase 7 plan, 2026-12-02)

Phase 6 indexes only the text an image carries. As of 6c, 556 of hippo's 1,355 raster
images and 279 of SCFH's 353 have none and so no record at all, and an image with text is
findable only by its words, never by what it shows. Phase 7 adds to each raster image's
record a short description written by a local vision-language model.

### Feasibility test (2026-12-02, live hippo)

Apple's on-device Foundation Model is open to scripts on macOS 27 through `/usr/bin/fm`:
model `system` ("AFM 3 Core Advanced"), once its license has been accepted machine-wide
with `sudo fm license` (Joe did, 2026-12-02). Images went inline, as base64 data URLs, to
`fm serve`'s Chat Completions endpoint on 127.0.0.1 — in memory, no image file written —
with one fixed prompt (one or two plain sentences: what the image shows, notable objects,
setting, kind of image; only what is visible) at temperature 0. Scripts stayed in the
session scratchpad; nothing was committed.

| Measurement | Result |
|---|---|
| Sample | 5 macOS system pictures, then 14 hippo raster images, evenly spaced: 10 that OCR found no text in, 4 it did. SCFH was closed and not touched. |
| Time | hippo median 1.1 s per image, max 1.6 s (0.3–2.2 MB images), round trip included; a one-shot `fm respond` process 1–2 s |
| Accuracy | 6 checked by eye (2 system, 4 hippo): nothing invented; the Golden Gate Bridge named |
| Specificity | names objects and setting ("copper pipes and a gray tank in a room", "a large tree with green leaves in a grassy area") but not always the subject or intent: a prickly-pear pad became "a green surface with several brown objects and shadows"; a red box drawn around one shrub went unmentioned; a metal lath with screws became "a metal grate with small holes and debris" |
| Images with text | adds the document's kind, which OCR lacks: "a statement of account from MedRite Urgent Care, showing a total amount of $20.00", "a medical bill with handwritten text" |
| Transport | `fm serve --socket` bound nothing on the session's 135-char scratch path (macOS caps a Unix socket path at 104 chars); TCP on 127.0.0.1 worked |
| Models | `system` available; `pcc` (Private Cloud Compute) unavailable outside Terminal — and never to be used, since it takes the image off the machine |

So on-device captioning is fast enough to be routine (~25 min for hippo's images,
~6 for SCFH's) and accurate where it speaks, but generic: it describes, it rarely
identifies. Whether that helps search is the open question 7a must answer.

### Design

Planned around Apple's model and `fm serve`; revised for 7b (2026-12-02) after 7a chose
qwen3-vl.

- **Captioner.** qwen3-vl 8B (`qwen3-vl:8b`, Q4_K_M) served by Ollama, the server that
  already embeds the index, through its Chat Completions endpoint
  (`/v1/chat/completions`), the endpoint 7a's rated captions came from. Like the
  embedding client, the client refuses any base URL that is not loopback. Each image
  goes inline as a base64 JPEG data URL. ImageIO makes the JPEG in memory, longest side
  at most 1,536 px, because Ollama cannot decode HEIC, TIFF, or AVIF. No image is
  written to disk. Temperature is 0. `--caption-model` names another model.
- **Why not the instruct tag.** Both tags were timed on five macOS system pictures
  (2026-12-02):
  - `qwen3-vl:8b-instruct` took 1.7–6.8 s an image; `qwen3-vl:8b` took 6.2–15.0 s.
  - The instruct tag ignored "one or two plain sentences". Four of its five replies ran
    to 50–100 words of markdown bullets or paragraphs, and one guessed at the picture's
    purpose ("promotional art for a video game").
  - The reasoning tag kept to one or two sentences each time.

  The reasoning tag is also the one Joe rated. Its extra time is mostly a one-time cost:
  about 3 hours for hippo's backfill, then seconds per new image.
- **Availability.** A run asks Ollama (`/api/show`) whether the model is pulled. If
  Ollama is not answering, the model is missing, or ImageIO (pyobjc's Quartz) is not
  installed, the run warns and goes on without captions, as OCR does without Vision.
- **Prompt.** 7a's prompt b, as the system message:

  > Describe this image for a search index in one or two plain sentences: what it
  > shows, any notable objects, setting, and the kind of image (photo, screenshot,
  > diagram, scan). State only what is visible. If something is drawn on the image to
  > point at part of it (a box, arrow, circle, or highlight), say what it marks. Name
  > things specifically when you can tell what they are, such as a plant's species, a
  > product's brand, or a document's issuer; otherwise describe them plainly.

  The user message is "Describe the image." The purpose comes from the host block's
  breadcrumb, which leads the record's embed input, so the caption does not guess at it.
- **Refusals and failures.** A refusal or apology must never be indexed as a
  description. Before a reply is judged, any `<think>` block that leaks into it is
  dropped, and a reply over 1,000 characters (twice 7a's longest) is cut at a word. Every
  image then ends one of three ways:
  - **Captioned.** The reply is kept.
  - **Declined.** The model answered with nothing usable: an empty reply, or one that
    matches 7a's refusal pattern (an apology, "I can't…", "as an AI"). An image ImageIO
    cannot decode counts too. A declined image is recorded as captioned with no text at
    the current `CAPTION_VERSION`, so the same answer is not refetched every run.
  - **Failed.** Ollama was unreachable, answered with an HTTP error, or gave no answer
    within 120 s. Nothing is recorded, so the next run tries again. Three failures in a
    row mean Ollama is down, not the images, so captioning stops for the rest of the run
    and no further image is fetched for a caption alone.
- **Cache.** The attachment text cache goes to schema v4, migrated in place, adding three
  columns:
  - `caption`.
  - `caption_version`, 0 for never captioned.
  - `caption_model`.

  Captions are versioned apart from OCR. Bumping `CAPTION_VERSION` for a new prompt or
  default model re-captions images without touching PDFs. A fetch for one reason keeps
  what the cache already has for the other:
  - An image refetched for its caption by a run without OCR keeps the OCR text an
    earlier run found.
  - An image refetched for new OCR keeps its caption.
- **Fetching.** Raster images only. A run with captions on fetches an image the cache
  lacks, or one whose `caption_version` is behind. One fetch feeds both OCR and the
  caption, so a new image costs one fetch. Image bytes are not kept, so the images
  already OCR'd must be fetched once more, about 1 GB, under the existing budgets
  (500 MB a CLI run by default).
- **Records.** An image's caption joins every record the image yields:
  - **Embed input.** The breadcrumb, then `Image "<upload name>"`, the caption, and the
    OCR chunk. The caption leads every chunk. 7a's put it in the first chunk only, but
    an image rarely runs past one chunk.
  - **Text.** The record's text stays what the image says (its OCR text, possibly
    empty), and the caption has a field of its own. This way a reader can tell what the
    model described from what the image says.
  - **Images without OCR text.** An image with a caption but no OCR text yields one
    record, with empty text. Today such an image yields none.
  - **Keyword ranking.** The FTS text column holds the caption, then the text, so
    keyword ranking sees the caption's words too.
- **Store and hits.** The index store goes to schema v4 by adding an
  `attachment_caption` column, in place; the migration re-embeds nothing. Hits carry
  `attachment_caption`, the MCP server passes it on, and `search` prints it.
- **Where it runs.** Captioning runs from the CLI only. `build`, `refresh`, and
  `extract-pdfs` caption by default (`--captions/--no-captions`, `--caption-model`); the
  MCP server never captions, as with OCR. The first CLI run after 7b therefore starts
  the backfill, within the byte budget. That run is 7c's, after a Roam Desktop relaunch;
  `--no-captions` keeps an earlier run quick.
- **Privacy.** Images stay in memory and go only to the local Ollama server, on loopback.
  Captions live in the owner-only cache and index, like OCR text.

### Sub-phases

- **7a — measure.** `spike/phase7a_image_caption_measure.py`, resumable, in memory like
  6b's: ~50 raster images per graph, evenly spaced, half with OCR text, each captioned by
  Apple's model under two prompts and by one Ollama vision model for comparison. Record
  time, refusals, caption length, and — over a run of 100+ calls — any rate limit or
  quota (`fm quota-usage`). Joe spot-checks ~20 captions per graph for accuracy; the
  results file keeps numbers only, and captions are shown for review, then discarded. The
  search check decides it: ~10 visual queries per graph with known target images ("copper
  pipes in the basement", "the oak tree"), ranked against a scratch copy of the store with
  and without caption records; a caption earns its place if targets rise and unrelated
  image records do not crowd the top ten. Also settle the captioner (Apple, Ollama, or
  both), the prompt, the Python SDK, and whether text-heavy screenshots are captioned.
- **7b — build.** 7a justified it. 7b builds the Ollama captioner client, cache v4, the
  fetch rule, records and `attachment_caption` (store v4), the CLI flags, and the README.
  Unit tests use a fake captioner; no model runs in the suite. SCFH's 7a sample stays
  deferred: hippo's results settled the captioner, and 7c's rerun covers SCFH.
  **DONE 2026-12-02.**
  - **Code.** `caption.py` holds the client. 7b also adds cache v4, store v4,
    `attachment_caption` on hits, and the `--captions/--no-captions` and
    `--caption-model` flags.
  - **Tests.** 57 new tests, 254 in all.
  - **Live check.** Run on scratch copies of hippo's cache and index, with nothing
    real touched:
    - Both files migrated to v4 in place.
    - Two `extract-pdfs --max-pdfs 3 --no-ocr` runs fetched three PDFs added since the
      last refresh, then two images. Each image was captioned in about 9 s and kept
      the OCR result an earlier run had cached.
    - A refresh embedded the two image records.
    - Searching "copper pipes and gas valves in the basement" ranked one of the images
      first on both legs. It has no OCR text, so it had no record before.
- **7c — backfill.** Relaunch Roam Desktop first (the 5b crash risk); hippo in two
  500 MB runs, SCFH in one, each only while its graph is open; refresh both; rerun 7a's
  visual queries against the real indexes; record the numbers here. **DONE 2026-12-03**
  (hippo, then SCFH). Results in *Phase 7c results* below.

### Phase 7a results (2026-12-02, live hippo; SCFH deferred)

Spike script: `spike/phase7a_image_caption_measure.py` (project venv; resumable; images
fetched into memory; `fm serve` on a Unix socket in a fresh owner-only directory under
`$TMPDIR`; numbers, and the captions and thumbnails kept only for Joe's review, in an
owner-only work directory). Sample: 50 of hippo's 1,388 raster images, evenly spaced, 25
that OCR found text in and 25 it found none in, each captioned three ways: Apple's
`system` model under prompt a (the feasibility test's) and prompt b (which also asks what
any drawn box, arrow, or highlight marks, and for specific names where the model can
tell), and qwen3-vl 8B (Ollama, Q4_K_M) under prompt b. Joe rated the captions of 20 of
the images (10 with OCR text, 10 without), shown blind and in random order.

| Measurement | Apple, prompt a | Apple, prompt b | qwen3-vl 8B, prompt b |
|---|---|---|---|
| Time per image | median 1.4 s, p90 1.7 s | median 0.9 s, p90 1.7 s | median 8.3 s, p90 12.9 s |
| Length | median 22 words | median 28 words | median 52 words |
| Refusals and errors | 0 of 50 | 0 of 50 | 0 of 50 |
| Joe's ratings, useful / generic / wrong | 0 / 15 / 5 | 0 / 15 / 5 | 19 / 1 / 0 |
| — images with OCR text | 0 / 9 / 1 | 0 / 9 / 1 | 10 / 0 / 0 |
| — images without | 0 / 6 / 4 | 0 / 6 / 4 | 9 / 1 / 0 |

Fetches took a median 0.55 s. No caption in 150 matched the refusal pattern, nor a wider
one for hedges and apologies. No call hit a rate limit, and `fm quota-usage` reports that
quotas apply only to Private Cloud Compute.

The search check: Joe wrote a search for each of the 20 rated images, each before
reading its captions. Each search ran against four copies of hippo's store: as it is, and
with each captioner's captions leading the 50 sampled images' records (built by the
index's own `attachment_records`). "Found" means the image's record or its host block
ranked in the top ten; "crowding" counts other sampled images in those top tens.

| Store | Found | Ranked 1st | MRR | With OCR text: found, MRR | Without: found, MRR | Crowding |
|---|---|---|---|---|---|---|
| As it is | 6 / 20 | 2 | 0.15 | 6 / 10, 0.30 | 0 / 10, 0.00 | 2 |
| Apple, prompt a | 13 / 20 | 7 | 0.47 | 8 / 10, 0.55 | 5 / 10, 0.38 | 6 |
| Apple, prompt b | 13 / 20 | 7 | 0.47 | 8 / 10, 0.55 | 5 / 10, 0.38 | 6 |
| qwen3-vl 8B | 13 / 20 | 6 | 0.42 | 6 / 10, 0.55 | 7 / 10, 0.30 | 6 |

The two Apple prompts gave every image the same rank. That is not a bug: their store
copies differ in 53 image records, and their top-ten lists differ around the targets,
but the captions share the words the searches hit. A smoke test with two deliberately
vague placeholder queries ("a screenshot") pulled 8–10 captioned images into the top
ten.

Findings:

- **Captions earn their place.** They more than double how often a search finds its
  image (6 to 13 of 20) and roughly triple MRR (0.15 to 0.42–0.47). Images without text gain
  most: none was found as the store stands, and 5–7 of 10 are with captions.
- **Search does not separate the captioners; accuracy does.** Apple's captions find as
  many images as qwen3-vl's, since a search matches on generic words — the kind of image,
  the everyday objects in it — that both supply. But Apple's captions were never rated useful and
  were wrong on a quarter of the images — the same five under both prompts, four of them
  without text — while qwen3-vl's were useful on 19 of 20 and wrong on none. A caption
  is shown with its hit (`attachment_caption`), and a wrong one misleads whoever reads
  it, so 7b would caption with qwen3-vl through Ollama, with the same Chat Completions
  client, and the `fm serve` lifecycle drops out. Prompt b changed none of Apple's
  ratings or ranks.
- **Captions do not crowd results, at least in searches for images.** With every image
  captioned, every target the sample's captions had found stayed in the top ten, and
  other images took two of the ten places on average, against 1.2 as the store stands
  (*Crowding test* below). 7b needs no remedy; 7c's rerun checks again with qwen3-vl's
  longer captions. Remedies if it ever crowds: drop captions matching a generic
  pattern, or weight image records down.
- **Captioning moves from minutes to hours.** At ~8.3 s an image, hippo's ~1,390 images
  take ~3.2 hours of captioning to backfill (Apple's model: ~30 minutes); a refresh
  captions only new images. The default `qwen3-vl:8b` tag reasons before every answer,
  and neither `think: false` nor `reasoning_effort: "none"` turned that off. The instruct
  tag (`qwen3-vl:8b-instruct`) is about twice as fast but ignores the prompt's length
  (*Design*, "Why not the instruct tag"), so 7b keeps `qwen3-vl:8b`.
- **Ollama takes image parts** on its Chat Completions endpoint, but cannot decode HEIC,
  TIFF, or AVIF, so each image goes to it as a JPEG made in memory by ImageIO, longest
  side 1,536 px.
- **Caption text-heavy screenshots too.** qwen3-vl's captions were rated useful on all 10
  images with OCR text.
- **Content-tagging is out.** Apple's `content-tagging` use case rejects images
  (`fm respond` fails with LanguageModelError -1), and `fm respond --image` takes only a
  file on disk, so `fm serve` was the only in-memory route to Apple's model.
- **The Python SDK was not tried.** `apple-fm-sdk` 0.2.2 builds only against a full
  Xcode, which this machine lacks; with Apple's model out, it no longer matters.

**Crowding test (2026-12-02, live hippo).** Apple's model (prompt b) captioned every
raster image OCR had seen — 1,329 beyond the sample, in 47 minutes, 831 MB through
`file.get`, a median 1.2 s a caption — standing in for qwen3-vl, since in the search
check its captions found images as often. Joe's 20 searches then ran against three store
copies. "Non-image results kept" counts, over all 20 searches, the pages, blocks, and PDF
passages in the as-it-is top ten that stayed there.

| Store | Images captioned | Found | MRR | Other image hits per search (max) | Searches with 4+ | Non-image results kept |
|---|---|---|---|---|---|---|
| As it is | 0 | 6 / 20 | 0.15 | 1.2 (7) | 3 | 170 / 170 |
| Sample captioned | 50 | 13 / 20 | 0.47 | 1.4 (7) | 3 | 159 / 170 |
| All captioned | 1,371 | 13 / 20 | 0.40 | 2.0 (9) | 5 | 141 / 170 |

Captioning every image lost no target: all 13 stayed in the top ten, three slipped
(1st to 4th, 2nd to 7th, 1st to 3rd), and one rose to 1st. The extra image hits
concentrated in searches that were already image-heavy: 14 of the 20 still had at most
one other image. Of the earlier non-image results, 29 of 170 (17%) left the top ten,
to the targets and other images that climbed in. All 20 searches were written to find images; Joe chose
not to add ordinary ones, so how captions affect searches for notes is unmeasured, and
7c's rerun should include some.

The pass also showed:

- **Apple's guardrails refuse ordinary images.** 7 of 1,329 (0.5%) came back as HTTP 500,
  "The model's safety guardrails were triggered" — an error, not text, so the refusal
  pattern never sees it. Joe looked at one: a harmless illustration of a cartoon
  skeleton on a sofa with a cigarette in an ashtray. `fm respond --guardrails
  permissive-content-transformations` captioned it correctly, and qwen3-vl captioned it
  without trouble. Whether `fm serve` takes that setting is unchecked, and with qwen3-vl
  chosen it no longer matters.
- **One caption timed out** (300 s), while other model work shared the GPU.
- **Roam Desktop held up.** Its main process grew from 704 MB to 1.65 GB over the pass,
  some 0.9 GB of images through `file.get` since its launch that morning, without a
  failed fetch. 7c's runs are within that, but relaunching first still stands.

Still open: SCFH's sample (deferred 2026-12-02; 7b went ahead on hippo's results). 7c's
rerun added ordinary searches (*Phase 7c results*).

### Phase 7c results (2026-12-03, live hippo and SCFH)

**Backfill.** Roam Desktop was relaunched first (2026-12-02 20:51), then two
`extract-pdfs --require-open-window` runs went under the 500 MB default, with hippo open
throughout:

| Run | Fetched | Time | Captioned | Failed |
|---|---|---|---|---|
| 1 | 787 attachments, 502 MB (budget reached) | 2 h 13 min | 779 | 1 (timeout) |
| 2 | 608 attachments, 380 MB (nothing left) | 1 h 44 min | 607 | 1 (timeout) |

- **Pace.** About 10 s an image, fetch and OCR included. The PDFs uploaded since the last
  refresh came along in run 1.
- **Coverage.** 1,386 of hippo's 1,388 raster images carry a caption: 816 with OCR text,
  570 without. None was declined, and none matched the refusal pattern. Captions run a
  median 56 words (p90 77, max 120). Of the other two, one is the looping image below,
  and one has failed to fetch since 2026-11-14 (a run retries it only with
  `--retry-failed`).
- **Roam Desktop held up.** Its main process went from 240 MB at launch to 468 MB after
  run 1 and 448 MB after run 2, with no failed fetch.
- **An image can send the model into a loop.** Run 1's timeout was captioned in run 2.
  Run 2's image times out every time: through `/v1/chat/completions`, qwen3-vl reasons
  without end. In 300 s it wrote 47,613 characters of reasoning and no answer; only 65
  of its 483 sentences were distinct, and one came 51 times. Through Ollama's native
  `/api/chat`, the same JPEG finished in 22 s (940 tokens). SCFH's run (below) hit a
  second such image, so it is 2 of 1,744 across both graphs. The cause is not settled.
  The model's own defaults (temperature 1, top_k 20, top_p 0.95) are overridden by
  temperature 0 on both paths, so the likelier difference is how each endpoint lays out
  the prompt, and either endpoint could loop on some other image. Greedy decoding repeats
  the loop on every run, and a failed caption is not recorded, so each CLI run spent
  120 s on each. **Remedy, built 2026-12-03:** the request caps the reply at 2,048 tokens
  (`CAPTION_MAX_TOKENS`), well above a normal caption's (the two needed 940 and 538
  through `/api/chat`), and a reply cut off before any answer is recorded as declined.
  Ollama counts reasoning tokens against the cap, so a loop ends with
  `finish_reason: "length"` and empty content. Live, hippo's image was declined in 47.6 s
  and SCFH's in 48.3 s, both recorded at caption version 1; the next run of each needed
  no extraction. Under greedy decoding the cap leaves every caption that ends before it
  unchanged, so `CAPTION_VERSION` stays 1.

**Refresh.** `refresh --require-open-window --no-captions` upgraded the store from v3 to
v4 in place and re-embedded 1,712 records in 40 s (13 deleted; 44,468 in all). Image
records went from 937 to 1,489, on 1,395 host blocks (834 before); 571 of them carry a
caption and no OCR text.

**Search rerun.** Joe's 20 image searches ran against a copy of the store from before
the backfill and against the refreshed store. Found, crowding, and "non-image results
kept" are measured as in 7a; 7a's simulation is shown for comparison.

| Store | Found | Ranked 1st | MRR | Other image hits per search (max) | Searches with 4+ | Non-image results kept |
|---|---|---|---|---|---|---|
| Before 7c | 6 / 20 | 2 | 0.15 | 1.2 (7) | 3 | 170 / 170 |
| After 7c (qwen3-vl, every image) | 12 / 20 | 5 | 0.34 | 2.5 (9) | 5 | 134 / 170 |
| 7a: Apple's captions, every image | 13 / 20 | 6 | 0.40 | 2.0 (9) | 5 | 141 / 170 |
| 7a: qwen3-vl's, the 50 sampled only | 13 / 20 | 6 | 0.42 | — | — | — |

- **Images without text gain most.** None of the 10 was found before; 6 are now. The
  6 images with text that were already found all rose or held (3rd to 1st twice, 5th
  to 4th, 10th to 6th).
- **Captioning every image costs a little, as 7a predicted.** Against qwen3-vl's
  sample-only captions, one target fell out (from 10th) and five slipped, by one to four
  places (the most: 1st to 4th, 2nd to 6th).
- **Crowding is slightly higher than in 7a's simulation.** Other images took 2.5 places
  in a top ten against 2.0, and 36 of 170 earlier non-image results left against 29.
  qwen3-vl's captions run about twice as long as Apple's. The extra hits stay
  concentrated: 14 of the 20 searches have at most two other images.
- **Ordinary searches are untouched.** Joe wrote none, so 20 were drawn mechanically:
  the titles of 20 non-daily pages with at least 5 records, evenly spread by a hash of
  the title. "Found" means a record of that page ranks in the top ten. Before and after:
  20 of 20 found, 15 first, MRR 0.85. No other page's image entered any top ten, and 70
  of 74 other non-image results stayed. A page's title is an easy search for that page,
  so this shows captions do not intrude where the notes match well. It does not show
  their effect on vaguer searches.

**SCFH** (06:54–07:57, with SCFH open; Roam Desktop not relaunched, since its main
process was well within 7a's range):

- **Backfill.** One `extract-pdfs --require-open-window` run fetched all 357 raster
  images (184 MB) in 63 minutes, about 10.5 s an image.
- **Coverage.** 356 carry a caption: 71 with OCR text, 285 without. None was declined.
  Captions run a median 48 words (p90 69, max 134). The one left loops like hippo's
  (above): in 200 s it wrote 35,324 characters of reasoning, and only 68 of 271
  sentences were distinct. Through `/api/chat` it finished in 14 s (538 tokens).
- **Roam Desktop held up.** Its main process, up for 10 hours by then, stayed between
  235 and 575 MB.
- **Refresh.** It upgraded the store to v4 in place and re-embedded 366 records in 6 s
  (17,540 in all). Image records went from 97 to 383, on 374 host blocks (88 before);
  288 of them carry a caption and no OCR text.
- **Search.** SCFH has no rated image searches, since its 7a sample stays deferred, so
  only the ordinary check ran. 20 page-title searches, drawn as for hippo, found 18
  pages before and after, 12 first, MRR 0.71. One image entered one top ten, and 83 of
  84 other non-image results stayed.

Still open: an image-search check on SCFH, which needs searches Joe writes for SCFH
images he remembers. (The looping images' remedy is built; see above.)

### Risks

- **Generic captions crowd results.** "A photo of a room" on hundreds of images could
  make near-duplicate records that surface for any vague query. 7a's search check is the
  test; dropping captions below a word count, or matching a generic pattern, is the
  remedy if needed.
- **A refusal indexed as fact** — guarded above, but a new phrasing could slip through.
  7a saw none from qwen3-vl in 50 images.
- **The model moves with Ollama.** Pulling the same tag again can bring new weights, and
  `caption_model` records the tag, not the weights. Caption style can drift, leaving a
  mixed corpus until a deliberate `CAPTION_VERSION` bump.
- **Roam Desktop under another ~1 GB of `file.get`** — relaunch first, and keep the byte
  budgets (5b, 6c).
- **Captions invent names.** A caption that cannot read cursive guesses a name: two
  signatures in hippo came back as "Rajesh Kumar" and "Emily Brown" (seen 2026-12-03,
  after 7c). A later `CAPTION_VERSION` could tell the model never to read a name from
  handwriting.

## Apple Photos (Phase 8 plan, 2026-12-03)

Joe asked whether the image indexing could cover his Photos library. Most of Phase 7's
machinery is not specific to Roam: the qwen3-vl captioner through Ollama, OCR, local
embeddings, hybrid search, the store, and the MCP server. Only fetching and records are.
Photos also adds what Roam's images lack. A caption cannot say who is in a photo ("a
person"), but Photos knows the people Joe has named, and where and when each photo was
taken.

This stretches the project's scope (*Constraints*: the graph is the source, and results
link back to Roam). The privacy constraint carries over unchanged. A Photos hit links
back to the Photos app instead of Roam.

### Measured (2026-12-03, read-only)

Counts come from `Photos.sqlite`, opened read-only as immutable, so they may miss the last
few minutes. Photos was not asked anything, and nothing was written.

| Measurement | Result |
|---|---|
| Library | `~/Pictures/Photos Library.photoslibrary`; `database/Photos.sqlite` is 903 MB |
| Assets, not trashed | 22,544 photos and 1,023 videos, December 2003 to 2026-12-02 |
| Named people | 22 |
| Favorites | 9 photos |
| On disk | originals 6.9 GB, previews (`resources/derivatives`) 6.8 GB. Most originals are probably in iCloud ("Optimize Mac Storage"); unchecked |
| Captioning cost | at 7c's ~10 s an image, every photo is about 62 hours of GPU |

### Design (draft; 8a settles the open parts)

- **A new source beside the graphs.** A `photos` index with its own store in the same
  schema family, listed by `list_indexes` and searched by `semantic_search`. Records are
  keyed by the Photos asset UUID, not a Roam uid.
- **Reading the library, never writing to it.** Two routes:
  - **osxphotos**: open source. It reads `Photos.sqlite` and follows its undocumented
    schema across macOS versions. It exposes people, albums, places, keywords, Photos'
    labels, and the paths of originals and previews. Its support for macOS 27's Photos
    is unverified.
  - **PhotoKit through pyobjc**: Apple's API. It needs Photos permission, and it can hand
    over an image at a chosen size.

  8a picks one.
- **Which image is captioned.** The local preview, not the original. 7b sends at most
  1,536 px anyway, and previews stay on disk when the originals are in iCloud. A photo
  with no local image waits rather than being downloaded.
- **Records.** One per photo; videos come later, if at all. The embed input is date ›
  place › albums › named people › Photos' labels › caption, then any OCR text. The
  caption has its own field, as in 7b, and FTS covers all of it.
- **Seeing a hit.** Open it in Photos, the counterpart of Roam's sidebar:
  `tell application "Photos" to spotlight media item id "<uuid>/L0/001"`. The image
  stays on the Mac. Untested on macOS 27.
- **Captioning in batches.** Captioning is CLI-only, as in 7b, and each run has a count
  or time budget, so 62 hours can run overnight in pieces. Metadata-only records come
  first, which takes minutes; captions follow as they are made.
- **Privacy.** As in 7b: images are read in place or held in memory, and go only to
  Ollama on loopback. The store is owner-only. Named people make this index more
  personal than the graphs' captions, so it never leaves the machine either.

### Sub-phases

- **8a — measure.** A read-only spike, after 7c's SCFH run. Settle the read route on
  macOS 27, and check:
  - whether previews are enough, and caption time on them;
  - how many photos have no local image;
  - which metadata is present (people, places, labels), and how an embed input reads.

  Sample ~50 photos, spread evenly over the years. For the search check, Joe writes
  ~15 searches for photos he remembers, some by person and some by scene. They rank
  against a scratch store with and without captions, and the same searches go into
  Photos' own search, which on macOS takes natural-language descriptions with Apple
  Intelligence. That shows whether the index adds enough to what Photos already does.
  Decide whether to build at all, which read route, and whether to caption every
  photo or a subset.
- **8b — build.** Only if 8a justifies it. A Photos source module, the store, CLI
  `build`/`refresh` with budgets, the MCP server's `photos` index and hit fields, and the
  open-in-Photos hint. Tests run against a fake library.
- **8c — backfill.** Metadata for every photo, then captions in overnight batches;
  record the numbers here.

### Risks

- **Photos' schema moves with macOS.** osxphotos or PhotoKit absorbs that, but a macOS
  update can break reading until they catch up.
- **Photos only in iCloud** get no caption until Photos downloads them.
- **GPU time.** Captioning everything is ~62 hours and competes with other model work.
- **Photos' own search may be enough.** 8a's comparison decides it.
- **Photos also attached in Roam** would be found in both indexes. Acceptable for now.

## Open questions

1. **Model choice.** `nomic-embed-text` is the default candidate; worth a
   small side-by-side (e.g. vs `mxbai-embed-large`) on real SCFH queries
   during Phase 1.
2. **Daily notes in or out?** RESOLVED 2026-08-05: in by default
   (`--no-daily-notes` opts out). Daily notes turned out to hold real project
   content — e.g. Emi's thumbnail-sketch reviews — not just journal noise, and
   their absence made well-matched blocks unfindable.
3. **Scope of block-ref resolution in normalize** — resolve one level only,
   or recursively with a depth cap?

## Decision log

- **2026-11-28 — The open-window check asks Roam, not its restore file.**
  `--require-open-window` (and the MCP server's `ROAM_SEMANTIC_SEARCH_REQUIRE_OPEN_WINDOW`)
  read Roam Desktop's window-restore list, `user-config.edn`, on the belief that the Local
  API offered no graph-agnostic route and that a request naming a graph is what opens it.
  The second half holds; the first does not. roam-mcp's `connect` asks
  `GET /api/graphs/open`, which names no graph, needs no token, and answers
  `{"success": true, "result": [{"name", "type"}, …]}` from Roam's live state. The restore
  file lags: Roam writes it on its own schedule, and on 2026-11-28 it still listed only the
  window Roam had launched with on 2026-11-25, so the SCFH window the user had just opened
  failed the gate twice while the route listed it. `graph_windows` now asks the route
  (5 s timeout; port from `~/.roam-local-api.json`) and keeps its three states: `OPEN` when
  the hosted graph is listed, `CLOSED` when Roam answers without it, `UNKNOWN` when Roam
  does not answer (not running, Local API off, an unrecognized reply) — and the gate skips
  on both of the last two. Only `hosted` entries count, since `/api/<name>` reaches the
  hosted graph of that name. What remains unknown is the same as before: the reply carries
  no lock state (neither does `/api/graphs/available`, which adds only `permission`), so
  whether an open but still-locked encrypted graph is served without a prompt is
  unverified, and `OPEN` still clears a request rather than promising it is served.
  That is the case Phases 4d and the 2026-09-24 entry turned on: a relaunch restoring a
  locked graph's window. If Roam lists such a graph only once it is unlocked, this gate is
  sufficient and a scheduled refresh could return; if it lists the restored window at
  once, nothing has changed there. It has not yet been observed either way.
- **2026-11-14 — Every fetch has a timeout.** In 6c's SCFH run one `file.get` went
  unanswered for 3,600 s, until Roam Desktop gave up with "Response timeout": guffin's
  `invoke_action` posted with no client timeout, and the fetch budget's `max_seconds` was
  checked only between fetches, so neither bounded a stuck fetch — an MCP refresh's "15 s"
  included. guffin's `invoke_action` and `GraphSource.fetch_file` now take a `timeout`
  (default `None`, the old behavior; the snapshot replay source ignores it), and every
  attachment fetch passes `FETCH_TIMEOUT_SECONDS` = 120 — over four times the slowest fetch
  seen, a 118 MB PDF at ~27 s — or the budget's time left if that is less
  (`PdfFetchBudget.fetch_timeout`). A fetch that outwaits the full 120 s is cached as
  `fetch-failed` (refetched by `--retry-failed`) and counts toward the five-in-a-row abort;
  one the budget cuts short stops the run with that attachment left pending, not failed, so
  a large PDF the 15 s interactive budget cannot fetch waits for a CLI run rather than
  being written off. Roam may still be working on a request the client abandoned; whether
  that slows the requests after it is not yet observed.
- **2026-11-14 — A server refuses to serve once its code changes.** A running MCP server
  keeps the code it started with, and the Claude app keeps reporting it healthy (✓, no
  Reconnect in `/mcp`). After 5c changed the store schema, the app's still-running copies
  failed every hippo search with `no such column: uid` — the error naming a symptom, not
  the cause. The server now fingerprints every source file it loaded from this package
  and guffin — modification time, size, and SHA-256 of the content — re-checks them
  before each tool call, and once any file's content has changed fails the call with a
  message saying to restart it (quit and reopen Claude, or the terminal `claude`).
  Refusing rather than warning is deliberate: old code reading an index or cache newer
  code wrote can answer wrongly as well as fail. The first version compared only
  `(mtime, size)` and tripped within minutes: fast-forwarding `main` from a feature branch
  rewrote `mcp_server.py` with identical content and a new time. A file whose time or size
  moved is now read and its content compared, so only a real change counts. Found the same day:
  the server was registered both in the Claude app's config and in `~/.claude.json`, so
  each Code-tab session started an extra copy that never answered; the user-scope
  registrations were removed and the README now says to register once per client.

- **2026-08-07 — Search-time staleness bound (auto-refresh), not refresh-on-every-search.**
  `semantic_search` now refreshes the store first *only* when its last capture is older
  than `ROAM_SEMANTIC_SEARCH_MAX_STALENESS` (default 3600 s; negative disables). Refreshing
  on every search was rejected: it would add seconds to every query and make search
  *require* Roam Desktop, whereas the snapshot answers in milliseconds without it. A failed
  auto-refresh degrades to the snapshot rather than erroring — search's availability must
  not inherit refresh's dependencies — and every response carries a `refresh` field
  (`fresh` / `refreshed` / `refresh-failed` + error / `disabled`) so staleness is visible
  rather than silent. An unknown capture age (unparseable meta timestamp) is treated as
  stale. The CLI `search` is unchanged: scripted use composes `refresh` explicitly.

- **2026-08-07 — Multi-graph, addressed by nickname; no local config.** Several
  graphs are connected at once (SCFH, hippo, Apple), so a single-graph server
  was the wrong shape. Graph identity, the shared Local API port, and per-graph
  bearer tokens are read from Roam's own files — `~/.roam-local-api.json`
  (`{"port": 3333}`) and `~/.roam-tools.json` (a `graphs` array) — via the new
  `graph_registry` module, so this project stores no graph configuration and
  cannot drift from Roam's. Three findings drove the shape:
  - **One port serves every graph.** The port lives in its own file and is
    app-wide; the graph is named by the request path (`/api/<name>`), not by a
    port of its own. An earlier assumption of per-graph ports was wrong.
  - **Registry tokens are ordinary Local API tokens**, interchangeable with
    `GUFFIN_ROAM_API_TOKEN` (a graph may have several minted; all work).
    Verified by `data.q` returning HTTP 200 under each, against a 401 control.
    So the registry is preferred over the environment variable, which names one
    default graph and whose token is the wrong credential for any other.
  - **Stores key off the canonical name, never the nickname**
    (`~/.cache/roam-semantic-search/hippo.db` for nickname `brain`), so the CLI
    and MCP server address the same file for the same graph.
- **2026-08-07 — The MCP tools require an explicit `graph`; no default.** A
  server-wide default would silently answer from whichever graph the process was
  configured for — a wrong answer indistinguishable from a right one, and the
  connected graphs are comparable in size (SCFH 10,127 entities, hippo 15,334),
  so nothing about a result would reveal the mistake. Requiring the argument
  makes the failure mode "you must choose" instead of "you were answered from
  the wrong graph". `list_indexes` (MCP) and `graphs` (CLI) exist so a caller can
  discover the legal values rather than guess. Consequence: the server no longer
  reads `GUFFIN_ROAM_GRAPH_NAME` or `ROAM_SEMANTIC_SEARCH_DB`.
- **2026-08-07 — Offline graphs are out of scope for now.** A registry entry of
  `type: offline` (local-only storage) rejects the `/api/<name>` path with
  *"Token is valid for offline graph … not hosted"*; the correct path is
  undocumented and probing `/api/offline/<name>` and neighbours returned 404.
  `graph_registry.api_endpoint_for` refuses such a graph with that explanation
  rather than letting it surface as an opaque 401. Roam's own MCP server reaches
  offline graphs, so the answer is recoverable from its source if this becomes
  worth supporting.
- **2026-08-05 — Concept-weighted indexing (schema v2).** Words are not equal:
  a `[[Page]]`/`#tag` reference in a block's own text names a well-identified
  concept (highest weight), a direct-child `tags::` value is the user's explicit
  classification of the block (middle), and everything else — own text plus the
  whole descendant subtree's folded words, full depth — is base weight. The
  keyword leg realizes the tiers as FTS5 per-column BM25 weights (4/2/1); the
  vector leg by embed-input composition (labeled `concepts:`/`tags:` segments,
  descendant text last so the length cap cuts it first). Motivating case: the
  Hedge Maze thumbnail-sketch review `((JOqXHpSTE))` — `[[Emi]]` ref +
  `tags:: #Illustration` child — ranked #239 vector / #218 keyword for
  "Emi illustration illustrator" and was unfindable; after the change it fuses
  into the top dozen. Requires a full `build` (the refresh guard rejects a
  mismatched `schema_version`).
- **2026-08-04 — Roam server-side embeddings rejected.** Roam's opt-in
  embeddings feature would have Roam's servers compute embeddings over
  decrypted SCFH content. Declined on privacy grounds; this project exists
  because of that decision.
- **2026-08-04 — Sibling project, not a guffin sub-package.** Guffin's charter
  is export; the index has its own lifecycle and store. Depends on guffin as a
  library, reusing the `roam/` fetch layer.
- **2026-08-04 — Ollama over in-process sentence-transformers.** A separate
  localhost process is independently observable (network monitoring can prove
  no egress) and models swap without touching the Python env.
- **2026-08-04 — sqlite-vec over Chroma/LanceDB.** One file, no server, FTS5
  in the same store enables hybrid search with a single join.
- **2026-08-04 — Hybrid retrieval (RRF) from the start.** Author queries mix
  paraphrase ("where do I argue…") with exact identifiers; neither pure
  vector nor pure BM25 covers both.
- **2026-08-04 — Brute-force numpy KNN instead of sqlite-vec.** The host
  Python 3.14 build ships `sqlite3` without loadable-extension support
  (`Connection.enable_load_extension` absent), so `sqlite-vec` cannot load.
  At ~10k vectors a single float32 matrix product answers in milliseconds;
  embeddings live as blobs in the `records` table. Revisit only if the index
  grows orders of magnitude.
- **2026-08-04 — Loopback enforcement in `embed.py`.** The embedding client
  refuses any non-loopback server URL (`ValueError`), so the no-egress
  guarantee is enforced in code, not merely assumed.
- **2026-08-04 — nomic-embed task prefixes.** Documents embed under
  `search_document:` and queries under `search_query:`, per the model's
  retrieval convention; omitting them measurably degrades nomic-embed
  retrieval quality.
- **2026-08-04 — Page titles: raw for display, cleaned for embedding.** A
  record keeps the raw title as its display identity, but breadcrumbs and
  embed inputs use the markup-cleaned form (`[[Programmer]]` → `Programmer`)
  so link chrome never pollutes the vectors.
- **2026-08-04 — Refresh selects by content hash alone; timestamps dropped.**
  The planned `create/edit`-time candidate selection was abandoned, for two
  measured reasons. It is *unnecessary*: Phase 0 showed a full fetch +
  normalize costs ~1 s, so there is nothing worth skipping ahead of the
  embed step. And it is *insufficient*: a record's embeddable input contains
  other entities' text (ancestors reach descendants' breadcrumbs; a
  referenced block's text reaches its referrers), so an edit moves hashes on
  records whose own timestamps never changed — a timestamp selector would
  silently leave their embeddings stale. The hash diff over the full record
  set is both simpler and the only correct selector; timestamps remain in
  the store as bookkeeping only.
