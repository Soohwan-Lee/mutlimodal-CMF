# Repository & Research Guidelines (`multimodal-CMF`)

## 1. Communication & Hard Constraints

- **Resuming work:** first read the newest `CMF - Handoff (Ver.x.y.z · YYMMDD).md` in the vault's `00_핵심_보고서_및_가이드/` (status, settled decisions, next-task queue). Do not start queued tasks the user has not confirmed.
- Talk to the user and write **all Obsidian vault notes** in **plain, concise, easy-to-understand Korean** (avoid dense jargon; explain technical terms simply so a first-time reader follows effortlessly). `AGENTS.md`, repo docs, commit messages, and code specs may stay in concise, claim-hygienic English.
- **Obsidian folder landmarks:** every folder in `multimodal-CMF` (except `99_구버전_보관소/2026-12` to prevent cross-project `2026-12.md` collision) must keep a same-named folder note (`<Folder>/<Folder>.md`) with a Waypoint `%% Begin Landmark %%` … `%% End Landmark %%` block and unique subfolder names (`A1–A3`, `B1–B3`) so Graph View preserves the full parent→child hierarchy.
- Never hardcode user-specific OS paths in scripts, tests, or CLI defaults; write shared paths as `<HOME>/Desktop/...`.
- **Stdlib-only core:** importing `cmf` (`webapp`, `retrieval`, `sessions`, `committee`, `nlp_alignment`, `rag`, `evaluation`, `report`, …) must stay Python 3.10+ stdlib-only. ML libraries (`torch`, `transformers`, `sentence-transformers`, `numpy`, `scipy`, `PIL`, `openpyxl`) are lazy-imported inside `cmf/adapters/` or optional reader paths only.
- **Frontend CSP (`cmf/static/*`):** no external `http(s)://` requests, no inline `on*` handlers, no `eval()`.
- **Privacy:** raw data, weights (`.pt`), caches, sessions, results JSON, PII, and Obsidian note bodies never enter this repo. Partner-institution documents stay in `CMF-private/partners/` and are for direction comparison only; never record their contents or numbers in this repo or the vault. Writers of private artifacts must reject symlinks and paths inside the repo (`not resolved.is_relative_to(repo)`).

## 2. Runtimes

1. **Stdlib core (`python3`):** Web Studio (`python3 -m cmf.webapp --open`), BM25/LOPO, splits, session analysis, SVG/HTML reports, full unit suite.
2. **Mac EG2 venv (`<HOME>/Desktop/CMF-private/.venv-eg2`):** Python 3.12, torch (MPS), transformers 5.27.1, sentence-transformers 6.3.0. `google/embeddinggemma-2` runs in **`bfloat16` only (never `float16`)**, offline via `HF_HUB_OFFLINE=1`.
3. **Windows CUDA venv (`<HOME>/Desktop/CMF-private/.venv-win-cuda`, RTX A6000):** uv-managed Python 3.12, torch 2.14.1+cu126, transformers 5.27.1. Set `USE_HUB_KERNELS=NO` and `HF_HUB_OFFLINE=1`. The two `0o600` permission tests fail on Windows by design of the OS (not a regression).
4. **Legacy BGE-M3 conda env (`valueconstellation-valuesnet`):** `BAAI/bge-m3`, `BM-K/KoSimCSE-roberta`, transformers 4.57.6.
5. **Optional Ollama:** inference only via `cmf.adapters.multimodal.OllamaEmbeddingBackend`.
- Restoring private data on a new machine: clone the private `CMF-private` restore repo outside `<HOME>/Desktop/CMF-private` and run `restore.py` (verifies SHA-256 of every file).

## 3. Workspace Map

| Role | Path (`<HOME>/Desktop/...`) | Rule |
|---|---|---|
| Public code repo | `github/mutlimodal-CMF` (`main`; keep the `mutlimodal` spelling) | Code, tests, bilingual docs, SVGs only. |
| Private data & ML artifacts | `CMF-private/` (`raw/2025/`, `cache/embeddings/`, `results/<YYMMDD>/`, `sessions/`, `review/`, venvs) | `0o600`; raw is read-only. |
| **Obsidian research vault** | `soohwan/10 Project/13 RESEARCH-PRIVATE/13.0 Future Preparing Research/multimodal-CMF` | Start at `CMF00 - Overview.md`, follow the vault `AGENTS.md`. **Never `git commit`/`push` inside the vault.** |
| Prior 180-specimen authority (read-only) | `github/smartCMF-quantitative` | Cite `final/INDEX.md`, `reports/`, `results/report_tables/`; never `REPORT.md §0`. |
| Read-only context | `soohwan/10 Project/14 INDUSTRY/Smart CMF Project`; sibling repos `cmf-affectiveExpression`, `CMF-UserReviewCrawling`, `reddit_CMF`; prior CHI 2026 SIMA notes/repos; sibling CHI 2027 projects | Do not merge artifacts; keep decoupled. |

**Module layout (`cmf/`):** ingestion & audit (`ingest`, `workbook`, `evidence`, `splits`, `properties`); retrieval & scaffolding (`retrieval`, `generation`, `committee`, `nlp_alignment`, `rag`, `sessions`); evaluation & reporting (`evaluation`, `benchmark`, `analyze_sessions`, `report`, `paper_figures`, `explainers` → `docs/assets/explain/`, newcomer guide `docs/guide*.md`); studio (`webapp`, `studio`, `gallery`, `static/`, `docs/pilot-protocol.md`); lazy ML adapters (`adapters/multimodal`, `finetune`, `ablation_v2`, `audit_v2`, `vision_repr`, `model_zoo`, `cir_v3`, `verified_rag`).

## 4. Research Framing

- Targets: **ACM UIST** (scaffolding architecture), **ACM CHI** (empirical human-AI alignment; distinct from prior CHI 2026 SIMA), or **ACM TOCHI** (integrated system + benchmark + transfer study).
- Goal is **transfer-first scaffolding**: judgment criteria that persist for people/teams after the system is turned off, evaluated on score-hidden unseen specimens. Retrieval accuracy is infrastructure, not the contribution.
- **Track A · Individual Intent Studio (`CMF-Ind`):** single-facet contrast pairs, QBC hypothesis committee locked until first choice, Devil's Advocate, 1-click facet filters, ambiguity clarifying options, citation-locked multimodal RAG.
- **Track B · Team Shared Criteria Studio (`CMF-Grp`):** blind multi-device submission → simultaneous reveal → 2×2 diagnosis (+ scope conflicts, lexicon bridge, shared-term referent splits) → versioned rules with Rule-Breaker boundary objects → blind transfer review.
- Majority- vs minority-preserving weighting is an analytical lens (`audit_rule_alignment`), not an optimization target.

## 5. Claim Hygiene

- **All citable numbers live in the Obsidian note `00_핵심_보고서_및_가이드/CMF - Verified Results Ledger (Ver.x.y.z · YYMMDD).md`.** Add new results there (new version + archive), not here. Raw JSON stays in `CMF-private/results/`.
- Never merge the prior **180-specimen** corpus with the **2025 190→182** catalog; always state the scope of a number.
- Never cite: legacy `40.2%`, `74.3%`, unnormalized Gap `.087/.064`, uncentered or set-centered all-180 retrieval/AUC, or `smartCMF-quantitative/REPORT.md §0`. The all-180 participant-centered control may be cited only with its permutation null.
- Label simulations as offline (non-human) and small-sample results (e.g. 36 test clusters) as exploratory.
- Remaining human gates (cannot be automated): independent 2025 photo-grounded queries (`독립 질의 수집` → `python3 -m cmf.benchmark`), blinded expansion error coding, `--study-lock` Track A/B pilots (`docs/pilot-protocol.md` → `python3 -m cmf.analyze_sessions`), full-text literature reading.

## 6. Git Workflow

- Work in bounded stages; after each, run `python3 -m unittest discover -s tests` (+ optional ML tests in a venv), `python3 -m compileall -q cmf`, `node --check cmf/static/app.js`, `git diff --check`, and a `git ls-files` privacy check.
- Commit in small, logical units as you work (`git add <files>`) and push without `--force` once each major milestone finishes (user standing preference 261218). **Never run git inside the Obsidian vault.**
- Obsidian notes: `<PREFIX> - Title (Ver.MAJOR.MINOR.PATCH · YYMMDD)` (`CMF`, `Ind`, `Grp`), written in plain Korean; archive superseded bytes under `99_구버전_보관소/YYYY-MM/` and log them in `CMF - Archive Index`; keep `CMF00 - Overview.md` filename fixed and keep each folder's `%% Begin Landmark %%` folder note in sync.
