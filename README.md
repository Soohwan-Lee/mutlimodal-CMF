<div align="center">

<img src="docs/assets/hero-banner.jpg" alt="Multimodal CMF Research Studio — Material Swatches and Alignment Guides" width="100%" />

# Multimodal CMF · Intent & Shared Criteria Studio

**English · [한국어 (`README.ko.md`)](README.ko.md)**

**A zero-dependency local HCI research system for affective Korean CMF (Color · Material · Finish) retrieval, individual intent scaffolding (Track A), and team shared criteria alignment & transfer (Track B).**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B%20Stdlib%20Core-1b4965?style=flat-square)](#quick-start)
[![Zero Core Dependencies](https://img.shields.io/badge/Core%20Dependencies-Zero-235c44?style=flat-square)](#quick-start)
[![Privacy](https://img.shields.io/badge/Raw%20Data%20%26%20Logs-Outside%20Repo%200o600-8f5d14?style=flat-square)](#system-architecture--privacy-boundary)
[![Tracks](https://img.shields.io/badge/Tracks-Ind%20%26%20Grp%20Studio-a63d24?style=flat-square)](#two-complementary-research-tracks)

[Why It Matters](#why-it-matters) · [Pipeline](#end-to-end-pipeline) · [Two Tracks](#two-complementary-research-tracks) · [Empirical Results](#verified-empirical-results) · [Quick Start](#quick-start) · [Studio Guide (`STUDIO.md`, KO)](STUDIO.md)

</div>

---

## Why It Matters

When a design brief asks for a handle finish that feels ***"calm and refined, not cold like a hospital instrument"*** (`"차분하고 고급스럽게, 병원 기구처럼 차갑지 않게"`), standard keyword search and averaged team scores break down in three concrete ways:

| Challenge in Real CMF Exploration | What Breaks in Vanilla Tools | How This Studio Solves It |
|---|---|---|
| **Negation & comparison inversion** | Character n-gram BM25 matches `차갑지` ("not cold") to `차가운` ("cold"), putting **4/5 cold/hospital errors** in the Top-5. | Korean negation clause splitting & demotion drops Top-5 cold/hospital errors from **`4/5 → 0/5`** and isolates rejected items into *Near Counterexamples*. |
| **Tacit individual taste** | Abstract words alone under-specify physical boundaries (1-person response Top-1 is **`10.8%`** vs. 10-person **`64.5%`**). | **1-facet diagnostic pairs** (`Leather-like vs. Rubber-like`, `0/3 → 3/3`), **post-choice AI hypothesis reveal**, 1-click filter transfer, and blind transfer checks. |
| **Hidden team misalignment** | Teammates use the same words for different finishes—or pick the same finish for incompatible reasons. | **Multi-device blind submission → simultaneous reveal**, 2×2 mismatch diagnosis (lexical + `BGE-M3` semantic sim), versioned rules with **Rule-Breakers**, and score-hidden independent review. |

---

## End-to-End Pipeline

<p align="center">
  <img src="docs/assets/pipeline-flow-en.svg" alt="Multimodal CMF End-to-End Pipeline — Shared Retrieval Core and Tracks A & B" width="100%" />
</p>

---

## Two Complementary Research Tracks

<p align="center">
  <img src="docs/assets/scaffolding-tracks.jpg" alt="Track A Individual Intent Scaffolding vs Track B Team Shared Criteria Alignment" width="100%" />
</p>

| Dimension | Track A · Individual Intent Studio (`Ind`) | Track B · Team Shared Criteria Studio (`Grp`) |
|---|---|---|
| **Core Goal** | Turn vague initial taste into an explicit brief another designer can apply accurately. | Surface hidden team misalignments, codify conditional rules, and verify consistent independent review. |
| **System Scaffolding** | Negation-aware RRF · physical cluster dedup (`190 → 182`) · 1-facet diagnostic pairs · **AI hypothesis locked until first user pick** | Multi-device invite links (`403` isolation, 4s sync) · simultaneous reveal · 2×2 diagnosis (lexical + `BGE-M3` sim) · Hit/Jaccard/Brier peer prediction |
| **Human Control** | Photo focus pin `(x, y)` · hypothesis `approve / edit / reject` · 1-click hypothesis-to-filter · card order lock · **Undo stack** | `AI draft → team approved` rules (`v1 → v2`) · scope-weighted **Rule-Breaker** checks · shared physical-inspection queue |
| **Transfer Verification** | Score-hidden unseen boundary pairs (self / partner / retest agreement) + exportable `.md` / `.json` brief | Score-hidden independent review + pairwise agreement + catalog `auto_constraint_audit` + `.md` / `.json` decision record |

> **How the tracks connect:** Track A helps each designer articulate concrete positive/negative boundaries *before* joining a team meeting; Track B's team edge cases and Rule-Breakers feed back into richer individual contrast criteria.

---

## Verified Empirical Results

We strictly separate **confirmed prior results**, **implemented within-set LOPO ablations**, and **pending human-authored catalog benchmarks**:

<p align="center">
  <img src="docs/assets/benchmark-charts-en.svg" alt="Verified Prior Baselines, Dense RRF LOPO Progression, and 2025 Catalog Audit" width="100%" />
</p>

### 1. Confirmed Prior Signal (`smartCMF-quantitative/final/INDEX.md` · `openai-3-large`)
- Across 5 stimulus sets (A–E, 36 specimens each, disjoint splits): **AUC `97.0%` · Top-5 `96.0%` · Top-1 `68.6%`** (label-shuffle control: Top-1 `2.8%`, Top-5 `13.8%`, AUC `49.9%`).
- Pooling responses `1 → 10` raises Top-1 from **`10.8% → 64.5%`**; reducing free text to keywords shrinks the within-set semantic gap from **`.041 → .023`**.

### 2. Local Text & Frozen Dense + BM25 Hybrid LOPO (`112 participants · 4,032 queries · set_macro`)
- Equal-weighted 5-set mean on Apple M3 Pro (MPS, frozen zero-shot, `k_rrf = 60`). Auto-expanding raw BM25 hurts Top-5 (`-1.21pp`, losing `221` queries heavy in comparisons `43.4%`, material/color `36.2%`, negations `13.1%`), whereas combining lexical BM25 with frozen dense embeddings via RRF lifts Top-5 by **`+10.48pp`**:

| Method (`set_macro` · within-set LOPO) | Dim | Top-1 | Top-5 | Top-10 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| Auto-Expanded BM25 (`M0` control) | — | 23.32% | 51.91% | 69.09% | .3760 | — |
| Raw BM25 (`M0` baseline) | — | 23.90% | 53.12% | 70.51% | .3817 | .4448 |
| `BM-K/KoSimCSE-roberta` (Dense) | 768 | 22.30% | 54.69% | 73.27% | .3780 | .4496 |
| `BM25 + KoSimCSE-roberta` (**RRF**) | 768 | 27.67% | 61.66% | 77.97% | .4317 | .5041 |
| `BAAI/bge-m3` (Dense) | 1024 | 27.64% | 61.17% | 77.41% | .4326 | .5033 |
| **`BM25 + BAAI/bge-m3` (RRF)** | **1024** | **29.66%** | **63.60%** | **79.41%** | **.4515** | **.5234** |

> *Scope boundary:* The table above evaluates participant-held-out prior responses (180 specimens). Benchmarking frozen `EmbeddingGemma 2` (text/photo/multimodal) and `BGE-M3` on the **2025 190-specimen catalog** awaits independent human-authored photo queries (`independent_queries.jsonl`), collected directly via the studio's top-bar **`독립 질의 수집`** drawer.

### 3. 2025 Catalog Provenance & Hardening Audit (`190 specimens`)
- **Complete multimodal records:** `190/190` affective descriptions (`Appliance 62 · Beauty 62 · Living 66`) and `190/190` verified embedded workbook photos.
- **Strict metadata join:** NFKC case-folded code matching verifies **`172/190`** `INPUT.csv` joins and isolates **`18`** unverified rows (`14` conflicts, `3` missing codes, `1` unmatched).
- **Physical cluster deduplication:** Union-Find on normalized codes + photo SHA-256 collapses **`8`** cross-category duplicate pairs into **`182` unique physical specimens** across both search/contrast pairs and locked `116 / 38 / 36` splits.

---

## Quick Start

The core runs on **Python 3.10+ standard library only** (zero `pip install`). Run from the repository root (on Windows, replace `python3` with `py -3` or `python`).

### 1. Launch the Local Web Studio (Stdlib Core)
```sh
python3 -m cmf.webapp --open
```
Binds strictly to `http://127.0.0.1:8765/`, loads `~/Desktop/CMF-private/raw/2025` with on-demand verified photos (`--no-workbook` for text-only), and saves all sessions outside the repo (`~/Desktop/CMF-private/sessions`).

### 2. Enable Local Dense RRF + Track B Semantic Diagnosis (Optional ML Env)
```sh
python -m cmf.webapp --open \
  --embedding-cache "bge=$HOME/Desktop/CMF-private/cache/embeddings/catalog-bge-m3-text.json"
```
A single `--embedding-cache` automatically enables `bge` / `rrf_all` hybrid search in Track A **and** wires the same local `BAAI/bge-m3` encoder into Track B's semantic mismatch diagnosis (without loading the model twice).

### 3. Lock Conditions for Human Pilot Studies (`docs/pilot-protocol.md`)
```sh
python3 -m cmf.webapp --study-lock --open
```
Prevents mid-session switching of experimental conditions or retrieval modes and generates per-member invite links for multi-device blind Track B sessions.

<details>
<summary><strong>Full CLI Pipeline &amp; Evaluation Reference (10 commands)</strong></summary>

| Task | Command | Purpose |
|---|---|---|
| **Raw Audit** | `python3 -m cmf.ingest --catalog-dir "$HOME/Desktop/CMF-private/raw/2025"` | Verify 2025 catalog rows and `INPUT` join integrity |
| **Locked Splits** | `python3 -m cmf.splits responses` · `python3 -m cmf.splits catalog` | Deterministic 112-participant & 182-cluster (`116/38/36`) splits |
| **LOPO Eval** | `python3 -m cmf.evaluation lopo --scope within-set` | Participant-held-out `set_macro`, `by_set`, 5,000-draw bootstrap CIs |
| **Error Export** | `python3 -m cmf.evaluation errors --scope within-set --top 25 --export-cases "$HOME/Desktop/CMF-private/results/261212/cases.csv"` | Specimen error breakdown & blinded coding CSV outside repo |
| **Catalog Benchmark** | `python3 -m cmf.benchmark --queries "<outside-repo>/independent_queries.jsonl"` | `Recall@20`, `nDCG@5`, `avoid_violation@5`, `p50/p95` ms latency |
| **Dense / Multimodal** | `python3 -m cmf.adapters.multimodal check`<br>`python3 -m cmf.adapters.multimodal index --backend transformers --model BAAI/bge-m3 --local-files-only --out "<cache>.json"`<br>`python3 -m cmf.adapters.multimodal lopo-eval --backend transformers --model BAAI/bge-m3 --local-files-only` | Inspect MPS/HF/Ollama readiness, build cached dense/multimodal indices, run dense vs. BM25 LOPO ablations |
| **Pilot Analyzer** | `python3 -m cmf.analyze_sessions --csv-out "$HOME/Desktop/CMF-private/results/261212/pilot-summary.csv"` | Privacy-safe Track A/B condition summary (`latency_ms`, focus pins, Jaccard/Brier, transfer) |
| **Visual Report** | `python3 -m cmf.report --svg-dir docs/assets --lang both --html "$HOME/Desktop/CMF-private/results/261212/cmf-visual-report.html"` | Regenerate all 6 bilingual SVGs + CSP-locked offline HTML report |
| **CLI Demo** | `python3 -m cmf.studio individual` · `python3 -m cmf.studio group` | Terminal retrieval/contrast demo & offline HTML sheets ([`STUDIO.md`](STUDIO.md)) |
| **Test Suite** | `python3 -m unittest discover -s tests` | Run all unit and local HTTP integration tests |

</details>

---

## System Architecture & Privacy Boundary

<p align="center">
  <img src="docs/assets/architecture-overview-en.svg" alt="Multimodal CMF System Architecture" width="100%" />
</p>

- **Strict Asset Isolation:** The prior 180-specimen response corpus and the 2025 190-specimen catalog share no trusted key and are never joined by row position or fuzzy names.
- **Code-Enforced External Writes:** Every private artifact (`*.state.json`, append-only `*.events.jsonl`, `independent_queries.jsonl`, blinded coding CSVs, visual HTML reports, embedding caches) enforces `not resolved.is_relative_to(repository)`, rejects symlinks, and writes with `0o600` permissions outside the git checkout (`~/Desktop/CMF-private/...`).
- **Clean Public Repository:** Zero proprietary spreadsheets, specimen photos, participant utterances, model weights, or credentials live in this repository.

<details>
<summary><strong>Repository Layout</strong></summary>

```text
mutlimodal-CMF/
├── cmf/
│   ├── ingest.py           # 2025 catalog, INPUT, and prior response CSV audit
│   ├── workbook.py         # XLSX embedded image verification, SHA-256 index, streaming
│   ├── evidence.py         # Evidence cards (172 verified INPUT joins, 182 physical clusters)
│   ├── generation.py       # Korean char n-gram BM25, evidence expansion, group greedy pick
│   ├── retrieval.py        # Negation split/demotion, cluster dedup, RRF, 1-facet pairs
│   ├── splits.py           # Set-stratified & SHA-256 physical-cluster splits + manifest
│   ├── evaluation.py       # Equal-weighted LOPO (set_macro/by_set), errors, blinded CSV
│   ├── benchmark.py        # Independent query catalog benchmark (Recall@20, nDCG@5)
│   ├── analyze_sessions.py # Privacy-safe Track A/B pilot aggregator (M3)
│   ├── sessions.py         # Track A/B state, M2 JSONL logs, token blind lock, transfer, audit
│   ├── webapp.py           # 127.0.0.1 stdlib HTTP server, REST APIs, auto semantic wiring
│   ├── adapters/           # Optional local Transformers / Ollama / EmbeddingGemma 2 hooks
│   ├── studio.py           # CLI search/contrast demo & offline HTML comparison sheets
│   ├── gallery.py          # CSP-restricted offline HTML contact-sheet generator
│   ├── report.py           # Reproducible bilingual SVGs & offline HTML visual report
│   └── static/             # Zero-JS-dep editorial web studio UI (index.html, styles.css, app.js)
├── docs/
│   ├── pilot-protocol.md   # Track A/B counterbalanced pilot protocol & query collection guide
│   └── assets/             # Editorial illustrations (JPG) & EN/KO vector diagrams/charts (SVG)
├── tests/                  # Unit & local HTTP integration test suite
├── README.md               # English README (Primary)
├── README.ko.md            # Korean README
└── STUDIO.md               # Studio user guide (Korean)
```

</details>
