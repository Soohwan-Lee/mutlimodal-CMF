<div align="center">

<img src="docs/assets/hero-banner.jpg" alt="Multimodal CMF Research Studio — Material Swatches and Alignment Guides" width="100%" />

# Multimodal CMF · Intent & Shared Criteria Studio

**English · [한국어 (`README.ko.md`)](README.ko.md)**

**A zero-dependency local HCI research system for affective Korean CMF (Color · Material · Finish) retrieval, individual intent scaffolding (Track A), and team shared criteria alignment & transfer (Track B)**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B%20(Stdlib%20Core)-1f4d6b?style=flat-square)](#quick-start-macos--windows)
[![Zero Core Dependencies](https://img.shields.io/badge/Core%20Dependencies-Zero-245c43?style=flat-square)](#quick-start-macos--windows)
[![Data Privacy](https://img.shields.io/badge/Raw%20Data%20%26%20Logs-Outside%20Repo%20Only-82520f?style=flat-square)](#data-separation--privacy-boundary)
[![Research Tracks](https://img.shields.io/badge/Tracks-Ind%20%26%20Grp%20Studio-943b27?style=flat-square)](#two-research-tracks-at-a-glance)

[Studio User Guide (`STUDIO.md`, KO)](STUDIO.md) · [Quick Start](#quick-start-macos--windows) · [Empirical Evidence](#empirical-evidence--2025-catalog-audit) · [Architecture](#system-architecture)

</div>

---

## Why This Studio Exists

Suppose a product design brief asks for a handle finish that feels ***"calm and refined, not cold like a hospital instrument"*** (`"차분하고 고급스럽게, 병원 기구처럼 차갑지 않게"`). A subtle brushed metal finish reads as refined to one designer and sterile/clinical to another. Analyzing real affective CMF catalogs reveals two failure modes that standard keyword retrieval and averaged group scores fail to handle:

1. **Negations and comparisons invert in vanilla retrieval:**
   In character n-gram BM25, the substring `차갑지` ("not cold") matches `차가운` ("cold"), causing **4 of the top 5 hits on the real 190-specimen catalog** to be cold or hospital-like finishes.
   With `cmf.retrieval`'s Korean negation-clause decomposition and demotion, **top-5 cold/hospital false positives drop from `4/5` to `0/5`**, isolating those 4 rejected finishes into a dedicated *Near Counterexamples* tray.
2. **Designers discover tacit criteria through concrete contrasts and transfer them after the system is removed:**
   Designers rarely articulate reliable CMF boundaries upfront in abstract words alone (1-person response Top-1 is `10.8%`), while teammates routinely use the same words for different physical specimens. This studio foregrounds **single-facet diagnostic pairs** (`외관느낌: Leather-like vs. Rubber-like`, improved `0/3 → 3/3` on real catalog runs), **post-choice hypothesis locking**, **blind team submissions before simultaneous reveal**, and **versioned conditional rules with rule-breaker stress-tests**.

---

## Two Research Tracks at a Glance

<p align="center">
  <img src="docs/assets/scaffolding-tracks.jpg" alt="Track A Individual Intent Scaffolding vs Track B Team Shared Criteria Alignment" width="100%" />
</p>

| Dimension | Track A · Individual Intent Studio (`Ind`) | Track B · Team Shared Criteria Studio (`Grp`) |
|---|---|---|
| **Research Question** | Can comparative & visual-tactile contrast scaffolding turn vague initial taste into an explicit brief transferable to peers? | Can heterogeneous teams surface hidden misalignments, codify conditional rules on boundary specimens, and apply them consistently without AI? |
| **System Scaffolding** | Negation decomposition · raw/RRF retrieval · single structured-facet diagnostic pairs · **AI hypothesis locked until first user judgment** | Blind per-member submission → **simultaneous reveal** · 2×2 mismatch diagnosis (`same words / diff picks`, `diff words / same picks`, `same picks / diff reasons`) · peer-prediction Brier score |
| **Human Agency** | Photo region focus pin `(x, y)` · explicit hypothesis `approve / edit / reject` · card order lock during judgment · **Undo stack** | `AI draft → team approved` rule versioning (`v1 → v2`) · explicit **Rule-Breaker** edge cases · shared physical-inspection queue |
| **Outputs & Transfer** | Positive/counterexample brief + physical checks + retrospective reflection (`.md`/`.json`) + score-hidden **transfer check** | Consensus rules + open exceptions + peer calibration + score-hidden **independent review agreement** (`.md`/`.json`) |

---

## System Architecture

<p align="center">
  <img src="docs/assets/architecture-overview-en.svg" alt="Multimodal CMF System Architecture" width="100%" />
</p>

```mermaid
flowchart LR
  Q["Raw Design Brief + Local Reference Image"] --> N["Korean Negation Split & Demotion (cmf.retrieval)"]
  N --> R["RRF Search: Raw BM25 + Code-Verified Facets (172/190)"]
  R --> P["Single Structured-Facet Diagnostic Pairs"]
  P --> G["Post-Choice Hypothesis Reveal (Approve/Edit/Reject + Undo)"]
  G --> T["Score-Hidden Transfer Eval & M2 Append-Only JSONL Logs"]
```

---

## Quick Start (macOS / Windows)

The core system runs on **Python 3.10+ using the standard library only**—zero pip installs required. Run all commands from the repository root (on Windows, replace `python3` with `py -3` or `python` where appropriate).

### 1. Launch the Local Web Studio (Recommended)

```sh
python3 -m cmf.webapp --open
```

- **Localhost only & optional study lock:** Binds strictly to `http://127.0.0.1:8765/`. Pass `--study-lock` (or `?study_lock=1`) to prevent mid-pilot switching of experimental condition or retrieval index.
- **Default private catalog & cluster dedup:** Reads `~/Desktop/CMF-private/raw/2025`, streams 190 verified workbook photos on demand (`--no-workbook` disables images), and deduplicates the 8 duplicate physical clusters (`190 → 182`) in search and contrast pairs.
- **Hypothesis-to-filter & boundary transfer:** In Track A, a 1-facet contrast judgment can immediately push keep/avoid facets into search filters (`apply_pair_facet`), and blind transfer trials prioritize unseen single-facet boundary pairs.
- **Multi-device blind Track B collaboration:** Facilitators can copy per-member invite tokens (`?track=grp&session=...&member=...&token=...`) with server-enforced `403` isolation, 4s live polling, stricter Hit/Jaccard/Brier peer metrics, scope-weighted rules, and catalog `auto_constraint_audit`.
- **In-app annotation:** Use the top-bar **`독립 질의 수집` (Independent Query Collection)** drawer to label photo-derived queries (`relevant_ids`, `avoid_ids`) straight into an outside-repo `independent_queries.jsonl`.

### 2. CLI Pipeline & Evaluation Reference

| Task | Command | Purpose |
|---|---|---|
| **Raw Audit** | `python3 -m cmf.ingest --catalog-dir "$HOME/Desktop/CMF-private/raw/2025"` | Verify 2025 catalog rows and `INPUT` join integrity |
| **Locked Splits** | `python3 -m cmf.splits responses`<br>`python3 -m cmf.splits catalog` | Deterministic 112-participant set-stratified split & 190-specimen SHA-256 duplicate-cluster split (`182 clusters → 116/38/36`) |
| **LOPO Eval** | `python3 -m cmf.evaluation lopo --scope within-set` | Leave-one-participant-out eval with equal 5-set `set_macro`, `by_set`, and 5,000-draw bootstrap CIs |
| **Error Export** | `python3 -m cmf.evaluation errors --scope within-set --top 25 --export-cases "$HOME/Desktop/CMF-private/results/261212/cases.csv"` | Per-specimen error breakdown & blinded manual-coding CSV outside repo |
| **Catalog Benchmark** | `python3 -m cmf.benchmark --queries "<outside-repo>/independent_queries.jsonl"` | `Recall@20`, `nDCG@5`, `avoid_violation@5`, and `p50/p95` ms latency across `raw`, `expanded`, `rrf_metadata`, and external caches |
| **Multimodal Adapter** | `python3 -m cmf.adapters.multimodal check`<br>`python3 -m cmf.adapters.multimodal index --backend transformers --model BAAI/bge-m3 --local-files-only --out "$HOME/Desktop/CMF-private/cache/embeddings/catalog-bge-m3-text.json"`<br>`python3 -m cmf.adapters.multimodal lopo-eval --backend transformers --model BAAI/bge-m3 --local-files-only --out "$HOME/Desktop/CMF-private/results/261212/lopo-bge-m3.json"` | Inspect Apple Silicon MPS / HF / Ollama readiness, build cached dense indices (Ollama / local Transformers / EmbeddingGemma 2), and run within-set dense vs. BM25 LOPO ablations |
| **Pilot Analyzer** | `python3 -m cmf.analyze_sessions --csv-out "$HOME/Desktop/CMF-private/results/261212/pilot-summary.csv"` | Aggregate privacy-safe Track A/B condition metrics (`latency_ms`, focus pins, Brier, transfer agreement) for [`docs/pilot-protocol.md`](docs/pilot-protocol.md) |
| **Visual Report** | `python3 -m cmf.report --svg-dir docs/assets --lang both --html "$HOME/Desktop/CMF-private/results/261212/cmf-visual-report.html"` | Generate bilingual SVGs + CSP-locked offline visual HTML report outside repo |
| **CLI Demo** | `python3 -m cmf.studio individual`<br>`python3 -m cmf.studio group` | Terminal retrieval/contrast demo & offline HTML comparison sheets ([`STUDIO.md`](STUDIO.md)) |
| **Test Suite** | `python3 -m unittest discover -s tests` | Run all unit and local HTTP integration tests |

---

## Empirical Evidence & 2025 Catalog Audit

We strictly separate **confirmed prior results**, **implemented M0–M2 baselines**, and **proposed M3–M4 extensions**:

<p align="center">
  <img src="docs/assets/benchmark-charts-en.svg" alt="Verified Empirical Baselines, M0 LOPO, and 2025 Catalog Audit" width="100%" />
</p>

1. **Confirmed Prior Quantitative Baseline (`smartCMF-quantitative/final/INDEX.md` · `openai-3-large`):**
   - Across 5 stimulus sets (A–E, 36 specimens each) with disjoint splits: **Discriminative AUC `97.0%`**, **Top-5 `96.0%`**, **Top-1 `68.6%`** (label-shuffle control: Top-1 `2.8%`, Top-5 `13.8%`, AUC `49.9%`).
   - Increasing averaged responses from 1 → 10 lifts Top-1 from `10.8% → 64.5%`; stripping free text down to keywords lowers the within-set semantic gap from `.041 → .023`.
2. **Implemented M0 Local Text Baseline (`cmf.evaluation` · 112 participants, 4,032 queries, uncentered):**
   - Equal-weighted 5-set mean (`set_macro`): raw character n-gram BM25 achieves **Top-1 `23.90%` · Top-5 `53.12%` · Top-10 `70.51%` · MRR `.382`**; corpus auto-expansion drops Top-5 to **`51.91%` (`-1.21pp`)**, losing 221 previously retrieved queries vs. gaining 171 (`-50` net). Dropped queries disproportionately contain comparisons (`43.4%`), material/color cues (`36.2%`), and negations (`13.1%`).
3. **2025 New Catalog Provenance Audit (`cmf.evidence` · `cmf.splits`):**
   - **190 specimens** (`가전`/Appliance `62` · `뷰티`/Beauty `62` · `생활`/Living `66`), all with affective free-text descriptions (`190/190`) and verified embedded workbook photos (`190/190`).
   - `INPUT.csv` enrichment is strictly gated on NFKC case-folded code equality (**172 verified joins**; 14 code conflicts, 3 missing codes, and 1 unmatched row are isolated with `partial_unknown` provenance tracking).
   - Union-Find grouping on normalized codes and image SHA-256 digests clusters 190 rows into **182 unique physical specimens** (`8` cross-category duplicate pairs) before locked `train 116 / val 38 / test 36` splitting.
4. **Frozen Local Dense + BM25 Hybrid Ablation (`cmf.adapters.multimodal lopo-eval` · Apple M3 Pro MPS, same 112-participant / 4,032-query within-set LOPO):**
   - Lexical BM25 and dense multilingual/Korean embeddings are complementary under Reciprocal Rank Fusion (`k=60`):

   | Model (`set_macro`) | Dim | Dense Top-1 | Dense Top-5 | Dense MRR | RRF(+BM25) Top-1 | RRF(+BM25) Top-5 | RRF(+BM25) MRR |
   |---|---:|---:|---:|---:|---:|---:|---:|
   | `bm25_raw` Baseline | — | 23.90% | 53.12% | .3817 | — | — | — |
   | `BM-K/KoSimCSE-roberta` | 768 | 22.30% | 54.69% | .3780 | 27.67% | 61.66% | .4317 |
   | `BAAI/bge-m3` | 1024 | 27.64% | 61.17% | .4326 | **29.66%** | **63.60%** | **.4515** |

   - *(Note: these numbers come from participant-held-out prior-response LOPO; independent human-authored photo queries on the 190-specimen 2025 catalog remain pending collection via `독립 질의 수집`.)*
5. **Planned Next Phases (M3–M4):**
   - Once human-authored independent photo queries (`independent_queries.jsonl`) are collected, benchmark frozen **EmbeddingGemma 2** (text / photo / fused) and **Ollama** dense rankers head-to-head against `raw` BM25 and `BM25 + bge-m3` RRF on `cmf.benchmark`, followed by Track A & Track B human pilot studies (`docs/pilot-protocol.md`).

---

## Data Separation & Privacy Boundary

- **Strict Asset Isolation:** The 180-specimen prior response corpus and the 2025 190-specimen catalog share no trusted key and are never joined by row index or fuzzy name.
- **Code-Enforced External Writes:** Session state files (`*.state.json`), append-only M2 logs (`*.events.jsonl`), `independent_queries.jsonl`, blinded error-coding CSVs, offline HTML reports, and embedding caches enforce `not resolved.is_relative_to(repository)` (plus symlink rejection and `0o600` file modes) so private artifacts always stay outside the git tree (`~/Desktop/CMF-private/...`).
- **Clean Public Repository:** Zero proprietary CSVs/XLSXs, specimen images, raw participant utterances, model weights, or credentials exist in this repository.

---

## Repository Layout

```text
mutlimodal-CMF/
├── cmf/
│   ├── ingest.py         # 2025 catalog, INPUT, and prior response CSV audit
│   ├── workbook.py       # XLSX embedded image verification, SHA-256 index, streaming
│   ├── evidence.py       # Evidence cards (172 verified INPUT joins vs. 18 isolated)
│   ├── generation.py     # Korean character n-gram BM25, evidence expansion, group greedy pick
│   ├── retrieval.py      # Negation clause split/demotion, RRF, single-facet pairs, ranker hook
│   ├── splits.py         # Set-stratified & SHA-256 duplicate-cluster splits, provenance manifest
│   ├── evaluation.py     # Equal-weighted LOPO (set_macro/by_set), error summary, blinded CSV
│   ├── benchmark.py      # Independent catalog eval (Recall@20, nDCG@5, avoid_violation@5)
│   ├── analyze_sessions.py # Privacy-safe Track A/B pilot telemetry & CSV aggregator (M3)
│   ├── sessions.py       # Track A/B state, M2 JSONL logging, blind lock, rule versioning, transfer
│   ├── webapp.py         # 127.0.0.1 stdlib HTTP server & Track A/B REST APIs
│   ├── adapters/         # Optional EmbeddingGemma 2 (MPS) / Ollama dense & multimodal hooks
│   ├── studio.py         # CLI search/contrast demo & offline HTML comparison sheets
│   ├── gallery.py        # CSP-restricted offline HTML contact-sheet generator
│   ├── report.py         # Reproducible bilingual SVG charts & offline visual HTML report
│   └── static/           # Zero-JS-dep editorial web studio UI (index.html, styles.css, app.js)
├── docs/
│   ├── pilot-protocol.md # Turnkey Track A/B counterbalanced study & independent query guide
│   └── assets/           # Public editorial illustrations (JPG) & EN/KO SVG charts
├── tests/                # Unit & local HTTP integration test suite
├── README.md             # English README (Primary)
├── README.ko.md          # Korean README
└── STUDIO.md             # Detailed studio guide (Korean)
```
