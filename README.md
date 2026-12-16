<div align="center">

<img src="docs/assets/hero-banner.jpg" alt="Multimodal CMF Research Studio — Material Swatches and Alignment Guides" width="100%" />

# Multimodal CMF · Intent & Shared Criteria Studio

**English · [한국어 (`README.ko.md`)](README.ko.md)**

**A zero-dependency local HCI research system for affective Korean CMF (Color · Material · Finish) retrieval, individual intent scaffolding (Track A), and team shared criteria alignment & transfer (Track B).**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B%20Stdlib%20Core-1b4965?style=flat-square)](#quick-start)
[![Zero Core Dependencies](https://img.shields.io/badge/Core%20Dependencies-Zero-235c44?style=flat-square)](#quick-start)
[![Privacy](https://img.shields.io/badge/Raw%20Data%20%26%20Logs-Outside%20Repo%200o600-8f5d14?style=flat-square)](#system-architecture--privacy-boundary)
[![Tracks](https://img.shields.io/badge/Tracks-Ind%20%26%20Grp%20Studio-a63d24?style=flat-square)](#two-complementary-research-tracks)

**[New here? 5-minute guide (`docs/guide.md`)](docs/guide.md)** · [In Five Minutes](#in-five-minutes) · [Why It Matters](#why-it-matters) · [Pipeline](#end-to-end-pipeline) · [Two Tracks](#two-complementary-research-tracks) · [Empirical Results](#verified-empirical-results) · [Paper Figures](docs/assets/paper/) · [Quick Start](#quick-start) · [Studio Guide (`STUDIO.md`, KO)](STUDIO.md)

</div>

---

## In Five Minutes

> **In one sentence:** Designers choose materials with *feeling words* ("calm and premium"). Instead of letting an AI pick for them, this tool helps people and teams **build judgment criteria they can use themselves**. The research checks whether those criteria **persist after the tool is turned off**.

<p align="center">
  <img src="docs/assets/explain/explain-01-problem-en.svg" alt="The problem: words and materials do not line up" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/explain/explain-02-how-en.svg" alt="Five steps: search engine (foundation) → scaffolding (main contribution) → transfer (what we measure)" width="100%" />
</p>

| Question | Short answer |
|---|---|
| What is it? | A local web studio that finds material samples (182) from text and photos, then helps people **refine their criteria** through contrasts, clarifying questions and counter-arguments |
| Who is it for? | A designer working alone (**Track A**) and a design team deciding together (**Track B**) |
| What is new? | It is designed and measured for **criteria that stay with people (transfer)**, not for search accuracy |
| Where are we? | The engine and both studios are built and verified offline. **Human pilots** come next |

The two tracks, the engine in pictures, results so far and the roadmap are explained with a glossary in the **[5-minute guide (`docs/guide.md`)](docs/guide.md)**. Everything below is the researcher-level detail.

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
<p align="center"><sub><b>Pipeline.</b> A shared retrieval core (input → negation split &amp; dedup → hybrid ranking) feeds Track A (individual) and Track B (team).</sub></p>

<p align="center">
  <img src="docs/assets/rag-rerank-flow-en.svg" alt="Fine-Tuned Embeddings + 3-Layer Reranking + Citation-Locked Multimodal RAG Pipeline" width="100%" />
</p>
<p align="center"><sub><b>Retrieval stack.</b> Tuned text + photo embeddings → three-layer re-ranking → RAG that may only cite retrieved specimen IDs.</sub></p>

---

## Two Complementary Research Tracks

<p align="center">
  <img src="docs/assets/explain/explain-03-tracks-en.svg" alt="Track A individual intent scaffolding vs Track B team shared criteria, with the 2×2 diagnosis" width="100%" />
</p>
<p align="center"><sub><b>Two tracks.</b> Track A: pick first, then see the AI's guess. Track B: pick privately, reveal at once, and let a 2×2 table surface "same word, different samples".</sub></p>

| Dimension | Track A · Individual Intent Studio (`Ind`) | Track B · Team Shared Criteria Studio (`Grp`) |
|---|---|---|
| **Core Goal** | Turn vague initial taste into an explicit brief another designer can apply accurately. | Surface hidden team misalignments, codify conditional rules, and verify consistent independent review. |
| **System Scaffolding** | Negation-aware RRF · physical cluster dedup (`190 → 182`) · 1-facet pairs · **QBC Hypothesis Committee (`hypothesis_committee`) locked until first pick** · **64-d/EG2 visual RRF & citation-locked Multimodal RAG (`cmf/rag.py`)** · **UX v2.1** (3-step journey, category pills, next-step ribbon) | Multi-device invite links (`403` isolation, 4s sync) · simultaneous reveal · 2×2 diagnosis (lexical + `BGE-M3`) · **NLP scope/aspect conflict & Lexicon-Referent Bridge** · Hit/Jaccard/Brier |
| **Human Control** | Photo focus pin `(x, y)` · **drag-drop/paste reference photo** · **`1`/`2` contrast shortcuts** · hypothesis & Devil's Advocate `approve / edit / reject` · 1-click filter apply · **Undo stack** | `AI draft → team approved` rules (`v1 → v2`) · **pluralistic minority-preserving audit** · scope-weighted **Rule-Breaker** checks · trajectory tracking |
| **Transfer Verification** | Score-hidden unseen boundary pairs (self / partner / retest agreement) + exportable `.md` / `.json` brief | Score-hidden independent review + pairwise agreement + catalog `auto_constraint_audit` + `.md` / `.json` decision record |

> **How the tracks connect:** Track A helps each designer articulate concrete positive/negative boundaries *before* joining a team meeting; Track B's team edge cases and Rule-Breakers feed back into richer individual contrast criteria.

---

## Verified Empirical Results

<p align="center">
  <img src="docs/assets/before-after-scorecard-en.svg" alt="Multimodal CMF Before and After Verified Impact Scorecard" width="100%" />
</p>
<p align="center"><sub><b>Overview.</b> Six before → after shifts, each tied to its own evaluation scope (prior 180-specimen LOPO, 2025 190 → 182-cluster catalog, offline simulation).</sub></p>

We keep three scopes strictly apart: **confirmed prior results**, **implemented within-set LOPO ablations**, and **pending human-authored catalog benchmarks**. Every figure below is a standalone vector file in [`docs/assets/paper/`](docs/assets/paper/) (`figNN-*-en.svg` English, `figNN-*.svg` Korean), regenerated from one stats ledger by `python3 -m cmf.report`.

### 1. Confirmed Prior Signal (`smartCMF-quantitative/final/INDEX.md` · `openai-3-large`)

<p align="center">
  <img src="docs/assets/paper/fig01-prior-pooling-signal-en.svg" alt="Fig. 01 Prior signal versus label shuffle and the pooling effect" width="86%" />
</p>
<p align="center"><sub><b>Fig. 01.</b> Within-set discrimination vs. label-shuffle control (a) and why a single designer's text under-specifies the target (b).</sub></p>

- Across 5 stimulus sets (A–E, 36 specimens each, disjoint splits): **AUC `97.0%` · Top-5 `96.0%` · Top-1 `68.6%`** (label-shuffle control: Top-1 `2.8%`, Top-5 `13.8%`, AUC `49.9%`).
- Pooling responses `1 → 10` raises Top-1 from **`10.8% → 64.5%`**; reducing free text to keywords shrinks the within-set semantic gap from **`.041 → .023`**.

### 2. Local Text & Frozen Dense + BM25 Hybrid LOPO (`112 participants · 4,032 queries · set_macro`)

<p align="center">
  <img src="docs/assets/paper/fig02-lopo-retrieval-progression-en.svg" alt="Fig. 02 Within-set LOPO retrieval progression from BM25 to EmbeddingGemma 2" width="86%" />
</p>
<p align="center"><sub><b>Fig. 02.</b> Participant-held-out Top-5 from lexical BM25 to frozen <code>EmbeddingGemma 2</code> (768d), equal-weighted 5-set mean.</sub></p>

Equal-weighted 5-set mean on Apple M3 Pro (MPS, frozen zero-shot, `k_rrf = 60`). Auto-expanding raw BM25 hurts Top-5 (`-1.21pp`, losing `221` queries heavy in comparisons `43.4%`, material/color `36.2%`, negations `13.1%`), combining BM25 with `BAAI/bge-m3` via RRF lifts Top-5 by **`+10.48pp`**, and zero-shot `google/embeddinggemma-2` (`768d`, 270M text) reaches **`68.76%` Top-5 (`+15.64pp`)**:

| Method (`set_macro` · within-set LOPO) | Dim | Top-1 | Top-5 | Top-10 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| Auto-Expanded BM25 (`M0` control) | — | 23.32% | 51.91% | 69.09% | .3760 | — |
| Raw BM25 (`M0` baseline) | — | 23.90% | 53.12% | 70.51% | .3817 | .4448 |
| `BM-K/KoSimCSE-roberta` (Dense) | 768 | 22.30% | 54.69% | 73.27% | .3780 | .4496 |
| `BM25 + KoSimCSE-roberta` (**RRF**) | 768 | 27.67% | 61.66% | 77.97% | .4317 | .5041 |
| `BAAI/bge-m3` (Dense) | 1024 | 27.64% | 61.17% | 77.41% | .4326 | .5033 |
| `BM25 + BAAI/bge-m3` (**RRF**) | 1024 | 29.66% | 63.60% | 79.41% | .4515 | .5234 |
| `google/embeddinggemma-2` (MRL 256d) | 256 | 32.90% | 67.02% | 82.22% | .4844 | .5567 |
| **`google/embeddinggemma-2` (Frozen 768d)** | **768** | **33.96%** | **68.76%** | **82.90%** | **.4974** | **.5688** |

> *Scope boundary:* The table above evaluates participant-held-out prior responses (180 specimens; naive 1:1 `BM25 + EG2` RRF lowers to `66.44%` because weak lexical BM25 pulls down EG2). Human-authored 2025 catalog queries (`independent_queries.jsonl`) await collection via **`질의 수집`** and `cmf.benchmark`.

### 3. 2025 Catalog Provenance & Hardening Audit (`190 specimens`)
- **Complete multimodal records:** `190/190` affective descriptions (`Appliance 62 · Beauty 62 · Living 66`) and `190/190` verified embedded workbook photos, indexed into `190` 64-d optical/texture descriptors (`cmf-visual-64d`), `EmbeddingGemma 2` `128–768d` vision caches, and fused multimodal indices.
- **Strict metadata join:** NFKC case-folded code matching verifies **`172/190`** `INPUT.csv` joins and isolates **`18`** unverified rows (`14` conflicts, `3` missing codes, `1` unmatched).
- **Physical cluster deduplication:** Union-Find on normalized codes + photo SHA-256 collapses **`8`** cross-category duplicate pairs into **`182` unique physical specimens** across both search/contrast pairs and locked splits (`116/38/36` catalog; `110/36/36` cross-modal).

### 4. Strict Unseen Splits, Training Audit & Real Backbone LoRA

<p align="center">
  <img src="docs/assets/paper/fig03-three-split-generalization-en.svg" alt="Fig. 03 Top-5 across unseen-participant, unseen-specimen and double-unseen splits" width="86%" />
</p>
<p align="center"><sub><b>Fig. 03.</b> Top-5 on three disjoint splits (5 seeds, 5,000 paired bootstraps). The fifth bar is the best adapted model per split (EG2 LoRA 256d · EG2 v2 · BGE LoRA 1024d).</sub></p>

<p align="center">
  <img src="docs/assets/paper/fig04-training-dynamics-v1-vs-v2-en.svg" alt="Fig. 04 Validation Top-5 of the buggy v1 MLP versus the fixed v2 adapter" width="86%" />
</p>
<p align="center"><sub><b>Fig. 04.</b> Held-out validation Top-5 over 16 epochs: the v1 MLP peaks at E2 and collapses; the fixed v2 adapter peaks at E7 and holds.</sub></p>

<p align="center">
  <img src="docs/assets/finetune-ollama-map-en.svg" alt="What each fine-tuning approach trains, and the Ollama versus Hugging Face runtimes" width="100%" />
</p>
<p align="center"><sub><b>Fine-tuning map.</b> (a) What each approach trains: a head on cached vectors (v1, v2) vs. LoRA inside the upper encoder layers. (b) Ollama serves inference only; LoRA training runs in the offline Hugging Face venv.</sub></p>

<p align="center">
  <img src="docs/assets/paper/fig05-backbone-lora-text-gains-en.svg" alt="Fig. 05 Upper-layer Transformer backbone LoRA gains on EG2 and BGE-M3" width="86%" />
</p>
<p align="center"><sub><b>Fig. 05.</b> Upper-layer Transformer LoRA (<code>float32</code> adapters over a frozen <code>bfloat16</code> base, &lt;0.14% trainable parameters): hollow = frozen, filled = LoRA; p-values from 5,000 paired bootstraps.</sub></p>

- *Root-cause fixes (`v1 → v2`):* Fixing `0.35` InfoNCE logit scaling, centroid sampling (now sampling genuine individual `(u_i, v_j)` pairs), and `fp16` precision (now `float32` LoRA over `bfloat16` base) eliminated Epoch-2 collapse (`v2` climbs to `60.02%` at E7 and holds `~58.5%` through E16).
- *Disjoint splits (`5` seeds `2025..2029` + `5,000` paired bootstraps; upper `last-8` Transformer LoRA `<0.14%` params):*

| Strict Unseen Split (Queries) | BM25 | Frozen BGE | `BGE v2 + RRF` (5-seed Mean ± SD) | Frozen EG2 768d | Real Transformer Backbone LoRA (`MPS`) |
|---|---:|---:|---:|---:|---|
| **Unseen Participant** (`828q`) | 55.67% | 63.06% | **68.67±1.06%** (`p=.0002`, nDCG `.5624`) | 72.44% | **`EG2 LoRA`**: **Top-1 `39.22%`** (`+4.66pp, p=.0002`), nDCG `.6181`, 256d Top-5 **`73.44%`** |
| **Unseen Specimen** (`784q`) | 56.47% | 63.10% | **70.06±0.51%** (`p=.0004`, nDCG `.5706`) | 70.78% | Post-hoc MLP lowers EG2 Top-1 (`38.19→32.92%`), validating backbone LoRA |
| **Double Unseen** (`161q`) | 59.43% | 66.57% | 74.04±0.69% (`v2 Dense 76.20±2.01%`) | 75.43% | **`BGE LoRA 1024d`**: **Top-5 `75.14%`** (`p=.0008`), Top-1 `39.71%`, RRF nDCG **`.6250`** |

### 5. 2025 Pure Vision, Zero-Shot Cross-Modal & Cross-Modal Backbone LoRA

<p align="center">
  <img src="docs/assets/paper/fig06-pure-vision-knn-purity-en.svg" alt="Fig. 06 Photo-only k-NN purity of 64d visual features versus EmbeddingGemma 2 Vision" width="86%" />
</p>
<p align="center"><sub><b>Fig. 06.</b> Photo-only k-NN Top-1 purity over 182 physical clusters (zero text): handcrafted 64d features vs. <code>EmbeddingGemma 2</code> Vision 768d.</sub></p>

<p align="center">
  <img src="docs/assets/paper/fig07-crossmodal-zeroshot-and-lora-en.svg" alt="Fig. 07 Zero-shot Korean text to photo retrieval and cross-modal backbone LoRA" width="86%" />
</p>
<p align="center"><sub><b>Fig. 07.</b> Korean affective text → unseen material photo. (a) Zero-shot on 182 clusters. (b) Backbone LoRA on 36 unseen clusters (frozen vs. LoRA).</sub></p>

<p align="center">
  <img src="docs/assets/paper/fig08-matryoshka-efficiency-curve-en.svg" alt="Fig. 08 Matryoshka dimension versus accuracy and storage" width="86%" />
</p>
<p align="center"><sub><b>Fig. 08.</b> Matryoshka truncation (128–768d) vs. accuracy and cache size. Three metrics share one axis; cross-modal LoRA was evaluated at 256/512/768d only.</sub></p>

| Multimodal Evaluation | Scope & Pool | Baseline / Pre-LoRA | `EmbeddingGemma 2` / After LoRA | Key Finding |
|---|---|---|---|---|
| **Pure Vision k-NN** (zero text) | `182` clusters (`4` facets) | 64-d optical `57.05%` (`35.81%` Finish Feel) | **EG2 Vision 768d `68.00%`** (Finish Feel **`56.08%`**) | **`+20.27pp`** Finish Feel gain; twin recovery **`87.5%`** (`14/16`) |
| **Zero-Shot Cross-Modal** (`Text → Photo`) | `182` clusters (MRL `128–768d`) | Random `0.55%` R@1 (`Med Rank 91.5`) | **EG2 768d `45.60%` R@1 · `73.63%` R@5 · `80.22%` R@10** | **`83×`** random R@1 (`Med Rank 2.0`); 256d holds `41.76% / 70.33%` |
| **Cross-Modal Backbone LoRA** | `110 / 36 / 36` unseen clusters (`299,008` params `0.068%`, `341.5s`) | Frozen `768d`: `55.56%` R@1 · `86.11%` R@5 · MRR `.6719` | **LoRA `768d`: `75.00%` R@1 · `94.44%` R@5 · `100.0%` R@10 · MRR `.8454`** | Bootstrap MRR `p=.0004`, Wilcoxon `p=.0090`; `512d` **`77.78%` R@1 / `.8630` MRR** |

> **Correction (2026-12-15):** The frozen cross-modal baseline above (`55.56%` R@1) **truncated queries at 128 tokens**. The untruncated (512-token) frozen baseline is `69.4%` (model comparison below); read the LoRA gain against that baseline.

### 5-b. Four Similar-Size Multimodal Embedding Models · Before vs. After Fine-Tuning (`261215-model-zoo`)

<p align="center">
  <img src="docs/assets/explain/explain-05-results-en.svg" alt="R@1 before and after fine-tuning for EmbeddingGemma 2, Korean CLIP and SigLIP 2 so400m/base" width="100%" />
</p>
<p align="center"><sub><b>Model comparison.</b> 2025 catalog, 182 clusters in a category-stratified group 5-fold (each test fold holds 36–38 unseen samples; 3 seeds per fold), full affective text → photo. Hollow = as downloaded; filled = mean with one shared recipe (attention LoRA on the top 25% of each layer stack, symmetric InfoNCE). p-values are cluster × seed hierarchical-bootstrap MRR with Holm correction.</sub></p>

| Model (same LoRA recipe) | Text token limit | Frozen R@1 / MRR | LoRA R@1 / MRR | 182-photo pool MRR frozen → LoRA | Holm p |
|---|---:|---:|---:|---:|---:|
| **`google/embeddinggemma-2`** | 512 | 68.1% / .763 | **83.2% / .896** | **.574 → .740** | <.001 |
| `Bingsu/clip-vit-large-patch14-ko` | 77 | 40.7% / .561 | 57.7% / .712 | .296 → .471 | <.001 |
| `google/siglip2-so400m-patch14-384` | 64 | 26.4% / .407 | 38.3% / .528 | .211 → .300 | <.001 |
| `google/siglip2-base-patch16-256` | 64 | 15.9% / .310 | 20.2% / .356 | .119 → .161 | .016 |

- All non-EG2 models **truncate 100%** of the affective texts (median 287–346 tokens), which caps them before and after tuning.
- Photo-only k-NN purity is similar across all four (69–71%); the gap is on the **text side**.
- `jina-clip-v2` (CC-BY-NC) was excluded: it is incompatible with transformers 5.
- **Shortcut probe:** with colour and material words removed from the descriptions, EG2 LoRA keeps a 182-pool MRR of `.583`. For the other three models, a query of only those words beats the full text, so they are close to word matching. Chunk-and-average encoding lifts Korean CLIP from `.295` to `.443`, so much of the gap comes from token limits.
- The earlier single split (one 36-sample test, `69.4→90.6%`) was on the lucky side, and SigLIP2-base, which looked flat there, shows a small but significant gain under 5-fold. Cite the 5-fold numbers.
- Queries are catalog descriptions, not independent human queries; read these as offline results.

### 6. `261213-v2` Deep Verification: Length, Tier-C Properties, Multi-View, 5-Fold / LOCO & Live Web Studio

<p align="center">
  <img src="docs/assets/paper/fig11-pool-length-and-multiview-en.svg" alt="Fig. 11 Pool size and token length sensitivity, and multi-view cross-modal MRR" width="86%" />
</p>
<p align="center"><sub><b>Fig. 11.</b> Pool size (36 vs. 182) &amp; truncation recovery (128 → 512 tokens) (a); full-182 cross-modal MRR across 6 image representations (b).</sub></p>

<p align="center">
  <img src="docs/assets/paper/fig12-m0-m7-ablation-and-constraints-en.svg" alt="Fig. 12 Leak-free M0-M7 full-182 ablation and explicit constraint benchmark" width="86%" />
</p>
<p align="center"><sub><b>Fig. 12.</b> Zero affective text in M0–M7 indexes (a; M7 = 1-click oracle sim); explicit physical/negative constraint enforcement (b).</sub></p>

<p align="center">
  <img src="docs/assets/paper/fig13-kfold-seed-loco-generalization-en.svg" alt="Fig. 13 Group 5-Fold CV, multi-seed stability, and Leave-One-Category-Out MRR" width="86%" />
</p>
<p align="center"><sub><b>Fig. 13.</b> 182-cluster Group 5-Fold &amp; multi-seed variance (a); Leave-One-Category-Out showing honest domain shift on Beauty (b).</sub></p>

- **Token Truncation & Pool Sensitivity (`fig11a`):** Tokenizing all `182` cluster descriptions shows `182/182` exceed `128` tokens (`median 294.5`, `max 468`). Evaluating on the full `182`-cluster catalog (`512` tok) drops frozen R@1 to `50.00%` (`MRR .6298`), while multi-length Text LoRA v2 recovers **`R@1 69.44% · R@5 94.44% · MRR .7902`**.
- **Provenance-Tracked Physical Properties (`fig12b`, `fig14b`):** `cmf.properties` extracts `328` catalog narrative measurements across `111/190` specimens (`pencil_hardness 92`, `roughness_ra_um 78`, `wear_resistance 50`, `thickness_um 46`, `tensile_mpa 31`, `gloss_gu 20`) and **`0` Tier-A certified lab records** (`[C]` badge preserved), Alerts are split by comparability: **conflict** only for same-construct pairs (gloss word vs GU, `4` specimens), **check** for cross-construct prompts (`47`: soft look vs rigid `32`, gloss word vs registry tag `13`, warm vs metal `12`), and **note** for provenance (`105` without lab values). Gloss/matte words in the affective prose agree with the registry `외관느낌` tag in `80%` [`68–88%`] of `60` comparable clusters, κ `.59` (exploratory). Enforcing explicit physical/avoid rules (`M6`) cuts `explicit_violation@5` from **`46.88% / 47.50% → 0.00%`**; this is rule compliance against the same extracted values, not physical verification (`Constraint Sat@5 100.0%`, `Compat nDCG@5 .6703`).
- **Multi-View Image Audit & Honest Twin Caveat (`fig11b`):** Across `182` clusters (full pool, zero LoRA), cross-modal MRR increases monotonically from `luminance_only .3342` → `global .5795` → `center_crop .5925` → `foreground .5986` → `texture_patches .6146 (R@5 79.67%)` → **`multi_view_fusion .6422`** (`256d R@1 53.85% / MRR .6459`). Two honest caveats remain: twin recovery splits into `identical photo 100%` vs. `different photo 50% (n=4)`, and `소재유형` photo k-NN (`82.42%`) trails majority class (`84.24%`).
- **Leak-Free `M0–M7`, Group 5-Fold CV, Multi-Seed, LOCO & CIR (`fig12a`, `fig13`):** With zero `affective_text` in catalog indexes, `M0_bm25_metadata` scores `MRR .1099` (`R@5 13.89%`) vs. `M2_text_lora_v2` `.7902`, `M5_mm_mat` `.7728`, `M6_physical_tier_c` `.7774`, and `M7_1click_oracle_sim` `.8839` *(offline sim)*. Group 5-Fold (`182` clusters) raises MRR `.5795±.0686 → .7185±.0360` (`p=.0002`); 5-seed Text LoRA holds `MRR .7824±.0136` (`R@5 92.78±1.52%`). LOCO improves `Appliance (.3972→.5281, p=.0012)` and `Living (.7121→.8010, p=.038)`, while honestly exposing domain shift on held-out `Beauty (.6355→.5431, p=.097)`. On `60` composed edit pairs, `text_only` (`.1562`) beats `late_rrf` (`.1006`) and untrained native `composed` (`.0416`).
- **Live Web Studio E2E (`--lora-weights` + Candidate Union Fusion):** Serving `eg2-cmf-lora-v2-text.pt` + multi-view gallery over HTTP reaches `R@5 63.89% · MRR@20 .4591` (`p50 227.8ms`) and adds `25.45` visual-only union candidates on composed photo turns (`4/4` multi-turn ref-photo & filter checks passing); profiling reveals `parse_negated_clauses()` self-penalizes `10/36` long catalog essays in `CMFSearchEngine`.
- **2026 Model & Literature Positioning:** Benchmarks contextualize `google/embeddinggemma-2` alongside 2026 peers (`SigLIP 2`, `Qwen3-VL-Embedding`, `jina-embeddings-v4`) and CMF perception/material literature (*Seeing Through Touch* CVPR '26, *Touch100k*, *OpenSubstance*, Soft Contrastive Learning).

### 7. Lexical Ambiguity Audit & Offline QBC Robustness Simulation

<p align="center">
  <img src="docs/assets/paper/fig09-lexical-ambiguity-entropy-en.svg" alt="Fig. 09 Normalized specimen entropy of abstract versus physical CMF terms" width="86%" />
</p>
<p align="center"><sub><b>Fig. 09.</b> Normalized specimen entropy over 4,032 responses: abstract feel words (red) scatter across many specimens; physical terms (green) stay anchored.</sub></p>

<p align="center">
  <img src="docs/assets/paper/fig10-qbc-and-scaffolding-impact-en.svg" alt="Fig. 10 Offline QBC hypothesis committee simulation versus random and single-facet pairs" width="86%" />
</p>
<p align="center"><sub><b>Fig. 10.</b> Offline simulation, not a human study: Kendall τ to a latent persona over 5 clicks for three pair-selection policies.</sub></p>

<p align="center">
  <img src="docs/assets/paper/fig14-committee-robustness-and-tierc-en.svg" alt="Fig. 14 6-regime committee robustness simulation and Tier-C property/conflict audit" width="86%" />
</p>
<p align="center"><sub><b>Fig. 14.</b> Offline 6-regime committee stress-test (a; not human data) and 190-specimen Tier-C narrative properties vs. cross-modal conflict alerts (b).</sub></p>

- **4,032-response ambiguity audit (`cmf.nlp_alignment`, `342` terms + `BAAI/bge-m3`):** Abstract feel terms scatter across specimens—highest normalized entropy **`질감`** (`167` specimens, `H_norm = .9606`) and **`촉감`** (`135`, `.9155`)—while physical descriptors stay tightly grounded (**`오렌지`** `7` / `.3482`, **`우드`** `11` / `.4277`, **`헤어라인`** `11` / `.4254`), motivating Track B's **Lexicon-Referent Bridge**.
- **Offline QBC & 6-Regime Robustness Simulation (`cmf.committee`):** Across `182` clusters (`127/55`), `hypothesis_committee` excels on in-model (`mean τ .6819 · final .8926 · pair acc 98.6%`) and blended 2-persona users (`τ .6792 · 92.5%`), but honestly degrades under out-of-model personas (`τ .1180` vs. `random_pair .2258`), 20% click noise (`τ .3438`), and unmodeled Tier-C physical priority conflicts (`τ .3955`)—empirically justifying `12%` posterior tempering, Undo, and free-search escape hatches *(offline simulation; human pilot evidence pending)*.
- **Counterbalanced Pilot Hardening (`docs/pilot-protocol.md`):** Upgrades Track A to a **6-sequence balanced Williams Latin Square**, optional commercial `facet_library` baseline, 3 query types (photo-grounded, blind brief, edit), and strict `--study-lock` 16-cluster holdout + twin isolation (`transfer_holdout_exhausted=True`, zero silent recycling).

### 8. From Findings to Design Decisions

<p align="center">
  <img src="docs/assets/research-insights-atlas-en.svg" alt="Empirical Findings to System Design Decisions Atlas" width="100%" />
</p>
<p align="center"><sub><b>Design atlas.</b> Each measured finding (left) and the design decision it motivated (right).</sub></p>

### 9. New Scaffolding Features & Next Steps

- **Track A · clarifying vague words (`detect_query_ambiguity`):**
  - When a query word spreads across many appearances or materials in the catalog, a clarifying question appears above the results.
    - Example: `질감` ("texture") → glossy 34 / rough 28 / rubber-like 20 / stone-like 11.
  - Each option applies as a filter in one click.
  - It is catalog-grounded and takes about 1–3 ms.
- **Track B · same word, different samples (`find_shared_term_referent_splits`):**
  - When two members use the same word but their picks share no appearance or material, the 2×2 diagnosis card flags it.

<p align="center">
  <img src="docs/assets/explain/explain-06-roadmap-en.svg" alt="Roadmap: done, next without people, needs people" width="100%" />
</p>
<p align="center"><sub><b>Roadmap.</b> Offline work fills in the design rationale; the main claim (transfer) can only be confirmed with human pilots.</sub></p>


---

## Quick Start

The core runs on **Python 3.10+ standard library only** (zero `pip install`). Run from the repository root (on Windows, replace `python3` with `py -3` or `python`).

### 1. Launch the Local Web Studio (Stdlib Core)
```sh
python3 -m cmf.webapp --open
```
Binds strictly to `http://127.0.0.1:8765/`, loads `~/Desktop/CMF-private/raw/2025` with on-demand verified photos (`--no-workbook` for text-only), and saves all sessions outside the repo (`~/Desktop/CMF-private/sessions`).

### 2. Enable Multimodal Visual-Text RAG, EmbeddingGemma 2, or Ollama (Optional ML Envs)
```sh
# A) BGE-M3 + Visual 1088d RAG + Track B semantic similarity
python -m cmf.webapp --open \
  --embedding-cache "mm=$HOME/Desktop/CMF-private/cache/embeddings/catalog-bge-m3-visual-multimodal.json"

# B) Offline EmbeddingGemma 2 (Apache 2.0) in isolated .venv-eg2 with LoRA + Multi-View Visual RAG
HF_HUB_OFFLINE=1 "$HOME/Desktop/CMF-private/.venv-eg2/bin/python" -m cmf.webapp --open \
  --lora-weights "$HOME/Desktop/CMF-private/cache/embeddings/eg2-cmf-lora-v2-text.pt"

# C) Ollama local inference outside sandbox proxy (inference-only; PyTorch LoRA uses HuggingFace weights)
ollama pull embeddinggemma-2:440m-bf16-text-vision
python3 -m cmf.webapp --open --ollama-model embeddinggemma-2:440m-bf16-text-vision
```
UX v2.1 includes a 3-step zero-state journey strip, drag-and-drop & clipboard paste reference photo upload directly onto the brief capsule, instant category pills (`전체 · 가전 · 뷰티 · 생활`), a contextual next-step guide ribbon, collapsed researcher disclosure (`<details>`), and `1`/`2` compare shortcuts.

### 3. Lock Conditions for Human Pilot Studies (`docs/pilot-protocol.md`)
```sh
python3 -m cmf.webapp --study-lock --open
```
Prevents mid-session switching of experimental conditions or retrieval modes and generates per-member invite links for multi-device blind Track B sessions.

<details>
<summary><strong>Full CLI Pipeline &amp; Evaluation Reference (12 commands)</strong></summary>

| Task | Command | Purpose |
|---|---|---|
| **Raw Audit** | `python3 -m cmf.ingest --catalog-dir "$HOME/Desktop/CMF-private/raw/2025"` | Verify 2025 catalog rows and `INPUT` join integrity |
| **Locked Splits** | `python3 -m cmf.splits responses` · `python3 -m cmf.splits catalog` | Deterministic 112-participant & 182-cluster (`116/38/36`) splits |
| **LOPO Eval** | `python3 -m cmf.evaluation lopo --scope within-set` | Participant-held-out `set_macro`, `by_set`, 5,000-draw bootstrap CIs |
| **Error Export** | `python3 -m cmf.evaluation errors --scope within-set --top 25 --export-cases "$HOME/Desktop/CMF-private/results/261212/cases.csv"` | Specimen error breakdown & blinded coding CSV outside repo |
| **Catalog Benchmark** | `python3 -m cmf.benchmark --queries "<outside-repo>/independent_queries.jsonl"` | `Recall@20`, `nDCG@5`, `avoid_violation@5`, `p50/p95` ms latency |
| **Dense / Multimodal** | `python3 -m cmf.adapters.multimodal check` · `index` · `vision-audit` · `lopo-eval` | Inspect MPS/HF/Ollama, build `64-d` & `EG2` caches, run pure-vision/cross-modal & LOPO audits |
| **NLP & QBC Sim** | `python3 -m cmf.nlp_alignment ambiguity-audit`<br>`python3 -m cmf.committee simulate` · `robustness` | Run 4,032-response ambiguity audit (`BGE-M3`) and 182-cluster QBC & 6-regime robustness simulations |
| **Properties Audit** | `python3 -m cmf.properties audit --catalog-dir "$HOME/Desktop/CMF-private/raw/2025"` | Audit Tier-C physical measurements & cross-modal conflicts |
| **MRL / LoRA Train** | `python -m cmf.adapters.finetune adapt-cached --split-mode double_unseen --seeds 2025,2026,2027,2028,2029`<br>`python -m cmf.adapters.finetune lora-backbone --last-n-layers 8`<br>`python -m cmf.adapters.finetune lora-embeddinggemma2 --epochs 3` | Multi-seed MRL v2 (`5,000`-resample bootstrap) & real upper-layer `float32`-over-`bfloat16` Transformer LoRA (text + 2025 cross-modal) |
| **Model Comparison** | `python -m cmf.adapters.model_zoo --models eg2,clip-ko,siglip2-so400m,siglip2-base --seeds 2025,2026,2027,2028,2029 --out "$HOME/Desktop/CMF-private/results/261215-model-zoo/model-zoo-main.json"` | Similar-size multimodal embedding models, before vs. after one shared LoRA recipe (ML venv) |
| **Explainer Figures** | `python3 -m cmf.explainers --svg-dir docs/assets/explain` | Six plain-language figures for first-time readers, Korean + English |
| **Pilot Analyzer** | `python3 -m cmf.analyze_sessions --csv-out "$HOME/Desktop/CMF-private/results/261212/pilot-summary.csv"` | Privacy-safe Track A/B condition summary (`latency_ms`, focus pins, Jaccard/Brier, transfer) |
| **Visual Report** | `python3 -m cmf.report --svg-dir docs/assets --lang both --html "$HOME/Desktop/CMF-private/results/261213-v2/cmf-visual-report-v2.html"` | Regenerate all 46 bilingual SVGs (9 dashboards + 14 standalone paper pairs) + `0o600` offline HTML report |
| **CLI Demo** | `python3 -m cmf.studio individual` · `python3 -m cmf.studio group` | Terminal retrieval/contrast demo & offline HTML sheets ([`STUDIO.md`](STUDIO.md)) |
| **Test Suite** | `python3 -m unittest discover -s tests` | Run all stdlib unit/HTTP tests (+ `.venv-eg2` for ML/PyTorch LoRA tests) |

</details>

---

## System Architecture & Privacy Boundary

<p align="center">
  <img src="docs/assets/architecture-overview-en.svg" alt="Multimodal CMF System Architecture" width="100%" />
</p>
<p align="center"><sub><b>Architecture.</b> Two data assets that are never joined, the stdlib retrieval core with optional ML adapters, outside-repo <code>0o600</code> state, and the two studios.</sub></p>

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
│   ├── properties.py       # Tier-C narrative physical extraction & cross-modal conflict audit
│   ├── generation.py       # Korean char n-gram BM25, evidence expansion, group greedy pick
│   ├── retrieval.py        # Negation split/demotion, cluster dedup, RRF, 1-facet pairs
│   ├── committee.py        # Track A 5-persona QBC pairwise active selector & Devil's Advocate
│   ├── nlp_alignment.py    # Track B Korean claim/scope extraction, Lexicon Bridge & pluralistic audit
│   ├── rag.py              # Strictly specimen-cited Multimodal RAG grounding synthesis
│   ├── splits.py           # Set-stratified & SHA-256 physical-cluster splits + manifest
│   ├── evaluation.py       # Equal-weighted LOPO (set_macro/by_set), errors, blinded CSV
│   ├── benchmark.py        # Independent query catalog benchmark (Recall@20, nDCG@5)
│   ├── analyze_sessions.py # Privacy-safe Track A/B pilot aggregator (M3)
│   ├── sessions.py         # Track A/B state, M2 JSONL logs, token blind lock, transfer, audit
│   ├── webapp.py           # 127.0.0.1 stdlib HTTP server, REST APIs, auto semantic/visual wiring
│   ├── adapters/           # Optional visual_cmf / Transformers / Ollama / EmbeddingGemma 2 / pure-PyTorch LoRA+MRL / model_zoo comparison
│   ├── studio.py           # CLI search/contrast demo & offline HTML comparison sheets
│   ├── gallery.py          # CSP-restricted offline HTML contact-sheet generator
│   ├── report.py           # Reproducible bilingual SVGs & offline HTML visual report
│   ├── paper_figures.py    # Standalone Fig01-14 paper figures (no in-image titles)
│   ├── diagrams.py         # Pipeline, architecture, retrieval-stack, fine-tuning, atlas & scorecard diagrams
│   ├── explainers.py       # Six plain-language explainer figures (problem, flow, tracks, engine, results, roadmap)
│   ├── figkit.py           # Shared minimal SVG drawing kit
│   └── static/             # Zero-JS-dep editorial web studio UI (index.html, styles.css, app.js)
├── docs/
│   ├── guide.md / guide.ko.md  # Five-minute guide for first-time readers (6 figures, glossary, FAQ)
│   ├── pilot-protocol.md   # Track A/B 6-sequence Latin square, holdout isolation & 3 query types
│   └── assets/             # Editorial JPGs, dashboard SVG pairs, paper/ Fig01-14 SVG pairs, explain/ 6 explainer pairs
├── tests/                  # Unit & local HTTP integration test suite
├── README.md               # English README (Primary)
├── README.ko.md            # Korean README
└── STUDIO.md               # Studio user guide (Korean)
```

</details>
