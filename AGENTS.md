# Repository & Research Guidelines (`multimodal-CMF`)

## 1. Communication, Constraints & Three Runtimes

- Communicate with the user in **Korean**; keep repository docs, commit messages, and engineering specs concise and claim-hygienic.
- Never hardcode user-specific OS paths inside scripts, tests, or CLI defaults; document shared Desktop paths as `<HOME>/Desktop/...` (`~/Desktop/...` on macOS/zsh, `%USERPROFILE%\Desktop\...` on Windows/PowerShell 5.1).
- **Zero-dependency stdlib core:** Importing `cmf` (`cmf.webapp`, `cmf.retrieval`, `cmf.sessions`, `cmf.committee`, `cmf.nlp_alignment`, `cmf.rag`, `cmf.evaluation`, `cmf.report`, etc.) MUST remain Python 3.10+ stdlib-only. Any ML library (`torch`, `transformers`, `sentence-transformers`, `numpy`, `scipy`, `PIL`, `openpyxl`) is strictly lazy-imported inside `cmf/adapters/` or optional reader paths.
- **Strict frontend CSP (`cmf/static/*`):** Zero external `http(s)://` requests, zero inline `on*` handlers, zero `eval()`.
- **Three supported execution environments:**
  1. **Stdlib Core (`python3`):** Runs the local Web Studio (`python3 -m cmf.webapp --open`), retrieval, LOPO BM25, splits, session analysis, SVG/HTML report generation, and full unit suite without `pip install`.
  2. **Legacy Dense / BGE-M3 Conda Env (`valueconstellation-valuesnet`):** Provides `BAAI/bge-m3`, `BM-K/KoSimCSE-roberta`, `transformers 4.57.6`, and `PyTorch` (Apple MPS) for cached dense indexing, semantic ambiguity audit, and `BGE-M3` MRL/LoRA fine-tuning.
  3. **Isolated EmbeddingGemma 2 Venv (`<HOME>/Desktop/CMF-private/.venv-eg2`):** Python `3.12.4`, `torch 2.15.0` (MPS), `transformers 5.27.1`, `sentence-transformers 6.3.0`, `torchvision 0.29.2`, `pillow 13.0`, `numpy 2.5.5`, `scipy 1.18.1` — runs Apache 2.0 `google/embeddinggemma-2` (`270M` text + `170M` vision, native `768d`, MRL `128–768d`, `bfloat16` ONLY, never `float16`) offline via `HF_HUB_OFFLINE=1 --local-files-only`.
  4. **Optional Ollama Inference (user's normal shell outside sandbox TLS proxy):** `ollama pull embeddinggemma-2:440m-bf16-text-vision` + `/api/embed` via `cmf.adapters.multimodal.OllamaEmbeddingBackend` for inference only (PyTorch LoRA uses HuggingFace weights).

---

## 2. Workspace, Vault & Prior CHI/CMF Folder Map

| Role | Relative Path (`<HOME>/Desktop/...`) | Rules & Access Scope |
|---|---|---|
| **Public Code Repository** | `<HOME>/Desktop/github/mutlimodal-CMF` | Active repo (`main`, preserve `mutlimodal-CMF` spelling). Public code, tests, bilingual docs, SVGs only. Never commit raw data, secrets, caches, `.pt` weights, PII, or Obsidian note bodies. |
| **Private Data & ML Artifacts (`0o600`)** | `<HOME>/Desktop/CMF-private/` | Outside-repo vault holding `raw/2025/` + `raw/SHA256SUMS` (`6` verified raw files, read-only), `cache/embeddings/`, `results/261212/`, `results/261213/`, `sessions/`, `review/`, `.venv-eg2/`. All code writers enforce `not resolved.is_relative_to(repo)` and reject symlinks. |
| **Primary Obsidian Research Vault** | `<HOME>/Desktop/soohwan/10 Project/13 RESEARCH-PRIVATE/13.0 Future Preparing Research/multimodal-CMF` | Start at `CMF00 - Overview.md` and follow vault `AGENTS.md`. Layout: `00_핵심_보고서_및_가이드/` (`피규어_시각화/`), `01_공통_데이터_및_선행연구/`, `02_트랙A_개인_탐색_스튜디오/`, `03_트랙B_팀_기준맞추기_스튜디오/`, `99_구버전_보관소/YYYY-MM/`. NEVER run `git commit`/`git push` inside the vault. |
| **Prior Quantitative Authority (Read-Only)** | `<HOME>/Desktop/github/smartCMF-quantitative` | Authoritative 180-specimen / 4,032-response stats live in `final/INDEX.md`, `data/responses_long.csv`, `reports/`, `results/report_tables/`. **Never cite superseded `REPORT.md §0`.** |
| **Prior Industry Obsidian Notes (Read-Only)** | `<HOME>/Desktop/soohwan/10 Project/14 INDUSTRY/Smart CMF Project` | Early industry context (`CMF - Quantitative Matrix/`, `CMF-Data Crawling/`). Early `2025 KIDP` proposals in `<HOME>/Desktop/soohwan/70 ARCHIVE/71 PROJECT/2025 KIDP CMF 감성 언어 제안서`. |
| **Sibling Exploratory CMF Repos (Read-Only)** | `<HOME>/Desktop/github/cmf-affectiveExpression`<br>`<HOME>/Desktop/github/CMF-UserReviewCrawling`<br>`<HOME>/Desktop/github/reddit_CMF` | Separate historical/exploratory projects (GPT-5.1 image-to-affective scripts, e-commerce review crawling, `r/IndustrialDesign` Qwen3 topic map). Do not merge artifacts. |
| **Prior CHI 2026 Conceptual Ancestor (Read-Only)** | Obsidian: `<HOME>/Desktop/soohwan/10 Project/12 RESEARCH/2026 CHI - Social Influence by Mutli-Agents`<br>Repos: `FINAL-CHI26-Social-Influence-by-Multi-agents`, `CHI26-SIMA-SupplementaryMaterial` | Prior CHI 2026 SIMA / Devil's Advocate multi-agent social influence work informing Track A's hypothesis cohort & Devil's Advocate and Track B's group-alignment framing. |
| **Sibling Active CHI / Writing Context (Read-Only)** | Obsidian `12 RESEARCH/2027 CHI - Negotiation` & `2027 CHI - Value Constellation` (`<HOME>/Desktop/github/valueConstellation`); `<HOME>/Desktop/github/HCI-Academic-Writing-Skills` | Sibling CHI projects & shared `valueconstellation-valuesnet` conda runtime. Keep completely decoupled from `mutlimodal-CMF`. |

### Module Layout (`cmf/`)

- **Ingestion & Auditing:** `ingest.py`, `workbook.py`, `evidence.py`, `splits.py`
- **Core Retrieval, Scaffolding & Alignment:** `retrieval.py`, `generation.py`, `committee.py`, `nlp_alignment.py`, `rag.py`, `sessions.py`
- **Evaluation & Reporting:** `evaluation.py`, `benchmark.py`, `analyze_sessions.py`, `report.py`
- **Local Web Studio & CLI:** `webapp.py`, `studio.py`, `gallery.py`, `static/{index.html,styles.css,app.js}`, `docs/pilot-protocol.md`, `docs/assets/*.svg`
- **Lazy ML Adapters (`pip`-optional):** `adapters/multimodal.py`, `adapters/finetune.py`

---

## 3. Target Venues, Research Framing & Two Complementary Tracks

- **Target Venues:** **ACM UIST** (interactive multi-surface scaffolding architecture), **ACM CHI** (upcoming cycle, distinct from prior CHI 2026 SIMA — empirical & sociotechnical human-AI alignment), or **ACM TOCHI** (full end-to-end systems + IR/ML/NLP benchmark + longitudinal/transfer evaluation). Supports either two focused Track A / Track B conference papers or one integrated journal article.
- **Core Paradigm Shift (Post `CMF - HCI Research Reset`):** Do not treat retrieval accuracy as the final goal. Build **cognitive and collaborative scaffolding that leaves durable, transferable human/team judgment criteria after the system is turned off** (transfer-first evaluation on score-hidden unseen specimens).
- **Track A · Individual Intent Studio (`CMF-Ind`):** Resolves the single-user articulation bottleneck (1-rater Top-1 `10.8%` vs. 10-rater `64.5%`) without eroding designer agency: single-facet contrast pairs (`0/3 -> 3/3`), Bayesian 5-persona QBC committee (`hypothesis_committee`) locked until first choice, Devil's Advocate counter-arguments, 1-click facet filtering, and citation-locked multimodal reference-photo RAG.
- **Track B · Team Shared Criteria Studio (`CMF-Grp`):** Detects hidden lexical illusions ("same word, different specimen") and stylistic divergence ("different words, same specimen") via multi-device blind submission (`403` isolation, 4s sync) → simultaneous reveal → 2×2 diagnosis + structural claim/scope conflict & Lexicon-Referent Bridge → versioned conditional rules (`v1 -> v2`) with Rule-Breaker boundary objects → blind independent transfer review.
- **Majority-Bias Audit Policy:** Majority-favoring vs. minority-preserving weighting is tracked as an **analytical diagnostic lens** (`audit_rule_alignment`) rather than a fixed optimization objective.

---

## 4. Verified Analysis & Benchmark Ledger (Claim Hygiene Required!)

**Always keep scopes strictly separated. Never merge the prior 180-specimen corpus with the 2025 190-specimen catalog.**

### Invalid / Deprecated Numbers (NEVER Cite as Current Findings)
- **Do NOT cite:** old Obsidian figures `40.2%`, `74.3%` (legacy split-half centroid summary before within-set redesign), inflated unnormalized Gap `.087 / .064`, uncentered all-180 retrieval/AUC, set-centered all-180 retrieval (label-permutation null collapsed to AUC `35.2%`), or `smartCMF-quantitative/REPORT.md §0`.

### Scope 1 · Prior 180-Specimen Authoritative Corpus (`smartCMF-quantitative/final/INDEX.md`)
- **Dataset:** `180` specimens across `5` disjoint sets (`A–E`, `36` each), `112` participants, `4,032` Korean affective responses (`within-set` required because participant pool and specimen pool co-vary by set).
- **Within-Set Discrimination (`openai-3-large`):** Pair AUC **`97.0%`** (chance `50%`), Top-5 **`96.0%`** (`13.89%`), Top-1 **`68.6%`** (`2.78%`), within-set Gap **`0.0408`** (jackknife 95% CI `[0.0357, 0.0458]`; label-shuffle null drops to Top-1 `2.8%`, Top-5 `13.8%`, AUC `49.9%`).
- **Pooling & Abstraction Effects:** Pooling `1 -> 10` responses raises Top-1 from **`10.8% -> 64.5%`**; compressing raw responses into LLM keywords shrinks within-set Gap from **`.0408 -> .0234`**.
- **Participant-Centered All-180 Control:** `Top-1 50.5%`, `Top-5 80.4%`, `AUC 97.3%` — cite **only** alongside permutation null (`Top-1 0.49%`, `AUC 50.6%`) and distractor same-set share (`19.7%` vs `19.55%` chance).

### Scope 2 · M0 Text & Zero-Shot Dense LOPO (`112 participants · 4,032 queries · set_macro`)
- Evaluated on Apple M3 Pro (`36 GB` RAM, MPS, `k_rrf = 60`):
  - **Auto-Expanded BM25 (`M0` control):** Top-1 `23.32%`, Top-5 **`51.91%`** (**`-1.21%p`** vs raw; drops `221` vs gains `171`, harming comparison `43.4%`, material/color `36.2%`, negation `13.1%`).
  - **Raw BM25 (`M0` baseline):** Top-1 **`23.90%`**, Top-5 **`53.12%`**, Top-10 `70.51%`, MRR `.3817`, nDCG@10 `.4448`.
  - **Frozen `BM-K/KoSimCSE-roberta` (`768d`):** Dense Top-5 `54.69%`; **`BM25 + KoSimCSE` RRF:** Top-1 `27.67%`, Top-5 **`61.66%`**, MRR `.4317`, nDCG@10 `.5041`.
  - **Frozen `BAAI/bge-m3` (`1024d`):** Dense Top-5 `61.17%`; **`BM25 + BGE-M3` RRF:** Top-1 `29.66%`, Top-5 **`63.60%`**, Top-10 `79.41%`, MRR `.4515`, nDCG@10 `.5234`.
  - **Frozen `google/embeddinggemma-2` (`768d`, 270M text, Apache 2.0):** **`Top-1 33.96% · Top-5 68.76% · Top-10 82.90% · MRR .4974 · nDCG@10 .5688`** (`512d`: `34.25% / 68.27%`, `256d`: `32.90% / 67.02%`, `128d`: `28.72% / 63.25%`; naive 1:1 `BM25 + EG2 768d RRF` lowers to `66.44%` because weak BM25 pulls down strong EG2).

### Scope 3 · NLP Lexical Ambiguity Audit (`cmf.nlp_alignment`, `4,032` responses · `342` terms · `BAAI/bge-m3`)
- Highest cross-specimen ambiguity: **`질감`** (`167` specimens, `H_norm = 0.9606`, dispersion `0.3751`), **`촉감`** (`135`, `0.9155`), **`부드러운`** (`123`, `0.8932`), **`고급`** (`119`, `0.8840`), **`차가운`** (`118`, `0.8794`).
- Tightest physical grounding: **`오렌지`** (`7` specimens, `0.3482`), **`물결`** (`10`, `0.4018`), **`헤어라인`** (`11`, `0.4254`), **`우드`** (`11`, `0.4277`), **`나뭇결`** (`11`, `0.4405`).
- Synonym vs. opposite pair calibration (`BAAI/bge-m3`): `"차분한 무광"` vs `"정적인 매트"` Jaccard `0.00` but cosine **`0.6506`** vs opposite briefs `0.477–0.502`.

### Scope 4 · 2025 New Catalog Hardening, Pure Vision & Cross-Modal Audit (`raw/2025`)
- **Integrity & Deduplication:** `190` specimens (`가전 62 · 뷰티 62 · 생활 66`), `190/190` affective text + verified embedded photos (`SHA256SUMS 6/6 OK`), **`172/190`** `INPUT.csv` joins verified (`14` conflicts, `3` missing, `1` unmatched quarantined). Union-Find (`code + photo SHA-256`) collapses **`8`** physical twin pairs into **`182` unique physical clusters** (`116/38/36` catalog split; `110/36/36` cross-modal split).
- **Interactive Search Checks:** Negation-clause splitting (`parse_negated_clauses`) reduces cold/hospital false positives in Top-5 from **`4/5 -> 0/5`** (`46.0 ms`); structural contrast selector raises single-facet focus pairs **`0/3 -> 3/3`**.
- **Pure Vision k-NN Purity (`182` physical clusters, zero text):**
  - `CMFVisualFeatureBackend (64d)`: Macro Top-1 **`57.05%`** (`소재유형 76.97%`, `색상유형 70.37%`, `외관느낌 35.81%`, `카테고리 45.05%`), P@5 `52.37%`, MRR `.6952` (`45.5 KB`, `0.50 ms`).
  - **`EmbeddingGemma 2 Vision (768d)`:** Macro Top-1 **`68.00%`** (`+10.95%p`; `소재유형 82.42%`, `색상유형 82.96%`, **`외관느낌 56.08%` [`+20.27%p`]**, `카테고리 50.55%`), P@5 `61.81%`, MRR `.7767` (`546 KB`, `5.12 ms`; `512d 67.36%`, `256d 66.58%`, `128d 65.03%`).
  - Twin recovery (`8` pairs / `16` queries): both achieve **`87.5%`** (`14/16`) Top-1 & Top-5.
- **Zero-Shot Cross-Modal (`Korean Affective Text -> Pure Photo`, `182` clusters):**
  - Random baseline: `R@1 0.55% · R@5 2.75% · R@10 5.49% · R@20 10.99% · Med Rank 91.5`.
  - **`EG2 768d`:** **`R@1 45.60%` (83× random) · `R@5 73.63%` · `R@10 80.22%` · `R@20 84.07%` · `MRR 0.5795` · `Med Rank 2.0`**. (`512d`: `43.96% / 73.08% / 80.77%`, `256d`: `41.76% / 70.33% / 79.12%`, `128d`: `30.22% / 54.95% / 69.23%`).

### Scope 5 · Fine-Tuning Audit & 3-Split 5-Seed Bootstrap Evaluation (`cmf.adapters.finetune`)
- **v1 (`35s` MLP) Root-Cause Audit & Fixes:** v1 trained a 2-layer MLP over frozen cached vectors, not the Transformer backbone, and suffered 3 defects that caused validation to peak at Epoch 2 and collapse thereafter: (1) `matryoshka_infonce_loss` multiplied all logits by `0.35` instead of adding hard negatives cleanly without false-negative collisions; (2) training sampled specimen centroids instead of genuine individual `(u_i, v_j)` pairs per specimen without specimen-unique batching; (3) `LoRALinear` kept weights in `float16` rather than `float32` over `bfloat16` base weights.
- **v2 `ContrastiveProjectionAdapter` (`5` seeds `2025..2029` · `5,000`-resample paired bootstrap & Wilcoxon, `results/261213/`):**
  - **`BGE-M3` (`527,617` params, `~8–16s`/seed):** Significantly improves Top-5/Top-10/nDCG@10 across all 3 strict disjoint splits:
    - `unseen_participant` (`828q`, 23 users): `frozen` `63.06%` → `adapted_v2_1024d` `65.62±0.46%` Top-5; **`BM25 + adapted_v2 RRF`**: Top-5 **`68.67±1.06%`** (`+3.80%p` vs `frozen_rrf`, participant bootstrap `p=0.0002`, Wilcoxon `p=0.0013`), Top-10 **`85.15±0.38%`**, nDCG@10 **`.5624±.0018`** (`p=0.0308`).
    - `unseen_specimen` (`784q`, 35 unseen specs, `1-of-36` pool): `frozen` `63.10%` → `adapted_v2_1024d` **`68.90±0.61%`** (participant Top-5 `+5.48%p, p=0.0056`); **`BM25 + adapted_v2 RRF`**: Top-5 **`70.06±0.51%`** (query Top-5 `+4.40%p, p=0.0008`), Top-10 `84.86%`, nDCG@10 **`.5706±.0021`** (`1-of-7 unseen_only`: Top-1 `56.73% -> 59.63%`, nDCG@10 `.7964 -> .8143`).
    - `double_unseen` (`161q`, 23 unseen users × 35 unseen specs): `frozen` `66.57%` → `adapted_v2_1024d` **`76.20±2.01%`** (participant Top-5 `+8.07%p, p=0.0204`), **`BM25 + adapted_v2 RRF`**: Top-5 `74.04±0.69%`, Top-10 `89.00%`, nDCG@10 **`.6096±.0112`**.
  - **`EmbeddingGemma 2` (`395,777` params):** Frozen `EG2` already leads cleanly (`unseen_participant` `72.44% / .5874`; `unseen_specimen` `70.78% / .5930`, Top-1 **`38.19%`**; `double_unseen` `75.43% / .6250`, `1-of-7` Top-5 **`99.43%`**). Post-hoc static MLP `adapted_v2_768d` (`71.48%`, `71.51%`, `75.60%`) does not surpass frozen EG2 Top-1 (`38.19% -> 32.92%`, `p=0.0002`), validating **upper-layer Transformer Backbone LoRA**.
- **Real Upper-Layer Transformer Backbone LoRA (`last-8` text / `last-4 text + 2 vision`, `float32` LoRA over `bfloat16` base, zero NaNs, `results/261213/finetune-rigorous-eval.json`):**
  - `BGE-M3 unseen_participant` (`393,216` params = `0.0692%`, `207.87s`): `lora_512d` `30.50% / 65.08%`, `bm25+lora_rrf` `31.78% / 67.47%` (`ndcg10 .5535`, `p=0.0002` vs BM25).
  - `BGE-M3 double_unseen` (`393,216` params = `0.0692%`, `93.15s`): `frozen` `66.57%` → **`lora_1024d` `75.14%`** (`Top-1 39.71%`, `ndcg10 .6065`, `p=0.0008` Top-5 / `p=0.0002` nDCG@10); **`BM25+lora_rrf`**: `39.93%` Top-1, `73.57%` Top-5, `89.00%` Top-10, **`.6250` nDCG@10** (`p=0.0008`).
  - `EmbeddingGemma 2 Text unseen_participant` (`370,688` params = `0.1366%`, `171.96s`): `frozen` `34.56% / 72.44% / .5874` → **`lora_768d` `39.22% Top-1` (`+4.66%p`, `p=0.0002`), `72.81% Top-5`, `87.44% Top-10`, `MRR .5453` (`p=0.0002`), `nDCG@10 .6181` (`p=0.0002`)**; `lora_256d` `73.44%` Top-5.
  - **`EmbeddingGemma 2 Cross-Modal 2025` (`110/36/36` unseen clusters, `299,008` params = `0.0681%`, `341.49s`):** Unseen 36-cluster test: `frozen 768d` `R@1 55.56% / R@5 86.11% / R@10 94.44% / MRR 0.6719` → **`LoRA 768d` `R@1 75.00% (+19.44%p) / R@5 94.44% / R@10 100.0% / MRR 0.8454`** (5,000 bootstrap `p=0.0004`, Wilcoxon `p=0.0090`); `512d` **`77.78%` R@1 / `.8630` MRR**, `256d` `75.00% / 97.22%`.
- **Stage 3 & 4 Implemented:** `cmf.report` + `cmf.paper_figures` output `9` bilingual dashboard SVG pairs (`18` files) + `14` standalone ACM CHI/UIST paper SVG pairs (`28` files under `docs/assets/paper/`) = **`46` SVGs total**, plus offline `0o600` HTML report (`cmf-visual-report-v2.html`); Web Studio UX v2.1 adds zero-state 3-step journey strip, drag/paste reference photo upload, contextual next-step ribbon, instant category filter pills, collapsed researcher disclosure, and `1`/`2` contrast shortcuts.
- **261213-v2 Comprehensive Re-Verification Ledger (`results/261213-v2/`):**
  - **Stage 1 (Truncation & Full Pool):** `182/182` cluster descriptions exceed `128` tokens (`median 294.5`, `max 468`). Full-182 `512`-token frozen EG2 MRR `.6298` (`R@1 50.00%`) vs LoRA v2 `.7579` (`unseen_36`: `.9106`).
  - **Stage 2 (Provenance Properties `cmf.properties`):** `328` Tier-C catalog narrative measurements extracted across `111/190` specimens (`pencil_hardness 92`, `roughness_ra_um 78`, `gloss_gu 20`, **`0` Tier-A lab records**); `126/190` cross-modal conflict alerts (`105` no-Tier-A, `32` soft-vs-rigid, `12` warm-vs-metal). Hard explicit constraints (`M6`) eliminate `explicit_violation@5` (`46.88%/47.50% -> 0.00%`, `Sat@5 100.0%`).
  - **Stage 3 (6-View Image Audit):** Full-182 cross-modal MRR: `luminance_only .3342` < `global .5795` < `center_crop .5925` < `foreground .5986` < `texture_patches .6146 (R@5 79.67%)` < `multi_view_fusion .6422` (`256d R@1 53.85% / MRR .6459`). Honest caveats: twin recovery is `100%` identical-photo vs `50%` different-photo (`n=4`), and `소재유형` k-NN (`82.42%`) trails majority baseline (`84.24%`).
  - **Stage 4 (Leak-Free `M0–M7`, 5-Fold, Multi-Seed, LOCO, CIR):** Zero `affective_text` in any catalog index: `M0_bm25_metadata` MRR `.1099` vs `M2_text_lora_v2` `.7902 (R@1 69.44%, R@5 94.44%)`, `M5` `.7728`, `M6` `.7774`, `M7` `.8839` *(sim)*. Group 5-Fold (`n=182`) lifts MRR `.5795±.0686 -> .7185±.0360 (p=.0002)`; 5-seed Text LoRA full-182 `MRR .7824±.0136`; LOCO gains in `가전 (.3972->.5281, p=.0012)` & `생활 (.7121->.8010, p=.038)`, honest drop in `뷰티 (.6355->.5431, p=.097)`. On `60` CIR pairs, `text_only .1562 > late_rrf .1006 > untrained native composed .0416`.
  - **Stage 5 (Live Web Studio E2E):** `--lora-weights` + Candidate Union Fusion + multi-view cache serves `full_query R@5 63.89%, MRR@20 .4591, p50 227.8ms`, adds `25.45` visual-only candidates, passes `4/4` multi-turn persistence/filter checks (`parse_negated_clauses` self-penalty noted on `10/36` long essays in `CMFSearchEngine`).

### Scope 6 · Offline Simulations (Non-Human Benchmarks)
- **Track A QBC Committee (`cmf.committee`, `182` clusters `127/55`, `5` personas, `5` clicks):** Mean Kendall $\tau$: `single_facet` `0.7835`, `random_pair` `0.8284`, **`hypothesis_committee` `0.8944` (`0.9998` at click 5)**.
- **Stage 6 6-Regime Robustness (`stage6-committee-robustness.json`):** `in_model τ .6819 / Acc 98.6%`, `blended .6792 / 92.5%`, `phys_priority .3955`, `mid_drift .3567`, `noisy_click_20% .3438`, `out_of_model .1180` (vs `random .2258`), demonstrating why `12%` tempering, Undo, and free-search escape remain mandatory.
- **Stage 6 HCI Hardening (`docs/pilot-protocol.md`, `cmf/sessions.py`, `cmf/webapp.py`):** 6-sequence balanced Williams Latin Square, optional commercial `facet_library` baseline, 3 query types, pre-reserved 16-cluster `--study-lock` holdout + twin/exposed isolation (`transfer_holdout_exhausted=True` with zero silent fallback).
- **Track B Synthetic 35-Team 2-vs-1 Baseline (`261212/group.json`):** Minority-aware aggregation shifts minority Top-3 recall `+9.43%p` and majority `-4.57%p`.

### Remaining Human / Paper-Readiness Gates (Cannot Be Automated)
1. **2025 Independent Human Queries:** Collect genuine photo-grounded queries via Web Studio **`독립 질의 수집`** → run `python3 -m cmf.benchmark`.
2. **Blinded Expansion Error Coding:** Manually code `<HOME>/Desktop/CMF-private/results/261212/blinded-expansion-cases.csv`.
3. **Human Pilot Studies (`M3`, `docs/pilot-protocol.md`):** Run `--study-lock` Track A & Track B sessions and aggregate with `python3 -m cmf.analyze_sessions`.
4. **Full-Text Literature & Zotero Import:** Read full PDFs for top priority papers (*MaterialVellum*, *WhittleSearch*, *Jury Learning*, and NLP alignment references).

---

## 5. Git Workflow & Obsidian Vault Rules

- **Staged Commits:** Implement bounded stages, review after each stage, commit with explicit `git add <files>`, verify tests (`unittest discover -s tests` + optional ML tests), type/syntax checks (`compileall`, `node --check`), `git diff --check`, and `git ls-files` privacy check before pushing (`git push` without `--force`).
- **Obsidian Vault:** Edit notes under `multimodal-CMF` freely using `<PREFIX> - Title (Ver.MAJOR.MINOR.PATCH · YYMMDD)` (`CMF`, `Ind`, `Grp`), archive superseded notes under `99_구버전_보관소/YYYY-MM/` + `CMF - Archive Index`, keep `CMF00 - Overview.md` filename fixed, and **never** run `git commit` or `git push` inside the Obsidian vault.
