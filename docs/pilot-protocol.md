# M3-HCI Pilot Study & Evaluation Protocol (`Track A · Ind` & `Track B · Grp`)

Turnkey study protocol for running controlled local pilot sessions with `python3 -m cmf.webapp`, collecting independent photo-grounded benchmark queries, and aggregating privacy-safe telemetry with `cmf.analyze_sessions`.

---

## 1. Independent Query Collection (Retrieval Ablation First)

Before comparing dense, LoRA-adapted, or multimodal rankers (`BM25` vs `BGE-M3` vs `EmbeddingGemma 2` vs `eg2_lora_xmodal` / `Ollama`):

1. Start the local studio (optionally with Stage 5 LoRA & multi-view visual index):
   ```sh
   python3 -m cmf.webapp --open
   ```
2. Open **`독립 질의 수집`** in the top bar (do not copy sentences from catalog cards). Collect a balanced mix across **3 required human query types**:
   - **(1) Photo-grounded description:** natural affective/visual/tactile description written while inspecting a specimen photo.
   - **(2) Blind design brief:** product-context design intent (target look, feel, and physical constraints) written *before* viewing target catalog specimens.
   - **(3) Specimen-anchored edit/modification query:** starting from an anchor specimen photo, specifying desired attribute changes (e.g., *"keep this warm woodgrain texture, make gloss lower and grip warmer"* — evaluates Composed Multimodal Retrieval).
3. Record balanced positive (`relevant_ids`), confusable negative (`avoid_ids`), and query-type notes; entries append to `~/Desktop/CMF-private/sessions/independent_queries.jsonl` (`0o600`).
4. Run offline evaluation (`Recall@20`, `nDCG@5`, `avoid_violation@5`, `p50/p95` ms):
   ```sh
   python3 -m cmf.benchmark --queries "$HOME/Desktop/CMF-private/sessions/independent_queries.jsonl"
   ```

---

## 2. Counterbalanced Experimental Designs

### Track A · Individual Intent Studio (`Ind`, 6-Sequence Balanced Williams Latin Square)

To eliminate interface order, learning, and fatigue effects across `diagnostic_pair` (single-facet diagnostic contrast + post-choice hypothesis gate), `free_compare`, and `list`, assign participants across all `3! = 6` condition permutations (`G1–G6`) paired with rotated brief scenarios (`S1`, `S2`, `S3`):

| Participant Block | Session 1 | Session 2 | Session 3 |
|---|---|---|---|
| **Block `G1` (`P1, P7, ...`)** | `S1 · diagnostic_pair` | `S2 · free_compare` | `S3 · list` |
| **Block `G2` (`P2, P8, ...`)** | `S2 · free_compare` | `S3 · list` | `S1 · diagnostic_pair` |
| **Block `G3` (`P3, P9, ...`)** | `S3 · list` | `S1 · diagnostic_pair` | `S2 · free_compare` |
| **Block `G4` (`P4, P10, ...`)** | `S1 · diagnostic_pair` | `S3 · list` | `S2 · free_compare` |
| **Block `G5` (`P5, P11, ...`)** | `S2 · list` | `S1 · free_compare` | `S3 · diagnostic_pair` |
| **Block `G6` (`P6, P12, ...`)** | `S3 · free_compare` | `S2 · diagnostic_pair` | `S1 · list` |

- **Optional Commercial Baseline (`facet_library`):** For full ACM CHI/UIST evaluations, add a standard metadata-only faceted filter baseline (`facet_library`: material/color/finish/process dropdowns + zoomed thumbnail list without contrast scaffolding, mirroring commercial CMF databases such as *Intops hida CMF Design Library*) as a fourth counterbalanced condition or between-subjects comparator.

### Track B · Team Shared Criteria Studio (`Grp`, Counterbalanced 3-Condition Team Study)

Compare `blind_reveal_diagnostic_rules` (full pipeline) vs. `blind_reveal` vs. `shared_board` across cross-functional teams of 2–4 members (CMF / ID / PM), counterbalancing condition order across teams (mirroring the 6-sequence Latin square for within-team sessions or stratified block randomization for between-team comparisons).

---

## 3. Standardized Korean CMF Brief Scenarios (Non-Proprietary Prompts)

1. **`S1` · 가전 손잡이 (부정어 + 온감 경계):**
   *"차분하고 고급스럽게, 병원 기구처럼 차갑지 않은 손잡이 마감"*
2. **`S2` · 뷰티 패키지 (촉감 vs 광택 트레이드오프):**
   *"손에 감기는 보송하고 따뜻한 무광이지만 번들거리거나 싸구려 고무처럼 보이지 않게"*
3. **`S3` · 리빙 오브제 (이해관계자 간 어휘 다의성):**
   *"공간에 자연스럽게 스며드는 담백하고 절제된 표면이지만 밋밋한 플라스틱 인상 회피"*

---

## 4. Facilitator Checklist & Timing

- **Pre-Session & Zero-Leakage Holdout Isolation (3 min):**
  - Run `python3 -m cmf.webapp --open --study-lock` (or pass `?track=ind&condition=diagnostic_pair&study_lock=1` per session block). Verify catalog telemetry shows `190` specimens, `190` verified photos, `172` INPUT joins, and `실험 조건 잠금`.
  - **Strict Transfer Holdout:** On session creation, `select_reserved_transfer_clusters()` deterministically reserves **16 category-stratified physical clusters** (`reserved_transfer_cluster_ids`) hidden from all exploration searches under `--study-lock`. Every specimen shown in search, team submission, or diagnosis reveal is recorded in `exposed_cluster_ids` via `record_exposed_clusters()`, and physical twins are excluded by `physical_cluster_id`.
  - **No Silent Fallback:** When generating transfer trials, `create_ind_transfer_trials()` and `create_grp_transfer_trials()` strictly exclude all interacted, exposed, and twin clusters; if unseen holdout clusters run out, they set `transfer_holdout_exhausted=True` and never silently recycle seen specimens.
  - Keep the Tier-C (`[추정·C]`) unverified physical/tactile notice visible; remind participants to queue uncertain tactile checks (`실물 확인 대기열`).
- **Track A Core Session (15–18 min / brief):**
  1. Enter raw brief in `원문 브리프`, review auto-split negations (`부정 표현 자동 분리`), optionally attach a local-only reference photo.
  2. Complete at least **2 contrast pair judgments** with reason + `(x, y)` photo focus pins before reviewing the unlocked AI hypothesis (`승인` / `수정 저장` / `거절`), optionally applying single-facet differences directly to search filters (`이 속성 차이를 검색 필터에 적용`).
  3. Curate `긍정 사례` & `제외 반례`, export `.md` / `.json` brief.
  4. **Transfer check (5 min):** Generate score-hidden boundary pairs (`새 검증 쌍 생성`), record `self`, `partner`, and optional `self_retest` judgments, and save `세션 회고` (`restored` / `discovered` / `mixed`).
- **Track B Core Session (25–30 min / team):**
  1. Setup team brief, constraints, and 2–4 members. Optionally bind `--host 0.0.0.0` on a closed lab LAN and share each participant's `?track=grp&session=...&member=...&token=...` link from Step 2 (`멀티 기기 블라인드 참여 링크`), or run single-device with shield screen switching.
  2. **Blind Step 2:** Each member submits brief interpretation + personal/project picks + reasons + peer predictions (`confidence` %) privately without seeing peers (4s live submission sync on multi-device links).
  3. **Reveal & Rules (Steps 3–4):** Facilitator triggers simultaneous reveal (`동시 공개 및 정렬 진단`), team reviews `2×2` mismatch cards & Hit/Jaccard/Brier metrics, promotes `AI 초안 → 팀 기준 승인` conditional rules (`v1 → v2`), and explicitly inspects surfaced `규칙 경계 반례 (Rule-Breakers)`.
  4. **Blind Transfer (Step 5):** Generate unseen holdout specimens (rule-breaker & rule-matched boundary specimens prioritized), collect independent judgments (`scores/peers` hidden), then trigger `독립 심사 집계 공개` (including catalog `auto_constraint_audit`) and export Team Decision Record `.md` / `.json`.

---

## 5. Post-Pilot Analysis Command (`cmf.analyze_sessions`)

Aggregate condition-level numeric & categorical metrics (zero raw participant text or PII emitted):

```sh
python3 -m cmf.analyze_sessions \
  --sessions-dir "$HOME/Desktop/CMF-private/sessions" \
  --csv-out "$HOME/Desktop/CMF-private/results/261212/pilot-summary.csv"
```
