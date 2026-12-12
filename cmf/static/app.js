(() => {
  "use strict";

  const state = {
    meta: null,
    ind: {
      sessionId: null,
      session: null,
      search: null,
      diagnosticPairs: [],
      referencedCards: {},
      transferMetrics: null,
      tray: "candidates",
      staleOrder: false,
      localDraft: {
        keep_terms: [],
        avoid_terms: [],
        unsure_notes: [],
        keep_facets: {},
        avoid_facets: {},
      },
      freeCompareSelection: [],
      focusPoint: null,
      refPhotoUrl: null,
    },
    grp: {
      sessionId: null,
      view: null,
      activeViewer: null,
      draftPersonal: [],
      draftProject: [],
      draftReasons: {},
      pickerItems: [],
    },
  };

  function el(tag, attrs = {}, children = []) {
    const node = document.createElement(tag);
    for (const [key, val] of Object.entries(attrs)) {
      if (val === null || val === undefined || val === false) continue;
      if (key === "className") {
        node.className = val;
      } else if (key === "dataset") {
        for (const [dk, dv] of Object.entries(val)) node.dataset[dk] = String(dv);
      } else if (key.startsWith("on") && typeof val === "function") {
        node.addEventListener(key.slice(2).toLowerCase(), val);
      } else if (key === "value") {
        node.value = val;
      } else if (key === "checked") {
        node.checked = Boolean(val);
      } else if (key === "disabled") {
        node.disabled = Boolean(val);
      } else if (key === "hidden") {
        node.hidden = Boolean(val);
      } else {
        node.setAttribute(key, String(val));
      }
    }
    for (const child of Array.isArray(children) ? children : [children]) {
      if (child === null || child === undefined) continue;
      node.appendChild(typeof child === "string" ? document.createTextNode(child) : child);
    }
    return node;
  }

  function showToast(message) {
    const box = document.getElementById("toast");
    box.textContent = message;
    box.hidden = false;
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => {
      box.hidden = true;
    }, 3200);
  }

  async function api(url, options = {}) {
    const opts = { ...options };
    if (opts.body && typeof opts.body !== "string") {
      opts.headers = { "Content-Type": "application/json", ...(opts.headers || {}) };
      opts.body = JSON.stringify(opts.body);
    }
    const resp = await fetch(url, opts);
    const contentType = resp.headers.get("Content-Type") || "";
    const payload = contentType.includes("application/json") ? await resp.json() : await resp.text();
    if (!resp.ok) {
      const msg = (payload && payload.error) || `HTTP ${resp.status}`;
      throw new Error(msg);
    }
    return payload;
  }

  function formatProvenanceBadge(card) {
    if (card.input_join_status === "verified_code_match") {
      return el("span", { className: "pill sage" }, "INPUT 코드검증됨");
    }
    if (card.input_join_status === "code_conflict") {
      return el("span", { className: "pill terracotta" }, "INPUT 코드상충·격리");
    }
    return el("span", { className: "pill amber" }, "INPUT 미연결");
  }

  function formatConstraintBadge(check) {
    if (!check) return null;
    if (check.status === "violated") {
      return el("span", { className: "pill terracotta" }, "조건 충돌");
    }
    if (check.status === "partial_unknown") {
      return el("span", { className: "pill amber" }, "조건 일부 결측");
    }
    if (check.matched && check.matched.length > 0) {
      return el("span", { className: "pill sage" }, "조건 일치");
    }
    return null;
  }

  function renderCardMedia(card, rankLabel = "", interactiveSide = null) {
    const wrap = el("div", {
      className: `card-media ${interactiveSide ? "pair-pinnable" : ""}`,
      title: interactiveSide ? "사진에서 주목한 위치를 클릭해 표시할 수 있습니다" : "",
    });
    if (card.has_image && card.image_url) {
      wrap.appendChild(el("img", { src: card.image_url, alt: `${card.specimen_id} 시편 사진`, loading: "lazy" }));
    } else {
      wrap.appendChild(el("div", { className: "no-photo" }, "검증된 사진 없음"));
    }
    if (rankLabel) {
      wrap.appendChild(el("span", { className: "card-rank-tag" }, rankLabel));
    }
    if (interactiveSide) {
      const fp = state.ind.focusPoint;
      if (fp && fp.side === interactiveSide) {
        wrap.appendChild(
          el("span", {
            className: "focus-pin-dot",
            style: `left:${(fp.x * 100).toFixed(1)}%;top:${(fp.y * 100).toFixed(1)}%;`,
          })
        );
      }
      wrap.addEventListener("click", (ev) => {
        const rect = wrap.getBoundingClientRect();
        const x = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(1, rect.width)));
        const y = Math.max(0, Math.min(1, (ev.clientY - rect.top) / Math.max(1, rect.height)));
        state.ind.focusPoint = { side: interactiveSide, x, y };
        const existing = wrap.querySelector(".focus-pin-dot");
        if (existing) existing.remove();
        wrap.appendChild(
          el("span", {
            className: "focus-pin-dot",
            style: `left:${(x * 100).toFixed(1)}%;top:${(y * 100).toFixed(1)}%;`,
          })
        );
        const focusInput = document.getElementById("ind-pair-focus");
        if (focusInput && !focusInput.value.trim()) {
          focusInput.value = `${interactiveSide} 사진 위치 (${Math.round(x * 100)}%, ${Math.round(y * 100)}%)`;
        }
      });
    }
    return wrap;
  }

  function openEvidenceModal(card) {
    const modal = document.getElementById("evidence-modal");
    document.getElementById("evidence-modal-title").textContent = `${card.specimen_id} · ${card.name}`;
    const dl = el("dl", { className: "detail-dl" }, [
      el("dt", {}, "카탈로그 출처"),
      el("dd", {}, `${card.source_file} (행 ${card.source_row})`),
      el("dt", {}, "샘플 코드명"),
      el("dd", {}, card.code || "(없음)"),
      el("dt", {}, "감성 원문"),
      el("dd", {}, card.affective_text),
      el("dt", {}, "INPUT 조인 상태"),
      el("dd", {}, card.input_join_status),
      el("dt", {}, "사진 검증"),
      el("dd", {}, card.has_image ? `${card.workbook_name} · SHA256 ${String(card.image_sha256 || "").slice(0, 16)}…` : "없음"),
      el("dt", {}, "관측된 구조/카탈로그 속성"),
      el("dd", {}, Object.entries(card.observed_facets || {}).map(([k, v]) => `${k}=${v}`).join(" | ") || "없음"),
      el("dt", {}, "결측 항목"),
      el("dd", {}, (card.missing_fields || []).join(", ") || "없음"),
      el("dt", {}, "관찰된 모달리티"),
      el("dd", {}, (card.observation_modes || []).join(", ")),
      el("dt", {}, "미검증 모달리티 (실물 확인 필요)"),
      el("dd", {}, (card.unverified_modalities || []).join(", ")),
    ]);
    document.getElementById("evidence-modal-body").replaceChildren(
      card.has_image && card.image_url ? renderCardMedia(card, card.specimen_id) : null,
      dl
    );
    modal.showModal();
  }

  // ---------------------------------------------------------------------------
  // Track Tabs & Meta
  // ---------------------------------------------------------------------------
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const track = btn.dataset.track;
      document.getElementById("track-ind").hidden = track !== "ind";
      document.getElementById("track-grp").hidden = track !== "grp";
    });
  });

  function updateFacetDatalist() {
    const key = document.getElementById("ind-facet-key").value;
    const dl = document.getElementById("facet-val-list");
    const opts = (state.meta && state.meta.facet_options && state.meta.facet_options[key]) || [];
    dl.replaceChildren(...opts.map((val) => el("option", { value: val })));
  }

  async function refreshSessionSelects() {
    try {
      const [indList, grpList] = await Promise.all([api("/api/ind/sessions"), api("/api/grp/sessions")]);
      const indSel = document.getElementById("ind-session-select");
      indSel.replaceChildren(
        el("option", { value: "" }, "-- 새 세션 시작 --"),
        ...(indList.sessions || []).map((s) =>
          el("option", { value: s.session_id }, `${s.session_id} · ${s.preview}`)
        )
      );
      if (state.ind.sessionId) indSel.value = state.ind.sessionId;

      const grpSel = document.getElementById("grp-session-select");
      grpSel.replaceChildren(
        el("option", { value: "" }, "-- 새 팀 세션 --"),
        ...(grpList.sessions || []).map((s) =>
          el("option", { value: s.session_id }, `${s.session_id} · ${s.preview}`)
        )
      );
      if (state.grp.sessionId) grpSel.value = state.grp.sessionId;
    } catch (_) {
      // Non-fatal
    }
  }

  async function loadMeta() {
    try {
      const meta = await api("/api/meta");
      state.meta = meta;
      const box = document.getElementById("meta-badges");
      box.replaceChildren(
        el("span", { className: "badge" }, `시편 ${meta.catalog_specimens}`),
        el("span", { className: "badge" }, `검증 사진 ${meta.verified_photos}`),
        el("span", { className: "badge" }, `INPUT 검증 ${meta.verified_input_joins}`),
        el("span", { className: "badge" }, `hash ${meta.dataset_hash}`)
      );
      updateFacetDatalist();
      await loadGrpPicker("");
      await refreshSessionSelects();

      const savedInd = localStorage.getItem("cmf_ind_sid");
      if (savedInd) {
        try {
          const view = await api(`/api/ind/sessions/${encodeURIComponent(savedInd)}`);
          document.getElementById("ind-raw-brief").value = view.session.raw_brief || "";
          document.getElementById("ind-condition").value = view.session.condition || "diagnostic_pair";
          document.getElementById("ind-mode").value = view.session.retrieval_mode || "raw";
          document.getElementById("ind-rerank").checked = Boolean(view.session.use_feedback_rerank);
          applyIndView(view);
        } catch (_) {
          localStorage.removeItem("cmf_ind_sid");
        }
      }

      const savedGrp = localStorage.getItem("cmf_grp_sid");
      if (savedGrp) {
        try {
          const gview = await api(`/api/grp/sessions/${encodeURIComponent(savedGrp)}`);
          state.grp.sessionId = gview.session_id;
          state.grp.view = gview;
          state.grp.activeViewer = (gview.members[0] && gview.members[0].member_id) || null;
          renderGrpView();
        } catch (_) {
          localStorage.removeItem("cmf_grp_sid");
        }
      }
    } catch (err) {
      showToast(`메타 정보 로드 실패: ${err.message}`);
    }
  }

  // ---------------------------------------------------------------------------
  // Track A: Individual Intent Studio
  // ---------------------------------------------------------------------------
  function getIndConfig() {
    if (state.ind.session) {
      return {
        keep_terms: state.ind.session.keep_terms || [],
        avoid_terms: state.ind.session.avoid_terms || [],
        unsure_notes: state.ind.session.unsure_notes || [],
        keep_facets: state.ind.session.keep_facets || {},
        avoid_facets: state.ind.session.avoid_facets || {},
      };
    }
    return state.ind.localDraft;
  }

  function applyIndView(view, { keepSearch = false } = {}) {
    state.ind.sessionId = view.session.session_id;
    state.ind.session = view.session;
    localStorage.setItem("cmf_ind_sid", view.session.session_id);
    state.ind.diagnosticPairs = view.diagnostic_pairs || [];
    state.ind.referencedCards = view.referenced_cards || {};
    state.ind.transferMetrics = view.transfer_metrics || null;
    if (!keepSearch && view.search !== undefined && view.search !== null) {
      state.ind.search = view.search;
      state.ind.staleOrder = false;
    }
    const refl = view.session.reflection || {};
    document.getElementById("ind-reflection-type").value = refl.type || "";
    document.getElementById("ind-reflection-note").value = refl.note || "";
    refreshSessionSelects();
    renderIndAll();
  }

  async function ensureIndSession() {
    if (state.ind.sessionId) return state.ind.sessionId;
    const rawBrief = document.getElementById("ind-raw-brief").value.trim();
    const condition = document.getElementById("ind-condition").value;
    const retrievalMode = document.getElementById("ind-mode").value;
    const rerank = document.getElementById("ind-rerank").checked;
    const view = await api("/api/ind/sessions", {
      method: "POST",
      body: {
        condition,
        retrieval_mode: retrievalMode,
        raw_brief: rawBrief,
        use_feedback_rerank: rerank,
      },
    });
    state.ind.sessionId = view.session.session_id;
    state.ind.session = view.session;
    // Sync any pre-added local draft tags
    if (
      state.ind.localDraft.keep_terms.length ||
      state.ind.localDraft.avoid_terms.length ||
      state.ind.localDraft.unsure_notes.length ||
      Object.keys(state.ind.localDraft.keep_facets).length ||
      Object.keys(state.ind.localDraft.avoid_facets).length
    ) {
      const updated = await api(`/api/ind/sessions/${state.ind.sessionId}/search`, {
        method: "POST",
        body: {
          raw_brief: rawBrief,
          ...state.ind.localDraft,
          condition,
          retrieval_mode: retrievalMode,
          use_feedback_rerank: rerank,
        },
      });
      applyIndView(updated);
    } else {
      applyIndView(view);
    }
    return state.ind.sessionId;
  }

  async function runIndSearch() {
    try {
      const rawBrief = document.getElementById("ind-raw-brief").value.trim();
      const cfg = getIndConfig();
      if (!rawBrief && cfg.keep_terms.length === 0) {
        showToast("원문 브리프나 유지 키워드를 입력하세요.");
        return;
      }
      const sid = await ensureIndSession();
      const view = await api(`/api/ind/sessions/${sid}/search`, {
        method: "POST",
        body: {
          raw_brief: rawBrief,
          keep_terms: cfg.keep_terms,
          avoid_terms: cfg.avoid_terms,
          unsure_notes: cfg.unsure_notes,
          keep_facets: cfg.keep_facets,
          avoid_facets: cfg.avoid_facets,
          condition: document.getElementById("ind-condition").value,
          retrieval_mode: document.getElementById("ind-mode").value,
          use_feedback_rerank: document.getElementById("ind-rerank").checked,
          top: 12,
        },
      });
      applyIndView(view);
    } catch (err) {
      showToast(`검색 오류: ${err.message}`);
    }
  }

  async function runIndAction(action, payload = {}) {
    try {
      const sid = await ensureIndSession();
      const view = await api(`/api/ind/sessions/${sid}/action`, {
        method: "POST",
        body: { action, ...payload },
      });
      if (state.ind.search) {
        state.ind.staleOrder = true;
      }
      applyIndView(view, { keepSearch: true });
    } catch (err) {
      showToast(`작업 실패: ${err.message}`);
    }
  }

  function renderIndChips() {
    const cfg = getIndConfig();
    const renderTermList = (containerId, terms, cls, removeAction) => {
      const box = document.getElementById(containerId);
      box.replaceChildren(
        ...terms.map((term) =>
          el("span", { className: `chip ${cls}` }, [
            term,
            el(
              "button",
              {
                type: "button",
                title: "제거",
                onClick: async () => {
                  if (state.ind.sessionId && removeAction) {
                    await runIndAction(removeAction, { term });
                  } else {
                    const key = cls === "keep" ? "keep_terms" : cls === "avoid" ? "avoid_terms" : "unsure_notes";
                    cfg[key] = cfg[key].filter((t) => t !== term);
                    if (state.ind.sessionId) await runIndSearch();
                    else renderIndChips();
                  }
                },
              },
              "×"
            ),
          ])
        )
      );
    };

    renderTermList("ind-keep-chips", cfg.keep_terms, "keep", "remove_keep_term");
    renderTermList("ind-avoid-chips", cfg.avoid_terms, "avoid", "remove_avoid_term");
    renderTermList("ind-unsure-chips", cfg.unsure_notes, "unsure", null);

    const facetBox = document.getElementById("ind-facet-chips");
    const facetNodes = [];
    for (const [k, v] of Object.entries(cfg.keep_facets || {})) {
      facetNodes.push(
        el("span", { className: "chip keep" }, [
          `유지 ${k}=${v}`,
          el(
            "button",
            {
              type: "button",
              onClick: () => {
                delete cfg.keep_facets[k];
                if (state.ind.sessionId) runIndSearch();
                else renderIndChips();
              },
            },
            "×"
          ),
        ])
      );
    }
    for (const [k, v] of Object.entries(cfg.avoid_facets || {})) {
      facetNodes.push(
        el("span", { className: "chip avoid" }, [
          `회피 ${k}=${v}`,
          el(
            "button",
            {
              type: "button",
              onClick: () => {
                delete cfg.avoid_facets[k];
                if (state.ind.sessionId) runIndSearch();
                else renderIndChips();
              },
            },
            "×"
          ),
        ])
      );
    }
    facetBox.replaceChildren(...facetNodes);
  }

  function renderIndSidebarBuckets() {
    const sess = state.ind.session;
    const pill = document.getElementById("ind-session-pill");
    const undoBtn = document.getElementById("ind-undo-btn");
    document.getElementById("ind-stale-notice").hidden = !state.ind.staleOrder;

    if (!sess) {
      pill.textContent = "새 세션";
      undoBtn.disabled = true;
      undoBtn.textContent = "되돌리기 (0)";
      return;
    }
    pill.textContent = `세션 ${sess.session_id}`;
    undoBtn.disabled = !sess.undo_depth;
    undoBtn.textContent = `되돌리기 (${sess.undo_depth || 0})`;

    const notes = sess.specimen_notes || {};
    const fillList = (listId, countId, items, actionRemove) => {
      document.getElementById(countId).textContent = String(items.length);
      const list = document.getElementById(listId);
      if (!items.length) {
        list.replaceChildren(el("li", { className: "empty-state" }, "없음"));
        return;
      }
      list.replaceChildren(
        ...items.map((item) => {
          const sid = typeof item === "string" ? item : item.specimen_id;
          const note = typeof item === "string" ? notes[sid] : item.reason;
          return el("li", {}, [
            el("span", {}, `${sid}${note ? ` · ${note}` : ""}`),
            actionRemove
              ? el(
                  "button",
                  {
                    type: "button",
                    className: "btn ghost small",
                    onClick: () => runIndAction(actionRemove, { specimen_id: sid }),
                  },
                  "해제"
                )
              : null,
          ]);
        })
      );
    };

    fillList("ind-pin-list", "ind-pin-count", sess.pinned_ids || [], "unpin");
    fillList("ind-reject-list", "ind-reject-count", sess.rejected_ids || [], "unreject");
    fillList("ind-queue-list", "ind-queue-count", sess.physical_check_queue || [], null);
  }

  function renderIndNegationBanner() {
    const banner = document.getElementById("ind-negation-banner");
    const search = state.ind.search;
    if (!search || ((!search.detected_negations || !search.detected_negations.length) && search.latency_ms === undefined)) {
      banner.hidden = true;
      return;
    }
    const negs = search.detected_negations || [];
    const clauses = search.negation_clauses || [];
    if (!negs.length && !clauses.length) {
      banner.hidden = true;
      return;
    }
    banner.hidden = false;
    document.getElementById("ind-latency-pill").textContent =
      search.latency_ms !== undefined ? `검색 ${search.latency_ms}ms` : "";
    document.getElementById("ind-negation-summary").textContent =
      `부정 표현(${clauses.join(", ")})을 감지해 긍정 질의("${search.executed_query}")에서 분리하고 아래 어근을 자동 감점했습니다.`;
    document.getElementById("ind-negation-chips").replaceChildren(
      ...negs.map((term) =>
        el("span", { className: "chip avoid" }, [
          `자동 회피: ${term}`,
          el(
            "button",
            {
              type: "button",
              title: "이번 세션에서 이 자동 회피 무시",
              onClick: async () => {
                await runIndAction("ignore_negation", { term });
                await runIndSearch();
              },
            },
            "무시"
          ),
        ])
      )
    );
  }

  function renderIndExpansion() {
    const panel = document.getElementById("ind-expansion-panel");
    const list = document.getElementById("ind-expansion-list");
    const exp = state.ind.search && state.ind.search.expansion_suggestions;
    if (!exp || !exp.terms || !exp.terms.length) {
      panel.hidden = true;
      return;
    }
    panel.hidden = false;
    const currentKeep = new Set(getIndConfig().keep_terms);
    list.replaceChildren(
      ...exp.terms.map((term) => {
        const sources = (exp.term_evidence[term] || []).join(", ");
        const added = currentKeep.has(term);
        return el("div", { className: "expansion-chip" }, [
          el("strong", {}, term),
          el("span", { className: "card-sub" }, `출처 ${sources}`),
          el(
            "button",
            {
              type: "button",
              className: added ? "btn sage small" : "btn secondary small",
              disabled: added,
              onClick: () => runIndAction("add_keep_term", { term, reason: `제안어 채택 (${sources})` }),
            },
            added ? "적용됨" : "+ 유지어 추가"
          ),
        ]);
      })
    );
  }

  function renderDiagnosticPairStage() {
    const stage = document.getElementById("ind-pair-stage");
    const countPill = document.getElementById("ind-pair-count");
    const condition = document.getElementById("ind-condition").value;
    const pairs = state.ind.diagnosticPairs || [];

    if (condition === "list") {
      countPill.textContent = "목록 조건";
      stage.replaceChildren(el("p", { className: "empty-state" }, "기본 목록(List) 조건에서는 대비 쌍을 비활성화했습니다."));
      return;
    }

    let activePair = pairs[0] || null;
    if (condition === "free_compare" && state.ind.freeCompareSelection.length === 2) {
      const [fId, sId] = state.ind.freeCompareSelection;
      activePair = {
        first_id: fId,
        second_id: sId,
        differing_facets: {},
        shared_facets: {},
        single_facet_focus: false,
        confounds_warning: "",
        hypothesis_text: "자유 비교 모드에서 사용자가 직접 고른 두 시편입니다.",
        question_prompt: `${fId}와 ${sId}를 나란히 보고 어느 쪽이 브리프에 가까운지 판단하세요.`,
      };
    }

    if (!activePair) {
      countPill.textContent = "대비 쌍 없음";
      stage.replaceChildren(
        el(
          "p",
          { className: "empty-state" },
          el(
          "button",
          {
            type: "button",
            className: "btn ghost small",
            onClick: () => openEvidenceModal(card),
          },
          "전체 근거 보기"
        ),
        condition === "free_compare"
            ? "아래 후보 카드에서 '비교 선택' 버튼을 눌러 두 시편을 고르세요."
            : "브리프를 검색하면 경쟁 가설을 가르는 대비 쌍이 여기에 나타납니다."
        )
      );
      return;
    }

    const cardA = state.ind.referencedCards[activePair.first_id];
    const cardB = state.ind.referencedCards[activePair.second_id];
    if (!cardA || !cardB) return;

    countPill.textContent = activePair.single_facet_focus ? "단일 속성 집중 쌍" : "대비 쌍 제시중";

    const buildSide = (label, card) =>
      el("div", { className: "specimen-card" }, [
        renderCardMedia(card, `${label} · ${card.specimen_id}`, label),
        el("div", { className: "card-body" }, [
          el("div", { className: "card-title-row" }, [
            el("span", { className: "card-id" }, `${card.specimen_id} · ${card.name}`),
            formatProvenanceBadge(card),
          ]),
          el("p", { className: "card-affective" }, card.affective_text),
          el(
            "div",
            { className: "facet-table" },
            Object.entries(card.observed_facets || {})
              .slice(0, 6)
              .map(([k, v]) => el("span", { className: "facet-kv" }, `${k}: ${v}`))
          ),
        ]),
      ]);

    const reasonInput = el("input", {
      type: "text",
      id: "ind-pair-reason",
      placeholder: "왜 이쪽을 고르셨나요? (첫 선택 후 AI 대비 해석이 공개됩니다)",
    });
    const focusInput = el("input", {
      type: "text",
      id: "ind-pair-focus",
      placeholder: "사진에서 특히 주목한 부분 (예: 모서리 반사, 표면 입자)",
    });

    const submitChoice = async (choice) => {
      try {
        const sid = await ensureIndSession();
        const res = await api(`/api/ind/sessions/${sid}/judge-pair`, {
          method: "POST",
          body: {
            first_id: cardA.specimen_id,
            second_id: cardB.specimen_id,
            choice,
            reason: reasonInput.value,
            visual_focus_note: focusInput.value,
            visual_focus_point: state.ind.focusPoint,
            ai_hypothesis: activePair.hypothesis_text,
            confounds_warning: activePair.confounds_warning,
          },
        });
        state.ind.freeCompareSelection = [];
        state.ind.focusPoint = null;
        applyIndView(res.view, { keepSearch: true });
        showToast("선택이 기록되었고 대비 해석 가설이 공개되었습니다.");
      } catch (err) {
        showToast(`쌍 판단 실패: ${err.message}`);
      }
    };

    stage.replaceChildren(
      el("p", {}, activePair.question_prompt || "어느 쪽 시편이 브리프에 더 가깝습니까?"),
      el("div", { className: "pair-compare-grid" }, [buildSide("A", cardA), buildSide("B", cardB)]),
      el("div", { className: "hypothesis-gate" }, [
        el("strong", {}, "가설 비공개 잠금 (앵커링 방지)"),
        el(
          "p",
          { className: "empty-state" },
          "시스템의 속성 차이 가설은 첫 선택을 마친 뒤 아래에 공개됩니다. 먼저 A/B를 선택하고 이유를 적어주세요."
        ),
        el("div", { className: "facet-add-grid" }, [reasonInput, focusInput]),
        el("div", { className: "btn-row" }, [
          el("button", { type: "button", className: "btn sage", onClick: () => submitChoice("A") }, `A 선택 (${cardA.specimen_id})`),
          el("button", { type: "button", className: "btn sage", onClick: () => submitChoice("B") }, `B 선택 (${cardB.specimen_id})`),
          el("button", { type: "button", className: "btn secondary", onClick: () => submitChoice("both") }, "둘 다 적합"),
          el("button", { type: "button", className: "btn terracotta", onClick: () => submitChoice("neither") }, "둘 다 아님"),
          el("button", { type: "button", className: "btn amber", onClick: () => submitChoice("physical_check") }, "실물 확인 보류"),
        ]),
      ])
    );
  }

  function renderJudgmentsHistory() {
    const sess = state.ind.session;
    const block = document.getElementById("ind-judgments-history");
    const list = document.getElementById("ind-judgments-list");
    const judgments = (sess && sess.pair_judgments) || [];
    if (!judgments.length) {
      block.hidden = true;
      return;
    }
    block.hidden = false;
    list.replaceChildren(
      ...[...judgments].reverse().map((j) => {
        const editInput = el("input", {
          type: "text",
          value: j.edited_hypothesis || j.ai_hypothesis || "",
          placeholder: "AI 가설 수정 내용 입력",
        });
        const review = async (status) => {
          try {
            const res = await api(`/api/ind/sessions/${sess.session_id}/hypothesis`, {
              method: "POST",
              body: {
                judgment_id: j.judgment_id,
                status,
                edited_hypothesis: editInput.value,
              },
            });
            applyIndView(res.view, { keepSearch: true });
          } catch (err) {
            showToast(`가설 검토 오류: ${err.message}`);
          }
        };
        const statusPillClass =
          j.hypothesis_status === "user_approved"
            ? "sage"
            : j.hypothesis_status === "user_rejected"
            ? "terracotta"
            : j.hypothesis_status === "user_edited"
            ? "slate"
            : "amber";

        return el("div", { className: "hypothesis-box" }, [
          el("div", { className: "panel-head" }, [
            el("strong", {}, `${j.first_id} vs ${j.second_id} → 선택: ${j.choice}`),
            el("span", { className: `pill ${statusPillClass}` }, j.hypothesis_status),
          ]),
          j.reason ? el("p", {}, `사용자 이유: ${j.reason}`) : null,
          j.visual_focus_note ? el("p", { className: "card-sub" }, `주목 부위: ${j.visual_focus_note}`) : null,
          el("p", {}, `공개된 AI 가설: ${j.ai_hypothesis || "(관측된 구조 차이 없음)"}`),
          j.confounds_warning ? el("p", { className: "notice-amber" }, j.confounds_warning) : null,
          el("div", { className: "inline-form", style: "margin-top:0.4rem;" }, [
            editInput,
            el("button", { type: "button", className: "btn sage small", onClick: () => review("user_approved") }, "승인"),
            el("button", { type: "button", className: "btn secondary small", onClick: () => review("user_edited") }, "수정 저장"),
            el("button", { type: "button", className: "btn terracotta small", onClick: () => review("user_rejected") }, "거절"),
          ]),
        ]);
      })
    );
  }

  function renderSpecimenCandidateCard(candidate, trayTag = "") {
    const card = candidate.card;
    const sess = state.ind.session;
    const pinned = sess && (sess.pinned_ids || []).includes(card.specimen_id);
    const rejected = sess && (sess.rejected_ids || []).includes(card.specimen_id);
    const condition = document.getElementById("ind-condition").value;
    const selectedForFree = state.ind.freeCompareSelection.includes(card.specimen_id);

    const cardNode = el("article", {
      className: `specimen-card ${pinned ? "pinned" : ""} ${rejected ? "rejected" : ""}`,
    });
    cardNode.appendChild(
      renderCardMedia(card, `${trayTag ? trayTag + " · " : ""}#${candidate.rank} (${candidate.score.toFixed(2)})`)
    );

    const body = el("div", { className: "card-body" });
    body.appendChild(
      el("div", { className: "card-title-row" }, [
        el("span", { className: "card-id" }, card.specimen_id),
        el("span", { className: "card-sub" }, card.code || "코드 없음"),
      ])
    );
    body.appendChild(el("div", { className: "card-sub" }, card.name));
    body.appendChild(el("p", { className: "card-affective" }, card.affective_text));

    const badges = el("div", { className: "badge-row" }, [
      formatProvenanceBadge(card),
      formatConstraintBadge(candidate.constraint_check),
      card.missing_fields && card.missing_fields.length
        ? el("span", { className: "pill" }, `결측 ${card.missing_fields.length}`)
        : null,
      candidate.matched_terms && candidate.matched_terms.length
        ? el("span", { className: "pill slate" }, `일치: ${candidate.matched_terms.slice(0, 3).join(", ")}`)
        : null,
    ]);
    body.appendChild(badges);

    body.appendChild(
      el(
        "div",
        { className: "facet-table" },
        Object.entries(card.observed_facets || {})
          .slice(0, 5)
          .map(([k, v]) => el("span", { className: "facet-kv" }, `${k}: ${v}`))
      )
    );

    const reasonInput = el("input", {
      type: "text",
      placeholder: "이유 기록 (선택)",
    });

    const actions = el("div", { className: "card-actions" }, [
      reasonInput,
      el("div", { className: "btn-row" }, [
        el(
          "button",
          {
            type: "button",
            className: pinned ? "btn sage small" : "btn secondary small",
            onClick: () => runIndAction(pinned ? "unpin" : "pin", { specimen_id: card.specimen_id, reason: reasonInput.value }),
          },
          pinned ? "핀 해제" : "긍정 핀"
        ),
        el(
          "button",
          {
            type: "button",
            className: rejected ? "btn terracotta small" : "btn secondary small",
            onClick: () => runIndAction(rejected ? "unreject" : "reject", { specimen_id: card.specimen_id, reason: reasonInput.value }),
          },
          rejected ? "반례 해제" : "반례 제외"
        ),
        el(
          "button",
          {
            type: "button",
            className: "btn amber small",
            onClick: () =>
              runIndAction("physical_check", {
                specimen_id: card.specimen_id,
                reason: reasonInput.value || `결측(${(card.missing_fields || []).slice(0, 2).join(", ")}) 실물 확인`,
              }),
          },
          "실물확인"
        ),
        el(
          "button",
          {
            type: "button",
            className: "btn ghost small",
            onClick: () => openEvidenceModal(card),
          },
          "전체 근거 보기"
        ),
        condition === "free_compare"
          ? el(
              "button",
              {
                type: "button",
                className: selectedForFree ? "btn primary small" : "btn ghost small",
                onClick: () => {
                  const sel = state.ind.freeCompareSelection;
                  if (sel.includes(card.specimen_id)) {
                    state.ind.freeCompareSelection = sel.filter((id) => id !== card.specimen_id);
                  } else {
                    state.ind.freeCompareSelection = [...sel.slice(-1), card.specimen_id];
                    state.ind.referencedCards[card.specimen_id] = card;
                  }
                  renderDiagnosticPairStage();
                  renderIndCandidates();
                },
              },
              selectedForFree ? "비교 선택됨" : "비교 선택"
            )
          : null,
      ]),
    ]);
    body.appendChild(actions);
    cardNode.appendChild(body);
    return cardNode;
  }

  function renderIndCandidates() {
    const container = document.getElementById("ind-cards-container");
    const search = state.ind.search;
    if (!search || !search.candidates || !search.candidates.length) {
      container.replaceChildren(
        el("p", { className: "empty-state" }, "일치하는 시편이 없습니다. 브리프나 회피 조건을 조정해 보세요.")
      );
      return;
    }

    if (state.ind.tray === "candidates") {
      container.replaceChildren(...search.candidates.map((c) => renderSpecimenCandidateCard(c)));
    } else if (state.ind.tray === "stratified") {
      const nodes = [
        ...search.representatives.map((c) => renderSpecimenCandidateCard(c, "대표")),
        ...search.near_counterexamples.map((c) => renderSpecimenCandidateCard(c, "가까운 반례")),
      ];
      container.replaceChildren(
        ...(nodes.length ? nodes : [el("p", { className: "empty-state" }, "계층별 후보가 없습니다.")])
      );
    } else {
      const nodes = search.physical_check_recommended.map((c) => renderSpecimenCandidateCard(c, "실물확인 권장"));
      container.replaceChildren(
        ...(nodes.length ? nodes : [el("p", { className: "empty-state" }, "결측으로 인한 실물 확인 권장 후보가 없습니다.")])
      );
    }
  }

  function renderIndTransfer() {
    const metricsBox = document.getElementById("ind-transfer-metrics");
    const listBox = document.getElementById("ind-transfer-list");
    const sess = state.ind.session;
    const m = state.ind.transferMetrics;
    if (!sess || !sess.transfer_trials || !sess.transfer_trials.length) {
      metricsBox.replaceChildren();
      listBox.replaceChildren(
        el("p", { className: "empty-state" }, "브리프 정리 후 '새 검증 쌍 생성'을 눌러 추천 없이 판단 일관성과 타인 전달 정확도를 점검하세요.")
      );
      return;
    }
    const fmt = (v) => (v === null || v === undefined ? "대기중" : `${(v * 100).toFixed(1)}%`);
    metricsBox.replaceChildren(
      el("div", { className: "metric-box" }, [el("span", { className: "label" }, "생성된 새 쌍"), el("span", { className: "val" }, String(m.total_trials))]),
      el("div", { className: "metric-box" }, [el("span", { className: "label" }, "타인 브리프 일치율"), el("span", { className: "val" }, fmt(m.self_partner_agreement))]),
      el("div", { className: "metric-box" }, [el("span", { className: "label" }, "본인 재검사 일치율"), el("span", { className: "val" }, fmt(m.self_retest_agreement))])
    );

    listBox.replaceChildren(
      ...sess.transfer_trials.map((trial) => {
        const cardA = state.ind.referencedCards[trial.first_id];
        const cardB = state.ind.referencedCards[trial.second_id];
        const roleSelect = el("select", {}, [
          el("option", { value: "self" }, "본인 (Self)"),
          el("option", { value: "partner" }, "브리프 읽은 타인 (Partner)"),
          el("option", { value: "self_retest" }, "본인 재검사 (Retest)"),
        ]);
        const reasonInput = el("input", { type: "text", placeholder: "판단 근거" });
        const judge = async (choice) => {
          try {
            const view = await api(`/api/ind/sessions/${sess.session_id}/transfer`, {
              method: "POST",
              body: {
                action: "judge",
                trial_id: trial.trial_id,
                actor_role: roleSelect.value,
                choice,
                reason: reasonInput.value,
              },
            });
            applyIndView(view, { keepSearch: true });
          } catch (err) {
            showToast(`전이 검증 오류: ${err.message}`);
          }
        };
        const recorded = Object.entries(trial.judgments || {})
          .map(([role, info]) => `${role}: ${info.choice}`)
          .join(" | ");
        return el("div", { className: "transfer-card" }, [
          el("div", { className: "panel-head" }, [
            el("strong", {}, `${trial.trial_id} · ${trial.first_id} vs ${trial.second_id}`),
            el("span", { className: "pill" }, "점수 숨김"),
          ]),
          el("div", { className: "pair-compare-grid" }, [
            cardA ? renderCardMedia(cardA, `A · ${cardA.specimen_id}`) : null,
            cardB ? renderCardMedia(cardB, `B · ${cardB.specimen_id}`) : null,
          ]),
          cardA && cardB
            ? el("p", { className: "card-sub" }, `A: ${cardA.name} / B: ${cardB.name}`)
            : null,
          recorded ? el("p", { className: "pill sage" }, `기록됨: ${recorded}`) : null,
          el("div", { className: "facet-add-grid" }, [roleSelect, reasonInput]),
          el("div", { className: "btn-row" }, [
            el("button", { type: "button", className: "btn secondary small", onClick: () => judge("A") }, "A 선택"),
            el("button", { type: "button", className: "btn secondary small", onClick: () => judge("B") }, "B 선택"),
            el("button", { type: "button", className: "btn secondary small", onClick: () => judge("physical_check") }, "실물확인"),
          ]),
        ]);
      })
    );
  }

  function renderIndAll() {
    renderIndChips();
    renderIndSidebarBuckets();
    renderIndNegationBanner();
    renderIndExpansion();
    renderDiagnosticPairStage();
    renderJudgmentsHistory();
    renderIndCandidates();
    renderIndTransfer();
  }

  // Track A Listeners
  document.getElementById("ind-ref-photo").addEventListener("change", (ev) => {
    const file = ev.target.files && ev.target.files[0];
    const preview = document.getElementById("ind-ref-preview");
    const img = document.getElementById("ind-ref-img");
    if (state.ind.refPhotoUrl) URL.revokeObjectURL(state.ind.refPhotoUrl);
    if (file) {
      state.ind.refPhotoUrl = URL.createObjectURL(file);
      img.src = state.ind.refPhotoUrl;
      preview.hidden = false;
    } else {
      preview.hidden = true;
    }
  });

  document.getElementById("ind-keep-add").addEventListener("click", async () => {
    const input = document.getElementById("ind-keep-input");
    const term = input.value.trim();
    if (!term) return;
    input.value = "";
    if (state.ind.sessionId) {
      await runIndAction("add_keep_term", { term });
    } else {
      if (!state.ind.localDraft.keep_terms.includes(term)) state.ind.localDraft.keep_terms.push(term);
      renderIndChips();
    }
  });

  document.getElementById("ind-avoid-add").addEventListener("click", async () => {
    const input = document.getElementById("ind-avoid-input");
    const term = input.value.trim();
    if (!term) return;
    input.value = "";
    if (state.ind.sessionId) {
      await runIndAction("add_avoid_term", { term });
    } else {
      if (!state.ind.localDraft.avoid_terms.includes(term)) state.ind.localDraft.avoid_terms.push(term);
      renderIndChips();
    }
  });

  document.getElementById("ind-unsure-add").addEventListener("click", async () => {
    const input = document.getElementById("ind-unsure-input");
    const note = input.value.trim();
    if (!note) return;
    input.value = "";
    const cfg = getIndConfig();
    if (!cfg.unsure_notes.includes(note)) cfg.unsure_notes.push(note);
    if (state.ind.sessionId) await runIndSearch();
    else renderIndChips();
  });

  document.getElementById("ind-facet-keep-btn").addEventListener("click", () => {
    const key = document.getElementById("ind-facet-key").value;
    const val = document.getElementById("ind-facet-val").value.trim();
    if (!val) return;
    document.getElementById("ind-facet-val").value = "";
    getIndConfig().keep_facets[key] = val;
    if (state.ind.sessionId) runIndSearch();
    else renderIndChips();
  });

  document.getElementById("ind-facet-avoid-btn").addEventListener("click", () => {
    const key = document.getElementById("ind-facet-key").value;
    const val = document.getElementById("ind-facet-val").value.trim();
    if (!val) return;
    document.getElementById("ind-facet-val").value = "";
    getIndConfig().avoid_facets[key] = val;
    if (state.ind.sessionId) runIndSearch();
    else renderIndChips();
  });

  document.getElementById("ind-search-btn").addEventListener("click", runIndSearch);
  document.getElementById("ind-condition").addEventListener("change", renderDiagnosticPairStage);
  document.getElementById("ind-facet-key").addEventListener("change", updateFacetDatalist);
  document.getElementById("ind-session-select").addEventListener("change", async (ev) => {
    const sid = ev.target.value;
    if (!sid) {
      document.getElementById("ind-new-btn").click();
      return;
    }
    try {
      const view = await api(`/api/ind/sessions/${encodeURIComponent(sid)}`);
      document.getElementById("ind-raw-brief").value = view.session.raw_brief || "";
      document.getElementById("ind-condition").value = view.session.condition || "diagnostic_pair";
      document.getElementById("ind-mode").value = view.session.retrieval_mode || "raw";
      document.getElementById("ind-rerank").checked = Boolean(view.session.use_feedback_rerank);
      applyIndView(view);
    } catch (err) {
      showToast(`세션 불러오기 오류: ${err.message}`);
    }
  });
  document.getElementById("ind-reflection-save").addEventListener("click", async () => {
    try {
      const sid = await ensureIndSession();
      const view = await api(`/api/ind/sessions/${sid}/reflection`, {
        method: "POST",
        body: {
          reflection_type: document.getElementById("ind-reflection-type").value,
          note: document.getElementById("ind-reflection-note").value,
        },
      });
      applyIndView(view, { keepSearch: true });
      showToast("회고가 저장되었습니다.");
    } catch (err) {
      showToast(`회고 저장 오류: ${err.message}`);
    }
  });

  document.getElementById("ind-undo-btn").addEventListener("click", async () => {
    if (!state.ind.sessionId) return;
    try {
      const res = await api(`/api/ind/sessions/${state.ind.sessionId}/undo`, { method: "POST", body: {} });
      state.ind.staleOrder = true;
      applyIndView(res.view, { keepSearch: true });
      showToast("이전 상태로 되돌렸습니다.");
    } catch (err) {
      showToast(`되돌리기 오류: ${err.message}`);
    }
  });

  document.getElementById("ind-new-btn").addEventListener("click", () => {
    localStorage.removeItem("cmf_ind_sid");
    state.ind.sessionId = null;
    state.ind.session = null;
    state.ind.search = null;
    state.ind.diagnosticPairs = [];
    state.ind.transferMetrics = null;
    state.ind.staleOrder = false;
    state.ind.focusPoint = null;
    state.ind.localDraft = { keep_terms: [], avoid_terms: [], unsure_notes: [], keep_facets: {}, avoid_facets: {} };
    document.getElementById("ind-raw-brief").value = "";
    document.getElementById("ind-session-select").value = "";
    renderIndAll();
  });

  document.querySelectorAll("#ind-view-tabs .subtab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#ind-view-tabs .subtab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.ind.tray = btn.dataset.tray;
      renderIndCandidates();
    });
  });

  document.getElementById("ind-transfer-gen").addEventListener("click", async () => {
    try {
      const sid = await ensureIndSession();
      const view = await api(`/api/ind/sessions/${sid}/transfer`, {
        method: "POST",
        body: { action: "generate", count: 4 },
      });
      applyIndView(view, { keepSearch: true });
    } catch (err) {
      showToast(`검증 쌍 생성 오류: ${err.message}`);
    }
  });

  document.getElementById("ind-export-md").addEventListener("click", () => {
    if (!state.ind.sessionId) return showToast("먼저 검색 세션을 시작하세요.");
    window.location.href = `/api/ind/sessions/${state.ind.sessionId}/export?format=md`;
  });

  document.getElementById("ind-export-json").addEventListener("click", () => {
    if (!state.ind.sessionId) return showToast("먼저 검색 세션을 시작하세요.");
    window.location.href = `/api/ind/sessions/${state.ind.sessionId}/export?format=json`;
  });

  // ---------------------------------------------------------------------------
  // Track B: Group Shared Criteria Studio
  // ---------------------------------------------------------------------------
  function parseMembersText(text) {
    return text
      .split("\n")
      .map((line) => line.trim())
      .filter(Boolean)
      .map((line, idx) => {
        const [id, name, role] = line.split(":").map((part) => part.trim());
        return {
          member_id: id || `M${idx + 1}`,
          display_name: name || id || `디자이너 ${idx + 1}`,
          role: role || "Designer",
        };
      });
  }

  async function loadGrpPicker(query) {
    try {
      const res = await api(`/api/specimens?q=${encodeURIComponent(query)}&limit=36`);
      state.grp.pickerItems = res.specimens || [];
      renderGrpPicker();
    } catch (err) {
      showToast(`시편 목록 오류: ${err.message}`);
    }
  }

  function renderGrpPicker() {
    const grid = document.getElementById("grp-picker-grid");
    const pSet = new Set(state.grp.draftPersonal);
    const fSet = new Set(state.grp.draftProject);
    grid.replaceChildren(
      ...state.grp.pickerItems.map((item) =>
        el("div", { className: "picker-card" }, [
          item.has_image
            ? el("img", { src: item.image_url, alt: item.specimen_id, loading: "lazy" })
            : null,
          el("strong", {}, `${item.specimen_id} · ${item.name}`),
          el("span", { className: "card-sub" }, item.affective_text.slice(0, 56)),
          el("div", { className: "btn-row" }, [
            el(
              "button",
              {
                type: "button",
                className: pSet.has(item.specimen_id) ? "btn slate small" : "btn secondary small",
                onClick: () => {
                  if (pSet.has(item.specimen_id)) {
                    state.grp.draftPersonal = state.grp.draftPersonal.filter((id) => id !== item.specimen_id);
                  } else {
                    state.grp.draftPersonal.push(item.specimen_id);
                  }
                  renderGrpDraftPicks();
                  renderGrpPicker();
                },
              },
              pSet.has(item.specimen_id) ? "취향 ✓" : "+ 개인취향"
            ),
            el(
              "button",
              {
                type: "button",
                className: fSet.has(item.specimen_id) ? "btn sage small" : "btn secondary small",
                onClick: () => {
                  if (fSet.has(item.specimen_id)) {
                    state.grp.draftProject = state.grp.draftProject.filter((id) => id !== item.specimen_id);
                  } else {
                    state.grp.draftProject.push(item.specimen_id);
                  }
                  renderGrpDraftPicks();
                  renderGrpPicker();
                },
              },
              fSet.has(item.specimen_id) ? "적합 ✓" : "+ 프로젝트적합"
            ),
          ]),
        ])
      )
    );
  }

  function renderGrpDraftPicks() {
    document.getElementById("grp-personal-picks-txt").textContent = state.grp.draftPersonal.join(", ") || "없음";
    document.getElementById("grp-project-picks-txt").textContent = state.grp.draftProject.join(", ") || "없음";
    const box = document.getElementById("grp-pick-reasons");
    box.replaceChildren(
      ...state.grp.draftProject.map((sid) =>
        el("div", { className: "field-row" }, [
          el("label", {}, `${sid} 적합 선택 이유`),
          el("input", {
            type: "text",
            value: state.grp.draftReasons[sid] || "",
            placeholder: `${sid}을 프로젝트에 적합한 후보로 고른 이유`,
            onInput: (ev) => {
              state.grp.draftReasons[sid] = ev.target.value;
            },
          }),
        ])
      )
    );
  }

  function renderGrpPeerPredictionInputs() {
    const view = state.grp.view;
    const container = document.getElementById("grp-peer-pred-inputs");
    if (!view) return;
    const active = state.grp.activeViewer;
    const ownSub = (view.submissions || {})[active] || {};
    const existingPreds = ownSub.peer_predictions || {};
    const peers = view.members.filter((m) => m.member_id !== active);

    container.replaceChildren(
      ...peers.map((peer) => {
        const prev = existingPreds[peer.member_id] || {};
        const confVal = Math.round((prev.confidence !== undefined ? prev.confidence : 0.6) * 100);
        const confLabel = el("span", { className: "card-sub" }, `확신도 ${confVal}%`);
        const slider = el("input", {
          type: "range",
          min: "0",
          max: "100",
          value: String(confVal),
          dataset: { predConf: peer.member_id },
          onInput: (ev) => {
            confLabel.textContent = `확신도 ${ev.target.value}%`;
          },
        });
        return el("div", { className: "field-row" }, [
          el("label", {}, `${peer.display_name} (${peer.member_id}) 예상 선택 시편 ID (쉼표 구분)`),
          el("input", {
            type: "text",
            value: (prev.predicted_picks || []).join(", "),
            placeholder: "예: 가전:011, 뷰티:005",
            dataset: { predPicks: peer.member_id },
          }),
          el("div", { className: "inline-form" }, [slider, confLabel]),
        ]);
      })
    );
  }

  async function selectGrpViewer(memberId) {
    state.grp.activeViewer = memberId;
    const view = await api(`/api/grp/sessions/${state.grp.sessionId}?viewer=${encodeURIComponent(memberId)}`);
    state.grp.view = view;
    const ownSub = (view.submissions || {})[memberId];
    document.getElementById("grp-member-brief").value = ownSub ? ownSub.brief_text || "" : "";
    document.getElementById("grp-member-constraints").value = ownSub ? (ownSub.must_constraints || []).join(", ") : "";
    state.grp.draftPersonal = ownSub ? [...(ownSub.personal_picks || [])] : [];
    state.grp.draftProject = ownSub ? [...(ownSub.project_fit_picks || [])] : [];
    state.grp.draftReasons = ownSub ? { ...(ownSub.reasons || {}) } : {};
    renderGrpView();
  }

  function renderGrpView() {
    const view = state.grp.view;
    if (!view) return;
    localStorage.setItem("cmf_grp_sid", view.session_id);
    document.getElementById("grp-session-pill").textContent = `팀 ${view.session_id}`;
    document.getElementById("grp-status-panel").hidden = false;
    document.getElementById("grp-submit-form-wrap").hidden = false;

    const grpQueue = view.physical_check_queue || [];
    document.getElementById("grp-queue-count").textContent = String(grpQueue.length);
    document.getElementById("grp-queue-list").replaceChildren(
      ...(grpQueue.length
        ? grpQueue.map((item) => el("li", {}, `${item.specimen_id} · ${item.reason}`))
        : [el("li", { className: "empty-state" }, "없음")])
    );

    const activeMember = view.members.find((m) => m.member_id === state.grp.activeViewer) || view.members[0];
    state.grp.activeViewer = activeMember.member_id;
    document.getElementById("grp-active-member-label").textContent = `${activeMember.display_name} (${activeMember.role})`;

    const submitted = new Set(view.submitted_members || []);
    const switcher = document.getElementById("grp-member-switcher");
    switcher.replaceChildren(
      ...view.members.map((m) =>
        el(
          "button",
          {
            type: "button",
            className: `member-btn ${m.member_id === state.grp.activeViewer ? "active" : ""}`,
            onClick: () => selectGrpViewer(m.member_id),
          },
          [
            el("span", {}, `${m.display_name} (${m.role})`),
            el(
              "span",
              { className: submitted.has(m.member_id) ? "pill sage" : "pill" },
              submitted.has(m.member_id) ? (view.revealed ? "공개됨" : "비공개 제출됨") : "대기"
            ),
          ]
        )
      )
    );

    const revealBtn = document.getElementById("grp-reveal-btn");
    revealBtn.disabled = submitted.size < 2;
    revealBtn.textContent = view.revealed ? "동시 공개 및 재진단 실행" : `동시 공개 실행 (${submitted.size}/${view.members.length} 제출)`;
    document.getElementById("grp-export-md").disabled = !view.revealed;
    document.getElementById("grp-export-json").disabled = !view.revealed;

    const privacyBadge = document.getElementById("grp-privacy-badge");
    privacyBadge.textContent = view.revealed ? "모두 공개됨" : "공개 전 타인 응답 비공개";
    privacyBadge.className = view.revealed ? "pill sage" : "pill amber";

    renderGrpDraftPicks();
    renderGrpPeerPredictionInputs();
    renderGrpPicker();

    const revealPanel = document.getElementById("grp-reveal-panel");
    const rulesPanel = document.getElementById("grp-rules-panel");
    const transferPanel = document.getElementById("grp-transfer-panel");
    revealPanel.hidden = !view.revealed;
    rulesPanel.hidden = !view.revealed;
    transferPanel.hidden = !view.revealed;
    if (!view.revealed) return;

    // Peer prediction metrics
    const peer = view.peer_prediction_metrics || {};
    const fmt = (v) => (v === null || v === undefined ? "-" : v.toFixed(3));
    document.getElementById("grp-peer-metrics").replaceChildren(
      el("div", { className: "metric-box" }, [el("span", { className: "label" }, "상호 예측 수"), el("span", { className: "val" }, String(peer.total_predictions || 0))]),
      el("div", { className: "metric-box" }, [el("span", { className: "label" }, "상대 선택 적중률"), el("span", { className: "val" }, peer.hit_rate !== null && peer.hit_rate !== undefined ? `${(peer.hit_rate * 100).toFixed(1)}%` : "-")]),
      el("div", { className: "metric-box" }, [el("span", { className: "label" }, "평균 Brier (낮을수록 정확)"), el("span", { className: "val" }, fmt(peer.mean_brier))])
    );

    // Side-by-side submissions
    document.getElementById("grp-submissions-compare").replaceChildren(
      ...view.members
        .filter((m) => view.submissions[m.member_id])
        .map((m) => {
          const sub = view.submissions[m.member_id];
          return el("div", { className: "submission-box" }, [
            el("strong", {}, `${m.display_name} (${m.role})`),
            el("p", {}, sub.brief_text || "(원문 미입력)"),
            el("p", { className: "card-sub" }, `개인 선호: ${(sub.personal_picks || []).join(", ") || "없음"}`),
            el("p", { className: "card-sub" }, `프로젝트 적합: ${(sub.project_fit_picks || []).join(", ") || "없음"}`),
            el("p", { className: "card-sub" }, `제약: ${(sub.must_constraints || []).join(", ") || "없음"}`),
          ]);
        })
    );

    // Divergence diagnosis items
    const divLabels = {
      same_words_different_picks: ["가짜 합의 · 같은 단어/다른 선택", "terracotta"],
      different_words_same_picks: ["가짜 이견 · 다른 단어/같은 선택", "amber"],
      same_picks_different_reasons: ["숨은 이유 분기 · 같은 선택/다른 이유", "amber"],
      aligned: ["정렬됨", "sage"],
    };
    const diagBox = document.getElementById("grp-diagnosis-list");
    diagBox.replaceChildren(
      ...(view.diagnosis_items || []).map((diag) => {
        const [label, pillCls] = divLabels[diag.divergence_type] || [diag.divergence_type, "slate"];
        const bp = diag.boundary_pair;
        const bpCards = bp
          ? [view.referenced_cards[bp.first_id], view.referenced_cards[bp.second_id]].filter(Boolean)
          : [];
        const noteInput = el("input", { type: "text", placeholder: "진단 확인/수정 메모" });
        const confirmDiag = async (status) => {
          try {
            const updated = await api(`/api/grp/sessions/${view.session_id}/confirm-diagnosis`, {
              method: "POST",
              body: {
                diagnosis_id: diag.diagnosis_id,
                member_id: state.grp.activeViewer,
                status,
                note: noteInput.value,
              },
            });
            state.grp.view = updated;
            renderGrpView();
          } catch (err) {
            showToast(`진단 확인 오류: ${err.message}`);
          }
        };
        const draftRule = async () => {
          try {
            const updated = await api(`/api/grp/sessions/${view.session_id}/rules`, {
              method: "POST",
              body: { action: "draft_from_diagnosis", diagnosis_id: diag.diagnosis_id },
            });
            state.grp.view = updated;
            renderGrpView();
            showToast("쟁점에서 AI 규칙 초안을 생성했습니다. 검토 후 팀 승인을 눌러주세요.");
          } catch (err) {
            showToast(`초안 생성 오류: ${err.message}`);
          }
        };

        return el("div", { className: "diagnosis-card" }, [
          el("div", { className: "panel-head" }, [
            el("strong", {}, `${diag.diagnosis_id} · ${diag.member_a} vs ${diag.member_b}`),
            el("span", { className: `pill ${pillCls}` }, `${label} (${diag.approval_state})`),
          ]),
          el("p", {}, diag.summary),
          bp
            ? el("div", { className: "history-item" }, [
                el("strong", {}, `경계 대비 시편: ${bp.first_id} vs ${bp.second_id}`),
                el("span", { className: "pill amber", style: "margin-left:0.4rem;" }, "단독 사진 기반 · 적용 맥락 가정"),
                el("p", { className: "card-sub" }, bp.hypothesis_text),
                bpCards.length === 2
                  ? el("div", { className: "pair-compare-grid" }, bpCards.map((c) => renderCardMedia(c, c.specimen_id)))
                  : null,
                el("div", { className: "btn-row", style: "margin-top:0.35rem;" }, [
                  el(
                    "button",
                    {
                      type: "button",
                      className: "btn amber small",
                      onClick: async () => {
                        try {
                          const updated = await api(`/api/grp/sessions/${view.session_id}/physical-check`, {
                            method: "POST",
                            body: { specimen_id: bp.first_id, reason: `${diag.diagnosis_id} 경계 실물 확인`, actor_id: state.grp.activeViewer || "team" },
                          });
                          state.grp.view = updated;
                          renderGrpView();
                          showToast(`${bp.first_id}이(가) 팀 실물 확인 대기열에 추가되었습니다.`);
                        } catch (err) {
                          showToast(`실물 확인 추가 오류: ${err.message}`);
                        }
                      },
                    },
                    `${bp.first_id} 팀 실물확인 추가`
                  ),
                ]),
              ])
            : null,
          el("div", { className: "inline-form", style: "margin-top:0.5rem;" }, [
            noteInput,
            el("button", { type: "button", className: "btn sage small", onClick: () => confirmDiag("user_approved") }, "진단 동의"),
            el("button", { type: "button", className: "btn secondary small", onClick: () => confirmDiag("user_edited") }, "수정 메모"),
            el("button", { type: "button", className: "btn terracotta small", onClick: () => confirmDiag("user_rejected") }, "해석 거절"),
            el("button", { type: "button", className: "btn amber small", onClick: draftRule }, "AI 규칙 초안 만들기"),
          ]),
        ]);
      })
    );

    // Rules history & rule evaluation
    const rulesHistory = document.getElementById("grp-rules-history");
    const rules = view.rules || [];
    rulesHistory.replaceChildren(
      ...(rules.length
        ? [...rules].reverse().map((r) =>
            el("div", { className: "history-item" }, [
              el("div", { className: "panel-head" }, [
                el("strong", {}, `${r.rule_id} v${r.version} · ${r.scope}`),
                el(
                  "span",
                  {
                    className: `pill ${
                      r.status === "team_approved" ? "sage" : r.status === "ai_draft" ? "amber" : ""
                    }`,
                  },
                  r.status
                ),
              ]),
              el("p", {}, r.statement),
              el("p", { className: "card-sub" }, `포함: ${(r.include_keywords || []).join(", ") || "-"} | 제외: ${(r.exclude_keywords || []).join(", ") || "-"}`),
              r.status === "ai_draft"
                ? el(
                    "button",
                    {
                      type: "button",
                      className: "btn sage small",
                      onClick: async () => {
                        try {
                          const updated = await api(`/api/grp/sessions/${view.session_id}/rules`, {
                            method: "POST",
                            body: {
                              action: "upsert",
                              rule_id: r.rule_id,
                              scope: r.scope,
                              statement: r.statement,
                              include_keywords: r.include_keywords,
                              exclude_keywords: r.exclude_keywords,
                              positive_ids: r.positive_ids,
                              counterexample_ids: r.counterexample_ids,
                              deferred_reason: r.deferred_reason,
                              status: "team_approved",
                              author: state.grp.activeViewer,
                            },
                          });
                          state.grp.view = updated;
                          renderGrpView();
                        } catch (err) {
                          showToast(`규칙 승인 오류: ${err.message}`);
                        }
                      },
                    },
                    "이 초안을 팀 기준으로 승인 (v+1)"
                  )
                : null,
            ])
          )
        : [el("p", { className: "empty-state" }, "아직 등록된 조건부 규칙이 없습니다.")])
    );

    const ruleEval = view.rule_evaluation || {};
    const renderMiniRuleCards = (items, isBreaker) =>
      items && items.length
        ? items.map((item) =>
            el("article", { className: "specimen-card" }, [
              renderCardMedia(item.card, isBreaker ? "경계 반례" : `점수 ${item.rule_score}`),
              el("div", { className: "card-body" }, [
                el("strong", {}, `${item.specimen_id} · ${item.card.name}`),
                el("p", { className: "card-affective" }, item.card.affective_text),
                isBreaker
                  ? el("p", { className: "pill terracotta" }, item.reason)
                  : el("p", { className: "pill sage" }, `충족 규칙: ${(item.matched_rules || []).join(", ")}`),
              ]),
            ])
          )
        : [el("p", { className: "empty-state" }, isBreaker ? "승인된 규칙을 깨는 경계 반례가 없습니다." : "승인된 규칙을 먼저 저장하세요.")];

    document.getElementById("grp-rule-ranked").replaceChildren(...renderMiniRuleCards(ruleEval.rule_ranked_candidates, false));
    document.getElementById("grp-rule-breakers").replaceChildren(...renderMiniRuleCards(ruleEval.rule_breakers, true));

    // Group transfer
    const tm = view.transfer_metrics || {};
    const pct = (v) => (v === null || v === undefined ? "대기중" : `${(v * 100).toFixed(1)}%`);
    document.getElementById("grp-transfer-metrics").replaceChildren(
      el("div", { className: "metric-box" }, [el("span", { className: "label" }, "독립 판단 쌍별 일치율"), el("span", { className: "val" }, pct(tm.pairwise_agreement_rate))]),
      el("div", { className: "metric-box" }, [el("span", { className: "label" }, "제약 충족률"), el("span", { className: "val" }, pct(tm.constraint_satisfaction_rate))])
    );

    document.getElementById("grp-transfer-list").replaceChildren(
      ...(view.transfer_trials || []).map((trial) => {
        const card = view.referenced_cards[trial.specimen_id];
        const reasonInput = el("input", { type: "text", placeholder: "독립 판단 근거 및 적용 규칙" });
        const metCheckbox = el("input", { type: "checkbox", checked: true });
        const judge = async (decision) => {
          try {
            const updated = await api(`/api/grp/sessions/${view.session_id}/transfer`, {
              method: "POST",
              body: {
                action: "judge",
                trial_id: trial.trial_id,
                member_id: state.grp.activeViewer,
                decision,
                constraints_met: metCheckbox.checked,
                reason: reasonInput.value,
              },
            });
            state.grp.view = updated;
            renderGrpView();
          } catch (err) {
            showToast(`독립 심사 오류: ${err.message}`);
          }
        };
        const recorded = view.transfer_revealed
          ? Object.entries(trial.judgments || {})
              .map(([m, j]) => `${m}: ${j.decision}`)
              .join(" | ")
          : `비공개 제출: ${(trial.submitted_members || Object.keys(trial.judgments || {})).join(", ") || "대기"}`;
        return el("div", { className: "transfer-card" }, [
          el("div", { className: "panel-head" }, [
            el("strong", {}, `${trial.trial_id} · ${trial.specimen_id}`),
            el("span", { className: "pill" }, `${activeMember.display_name} 독립 심사`),
          ]),
          card ? renderCardMedia(card, card.specimen_id) : null,
          card ? el("p", { className: "card-affective" }, card.affective_text) : null,
          recorded ? el("p", { className: "pill sage" }, `기록됨: ${recorded}`) : null,
          el("label", { className: "checkbox-row" }, [metCheckbox, el("span", {}, "사전 필수 제약 충족")]),
          reasonInput,
          el("div", { className: "btn-row", style: "margin-top:0.4rem;" }, [
            el("button", { type: "button", className: "btn sage small", onClick: () => judge("accept") }, "채택"),
            el("button", { type: "button", className: "btn terracotta small", onClick: () => judge("reject") }, "제외"),
            el("button", { type: "button", className: "btn amber small", onClick: () => judge("physical_check") }, "실물확인"),
          ]),
        ]);
      })
    );
  }

  // Track B Listeners
  document.getElementById("grp-create-btn").addEventListener("click", async () => {
    try {
      const brief = document.getElementById("grp-project-brief").value.trim();
      const constraints = document
        .getElementById("grp-constraints")
        .value.split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      const members = parseMembersText(document.getElementById("grp-members-input").value);
      const condition = document.getElementById("grp-condition").value;
      const view = await api("/api/grp/sessions", {
        method: "POST",
        body: { project_brief: brief, required_constraints: constraints, members, condition },
      });
      state.grp.sessionId = view.session_id;
      state.grp.view = view;
      state.grp.activeViewer = view.members[0].member_id;
      state.grp.draftPersonal = [];
      state.grp.draftProject = [];
      state.grp.draftReasons = {};
      await refreshSessionSelects();
      renderGrpView();
      showToast("새 팀 세션이 시작되었습니다. 구성원별로 비공개 제출을 진행하세요.");
    } catch (err) {
      showToast(`팀 세션 생성 오류: ${err.message}`);
    }
  });

  document.getElementById("grp-picker-search-btn").addEventListener("click", () => {
    loadGrpPicker(document.getElementById("grp-picker-search").value);
  });

  document.getElementById("grp-submit-btn").addEventListener("click", async () => {
    try {
      const memberId = state.grp.activeViewer;
      const briefText = document.getElementById("grp-member-brief").value.trim();
      const mustConstraints = document
        .getElementById("grp-member-constraints")
        .value.split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      const peerPredictions = {};
      document.querySelectorAll("[data-pred-picks]").forEach((input) => {
        const targetId = input.dataset.predPicks;
        const confSlider = document.querySelector(`[data-pred-conf="${targetId}"]`);
        const picks = input.value
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean);
        peerPredictions[targetId] = {
          predicted_picks: picks,
          confidence: confSlider ? Number(confSlider.value) / 100 : 0.6,
        };
      });

      const view = await api(`/api/grp/sessions/${state.grp.sessionId}/submit`, {
        method: "POST",
        body: {
          member_id: memberId,
          brief_text: briefText,
          personal_picks: state.grp.draftPersonal,
          project_fit_picks: state.grp.draftProject,
          must_constraints: mustConstraints,
          reasons: state.grp.draftReasons,
          peer_predictions: peerPredictions,
        },
      });
      state.grp.view = view;
      renderGrpView();
      showToast(`${memberId}의 비공개 응답이 저장되었습니다.`);
    } catch (err) {
      showToast(`제출 오류: ${err.message}`);
    }
  });

  document.getElementById("grp-reveal-btn").addEventListener("click", async () => {
    try {
      const view = await api(`/api/grp/sessions/${state.grp.sessionId}/reveal`, {
        method: "POST",
        body: {},
      });
      state.grp.view = view;
      renderGrpView();
      showToast("전체 구성원 응답이 동시 공개되었고 정렬 진단이 완료되었습니다.");
    } catch (err) {
      showToast(`동시 공개 오류: ${err.message}`);
    }
  });

  async function saveGrpRule(status) {
    try {
      const splitList = (id) =>
        document
          .getElementById(id)
          .value.split(",")
          .map((s) => s.trim())
          .filter(Boolean);
      const view = await api(`/api/grp/sessions/${state.grp.sessionId}/rules`, {
        method: "POST",
        body: {
          action: "upsert",
          rule_id: document.getElementById("grp-rule-id").value.trim() || null,
          scope: document.getElementById("grp-rule-scope").value.trim(),
          statement: document.getElementById("grp-rule-statement").value.trim(),
          include_keywords: splitList("grp-rule-include"),
          exclude_keywords: splitList("grp-rule-exclude"),
          positive_ids: splitList("grp-rule-pos-ids"),
          counterexample_ids: splitList("grp-rule-ce-ids"),
          deferred_reason: document.getElementById("grp-rule-deferred").value.trim(),
          status,
          author: state.grp.activeViewer || "team",
        },
      });
      state.grp.view = view;
      renderGrpView();
      showToast(status === "team_approved" ? "팀 공동 규칙이 승인되었습니다." : "AI 초안 규칙이 저장되었습니다.");
    } catch (err) {
      showToast(`규칙 저장 오류: ${err.message}`);
    }
  }

  document.getElementById("grp-rule-draft-btn").addEventListener("click", () => saveGrpRule("ai_draft"));
  document.getElementById("grp-rule-approve-btn").addEventListener("click", () => saveGrpRule("team_approved"));

  document.getElementById("grp-transfer-gen").addEventListener("click", async () => {
    try {
      const view = await api(`/api/grp/sessions/${state.grp.sessionId}/transfer`, {
        method: "POST",
        body: { action: "generate", count: 4 },
      });
      state.grp.view = view;
      renderGrpView();
    } catch (err) {
      showToast(`심사 시편 생성 오류: ${err.message}`);
    }
  });

  document.getElementById("grp-transfer-reveal").addEventListener("click", async () => {
    try {
      const view = await api(`/api/grp/sessions/${state.grp.sessionId}/transfer`, {
        method: "POST",
        body: { action: "reveal_transfer" },
      });
      state.grp.view = view;
      renderGrpView();
      showToast("독립 심사 결과가 공개되어 일치율이 계산되었습니다.");
    } catch (err) {
      showToast(`심사 집계 오류: ${err.message}`);
    }
  });

  document.getElementById("grp-session-select").addEventListener("change", async (ev) => {
    const sid = ev.target.value;
    if (!sid) return;
    try {
      const view = await api(`/api/grp/sessions/${encodeURIComponent(sid)}`);
      state.grp.sessionId = view.session_id;
      state.grp.view = view;
      state.grp.activeViewer = (view.members[0] && view.members[0].member_id) || null;
      renderGrpView();
    } catch (err) {
      showToast(`팀 세션 불러오기 오류: ${err.message}`);
    }
  });

  document.getElementById("evidence-modal-close").addEventListener("click", () => {
    document.getElementById("evidence-modal").close();
  });
  document.getElementById("open-annot-modal").addEventListener("click", () => {
    document.getElementById("annot-modal").showModal();
  });
  document.getElementById("annot-modal-close").addEventListener("click", () => {
    document.getElementById("annot-modal").close();
  });
  document.getElementById("annot-save-btn").addEventListener("click", async () => {
    try {
      const splitIds = (id) =>
        document
          .getElementById(id)
          .value.split(",")
          .map((s) => s.trim())
          .filter(Boolean);
      const rec = await api("/api/annotations", {
        method: "POST",
        body: {
          query: document.getElementById("annot-query").value,
          relevant_ids: splitIds("annot-relevant"),
          avoid_ids: splitIds("annot-avoid"),
          actor_id: document.getElementById("annot-actor").value,
          notes: document.getElementById("annot-notes").value,
        },
      });
      document.getElementById("annot-query").value = "";
      document.getElementById("annot-relevant").value = "";
      document.getElementById("annot-avoid").value = "";
      document.getElementById("annot-notes").value = "";
      document.getElementById("annot-modal").close();
      showToast(`독립 질의(${rec.query_id})가 저장소 밖 파일에 기록되었습니다.`);
    } catch (err) {
      showToast(`독립 질의 저장 오류: ${err.message}`);
    }
  });

  document.getElementById("grp-export-md").addEventListener("click", () => {
    if (!state.grp.sessionId) return;
    window.location.href = `/api/grp/sessions/${state.grp.sessionId}/export?format=md`;
  });

  document.getElementById("grp-export-json").addEventListener("click", () => {
    if (!state.grp.sessionId) return;
    window.location.href = `/api/grp/sessions/${state.grp.sessionId}/export?format=json`;
  });

  loadMeta();
  renderIndAll();
})();
