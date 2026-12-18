/* Strict CSP-compliant blind query collection client (zero eval, zero external URLs). */
(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const state = {
    specimens: [],
    order: [],
    qtype: "photo",
    category: "",
    idFilter: "",
    shielded: false,
    anchorId: "",
    relevant: new Set(),
    avoid: new Set(),
  };

  const TYPE_HINTS = {
    photo: {
      hint: "시편 사진 1~2장만 보고 떠오르는 시각·촉감·마감 인상을 본인 말로 적어주세요. (카탈로그 원문 복붙 금지)",
      label: "사진 기반 묘사 문장 *",
      placeholder: "예: 결이 곱게 샌드블라스트된 차분한 웜그레이 무광 금속 표면",
    },
    brief: {
      hint: "시편을 보기 전 제품 맥락·원하는 감성·피할 조건(~하지 않게)을 먼저 적은 뒤 사진을 열어 적합·회피 시편을 골라주세요.",
      label: "블라인드 디자인 브리프 *",
      placeholder: "예: 욕실 가전 손잡이용으로 보송하고 따뜻하지만 병원 기구처럼 차갑거나 번들거리지 않게",
    },
    cir: {
      hint: "기준(Anchor) 시편 사진 하나를 먼저 찍고, 거기서 바꾸고 싶은 속성(광택·온감·거칠기 등)과 목표(적합) 시편을 골라주세요.",
      label: "기준 시편 대비 수정 지시문 *",
      placeholder: "예: 이 시편의 따뜻한 색감은 유지하되 광택을 훨씬 낮추고 표면을 매트하게",
    },
  };

  function toast(msg, kind = "ok") {
    const box = $("#toasts");
    if (!box) return;
    const el = document.createElement("div");
    el.className = `toast toast--${kind}`;
    el.textContent = msg;
    box.appendChild(el);
    window.setTimeout(() => el.remove(), 3400);
  }

  function splitIds(raw) {
    return String(raw || "")
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
  }

  function syncInputsToState() {
    state.relevant = new Set(splitIds($("#c-relevant").value));
    state.avoid = new Set(splitIds($("#c-avoid").value));
    state.anchorId = $("#c-anchor").value.trim();
  }

  function syncStateToInputs() {
    $("#c-relevant").value = Array.from(state.relevant).join(", ");
    $("#c-avoid").value = Array.from(state.avoid).join(", ");
    $("#c-anchor").value = state.anchorId;
  }

  async function refreshSummary() {
    try {
      const resp = await fetch("/api/annotations/summary");
      if (!resp.ok) return;
      const data = await resp.json();
      const by = data.by_type || {};
      const box = $("#collect-stats");
      box.textContent = "";
      const items = [
        `누적 ${data.total || 0}건`,
        `사진묘사 ${by.photo || 0}`,
        `브리프 ${by.brief || 0}`,
        `사진수정(CIR) ${by.cir || 0}`,
      ];
      for (const text of items) {
        const chip = document.createElement("span");
        chip.className = "stat-chip";
        chip.textContent = text;
        box.appendChild(chip);
      }
    } catch (_err) {
      // Keep UI usable even if summary check fails transiently.
    }
  }

  function togglePick(sid, role) {
    if (role === "anchor") {
      state.anchorId = state.anchorId === sid ? "" : sid;
      if (state.anchorId === sid) {
        state.relevant.delete(sid);
      }
    } else if (role === "rel") {
      if (state.relevant.has(sid)) {
        state.relevant.delete(sid);
      } else {
        state.relevant.add(sid);
        state.avoid.delete(sid);
        if (state.qtype === "cir" && state.anchorId === sid) {
          state.anchorId = "";
        }
      }
    } else if (role === "avoid") {
      if (state.avoid.has(sid)) {
        state.avoid.delete(sid);
      } else {
        state.avoid.add(sid);
        state.relevant.delete(sid);
      }
    }
    syncStateToInputs();
    renderGrid();
  }

  function makePickButton(sid, role, label, activeClass) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `pick-btn ${activeClass}`;
    btn.textContent = label;
    btn.addEventListener("click", () => togglePick(sid, role));
    return btn;
  }

  function openZoom(item) {
    const dlg = $("#zoom-dialog");
    $("#zoom-title").textContent = item.specimen_id;
    const img = $("#zoom-img");
    img.src = item.image_url || "";
    img.alt = `${item.specimen_id} 시편 사진`;
    const act = $("#zoom-actions");
    act.textContent = "";
    if (state.qtype === "cir") {
      act.appendChild(
        makePickButton(
          item.specimen_id,
          "anchor",
          state.anchorId === item.specimen_id ? "⚓ 기준 해제" : "⚓ 기준 지정",
          state.anchorId === item.specimen_id ? "is-anchor" : ""
        )
      );
    }
    act.appendChild(
      makePickButton(
        item.specimen_id,
        "rel",
        state.relevant.has(item.specimen_id) ? "✓ 적합 해제" : "✓ 적합 추가",
        state.relevant.has(item.specimen_id) ? "is-rel" : ""
      )
    );
    act.appendChild(
      makePickButton(
        item.specimen_id,
        "avoid",
        state.avoid.has(item.specimen_id) ? "✕ 회피 해제" : "✕ 회피 추가",
        state.avoid.has(item.specimen_id) ? "is-avoid" : ""
      )
    );
    if (typeof dlg.showModal === "function") {
      dlg.showModal();
    }
  }

  function renderGrid() {
    const shield = $("#blind-shield");
    const grid = $("#blind-grid");
    if (state.shielded) {
      shield.hidden = false;
      grid.hidden = true;
      return;
    }
    shield.hidden = true;
    grid.hidden = false;
    grid.textContent = "";

    const needle = state.idFilter.trim().toLowerCase();
    const byId = new Map(state.specimens.map((s) => [s.specimen_id, s]));
    const ordered = state.order.map((id) => byId.get(id)).filter(Boolean);

    for (const item of ordered) {
      if (state.category && item.category !== state.category) continue;
      if (needle && !item.specimen_id.toLowerCase().includes(needle)) continue;

      const sid = item.specimen_id;
      const isRel = state.relevant.has(sid);
      const isAvoid = state.avoid.has(sid);
      const isAnchor = state.qtype === "cir" && state.anchorId === sid;

      const card = document.createElement("article");
      card.className = "blind-card" + (isAnchor ? " is-anchor" : isRel ? " is-rel" : isAvoid ? " is-avoid" : "");

      const thumbBtn = document.createElement("button");
      thumbBtn.type = "button";
      thumbBtn.className = "blind-thumb-btn";
      thumbBtn.title = `${sid} 크게 보기`;
      if (item.has_image && item.image_url) {
        const img = document.createElement("img");
        img.loading = "lazy";
        img.src = item.image_url;
        img.alt = `${sid} 시편`;
        thumbBtn.appendChild(img);
      } else {
        const span = document.createElement("span");
        span.textContent = "사진 없음";
        thumbBtn.appendChild(span);
      }
      thumbBtn.addEventListener("click", () => openZoom(item));
      card.appendChild(thumbBtn);

      const meta = document.createElement("div");
      meta.className = "blind-meta";

      const idRow = document.createElement("div");
      idRow.className = "blind-id-row";
      const idEl = document.createElement("span");
      idEl.className = "blind-id";
      idEl.textContent = sid;
      idRow.appendChild(idEl);

      if (item.twin_ids && item.twin_ids.length > 0) {
        const twinEl = document.createElement("span");
        twinEl.className = "blind-twin";
        twinEl.textContent = `쌍둥이 ${item.twin_ids.join(",")}`;
        idRow.appendChild(twinEl);
      }
      meta.appendChild(idRow);

      const actions = document.createElement("div");
      actions.className = "blind-actions";
      if (state.qtype === "cir") {
        actions.appendChild(
          makePickButton(sid, "anchor", isAnchor ? "⚓ 기준" : "기준", isAnchor ? "is-anchor" : "")
        );
      }
      actions.appendChild(
        makePickButton(sid, "rel", isRel ? "✓ 적합" : "+ 적합", isRel ? "is-rel" : "")
      );
      actions.appendChild(
        makePickButton(sid, "avoid", isAvoid ? "✕ 회피" : "+ 회피", isAvoid ? "is-avoid" : "")
      );
      meta.appendChild(actions);

      card.appendChild(meta);
      grid.appendChild(card);
    }
  }

  function setQueryType(qtype) {
    state.qtype = qtype;
    for (const btn of $$(".type-pill")) {
      btn.classList.toggle("is-active", btn.dataset.qtype === qtype);
    }
    const cfg = TYPE_HINTS[qtype] || TYPE_HINTS.photo;
    $("#type-hint").textContent = cfg.hint;
    $("#c-query-label").textContent = cfg.label;
    $("#c-query").placeholder = cfg.placeholder;
    $("#anchor-field").hidden = qtype !== "cir";
    state.shielded = qtype === "brief" && !$("#c-query").value.trim();
    renderGrid();
  }

  function shuffleOrder() {
    const arr = [...state.order];
    for (let i = arr.length - 1; i > 0; i -= 1) {
      const j = Math.floor(Math.random() * (i + 1));
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
    state.order = arr;
    renderGrid();
  }

  function resetSelection(clearQuery = false) {
    state.relevant.clear();
    state.avoid.clear();
    state.anchorId = "";
    syncStateToInputs();
    if (clearQuery) {
      $("#c-query").value = "";
      $("#c-memo").value = "";
      if (state.qtype === "brief") {
        state.shielded = true;
      }
    }
    renderGrid();
  }

  async function init() {
    const savedActor = window.localStorage.getItem("cmf_annot_actor");
    if (savedActor) {
      $("#c-actor").value = savedActor;
    }

    const resp = await fetch("/api/blind-specimens?dedupe=1");
    if (!resp.ok) {
      toast("시편 목록을 불러오지 못했습니다.", "error");
      return;
    }
    const data = await resp.json();
    state.specimens = data.specimens || [];
    state.order = state.specimens.map((s) => s.specimen_id);

    const cats = { "": state.specimens.length };
    for (const s of state.specimens) {
      cats[s.category] = (cats[s.category] || 0) + 1;
    }
    for (const btn of $$(".cat-btn")) {
      const c = btn.dataset.cat || "";
      const label = c || "전체";
      if (cats[c] !== undefined) {
        btn.textContent = `${label} (${cats[c]})`;
      }
      btn.addEventListener("click", () => {
        state.category = c;
        for (const b of $$(".cat-btn")) b.classList.toggle("is-active", b === btn);
        renderGrid();
      });
    }

    for (const btn of $$(".type-pill")) {
      btn.addEventListener("click", () => setQueryType(btn.dataset.qtype));
    }

    $("#shuffle-btn").addEventListener("click", shuffleOrder);
    $("#id-filter").addEventListener("input", (e) => {
      state.idFilter = e.target.value;
      renderGrid();
    });
    $("#reveal-grid-btn").addEventListener("click", () => {
      if (!$("#c-query").value.trim()) {
        toast("블라인드 브리프 문장을 먼저 한 줄 이상 적어주세요.", "error");
        $("#c-query").focus();
        return;
      }
      state.shielded = false;
      renderGrid();
    });

    for (const id of ["#c-relevant", "#c-avoid", "#c-anchor"]) {
      $(id).addEventListener("input", () => {
        syncInputsToState();
        renderGrid();
      });
    }

    $("#c-reset").addEventListener("click", () => resetSelection(false));
    $("#zoom-close").addEventListener("click", () => $("#zoom-dialog").close());
    $("#zoom-dialog").addEventListener("click", (e) => {
      if (e.target === $("#zoom-dialog")) $("#zoom-dialog").close();
    });

    $("#collect-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      syncInputsToState();
      const query = $("#c-query").value.trim();
      const rel = Array.from(state.relevant);
      const avoid = Array.from(state.avoid);
      const actor = $("#c-actor").value.trim() || "designer-1";
      const memo = $("#c-memo").value.trim();

      if (!query || rel.length === 0) {
        toast("질의 문장과 최소 1개 이상의 적합 시편 ID가 필요합니다.", "error");
        return;
      }
      if (state.qtype === "cir" && !state.anchorId) {
        toast("사진+수정(CIR) 유형에서는 기준(Anchor) 시편을 하나 선택해 주세요.", "error");
        return;
      }

      const noteParts = [`type=${state.qtype}`];
      if (state.qtype === "cir" && state.anchorId) {
        noteParts.push(`anchor=${state.anchorId}`);
      }
      if (memo) {
        noteParts.push(memo);
      }

      window.localStorage.setItem("cmf_annot_actor", actor);
      const saveResp = await fetch("/api/annotations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          relevant_ids: rel,
          avoid_ids: avoid,
          actor_id: actor,
          notes: noteParts.join("; "),
        }),
      });
      const payload = await saveResp.json();
      if (!saveResp.ok) {
        toast(`저장 실패: ${payload.error || saveResp.status}`, "error");
        return;
      }
      toast(`독립 질의(${payload.query_id})가 저장소 밖 파일에 저장되었습니다.`, "ok");
      resetSelection(true);
      await refreshSummary();
    });

    await refreshSummary();
    renderGrid();
  }

  window.addEventListener("DOMContentLoaded", init);
})();
