/*
 * Multimodal CMF Studio — local client.
 * Vanilla ES2020, no external dependencies. All DOM text goes through
 * textContent (via h()); every handler is bound with addEventListener /
 * event delegation (CSP: script-src 'self', no inline handlers).
 */
(() => {
  "use strict";

  // =========================================================================
  // 1. Core utilities
  // =========================================================================

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const enc = encodeURIComponent;
  const LS_IND = "cmf_ind_sid";
  const LS_GRP = "cmf_grp_sid";
  const LS_TRACK = "cmf_track";
  const AUTH = {
    token: null,
    lockedMember: null,
    isParticipantLink: false,
    urlStudyLock: false,
    initCondition: null,
    initMode: null,
    initTrack: null,
    initView: null,
    initStep: 0,
    initSession: null,
  };

  // Participant-facing editions. "/personal" = Track A only, "/team" = Track B only.
  // Same page as the researcher studio ("/"), with lab-only details hidden and the
  // best-performing configuration fixed (see docs/editions.md).
  const EDITION = (() => {
    const p = window.location.pathname.replace(/\/+$/, "");
    if (p === "/personal") return "personal";
    if (p === "/team") return "team";
    return null;
  })();
  const CLEAN = Boolean(EDITION);
  const FACET_KO = { 외관느낌: "외관", 소재1: "소재", 소재유형: "소재 구성", 색상유형: "색", 표면처리: "표면", 카테고리: "분야" };

  // Mirrors cmf.nlp_alignment.APPEARANCE_LABEL_KO so participants never see English catalog codes.
  const APPEAR_KO = {
    Glossy: "유광", Rough: "거친 표면", "Rubber-like": "고무 같은", Colorful: "다채색", "Stone-like": "석재 같은",
    Graphic: "그래픽·패턴", Bio: "바이오 소재감", Brushed: "헤어라인", "Fabric-like": "패브릭 같은", "Wood-like": "우드 같은",
    Composite: "복합 소재감", "Leather-like": "가죽 같은", Solid: "단색", Multi: "여러 색", Iridescence: "보는 각도에 따라 색 변화",
    Matte: "무광", Metallic: "금속성", Pearl: "펄",
  };

  /** Short, human facet label: "플라스틱(Plastics) > ABS" -> "플라스틱", "Rubber-like" -> "고무 같은". */
  function facetShort(v) {
    const top = String(v || "").split(">")[0].replace(/\(.*?\)/g, "").trim();
    const parts = top.split(/\s*,\s*/).filter(Boolean).map((x) => APPEAR_KO[x] || x);
    return parts.slice(0, 2).join(", ");
  }

  /** Catalog code as printed on a sample tag: "뷰티:055" -> "뷰티 055". */
  function tagCode(sid) {
    return String(sid || "").replace(":", " ");
  }

  /** Korean particle by final consonant: josa("분야", "은", "는") -> "는". */
  function josa(word, withBatchim, without) {
    const code = String(word || "").charCodeAt(String(word || "").length - 1);
    if (code < 0xac00 || code > 0xd7a3) return without;
    return (code - 0xac00) % 28 ? withBatchim : without;
  }

  /** Catalog names often repeat themselves: "Posmac (Posmac)", "A (B) (A (B))". */
  function cleanName(name) {
    let n = String(name || "").trim();
    for (let i = n.indexOf(" ("); i > 0; i = n.indexOf(" (", i + 1)) {
      const head = n.slice(0, i);
      if (n === `${head} (${head})`) return head;
    }
    const parts = n.match(/\(([^()]*)\)/g) || [];
    for (const p of parts) if (n.split(p).length > 2) n = n.replace(` ${p}`, "");
    // Korean name followed by an English gloss: keep the Korean ("페인트 코팅 (Paint Coating)" -> "페인트 코팅").
    const ko = n.replace(/\s*\((?:[^()]|\([^()]*\))*[A-Za-z](?:[^()]|\([^()]*\))*\)\s*$/, "");
    if (ko !== n && /[가-힣]/.test(ko) && !/[가-힣]/.test(n.slice(ko.length))) n = ko;
    return n;
  }

  /** Build an element. Children (strings/nodes/arrays) are appended as text-safe nodes. */
  function h(spec, attrs, ...kids) {
    const [tag, ...classes] = spec.split(".");
    const node = document.createElement(tag || "div");
    if (classes.length) node.className = classes.join(" ");
    if (attrs !== undefined && (attrs === null || typeof attrs !== "object" || attrs instanceof Node || Array.isArray(attrs))) {
      kids.unshift(attrs);
      attrs = null;
    }
    if (attrs) {
      for (const [key, val] of Object.entries(attrs)) {
        if (val === null || val === undefined || val === false) continue;
        if (key === "class") node.className = [node.className, val].filter(Boolean).join(" ");
        else if (key === "data") {
          for (const [dk, dv] of Object.entries(val)) if (dv !== null && dv !== undefined) node.dataset[dk] = String(dv);
        } else if (key === "text") node.textContent = String(val);
        else if (key === "value") node.value = String(val);
        else if (["checked", "disabled", "hidden", "selected", "required", "open"].includes(key)) node[key] = Boolean(val);
        else if (key === "style") for (const [sk, sv] of Object.entries(val)) node.style.setProperty(sk, sv);
        else node.setAttribute(key, val === true ? "" : String(val));
      }
    }
    appendKids(node, kids);
    return node;
  }

  function appendKids(node, kids) {
    for (const kid of kids.flat(Infinity)) {
      if (kid === null || kid === undefined || kid === false || kid === "") continue;
      node.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    }
  }

  function setKids(node, ...kids) {
    if (!node) return;
    node.replaceChildren();
    appendKids(node, kids);
  }

  const splitList = (text) =>
    String(text || "")
      .split(/[,\n]/)
      .map((s) => s.trim())
      .filter(Boolean);

  const unique = (arr) => Array.from(new Set(arr));

  const fmtPct = (v) => (v === null || v === undefined ? null : `${(Number(v) * 100).toFixed(1)}%`);
  const fmtNum = (v, d = 3) => (v === null || v === undefined ? null : Number(v).toFixed(d));

  function debounce(fn, ms) {
    let timer = null;
    return (...args) => {
      clearTimeout(timer);
      timer = setTimeout(() => fn(...args), ms);
    };
  }

  // ---- Icons (static path data only; parsed once, then cloned) -----------
  const ICON_PATHS = {
    search: "M10.5 4a6.5 6.5 0 1 0 0 13 6.5 6.5 0 0 0 0-13Z|m20 20-4.6-4.6",
    plus: "M12 5v14|M5 12h14",
    close: "M6 6l12 12|M18 6 6 18",
    check: "m5 12.5 4.5 4.5L19 7.5",
    pin: "M12 21s-6.5-5.6-6.5-11.2a6.5 6.5 0 0 1 13 0C18.5 15.4 12 21 12 21Z|M12 7.8a2 2 0 1 0 0 4 2 2 0 0 0 0-4Z",
    reject: "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18Z|m9 9 6 6|m15 9-6 6",
    scan: "M4 8V5.5A1.5 1.5 0 0 1 5.5 4H8|M16 4h2.5A1.5 1.5 0 0 1 20 5.5V8|M20 16v2.5a1.5 1.5 0 0 1-1.5 1.5H16|M8 20H5.5A1.5 1.5 0 0 1 4 18.5V16|M9 12h6",
    doc: "M7 3h7l5 5v13H7Z|M14 3v5h5|M10 13h6|M10 17h4",
    lock: "M6 11h12v10H6Z|M8.5 11V7.5a3.5 3.5 0 0 1 7 0V11",
    spark: "M12 3.5l1.9 5.6 5.6 1.9-5.6 1.9L12 18.5l-1.9-5.6L4.5 11l5.6-1.9Z",
    crosshair: "M12 2.5v6|M12 15.5v6|M2.5 12h6|M15.5 12h6|M12 8.5a3.5 3.5 0 1 0 0 7 3.5 3.5 0 0 0 0-7Z",
    eyeoff: "M3 3l18 18|M10.6 6.1A9.6 9.6 0 0 1 12 6c5 0 8.5 4.5 9.5 6-.5.8-1.6 2.2-3.1 3.5|M6.6 7.6C4.6 9 3.2 10.9 2.5 12c1 1.5 4.5 6 9.5 6 1.6 0 3-.4 4.3-1.1|M9.9 10a3 3 0 0 0 4.1 4.1",
    image: "M4 5h16v14H4Z|m4 16 5-5 4 4 2.5-2.5L20 16|M15.5 8.5a1 1 0 1 0 0 2 1 1 0 0 0 0-2Z",
    alert: "M12 4 2.8 19.5h18.4Z|M12 10v4.5|M12 17.2v.1",
    layers: "m12 3 9 5-9 5-9-5Z|m3 13 9 5 9-5",
    refresh: "M20 11a8 8 0 1 0-2.3 5.7|M20 5v6h-6",
    left: "m15 6-6 6 6 6",
    right: "m9 6 6 6-6 6",
    download: "M12 4v11|m7 10 5 5 5-5|M5 20h14",
    eye: "M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12Z|M12 9.5a2.5 2.5 0 1 0 0 5 2.5 2.5 0 0 0 0-5Z",
  };
  const iconCache = new Map();
  function icon(name) {
    if (!iconCache.has(name)) {
      const tpl = document.createElement("template");
      const paths = (ICON_PATHS[name] || "")
        .split("|")
        .map((d) => `<path d="${d}"/>`)
        .join("");
      tpl.innerHTML = `<svg class="svg-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">${paths}</svg>`;
      iconCache.set(name, tpl.content.firstElementChild);
    }
    return iconCache.get(name).cloneNode(true);
  }

  // ---- Network -------------------------------------------------------------
  async function api(url, options = {}) {
    const opts = { ...options };
    const headers = { ...(opts.headers || {}) };
    if (AUTH.token) headers["X-CMF-Token"] = AUTH.token;
    if (opts.body !== undefined && typeof opts.body !== "string") {
      headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(opts.body);
    }
    if (Object.keys(headers).length) opts.headers = headers;
    const resp = await fetch(url, opts);
    const ctype = resp.headers.get("Content-Type") || "";
    const payload = ctype.includes("application/json") ? await resp.json() : await resp.text();
    if (!resp.ok) throw new Error((payload && payload.error) || `HTTP ${resp.status}`);
    return payload;
  }

  function triggerDownload(href, filename) {
    const a = h("a", { href, download: filename || "" });
    document.body.append(a);
    a.click();
    a.remove();
  }

  async function downloadJson(url, filename) {
    const data = await api(url);
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const href = URL.createObjectURL(blob);
    triggerDownload(href, filename);
    setTimeout(() => URL.revokeObjectURL(href), 4000);
  }

  // ---- Toasts --------------------------------------------------------------
  function toast(message, tone = "info") {
    const region = $("#toasts");
    const node = h(
      `div.toast${tone === "error" ? ".toast--error" : tone === "ok" ? ".toast--ok" : ""}`,
      tone === "error" ? icon("alert") : tone === "ok" ? icon("check") : icon("spark"),
      h("span", message)
    );
    region.append(node);
    while (region.children.length > 4) region.firstElementChild.remove();
    setTimeout(() => {
      node.classList.add("is-leaving");
      setTimeout(() => node.remove(), 220);
    }, tone === "error" ? 5200 : 3400);
  }

  // =========================================================================
  // 2. Domain vocabulary
  // =========================================================================

  const IND_COND = {
    diagnostic_pair: "진단 대비쌍",
    hypothesis_committee: "가설 위원회 (QBC)",
    free_compare: "자유 비교",
    list: "기본 목록",
  };
  const GRP_COND = {
    blind_reveal_diagnostic_rules: "비공개→동시 공개 + 진단·규칙",
    blind_reveal: "비공개→동시 공개",
    shared_board: "공유 보드 (대조군)",
  };
  const MODE_LABEL = {
    raw: "원문 감성어 BM25",
    rrf_metadata: "원문 + 검증속성 RRF",
    expanded: "자동 확장 (대조 실험)",
    rrf_all: "전체 RRF (외부 랭커 포함)",
    eg2_lora_v2: "EmbeddingGemma 2 LoRA v2",
    eg2_lora_xmodal: "EG2 LoRA 다중뷰 교차모달",
  };
  const modeLabel = (m) => MODE_LABEL[m] || `외부 랭커 · ${m}`;
  const CHOICES = [
    ["A", "A 선택", "btn--slate"],
    ["B", "B 선택", "btn--slate"],
    ["both", "둘 다", "btn--sage"],
    ["neither", "둘 다 아님", "btn--clay"],
    ["physical_check", "실물 확인", "btn--ochre"],
  ];
  const CHOICE_LABEL = { A: "A", B: "B", both: "둘 다", neither: "둘 다 아님", physical_check: "실물 확인" };
  const HYP_STATUS = {
    ai_proposed: ["AI 제안 · 검토 대기", "ochre"],
    user_approved: ["승인", "sage"],
    user_edited: ["수정 저장", "slate"],
    user_rejected: ["거절", "clay"],
  };
  const ROLE_LABEL = { self: "본인", partner: "브리프 읽은 타인", self_retest: "본인 재검사" };
  const DECISIONS = [
    ["accept", "채택", "btn--sage"],
    ["reject", "제외", "btn--clay"],
    ["physical_check", "실물 확인", "btn--ochre"],
  ];
  const DECISION_LABEL = { accept: "채택", reject: "제외", physical_check: "실물 확인" };
  const DIVERGENCE = {
    same_words_different_picks: { label: "가짜 합의", sub: "같은 말, 다른 선택", tone: "clay" },
    different_words_same_picks: { label: "가짜 이견", sub: "다른 말, 같은 선택", tone: "ochre" },
    same_picks_different_reasons: { label: "숨은 이유 분기", sub: "같은 선택, 다른 이유", tone: "ochre" },
    different_words_different_picks: { label: "실제 이견", sub: "다른 말, 다른 선택", tone: "clay" },
    aligned: { label: "정렬됨", sub: "말과 선택 일치", tone: "sage" },
  };
  const APPROVAL = {
    ai_proposed: ["AI 제안", "ochre"],
    user_approved: ["동의", "sage"],
    user_edited: ["수정 메모", "slate"],
    user_rejected: ["해석 거절", "clay"],
  };
  const RULE_STATUS = {
    ai_draft: ["AI 초안", "ochre"],
    team_approved: ["팀 승인", "sage"],
    superseded: ["이전 버전", ""],
  };
  // Thresholds mirrored from cmf/sessions.py diagnose_group_alignment (display only).
  const LEX_SAME = 0.3;
  const PICK_SAME = 0.34;

  // =========================================================================
  // 3. Shared specimen components
  // =========================================================================

  const cardCache = new Map();

  function rememberCards(cards) {
    if (!cards) return;
    const list = Array.isArray(cards) ? cards : Object.values(cards);
    for (const card of list) {
      if (!card || !card.specimen_id) continue;
      cardCache.set(card.specimen_id, { ...(cardCache.get(card.specimen_id) || {}), ...card });
    }
  }

  async function getFullCard(sid) {
    const cached = cardCache.get(sid);
    if (cached && "source_file" in cached) return cached;
    const full = await api(`/api/specimens/${enc(sid)}`);
    rememberCards([full]);
    return cardCache.get(sid);
  }

  function badge(text, tone = "", plain = false) {
    return h(`span.badge${tone ? `.badge--${tone}` : ""}${plain ? ".badge--plain" : ""}`, text);
  }

  function joinBadge(card) {
    if (!card) return null;
    if (card.input_join_status === "verified_code_match") return badge("INPUT 코드 검증", "sage");
    if (card.input_join_status === "code_conflict") return badge("코드 상충 · 격리", "clay");
    return badge("미검증 격리", "ochre");
  }

  function constraintBadge(check) {
    if (!check) return null;
    if (check.status === "violated") {
      const b = badge("조건 충돌", "clay");
      b.title = (check.violated || []).join(" · ");
      return b;
    }
    if (check.status === "partial_unknown") {
      const b = badge("조건 일부 결측", "ochre");
      b.title = (check.unknown || []).join(" · ");
      return b;
    }
    if (check.matched && check.matched.length) {
      const b = badge("조건 일치", "sage");
      b.title = check.matched.join(" · ");
      return b;
    }
    return null;
  }

  function facetPills(facets, limit = 5, highlight = []) {
    const entries = Object.entries(facets || {});
    if (!entries.length) return null;
    const hi = new Set(highlight);
    const shown = entries.slice(0, limit);
    return h(
      "div.spec__facets",
      shown.map(([k, v]) => h(`span.facet${hi.has(k) ? ".facet--hit" : ""}`, { title: `${k}: ${v}` }, h("b", k), v)),
      entries.length > limit ? h("span.facet", `+${entries.length - limit}`) : null
    );
  }

  function pinMarker(point, label) {
    return h(
      "span.pin",
      { "aria-hidden": "true", style: { left: `${(point.x * 100).toFixed(1)}%`, top: `${(point.y * 100).toFixed(1)}%` } },
      icon("crosshair"),
      label ? h("span.pin__label", label) : null
    );
  }

  /** 4:3 photography frame. Options: tag, tagRight, pinSide, focus, small. */
  function frame(card, opts = {}) {
    const node = h(`div.frame${opts.small ? ".frame--sm" : ""}`);
    if (card && card.has_image && card.image_url) {
      node.append(h("img", { src: card.image_url, alt: `${card.specimen_id} 시편 사진`, loading: "lazy", decoding: "async", draggable: "false" }));
    } else {
      node.append(h("div.frame__empty", icon("image"), h("span", "검증된 사진 없음")));
    }
    if (opts.tag) node.append(h("span.frame__tag", opts.tag));
    if (opts.tagRight) node.append(h("span.frame__tag.frame__tag--right", opts.tagRight));
    if (opts.pinSide) {
      node.classList.add("frame--pinnable");
      node.dataset.pinSide = opts.pinSide;
      node.setAttribute("role", "button");
      node.setAttribute("tabindex", "0");
      node.setAttribute("aria-label", `${opts.pinSide} 사진에서 주목한 지점 표시`);
    }
    if (opts.focus) {
      node.classList.add("has-pin");
      node.append(pinMarker(opts.focus, `${Math.round(opts.focus.x * 100)}, ${Math.round(opts.focus.y * 100)}`));
    }
    return node;
  }

  function thumbButton(sid, ctx, extra = {}) {
    const card = cardCache.get(sid);
    return h(
      "button.thumb",
      { type: "button", data: { action: "inspect", sid, ctx, ...extra }, title: `${sid} 근거 상세` },
      frame(card || { specimen_id: sid }, { small: true }),
      h("span.thumb__id", sid)
    );
  }

  function kpi(label, value, sub) {
    return h(
      "div.kpi",
      h(`div.kpi__val${value === null || value === undefined ? ".kpi__val--pending" : ""}`, value === null || value === undefined ? "대기 중" : value),
      h("div.kpi__label", label),
      sub ? h("div.kpi__label", sub) : null
    );
  }

  function emptyState(text, inline = false) {
    return h(`div.empty${inline ? ".empty--inline" : ""}`, text);
  }

  /** Direct conflicts (same construct, e.g. gloss words vs gloss value) vs cross-construct "check" prompts. */
  function alertBadge(conflicts) {
    const active = conflicts.filter((c) => c.kind !== "note");
    if (!active.length) return null;
    const hard = active.filter((c) => c.kind === "conflict").length;
    return hard ? badge(`충돌 ${hard}`, "clay", true) : badge(`확인 필요 ${active.length}`, "ochre", true);
  }

  function callout(tone, ...content) {
    return h(`div.callout${tone ? `.callout--${tone}` : ""}`, ...content);
  }

  // =========================================================================
  // 4. Meta, telemetry, session lists, track switch
  // =========================================================================

  let META = null;
  const FACET_ORDER = ["외관느낌", "소재유형", "표면처리", "색상유형", "카테고리"];

  function applyMeta(meta) {
    META = meta;
    const modes = meta.retrieval_modes || [];
    const item = (val, label, title) =>
      h("div.telemetry__item", title ? { title } : null, h("span.telemetry__val", val), h("span.telemetry__label", label));
    const clusterSuffix = meta.physical_clusters && meta.physical_clusters !== meta.catalog_specimens
      ? ` (${meta.physical_clusters} 클러스터)`
      : "";
    setKids(
      $("#telemetry"),
      item(String(meta.catalog_specimens), `시편${clusterSuffix}`),
      item(String(meta.verified_photos), "사진"),
      meta.visual_search_ready ? item("ON", "시각 검색", String(meta.active_visual_label || "CMF 시각 인덱스")) : null,
      meta.lora_weights_active ? item("LoRA v2", "파인튜닝", String(meta.active_lora_label || "")) : null,
      meta.composed_search_ready ? item("ON", "복합 검색", "사진+수정텍스트 결합(<|image|> + text)") : null,
      meta.semantic_encoder_model ? item("ON", "의미 엔진", String(meta.semantic_encoder_model)) : null
    );

    const modeSel = $("#ind-mode");
    const current = modeSel.value || "raw";
    setKids(modeSel, modes.map((m) => h("option", { value: m }, modeLabel(m))));
    // Editions use the strongest available index: semantic fusion (EG2/LoRA caches) if loaded, else text+facet RRF.
    const editionMode = CLEAN ? ["rrf_all", "rrf_metadata"].find((m) => modes.includes(m)) : null;
    const desiredMode = AUTH.initMode && modes.includes(AUTH.initMode) ? AUTH.initMode : editionMode || current;
    modeSel.value = modes.includes(desiredMode) ? desiredMode : modes[0] || "raw";

    const keys = Object.keys(meta.facet_options || {});
    const ordered = unique([...FACET_ORDER.filter((k) => keys.includes(k)), ...keys]);
    const facetSel = $("#ind-facet-key");
    setKids(facetSel, (ordered.length ? ordered : FACET_ORDER).map((k) => h("option", { value: k }, k)));
    updateFacetDatalist();
    syncLockControls();
  }

  function updateFacetDatalist() {
    const key = $("#ind-facet-key").value;
    const opts = (META && META.facet_options && META.facet_options[key]) || [];
    setKids($("#facet-val-list"), opts.map((v) => h("option", { value: v })));
  }

  async function refreshSessionLists() {
    try {
      const [indList, grpList] = await Promise.all([api("/api/ind/sessions"), api("/api/grp/sessions")]);
      const indSel = $("#ind-session-select");
      setKids(
        indSel,
        h("option", { value: "" }, "새 세션 (저장 전)"),
        (indList.sessions || []).map((s) =>
          h("option", { value: s.session_id }, `${s.session_id.slice(0, 6)} · ${IND_COND[s.condition] || s.condition} · ${s.preview}`)
        )
      );
      indSel.value = A.sessionId || "";
      const grpSel = $("#grp-session-select");
      setKids(
        grpSel,
        h("option", { value: "" }, "이전 팀 세션 이어하기…"),
        (grpList.sessions || []).map((s) => h("option", { value: s.session_id }, CLEAN ? s.preview : `${s.session_id.slice(0, 6)} · ${s.preview}`))
      );
      grpSel.value = B.sessionId || "";
    } catch (_) {
      /* non-fatal */
    }
  }

  function setTrack(track) {
    const t = track === "grp" ? "grp" : "ind";
    $$(".track-switch__opt").forEach((btn) => btn.setAttribute("aria-selected", String(btn.dataset.track === t)));
    $("#track-ind").hidden = t !== "ind";
    $("#track-grp").hidden = t !== "grp";
    localStorage.setItem(LS_TRACK, t);
  }

  // =========================================================================
  // 5. Track A — Individual Intent Studio
  // =========================================================================

  const emptyDraft = () => ({ keep_terms: [], avoid_terms: [], unsure_notes: [], keep_facets: {}, avoid_facets: {} });

  const A = {
    sessionId: null,
    session: null,
    search: null,
    pairs: [],
    committee: null,
    metrics: null,
    view: "explore",
    drawerOpen: false,
    settingsOpen: false,
    tray: "all",
    catFilter: "all",
    stale: false,
    draft: emptyDraft(),
    freeSel: [],
    focus: null,
    pairCursor: 0,
    pairDraft: { key: "", reason: "", note: "" },
    revealedJid: null,
    cardReasons: {},
    transferRole: {},
    transferReason: {},
    refPhotoUrl: null,
    refPhotoB64: null,
    propFilters: { material_family: "", gloss_level: "", hardness_level: "" },
    serverHasRef: false,
    clearServerRefPending: false,
  };

  function hasActivePropFilters() {
    return Object.values(A.propFilters || {}).some((v) => Boolean(String(v || "").trim()));
  }

  function activePropFiltersPayload() {
    const out = {};
    for (const [k, v] of Object.entries(A.propFilters || {})) {
      if (String(v || "").trim()) out[k] = String(v).trim();
    }
    return out;
  }

  function syncRefBannerUI() {
    const banner = $("#ind-ref-banner");
    const txt = $("#ind-ref-banner-text");
    if (!banner) return;
    const show = Boolean(A.serverHasRef || A.refPhotoB64);
    banner.hidden = !show;
    if (txt) {
      if (A.search && A.search.composed_active) {
        txt.textContent = "복합 멀티모달 검색 활성 (<|image|> + 텍스트 수정) · 세션 참조 사진이 필터/패싯 변경 후에도 유지됩니다.";
      } else if (A.serverHasRef) {
        txt.textContent = "세션에 참조 사진이 유지되고 있습니다 · 사진 질감 유지 + 텍스트 수정 조건을 추가하거나 '참조 사진 해제'를 누르세요.";
      } else {
        txt.textContent = "로컬 참조 사진 선택됨 · 검색 실행 시 세션에 유지되어 필터 변경에도 이어집니다.";
      }
    }
  }

  const indCondition = () => ($('input[name="ind-condition"]:checked') || {}).value || "diagnostic_pair";

  function indCfg() {
    const s = A.session;
    if (!s) return A.draft;
    s.keep_terms = s.keep_terms || [];
    s.avoid_terms = s.avoid_terms || [];
    s.unsure_notes = s.unsure_notes || [];
    s.keep_facets = s.keep_facets || {};
    s.avoid_facets = s.avoid_facets || {};
    return s;
  }

  function snapshotCfg() {
    const c = indCfg();
    return {
      keep_terms: [...c.keep_terms],
      avoid_terms: [...c.avoid_terms],
      unsure_notes: [...c.unsure_notes],
      keep_facets: { ...c.keep_facets },
      avoid_facets: { ...c.avoid_facets },
    };
  }

  function isIndLocked() {
    return Boolean((META && META.study_lock) || AUTH.urlStudyLock || (A.session && A.session.study_locked));
  }

  function isGrpLocked() {
    return Boolean((META && META.study_lock) || AUTH.urlStudyLock || (B.view && B.view.study_locked));
  }

  function syncLockControls() {
    const indLocked = isIndLocked();
    $$('input[name="ind-condition"]').forEach((r) => (r.disabled = indLocked));
    const modeSel = $("#ind-mode");
    if (modeSel) modeSel.disabled = indLocked;
    const disc = $("#ind-research-disclosure");
    if (disc && (indLocked || AUTH.initCondition || AUTH.initMode)) disc.open = true;
    const grpLocked = isGrpLocked();
    $$('input[name="grp-condition"]').forEach((r) => (r.disabled = grpLocked));
  }

  function setIndView(view) {
    const v = ["explore", "compare", "verify"].includes(view) ? view : "explore";
    A.view = v;
    $$("#ind-subnav [data-action='ind-view']").forEach((btn) =>
      btn.setAttribute("aria-selected", String(btn.dataset.view === v))
    );
    $("#ind-view-explore").hidden = v !== "explore";
    $("#ind-view-compare").hidden = v !== "compare";
    $("#ind-view-verify").hidden = v !== "verify";
    renderNextRibbon();
  }

  function toggleDrawer(force) {
    const next = force === undefined ? !A.drawerOpen : Boolean(force);
    A.drawerOpen = next;
    $("#collection-drawer").hidden = !next;
    $("#drawer-backdrop").hidden = !next;
    $("#collection-toggle-btn").setAttribute("aria-expanded", String(next));
  }

  function toggleSettings(force) {
    const next = force === undefined ? !A.settingsOpen : Boolean(force);
    A.settingsOpen = next;
    $("#ind-settings-panel").hidden = !next;
    $("#ind-settings-toggle").setAttribute("aria-expanded", String(next));
  }

  function syncIndControls(session) {
    $("#ind-raw-brief").value = session ? session.raw_brief || "" : "";
    const cond = (session && session.condition) || AUTH.initCondition || "diagnostic_pair";
    $$('input[name="ind-condition"]').forEach((r) => (r.checked = r.value === cond));
    const modeSel = $("#ind-mode");
    const mode = (session && session.retrieval_mode) || AUTH.initMode || "raw";
    if (!$$("option", modeSel).some((o) => o.value === mode)) modeSel.append(h("option", { value: mode }, modeLabel(mode)));
    modeSel.value = mode;
    $("#ind-rerank").checked = session ? Boolean(session.use_feedback_rerank) : true;
    const refl = (session && session.reflection) || {};
    $$('input[name="ind-reflection"]').forEach((r) => (r.checked = r.value === refl.type));
    $("#ind-reflection-note").value = refl.note || "";
    syncLockControls();
  }

  function resetIndState() {
    Object.assign(A, {
      sessionId: null,
      session: null,
      search: null,
      pairs: [],
      committee: null,
      metrics: null,
      view: "explore",
      catFilter: "all",
      stale: false,
      draft: emptyDraft(),
      freeSel: [],
      focus: null,
      pairCursor: 0,
      pairDraft: { key: "", reason: "", note: "" },
      revealedJid: null,
      cardReasons: {},
      transferRole: {},
      transferReason: {},
      propFilters: { material_family: "", gloss_level: "", hardness_level: "" },
      serverHasRef: false,
      clearServerRefPending: false,
    });
    syncRefBannerUI();
  }

  function applyIndView(view, { keepSearch = false } = {}) {
    A.sessionId = view.session.session_id;
    A.session = view.session;
    localStorage.setItem(LS_IND, A.sessionId);
    A.pairs = view.diagnostic_pairs || [];
    A.committee = view.committee || null;
    rememberCards(view.referenced_cards);
    A.metrics = view.transfer_metrics || null;
    if (!keepSearch && view.search) {
      A.search = view.search;
      A.stale = false;
      for (const key of ["candidates", "representatives", "near_counterexamples", "physical_check_recommended"]) {
        rememberCards((view.search[key] || []).map((c) => c.card));
      }
    }
    A.serverHasRef = Boolean(
      (view.session && view.session.has_reference_image) || (view.search && view.search.has_persisted_reference_image)
    );
    const spf = (view.session && view.session.property_filters) || null;
    if (spf && typeof spf === "object") {
      A.propFilters = {
        material_family: spf.material_family || "",
        gloss_level: spf.gloss_level || "",
        hardness_level: spf.hardness_level || "",
      };
    }
    syncRefBannerUI();
    if (A.pairCursor >= A.pairs.length) A.pairCursor = 0;
    renderInd();
  }

  async function ensureIndSession({ syncDraft = true } = {}) {
    if (A.sessionId) return A.sessionId;
    const draft = snapshotCfg();
    const view = await api("/api/ind/sessions", {
      method: "POST",
      body: {
        condition: indCondition(),
        retrieval_mode: $("#ind-mode").value,
        raw_brief: $("#ind-raw-brief").value.trim(),
        use_feedback_rerank: $("#ind-rerank").checked,
        study_locked: isIndLocked(),
      },
    });
    const hasDraft =
      draft.keep_terms.length || draft.avoid_terms.length || draft.unsure_notes.length ||
      Object.keys(draft.keep_facets).length || Object.keys(draft.avoid_facets).length;
    if (syncDraft && hasDraft) {
      const synced = await api(`/api/ind/sessions/${enc(view.session.session_id)}/search`, {
        method: "POST",
        body: {
          raw_brief: $("#ind-raw-brief").value.trim(),
          ...draft,
          condition: indCondition(),
          retrieval_mode: $("#ind-mode").value,
          use_feedback_rerank: $("#ind-rerank").checked,
          ...(A.refPhotoB64 ? { reference_image_b64: A.refPhotoB64 } : {}),
        },
      });
      applyIndView(synced);
    } else {
      applyIndView(view);
    }
    A.draft = emptyDraft();
    refreshSessionLists();
    return A.sessionId;
  }

  async function runIndSearch() {
    const raw = $("#ind-raw-brief").value.trim();
    const cfg = snapshotCfg();
    const propPayload = activePropFiltersPayload();
    if (!raw && !cfg.keep_terms.length && !A.refPhotoB64 && !A.serverHasRef && !hasActivePropFilters()) {
      toast("원문 브리프, 유지 키워드, 참고 사진 또는 물성 필터 중 하나 이상을 입력하세요.", "error");
      $("#ind-raw-brief").focus();
      return;
    }
    const btn = $("#ind-search-btn");
    btn.disabled = true;
    setKids($("#ind-search-label"), "검색 중…");
    try {
      const sid = await ensureIndSession({ syncDraft: false });
      const view = await api(`/api/ind/sessions/${enc(sid)}/search`, {
        method: "POST",
        body: {
          raw_brief: raw,
          keep_terms: cfg.keep_terms,
          avoid_terms: cfg.avoid_terms,
          unsure_notes: cfg.unsure_notes,
          keep_facets: cfg.keep_facets,
          avoid_facets: cfg.avoid_facets,
          property_filters: propPayload,
          condition: indCondition(),
          retrieval_mode: $("#ind-mode").value,
          use_feedback_rerank: $("#ind-rerank").checked,
          top: 12,
          ...(A.clearServerRefPending
            ? { clear_reference_image: true }
            : A.refPhotoB64
            ? { reference_image_b64: A.refPhotoB64 }
            : {}),
        },
      });
      A.clearServerRefPending = false;
      A.freeSel = [];
      A.catFilter = "all";
      A.pairCursor = 0;
      A.view = "explore";
      applyIndView(view);
    } catch (err) {
      toast(`검색 오류: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
      updateSearchLabel();
    }
  }

  async function indAction(action, payload = {}) {
    try {
      const sid = await ensureIndSession();
      const view = await api(`/api/ind/sessions/${enc(sid)}/action`, { method: "POST", body: { action, ...payload } });
      if (A.search && action !== "physical_check") A.stale = true;
      applyIndView(view, { keepSearch: true });
      return true;
    } catch (err) {
      toast(`작업 실패: ${err.message}`, "error");
      return false;
    }
  }

  async function loadIndSession(sid, { quiet = false } = {}) {
    const view = await api(`/api/ind/sessions/${enc(sid)}`);
    resetIndState();
    syncIndControls(view.session);
    applyIndView(view);
    if (!quiet) toast(`세션 ${sid}을(를) 이어서 엽니다.`, "ok");
  }

  function newIndSession() {
    localStorage.removeItem(LS_IND);
    resetIndState();
    syncIndControls(null);
    $("#ind-session-select").value = "";
    renderInd();
  }

  // ---- Pair helpers ---------------------------------------------------------
  function activePair() {
    const cond = indCondition();
    if (cond === "list") return null;
    if (cond === "free_compare") {
      if (A.freeSel.length !== 2) return null;
      const [first, second] = A.freeSel;
      return {
        first_id: first,
        second_id: second,
        differing_facets: {},
        shared_facets: {},
        single_facet_focus: false,
        confounds_warning: "",
        hypothesis_text: "",
        question_prompt: `${first}와 ${second}를 나란히 보고, 어느 쪽이 브리프에 더 가까운지 판단하세요.`,
        free: true,
      };
    }
    return A.pairs.length ? A.pairs[A.pairCursor % A.pairs.length] : null;
  }

  // ---- Renderers ------------------------------------------------------------
  function updateSearchLabel() {
    setKids($("#ind-search-label"), A.search ? (CLEAN ? "다시 찾기" : "근거 반영 재검색") : CLEAN ? "찾기" : "검색");
  }

  function renderIndHeader() {
    const s = A.session;
    const search = A.search;
    const depth = (s && s.undo_depth) || 0;
    $("#ind-undo-btn").disabled = !depth;
    setKids($("#ind-undo-label"), `되돌리기 (${depth})`);
    const baseTag = s ? `SESSION ${s.session_id}` : "세션 없음 · 첫 검색 때 자동 시작";
    setKids($("#ind-session-tag"), isIndLocked() ? `${baseTag} · 실험 조건 잠금` : baseTag);
    const sel = $("#ind-session-select");
    if (s && sel.value !== s.session_id && $$("option", sel).some((o) => o.value === s.session_id)) sel.value = s.session_id;

    const isZero = !s && !search;
    const hero = $("#ind-hero");
    if (hero) hero.classList.toggle("is-zero", isZero);
    const starters = $("#ind-starters");
    if (starters) starters.hidden = !isZero;

    const subnav = $("#ind-subnav");
    if (subnav) subnav.hidden = isZero;
    setKids($("#ind-nav-count-explore"), String(search && search.candidates ? search.candidates.length : 0));
    const pairCount = indCondition() === "free_compare" ? (A.freeSel.length === 2 ? 1 : 0) : A.pairs.length;
    setKids($("#ind-nav-count-compare"), String(pairCount));
    setKids($("#ind-nav-count-verify"), String(s && s.transfer_trials ? s.transfer_trials.length : 0));

    // Active context strip below command capsule
    const cfg = indCfg();
    const activeBox = $("#ind-active-pills");
    if (activeBox) {
      const modeVal = ($("#ind-mode") || {}).value || "raw";
      const condVal = indCondition();
      const pills = [];
      if (!isZero || condVal !== "diagnostic_pair" || modeVal !== "raw") {
        pills.push(badge(IND_COND[condVal] || condVal, condVal === "hypothesis_committee" ? "slate" : "", true));
        pills.push(badge(modeLabel(modeVal), "", true));
      }
      for (const t of cfg.keep_terms || []) pills.push(h("span.chip.chip--keep", `+ ${t}`, h("button.chip__x", { type: "button", data: { action: "term-remove", kind: "keep", term: t } }, "✕")));
      for (const t of cfg.avoid_terms || []) pills.push(h("span.chip.chip--avoid", `− ${t}`, h("button.chip__x", { type: "button", data: { action: "term-remove", kind: "avoid", term: t } }, "✕")));
      for (const [k, v] of Object.entries(cfg.keep_facets || {})) pills.push(h("span.chip.chip--keep", `${k}=${v}`, h("button.chip__x", { type: "button", data: { action: "facet-remove", kind: "keep", facet: k } }, "✕")));
      for (const [k, v] of Object.entries(cfg.avoid_facets || {})) pills.push(h("span.chip.chip--avoid", `제외 ${k}=${v}`, h("button.chip__x", { type: "button", data: { action: "facet-remove", kind: "avoid", facet: k } }, "✕")));
      if (s) pills.push(h("button.btn.btn--sm.btn--quiet", { type: "button", data: { action: "ind-new" } }, "새 탐색"));
      activeBox.hidden = !pills.length;
      setKids(activeBox, pills);
    }

    const totalCol = s ? (s.pinned_ids || []).length + (s.rejected_ids || []).length + (s.physical_check_queue || []).length : 0;
    const colBtn = $("#collection-toggle-btn");
    const colCnt = $("#collection-count");
    if (colCnt) colCnt.textContent = String(totalCol);
    if (colBtn) colBtn.classList.toggle("has-items", totalCol > 0);

    setIndView(A.view);
    syncLockControls();
    updateSearchLabel();
  }

  function renderIndChips() {
    const cfg = indCfg();
    const termChips = (list, kind, cls) =>
      list.map((term) =>
        h(
          `span.chip.chip--${cls}`,
          term,
          h("button.chip__x", { type: "button", "aria-label": `${term} 제거`, data: { action: "term-remove", kind, term } }, "✕")
        )
      );
    setKids($("#ind-keep-chips"), termChips(cfg.keep_terms, "keep", "keep"));
    setKids($("#ind-avoid-chips"), termChips(cfg.avoid_terms, "avoid", "avoid"));
    setKids($("#ind-unsure-chips"), termChips(cfg.unsure_notes, "unsure", "unsure"));
    const facetChips = (obj, kind, cls, label) =>
      Object.entries(obj || {}).map(([k, v]) =>
        h(
          `span.chip.chip--${cls}`,
          `${label} · ${k} = ${v}`,
          h("button.chip__x", { type: "button", "aria-label": `${k} 조건 제거`, data: { action: "facet-remove", kind, facet: k } }, "✕")
        )
      );
    setKids($("#ind-facet-chips"), facetChips(cfg.keep_facets, "keep", "keep", "유지"), facetChips(cfg.avoid_facets, "avoid", "avoid", "회피"));
    const total =
      cfg.keep_terms.length + cfg.avoid_terms.length + cfg.unsure_notes.length +
      Object.keys(cfg.keep_facets).length + Object.keys(cfg.avoid_facets).length;
    const cnt = $("#ind-advanced-count");
    setKids(cnt, CLEAN ? String(total) : `조건 ${total}`);
    if (CLEAN) cnt.hidden = !total;
  }

  function signal(tone, iconName, title, body, aside) {
    return h(
      `div.signal${tone ? `.signal--${tone}` : ""}`,
      h("span.signal__icon", icon(iconName)),
      h("div.signal__body", h("div.signal__title", title), body),
      aside || null
    );
  }

  function renderIndSignals() {
    const nodes = [];
    const s = A.session;
    const search = A.search;

    if (A.stale) {
      nodes.push(
        signal(
          "ochre",
          "refresh",
          "핀/반례가 변경됨 — 재정렬하려면 근거 반영 재검색",
          h("p.signal__text", "판단 중 혼란을 막기 위해 현재 카드 순서를 고정했습니다."),
          h("button.btn.btn--sm.btn--ochre", { type: "button", data: { action: "ind-search" } }, "근거 반영 재검색")
        )
      );
    }

    if (!CLEAN && s && search && (s.condition !== indCondition() || s.retrieval_mode !== $("#ind-mode").value || Boolean(s.use_feedback_rerank) !== $("#ind-rerank").checked)) {
      nodes.push(
        signal("slate", "alert", "검색 설정이 바뀌었습니다", h("p.signal__text", "실험 조건·검색 인덱스·재검색 반영 변경은 다음 검색 때 세션에 기록됩니다."))
      );
    }

    if (search) {
      const negs = search.detected_negations || [];
      const ignored = (s && s.ignored_negations) || [];
      const clauses = search.negation_clauses || [];
      if (CLEAN && negs.length) {
        const shown = negs.filter((term, i) => !negs.slice(0, i).some((prev) => prev.slice(0, -1) === term.slice(0, -1)));
        nodes.push(
          h(
            "div.sheet-row",
            h("div.sheet-row__k", "제외한 느낌"),
            h(
              "div.sheet-row__v",
              shown.map((term) => h("button.tag-btn", { type: "button", data: { action: "neg-toggle", mode: "ignore", term }, title: "눌러서 다시 포함" }, term, h("span.tag-btn__x", { "aria-hidden": "true" }, "×")))
            )
          )
        );
      } else if (!CLEAN && (negs.length || ignored.length || clauses.length)) {
        nodes.push(
          signal(
            "clay",
            "alert",
            "부정 표현 자동 분리",
            [
              h(
                "p.signal__text",
                clauses.length
                  ? `“${clauses.join("”, “")}”를 부정 절로 감지해 긍정 질의 “${search.executed_query || ""}”에서 분리했습니다. 아래 어근은 자동 감점됩니다 — 눌러서 이번 세션에서 무시하거나 복원하세요.`
                  : "무시 처리된 자동 회피어가 있습니다. 눌러서 복원할 수 있습니다."
              ),
              h(
                "div.chips",
                negs.map((term) =>
                  h("button.chip.chip--avoid.chip--static", { type: "button", data: { action: "neg-toggle", mode: "ignore", term }, title: "이번 세션에서 이 자동 회피 무시" }, `자동 회피 · ${term}`, h("span.mono", " ✕"))
                ),
                ignored.map((term) =>
                  h("button.chip.chip--muted.chip--static", { type: "button", data: { action: "neg-toggle", mode: "restore", term }, title: "자동 회피로 복원" }, `무시됨 · ${term}`)
                )
              ),
            ],
            search.latency_ms !== undefined ? h("span.badge.badge--plain.mono", `${search.latency_ms} ms`) : null
          )
        );
      }

      const nudges = search.ambiguity_nudges || [];
      nudges.forEach((n) => {
        if (CLEAN) {
          nodes.push(
            h(
              "div.sheet-row.sheet-row--ask",
              h("div.sheet-row__k", `‘${n.term}’의 뜻`),
              h(
                "div.sheet-row__v",
                (n.options || []).map((o) =>
                  h("button.clarify__opt", { type: "button", data: { action: "clarify-facet", facet: n.facet, value: o.value, term: n.term } }, o.label)
                ),
                h("span.clarify__skip", "선택 사항")
              )
            )
          );
          return;
        }
        nodes.push(
          signal(
            "ochre",
            "crosshair",
            `‘${n.term}’ — 어떤 뜻인가요?`,
            [
              h("p.signal__text", `${n.prompt} 하나를 누르면 유지 조건으로 걸고 다시 검색합니다. 건너뛰어도 됩니다.`),
              h(
                "div.chips",
                (n.options || []).map((o) =>
                  h(
                    "button.chip.chip--static",
                    { type: "button", data: { action: "clarify-facet", facet: n.facet, value: o.value, term: n.term }, title: `${n.facet}=${o.value} 유지` },
                    `${o.label} `,
                    h("span.mono", `· ${o.count}`)
                  )
                )
              ),
            ]
          )
        );
      });

      const exp = search.expansion_suggestions;
      if (!CLEAN && exp && exp.terms && exp.terms.length) {
        const keep = new Set(indCfg().keep_terms);
        nodes.push(
          h(
            "details.signal-details",
            h(
              "summary.signal-details__summary",
              icon("layers"),
              h("span", `카탈로그 근거 확장 제안 · ${exp.terms.length}개 표현 (자동 적용 안 함)`),
              h("span.signal-details__hint", "펼쳐서 유지어 추가")
            ),
            h(
              "div.signal-details__body",
              h("p.signal__text", "상위 시편의 원문에서 함께 쓰인 표현입니다. 직접 눌러야 유지 키워드로 추가됩니다."),
              h(
                "div.chips",
                exp.terms.map((term) => {
                  const src = ((exp.term_evidence || {})[term] || []).slice(0, 3);
                  const added = keep.has(term);
                  return h(
                    "span.exp-term",
                    h("strong", term),
                    src.length ? h("span.exp-term__src", src.join(" · ")) : null,
                    h(
                      `button.btn.btn--sm${added ? ".btn--sage.is-on" : ".btn--sage"}`,
                      { type: "button", disabled: added, data: { action: "exp-add", term, sources: src.join(", ") } },
                      added ? "적용됨" : "+ 유지어"
                    )
                  );
                })
              )
            )
          )
        );
      }
    }
    setKids($("#ind-signals"), nodes);
  }

  /** Participant edition: photo, name, the one differing quality, a short description. */
  function cleanPairSide(letter, card, pair) {
    const focus = A.focus && A.focus.side === letter ? A.focus : null;
    const idx = letter === "A" ? 0 : 1;
    const diff = Object.entries(pair.differing_facets || {});
    return h(
      "article.pair-card.pair-card--clean",
      frame(card, { pinSide: letter, focus }),
      h(
        "div.pair-card__caption",
        h("span.pair-card__letter", letter),
        h("div.grow", h("div.spec__name", cleanName(card.name) || ""), h("div.spec__tag", tagCode(card.specimen_id))),
        h("button.link-btn", { type: "button", data: { action: "inspect", sid: card.specimen_id, ctx: "ind", side: letter } }, "자세히")
      ),
      diff.length
        ? h("p.pair-card__diff", diff.map(([facet, vals]) => h("span", h("b", `${FACET_KO[facet] || facet} `), facetShort(vals[idx]))))
        : null,
      h("p.pair-card__text", card.affective_text || "")
    );
  }

  function pairSide(letter, card, pair) {
    if (CLEAN) return cleanPairSide(letter, card, pair);
    const focus = A.focus && A.focus.side === letter ? A.focus : null;
    const missing = card.missing_fields || [];
    return h(
      "article.pair-card",
      h(
        "div.pair-card__head",
        h("span.pair-card__letter", letter),
        h("div.grow", h("div.spec__id", card.specimen_id), h("div.spec__name", card.name || "")),
        joinBadge(card)
      ),
      frame(card, { pinSide: letter, focus, tagRight: card.code || null }),
      h("p.spec__text.spec__text--full", card.affective_text || ""),
      facetPills(card.observed_facets, 8, Object.keys(pair.differing_facets || {})),
      missing.length ? h("p.spec__missing", `결측 · ${missing.join(", ")}`) : null,
      h(
        "div.row",
        h("button.btn.btn--sm.btn--quiet", { type: "button", data: { action: "inspect", sid: card.specimen_id, ctx: "ind", side: letter } }, icon("doc"), "근거 상세")
      )
    );
  }

  function renderPairStage() {
    const stage = $("#ind-pair-stage");
    const aside = $("#ind-pair-aside");
    const cond = indCondition();

    if (cond === "list") {
      setKids(aside, badge("기본 목록 조건", "", true));
      setKids(stage, emptyState("기본 목록(List) 조건에서는 대비 쌍을 제시하지 않습니다. 아래 아카이브에서 핀·반례로 근거를 모으세요."));
      return;
    }

    const pair = activePair();
    if (!pair) {
      setKids(aside, badge(cond === "free_compare" ? `자유 비교 · ${A.freeSel.length}/2 선택` : "대비 쌍 없음", "", true));
      setKids(
        stage,
        emptyState(
          cond === "free_compare"
            ? "아래 아카이브 카드에서 ‘비교 선택’으로 두 시편을 고르면 이곳에 나란히 놓입니다."
            : A.search
            ? "새로 제시할 대비 쌍이 없습니다. 브리프나 조건을 바꿔 재검색해 보세요."
            : "원문 브리프로 검색하면, 경쟁 가설을 가르는 대비 쌍이 여기에 나타납니다."
        )
      );
      return;
    }

    const a = cardCache.get(pair.first_id);
    const b = cardCache.get(pair.second_id);
    if (!a || !b) {
      setKids(stage, emptyState("시편 정보를 불러오는 중입니다…"));
      return;
    }

    const key = `${pair.first_id}|${pair.second_id}`;
    if (A.pairDraft.key !== key) {
      A.pairDraft = { key, reason: "", note: "" };
      A.focus = null;
    }

    const asideKids = [
      pair.free
        ? badge("자유 비교", "slate")
        : pair.single_facet_focus
        ? badge("단일 속성 대비", "sage")
        : badge("복합 대비", "ochre"),
    ];
    if (!pair.free && A.pairs.length > 1) {
      asideKids.push(
        h(
          "span.pair-nav",
          h("button.icon-btn", { type: "button", "aria-label": "이전 대비 쌍", data: { action: "pair-nav", dir: "-1" } }, icon("left")),
          `${(A.pairCursor % A.pairs.length) + 1} / ${A.pairs.length}`,
          h("button.icon-btn", { type: "button", "aria-label": "다음 대비 쌍", data: { action: "pair-nav", dir: "1" } }, icon("right"))
        )
      );
    }
    setKids(aside, asideKids);

    const diff = Object.entries(pair.differing_facets || {});
    const shared = Object.entries(pair.shared_facets || {});
    const axis = h(
      "div.axis",
      h("span.eyebrow", "대비 축"),
      diff.length
        ? diff.map(([facet, vals]) =>
            h("span.axis__row", h("span.axis__facet", facet), h("span.axis__val", `A ${vals[0]}`), h("span.axis__vs", "vs"), h("span.axis__val", `B ${vals[1]}`))
          )
        : h("span.axis__shared", pair.free ? "직접 고른 쌍 — 구조 속성 차이는 선택 후 공개되는 가설에서 확인합니다." : "기록된 구조 속성 차이 없음 — 감성 원문과 사진 단서를 직접 대조하세요."),
      shared.length ? h("span.axis__shared", `공통 · ${shared.map(([k, v]) => `${k}=${v}`).join(", ")}`) : null
    );

    const focusReadout = A.focus
      ? h(
          "div.focus-readout",
          icon("crosshair"),
          `주목 지점 · ${A.focus.side} (${Math.round(A.focus.x * 100)}%, ${Math.round(A.focus.y * 100)}%)`,
          h("button.btn.btn--sm.btn--quiet", { type: "button", data: { action: "pin-clear" } }, "지우기")
        )
      : h("div.focus-readout", icon("crosshair"), "사진을 클릭하면 판단에 쓴 위치(x, y)가 함께 기록됩니다.");

    const decision = h(
      "div.decision",
      h(
        "div.decision__inputs",
        h(
          "div.field",
          h("label.field__label", { for: "ind-pair-reason" }, "선택 이유 · 필수"),
          h("input.input", {
            id: "ind-pair-reason",
            type: "text",
            value: A.pairDraft.reason,
            placeholder: "왜 이쪽인가요? (예: 모서리 반사가 덜 차갑게 느껴짐)",
            data: { role: "pair-reason" },
            autocomplete: "off",
          })
        ),
        h(
          "div.field",
          h("label.field__label", { for: "ind-pair-note" }, "사진에서 주목한 부분"),
          h("input.input", {
            id: "ind-pair-note",
            type: "text",
            value: A.pairDraft.note,
            placeholder: "예: 표면 입자, 하이라이트 번짐",
            data: { role: "pair-note" },
            autocomplete: "off",
          })
        )
      ),
      focusReadout,
      h(
        "div.choice-row",
        CHOICES.map(([value, label, cls]) => {
          const text = value === "A" ? `A · ${a.specimen_id}` : value === "B" ? `B · ${b.specimen_id}` : label;
          const kbd = value === "A" || value === "B" ? h("kbd.kbd-hint", value === "A" ? "1" : "2") : null;
          return h(`button.btn.${cls}`, { type: "button", data: { action: "pair-choose", choice: value } }, text, kbd);
        })
      )
    );

    const gate = h(
      "div.gate",
      h("div.gate__lines", h("span"), h("span"), h("span"), h("span")),
      h(
        "div.gate__veil",
        h("strong", icon("lock"), "AI 대비 가설 잠금"),
        h("p", "앵커링을 막기 위해 시스템 가설은 선택과 이유를 기록한 뒤에 공개됩니다.")
      )
    );

    if (CLEAN) {
      // Plain-language framing of the same pair; the lab view keeps the structured axis.
      if (aside.firstChild && aside.firstChild.classList && aside.firstChild.classList.contains("badge")) aside.firstChild.remove();
      const facetName = diff.length === 1 ? FACET_KO[diff[0][0]] || diff[0][0] : null;
      const sameList = shared.map(([k]) => FACET_KO[k]).filter(Boolean).slice(0, 3);
      const prompt = facetName
        ? `${facetName}만 다른 두 시편입니다. 원하는 느낌에 더 가까운 쪽은?`
        : "원하는 느낌에 더 가까운 쪽은 어느 쪽인가요?";
      const reasonInput = $("#ind-pair-reason", decision);
      if (reasonInput) reasonInput.placeholder = "왜 그쪽인가요? 한 줄이면 충분합니다";
      const labels = $$(".field__label", decision);
      if (labels[0]) labels[0].textContent = "고른 이유";
      if (labels[1]) labels[1].textContent = "사진에서 눈여겨본 곳 (선택)";
      const readout = $(".focus-readout", decision);
      if (readout && !A.focus) setKids(readout, icon("crosshair"), "사진에서 눈여겨본 곳을 누르면 함께 기록됩니다.");
      $$("[data-action='pair-choose']", decision).forEach((btn) => {
        const c = btn.dataset.choice;
        if (c === "A" || c === "B") setKids(btn, `${c}가 더 가까움`, h("kbd.kbd-hint", c === "A" ? "1" : "2"));
      });
      const veil = $(".gate__veil", gate);
      if (veil) setKids(veil, h("strong", icon("lock"), "AI가 추측한 기준은 고른 뒤에 보여 드립니다"), h("p", "먼저 내 눈으로 판단하기 위해서입니다."));
      setKids(
        stage,
        h("p.pair-prompt", prompt),
        sameList.length ? h("p.pair-same", `${sameList.join(", ")}${josa(sameList[sameList.length - 1], "은", "는")} 두 시편이 같습니다.`) : null,
        h("div.pair-grid", pairSide("A", a, pair), pairSide("B", b, pair)),
        decision,
        gate
      );
      return;
    }
    setKids(stage, h("p.pair-prompt", pair.question_prompt || "어느 쪽 시편이 브리프에 더 가깝습니까?"), axis, h("div.pair-grid", pairSide("A", a, pair), pairSide("B", b, pair)), decision, gate);
  }

  function hypothesisCard(j, prominent) {
    const [label, tone] = HYP_STATUS[j.hypothesis_status] || [j.hypothesis_status, ""];
    const point = j.visual_focus_point;
    const mine = [h("b", "내 선택 "), CHOICE_LABEL[j.choice] || j.choice];
    if (j.reason) mine.push(` — ${j.reason}`);
    if (j.visual_focus_note) mine.push(` · 주목: ${j.visual_focus_note}`);
    if (point) mine.push(` · 지점 ${point.side} (${Math.round(point.x * 100)}%, ${Math.round(point.y * 100)}%)`);
    const text = j.edited_hypothesis || j.ai_hypothesis || "(관측된 구조 차이 없음)";
    const diffEntries = Object.entries(j.differing_facets || {});
    let applyBar = null;
    if ((j.choice === "A" || j.choice === "B") && diffEntries.length === 1) {
      const [facet, vals] = diffEntries[0];
      if (Array.isArray(vals) && vals.length === 2 && vals[0] !== vals[1]) {
        const keepVal = j.choice === "A" ? vals[0] : vals[1];
        const avoidVal = j.choice === "A" ? vals[1] : vals[0];
        applyBar = h(
          "div.hyp__apply",
          h("span.hint", `단일 속성 분기 감지 · ${facet}: '${keepVal}' 유지, '${avoidVal}' 회피`),
          h(
            "button.btn.btn--sm.btn--slate",
            {
              type: "button",
              data: { action: "hyp-apply-facet", facet, keep: keepVal, avoid: avoidVal },
            },
            icon("check"),
            "이 속성 차이를 검색 필터에 적용"
          )
        );
      }
    }
    return h(
      prominent ? "div.hyp" : "div.history__item",
      h(
        "div.hyp__head",
        prominent ? icon("spark") : null,
        h("strong", prominent ? "AI 대비 가설 · 선택 후 공개" : `${j.first_id} vs ${j.second_id}`),
        prominent ? h("span.mono.muted", `${j.first_id} vs ${j.second_id}`) : null,
        badge(label, tone),
        h(
          "span.row",
          { style: { "margin-left": "auto" } },
          h("button.btn.btn--sm.btn--quiet", { type: "button", data: { action: "inspect", sid: j.first_id, ctx: "ind", jid: j.judgment_id, side: "A" } }, "A 근거"),
          h("button.btn.btn--sm.btn--quiet", { type: "button", data: { action: "inspect", sid: j.second_id, ctx: "ind", jid: j.judgment_id, side: "B" } }, "B 근거")
        )
      ),
      h(prominent ? "p.hyp__text" : "p", text),
      j.edited_hypothesis ? h("p.hint", `원래 AI 가설: ${j.ai_hypothesis || "-"}`) : null,
      j.confounds_warning ? callout("", icon("alert"), h("span", j.confounds_warning)) : null,
      applyBar,
      h("p.hyp__mine", mine),
      h(
        "div.hyp__review",
        h("input.input.input--sm", {
          type: "text",
          value: j.edited_hypothesis || j.ai_hypothesis || "",
          placeholder: "가설을 내 언어로 고쳐 쓰기",
          "aria-label": "AI 가설 수정",
          data: { role: "hyp-edit", jid: j.judgment_id },
        }),
        h(`button.btn.btn--sm.btn--sage${j.hypothesis_status === "user_approved" ? ".is-on" : ""}`, { type: "button", data: { action: "hyp-review", jid: j.judgment_id, status: "user_approved" } }, "승인"),
        h(`button.btn.btn--sm.btn--slate${j.hypothesis_status === "user_edited" ? ".is-on" : ""}`, { type: "button", data: { action: "hyp-review", jid: j.judgment_id, status: "user_edited" } }, "수정 저장"),
        h(`button.btn.btn--sm.btn--clay${j.hypothesis_status === "user_rejected" ? ".is-on" : ""}`, { type: "button", data: { action: "hyp-review", jid: j.judgment_id, status: "user_rejected" } }, "거절")
      )
    );
  }

  function committeeCard(committee) {
    if (!committee || !committee.revealed) return null;
    const personas = committee.ranked_personas || [];
    const da = committee.devils_advocate;
    return h(
      "details.history",
      { style: { "margin-top": "12px" }, open: indCondition() === "hypothesis_committee" },
      h(
        "summary",
        icon("spark"),
        "가설 위원회 가중치 & 반대 비평가 (Devil's Advocate)",
        committee.top_persona ? badge(`${committee.top_persona.label_ko} ${fmtPct(committee.top_persona.weight)}`, "slate", true) : null
      ),
      h(
        "div.stack",
        { style: { "margin-top": "10px" } },
        h(
          "div.chips",
          personas.map((p) => h("span.chip.chip--static", `${p.label_ko} · ${Math.round((p.weight || 0) * 100)}%`))
        ),
        da
          ? h(
              "div.nlp-box.nlp-box--ochre",
              h("span.eyebrow", `반대 비평가 · ${da.critique_persona_label}`),
              h("p.nlp-box__line", da.blind_spot_warning),
              h("p.hint", da.question),
              h(
                "div.row",
                h("button.btn.btn--sm", { type: "button", data: { action: "inspect", sid: da.counterexample_id, ctx: "ind" } }, icon("eye"), `대조 시편 ${da.counterexample_id} 보기`)
              )
            )
          : null
      )
    );
  }

  function renderHypothesis() {
    const judgments = (A.session && A.session.pair_judgments) || [];
    const revealed = A.revealedJid ? judgments.find((j) => j.judgment_id === A.revealedJid) : null;
    const committeeEl = committeeCard(A.committee);
    setKids($("#ind-hyp"), revealed ? hypothesisCard(revealed, true) : null, committeeEl);

    const others = judgments.filter((j) => j.judgment_id !== A.revealedJid).reverse();
    const hist = $("#ind-history");
    if (!others.length) {
      setKids(hist);
      return;
    }
    const wasOpen = Boolean($("details", hist) && $("details", hist).open);
    setKids(
      hist,
      h(
        "details.history",
        { open: wasOpen },
        h("summary", icon("right"), `판단 이력 · ${others.length}건`, h("span.hint", "  가설 승인·수정·거절 기록")),
        h("div.history__list", others.map((j) => hypothesisCard(j, false)))
      )
    );
    const chev = $("summary .svg-icon", hist);
    if (chev) chev.classList.add("drawer__chev");
  }

  function specCard(candidate, trayTag) {
    const card = candidate.card;
    const sid = card.specimen_id;
    const s = A.session;
    const pinned = Boolean(s && (s.pinned_ids || []).includes(sid));
    const rejected = Boolean(s && (s.rejected_ids || []).includes(sid));
    const queued = Boolean(s && (s.physical_check_queue || []).some((q) => q.specimen_id === sid));
    const selIdx = A.freeSel.indexOf(sid);
    const missing = card.missing_fields || [];
    const free = indCondition() === "free_compare";
    const rightTag = selIdx >= 0
      ? `비교 ${selIdx === 0 ? "A" : "B"}`
      : pinned
      ? "핀됨"
      : rejected
      ? "반례"
      : queued
      ? "실물대기"
      : null;

    const cls = ["article.spec", pinned && "is-pinned", rejected && "is-rejected", selIdx >= 0 && "is-selected"].filter(Boolean).join(".");
    const propMeas = (candidate.property_profile && candidate.property_profile.measurements) || {};
    const propEntries = Object.entries(propMeas);
    const propBadgeText = propEntries.length
      ? (() => {
          const [pk, pv] = propEntries[0];
          const lbl = pv.raw_label || (pv.value_min !== null && pv.value_min !== undefined ? `${pv.value_min}${pv.unit || ""}` : pv.band);
          return `[추정·C] ${pk.replace("_um", "").replace("_gu", "").replace("_", " ")} ${lbl}`;
        })()
      : null;
    const conflicts = candidate.cross_modal_conflicts || [];
    const uSources = candidate.union_sources || [];
    const hasVisualUnion = uSources.includes("visual") && !uSources.includes("text");
    const hasComposed = uSources.includes("composed");
    if (CLEAN) return cleanSpecCard(candidate, { sid, card, cls, pinned, rejected, queued, rightTag });
    return h(
      cls,
      { data: { sid } },
      h(
        "button.spec__inspect",
        { type: "button", data: { action: "inspect", sid, ctx: "ind" }, title: `${sid} 상세 보기` },
        frame(card, { tag: `#${candidate.rank}${trayTag ? ` · ${trayTag}` : ""}`, tagRight: rightTag })
      ),
      h(
        "div.spec__body",
        h("div.spec__head", h("span.spec__id", sid), h("span.spec__score", { title: "추천 점수" }, `${Number(candidate.score).toFixed(3)}`)),
        h("div.spec__name", { role: "button", tabindex: "0", data: { action: "inspect", sid, ctx: "ind" } }, card.name || sid),
        h(
          "div.spec__badges",
          card.input_join_status !== "verified_code_match" ? joinBadge(card) : null,
          constraintBadge(candidate.constraint_check),
          hasComposed ? badge("복합 매칭", "sage", true) : null,
          hasVisualUnion ? badge("시각 합집합", "slate", true) : null,
          propBadgeText ? badge(propBadgeText, "amber", true) : null,
          conflicts.length ? alertBadge(conflicts) : null,
          (candidate.matched_terms || []).length ? badge(`일치 ${candidate.matched_terms.slice(0, 2).join(", ")}`, "slate", true) : null
        ),
        h("p.spec__text", { title: card.affective_text || "" }, card.affective_text || ""),
        missing.length ? h("p.spec__missing", `결측 · ${missing.slice(0, 3).join(", ")}`) : null,
        facetPills(card.observed_facets, 3),
        h(
          "div.spec__actions",
          h(
            "div.spec__btns",
            h(`button.btn.btn--sm.btn--sage${pinned ? ".is-on" : ""}`, { type: "button", data: { action: "ind-act", act: pinned ? "unpin" : "pin", sid }, title: pinned ? "핀 해제" : "긍정 사례로 수집" }, icon("pin"), pinned ? "해제" : "핀"),
            h(`button.btn.btn--sm.btn--clay${rejected ? ".is-on" : ""}`, { type: "button", data: { action: "ind-act", act: rejected ? "unreject" : "reject", sid }, title: rejected ? "반례 해제" : "제외 반례로 표시" }, icon("reject"), rejected ? "해제" : "반례"),
            h(`button.btn.btn--sm.btn--ochre${queued ? ".is-on" : ""}`, { type: "button", disabled: queued, data: { action: "ind-act", act: "physical_check", sid }, title: "실물 확인 대기열에 추가" }, icon("scan"), queued ? "대기" : "실물")
          ),
          free
            ? h(`button.btn.btn--sm.btn--slate${selIdx >= 0 ? ".is-on" : ""}`, { type: "button", data: { action: "free-select", sid } }, selIdx >= 0 ? `비교 ${selIdx === 0 ? "A" : "B"}` : "비교 선택")
            : h("button.btn.btn--sm.btn--quiet", { type: "button", data: { action: "inspect", sid, ctx: "ind" } }, "상세")
        )
      )
    );
  }

  /** Participant edition card: photo first, name, two plain facts, quiet actions. */
  function cleanSpecCard(candidate, o) {
    const { sid, card, cls, pinned, rejected, queued, rightTag } = o;
    const f = card.observed_facets || {};
    const facts = ["외관느낌", "소재1", "색상유형"]
      .filter((k) => f[k])
      .slice(0, 2)
      .map((k) => h("span.spec__fact", facetShort(f[k])));
    const check = candidate.constraint_check;
    const clash = check && check.status === "violated";
    return h(
      `${cls}.spec--clean`,
      { data: { sid } },
      h(
        "button.spec__inspect",
        { type: "button", data: { action: "inspect", sid, ctx: "ind" }, title: "자세히 보기" },
        frame(card, { tagRight: rightTag })
      ),
      h(
        "div.spec__body",
        h("div.spec__name", { role: "button", tabindex: "0", data: { action: "inspect", sid, ctx: "ind" } }, cleanName(card.name) || sid),
        facts.length ? h("div.spec__facts", facts) : null,
        h("div.spec__tag", h("span", tagCode(sid)), clash ? h("span.spec__warn", "조건과 다름") : null),
        h(
          "div.spec__btns.spec__btns--clean",
          h(`button.icon-btn${pinned ? ".is-on" : ""}`, { type: "button", data: { action: "ind-act", act: pinned ? "unpin" : "pin", sid }, title: pinned ? "모아두기 해제" : "마음에 듦 — 모아두기", "aria-label": "모아두기" }, icon("pin"), h("span", pinned ? "모아둠" : "좋아요")),
          h(`button.icon-btn${rejected ? ".is-on" : ""}`, { type: "button", data: { action: "ind-act", act: rejected ? "unreject" : "reject", sid }, title: rejected ? "제외 해제" : "이런 건 아님 — 제외", "aria-label": "제외" }, icon("reject"), h("span", rejected ? "제외됨" : "아님")),
          h(`button.icon-btn${queued ? ".is-on" : ""}`, { type: "button", disabled: queued, data: { action: "ind-act", act: "physical_check", sid }, title: "실물로 확인할 목록에 추가", "aria-label": "실물 확인" }, icon("scan"), h("span", queued ? "확인 대기" : "실물"))
        )
      )
    );
  }

  /** Participant edition evidence note: which samples, what they share, what to double-check. */
  function cleanEvidence(search) {
    const top = (search.candidates || []).slice(0, 3);
    if (!top.length) return null;
    const shared = [];
    for (const k of ["외관느낌", "소재1"]) {
      const vals = top.map((c) => facetShort((c.card.observed_facets || {})[k])).filter(Boolean);
      if (vals.length === top.length && new Set(vals).size === 1) shared.push(`${FACET_KO[k]}${josa(FACET_KO[k], "은", "는")} 모두 ‘${vals[0]}’`);
    }
    const conflicts = top.filter((c) => (c.cross_modal_conflicts || []).some((cf) => cf.kind !== "note")).length;
    return h(
      "aside.evidence-note",
      h("div.sheet-row__k", "근거"),
      h(
        "ol.evidence-note__list",
        top.map((c) =>
          h(
            "li",
            h("button.link-btn", { type: "button", data: { action: "inspect", sid: c.card.specimen_id, ctx: "ind" } }, cleanName(c.card.name) || c.card.specimen_id),
            (c.matched_terms || []).length ? h("span.evidence-note__why", c.matched_terms.slice(0, 2).join(", ")) : null
          )
        )
      ),
      shared.length ? h("p.evidence-note__text", h("b", "공통 "), shared.join(", ")) : null,
      conflicts ? h("p.evidence-note__text.evidence-note__text--caution", h("b", "실물 확인 "), `${conflicts}개 (설명과 등록 정보가 엇갈림)`) : null,
      h("p.evidence-note__foot", "출처: 카탈로그 사진·설명. 물성은 실측값 아님.")
    );
  }

  function cardCategory(item) {
    const card = (item && item.card) || item || {};
    return String((card.observed_facets && card.observed_facets["카테고리"]) || card.category || "").trim();
  }

  function renderTray() {
    const search = A.search;
    const shell = $("#ind-gallery-shell");
    const tray = $("#ind-tray");
    const meta = $("#ind-tray-meta");
    const counts = {
      all: search ? (search.candidates || []).length : 0,
      stratified: search ? (search.representatives || []).length + (search.near_counterexamples || []).length : 0,
      physical: search ? (search.physical_check_recommended || []).length : 0,
    };
    $$("#ind-tray-tabs .tab").forEach((tab) => {
      tab.setAttribute("aria-selected", String(tab.dataset.tray === A.tray));
      const c = $(".tab__count", tab);
      if (c) c.textContent = search ? String(counts[tab.dataset.tray]) : "";
    });

    if (!search) {
      if (shell) shell.hidden = true;
      meta.hidden = true;
      setKids($("#ind-rag"));
      setKids(tray);
      return;
    }
    if (shell) shell.hidden = false;

    const activePool =
      A.tray === "stratified"
        ? [...(search.representatives || []), ...(search.near_counterexamples || [])]
        : A.tray === "physical"
        ? search.physical_check_recommended || []
        : search.candidates || [];
    const catCounts = { all: activePool.length, 가전: 0, 뷰티: 0, 생활: 0 };
    for (const item of activePool) {
      const cat = cardCategory(item);
      if (cat in catCounts) catCounts[cat] += 1;
    }
    $$("#ind-cat-pills [data-action='cat-filter']").forEach((btn) => {
      const cat = btn.dataset.cat || "all";
      btn.setAttribute("aria-pressed", String(cat === A.catFilter));
      const cntEl = $(`[data-cat-count="${cat}"]`, btn);
      if (cntEl) cntEl.textContent = String(catCounts[cat] ?? 0);
    });
    $$("#ind-prop-pills [data-action='prop-filter']").forEach((btn) => {
      const pk = btn.dataset.propKey || "";
      const pv = btn.dataset.propVal || "";
      btn.setAttribute("aria-pressed", String(Boolean(pk && A.propFilters[pk] === pv)));
    });
    const matchesCat = (item) => A.catFilter === "all" || cardCategory(item) === A.catFilter;

    const rag = search.rag_grounding;
    const unionInfo = search.union_sources || null;
    setKids(
      $("#ind-rag"),
      CLEAN
        ? cleanEvidence(search)
        : rag
        ? h(
            "div.rag-card",
            h(
              "div.rag-card__head",
              h("span.rag-card__title", icon("spark"), "AI 근거 인용 요약 · Multimodal RAG"),
              search.visual_hits && search.visual_hits.length ? badge(`참고사진 시각 매칭 ${search.visual_hits.length}건`, "sage", true) : null,
              search.composed_active ? badge("복합 질의 활성", "sage", true) : null,
              unionInfo && unionInfo.visual_only_added ? badge(`시각 합집합 +${unionInfo.visual_only_added}건`, "slate", true) : null
            ),
            h("p.rag-card__summary", rag.evidence_summary),
            (rag.visual_match_notes || []).length ||
              (rag.property_citations || []).length ||
              (rag.conflict_alerts || []).length ||
              (rag.missing_modality_warnings || []).length
              ? h(
                  "div.rag-card__notes",
                  (rag.visual_match_notes || []).map((line) => h("div", line)),
                  (rag.property_citations || []).length
                    ? h("div", `물성 근거(추정·C): ${rag.property_citations.slice(0, 2).join(" · ")}`)
                    : null,
                  (rag.conflict_alerts || []).length
                    ? h("div", { style: { color: "var(--clay)" } }, `교차모달 확인: ${rag.conflict_alerts.slice(0, 2).join(" · ")}`)
                    : null,
                  (rag.missing_modality_warnings || []).length
                    ? h("div", { style: { color: "var(--ochre)" } }, `주의: ${rag.missing_modality_warnings.slice(0, 2).join(" · ")}`)
                    : null
                )
              : null
          )
        : null
    );
    meta.hidden = false;
    setKids(
      meta,
      h("span", "질의 ", h("b", search.executed_query || "—")),
      h("span", "인덱스 ", h("b", modeLabel(search.mode))),
      unionInfo ? h("span", "후보 합집합 ", h("b", `텍스트 ${unionInfo.text} · 시각 ${unionInfo.visual} · 복합 ${unionInfo.composed}`)) : null,
      search.latency_ms !== undefined ? h("span", h("b.mono", `${search.latency_ms} ms`)) : null,
      A.stale ? h("button.btn.btn--sm.btn--ochre", { type: "button", data: { action: "ind-search" } }, icon("refresh"), "핀 반영 재정렬") : null
    );

    if (!counts.all) {
      setKids(tray, emptyState("일치하는 시편이 없습니다. 브리프나 회피 조건을 조정해 보세요."));
      return;
    }

    if (A.tray === "stratified") {
      const reps = (search.representatives || []).filter(matchesCat);
      const near = (search.near_counterexamples || []).filter(matchesCat);
      setKids(
        tray,
        h(
          "div.gallery-group",
          h("div.gallery-group__head", h("span.panel__title", "대표 시편"), h("span.hint", "브리프를 가장 잘 대표하는 후보")),
          reps.length ? h("div.gallery", reps.map((c) => specCard(c, "대표"))) : emptyState("대표 후보가 없습니다.", true)
        ),
        h(
          "div.gallery-group",
          h("div.gallery-group__head", h("span.panel__title", { style: { color: "var(--clay)" } }, "가까운 반례"), h("span.hint", "점수는 가깝지만 조건과 충돌하거나 경계에 있는 후보")),
          near.length ? h("div.gallery", near.map((c) => specCard(c, "반례"))) : emptyState("가까운 반례가 없습니다.", true)
        )
      );
    } else if (A.tray === "physical") {
      const phys = (search.physical_check_recommended || []).filter(matchesCat);
      setKids(
        tray,
        phys.length
          ? [callout("", icon("scan"), h("span", "구조 속성이 결측되어 사진·문장만으로는 판단이 어려운 후보입니다. 실물 확인 대기열로 보내세요.")), h("div.gallery", { style: { "margin-top": "14px" } }, phys.map((c) => specCard(c, "실물")))]
          : emptyState(A.catFilter === "all" ? "결측으로 인한 실물 확인 권장 후보가 없습니다." : `선택한 '${A.catFilter}' 카테고리에 실물 확인 권장 후보가 없습니다.`)
      );
    } else {
      const filtered = (search.candidates || []).filter(matchesCat);
      setKids(
        tray,
        filtered.length
          ? h("div.gallery", filtered.map((c) => specCard(c)))
          : h(
              "div.empty",
              `선택한 '${A.catFilter}' 카테고리에 해당하는 검색 후보가 없습니다. `,
              h("button.btn.btn--sm", { type: "button", data: { action: "cat-filter", cat: "all" } }, "전체 보기")
            )
      );
    }
  }

  function renderTransfer() {
    const s = A.session;
    const trials = (s && s.transfer_trials) || [];
    const m = A.metrics || {};
    if (!trials.length) {
      setKids($("#ind-transfer-kpi"));
      setKids($("#ind-transfer-list"), emptyState("브리프를 정리한 뒤 ‘새 검증 쌍 생성’을 누르세요. 추천 점수 없이 본인 판단 일관성과 타인 전달 정확도를 점검합니다."));
      return;
    }
    setKids(
      $("#ind-transfer-kpi"),
      h(
        "div.kpis",
        kpi("생성된 검증 쌍", String(m.total_trials || trials.length)),
        kpi("본인 ↔ 타인 일치율", fmtPct(m.self_partner_agreement), `${m.partner_paired_trials || 0}쌍 비교`),
        kpi("본인 재검사 일치율", fmtPct(m.self_retest_agreement), `${m.retest_paired_trials || 0}쌍 비교`)
      )
    );
    setKids(
      $("#ind-transfer-list"),
      h(
        "div.trial-list",
        trials.map((t) => {
          const role = A.transferRole[t.trial_id] || "self";
          const done = t.judgments || {};
          const a = cardCache.get(t.first_id) || { specimen_id: t.first_id };
          const b = cardCache.get(t.second_id) || { specimen_id: t.second_id };
          return h(
            "article.trial",
            h("div.row.row--between", h("strong.mono", t.trial_id), badge("점수 숨김", "", true)),
            h(
              "div.trial__pair",
              h("div.stack.stack--tight", h("button.thumb", { type: "button", data: { action: "inspect", sid: t.first_id, ctx: "ind" } }, frame(a, { tag: "A" })), h("span.hint", a.name || t.first_id)),
              h("div.stack.stack--tight", h("button.thumb", { type: "button", data: { action: "inspect", sid: t.second_id, ctx: "ind" } }, frame(b, { tag: "B" })), h("span.hint", b.name || t.second_id))
            ),
            h(
              "div.trial__roles",
              Object.keys(ROLE_LABEL).map((r) => badge(`${ROLE_LABEL[r]} ${done[r] ? "✓" : "–"}`, done[r] ? "sage" : "", !done[r]))
            ),
            h(
              "div.seg",
              { role: "radiogroup", "aria-label": `${t.trial_id} 판단자` },
              Object.entries(ROLE_LABEL).map(([r, label]) =>
                h("label.seg__opt", h("input", { type: "radio", name: `tr-role-${t.trial_id}`, value: r, checked: r === role, data: { role: "transfer-role", trial: t.trial_id } }), h("span", label))
              )
            ),
            h("input.input.input--sm", {
              type: "text",
              value: A.transferReason[t.trial_id] || "",
              placeholder: "판단 근거",
              "aria-label": `${t.trial_id} 판단 근거`,
              data: { role: "transfer-reason", trial: t.trial_id },
            }),
            h(
              "div.trial__choices",
              CHOICES.map(([value, label, cls]) => h(`button.btn.btn--sm.${cls}`, { type: "button", data: { action: "transfer-judge", trial: t.trial_id, choice: value } }, value === "A" || value === "B" ? value : label))
            ),
            Object.keys(done).length
              ? h(
                  "details",
                  h("summary.hint", "기록된 선택 보기 (재검사·타인 판단 전에는 열지 마세요)"),
                  h(
                    "ul.stack.stack--tight",
                    { style: { "margin-top": "6px" } },
                    Object.entries(done).map(([r, info]) => h("li.hint", `${ROLE_LABEL[r] || r}: ${CHOICE_LABEL[info.choice] || info.choice}${info.reason ? ` — ${info.reason}` : ""}`))
                  )
                )
              : null
          );
        })
      )
    );
  }

  function railItem(sid, note, actions) {
    const card = cardCache.get(sid);
    return h(
      "li.rail-item",
      h("div.rail-item__thumb", card && card.has_image && card.image_url ? h("img", { src: card.image_url, alt: "", loading: "lazy" }) : null),
      h("div", { style: { "min-width": "0" } }, h("div.rail-item__id", sid), h("div.rail-item__note", { title: note || "" }, note || (card && card.name) || "")),
      h("div.rail-item__acts", actions)
    );
  }

  function renderRail() {
    const s = A.session;
    const cfg = indCfg();
    const notes = (s && s.specimen_notes) || {};
    const brief = (s && s.raw_brief) || $("#ind-raw-brief").value.trim();
    const inspectBtn = (sid) => h("button.icon-btn", { type: "button", "aria-label": `${sid} 근거 상세`, data: { action: "inspect", sid, ctx: "ind" } }, icon("eye"));

    const section = (title, color, items, emptyText) =>
      h(
        "section.rail-section",
        h("div.rail-section__head", h("span.rail-section__dot", { style: { background: color } }), h("span.eyebrow", title), h("span.rail-section__count", String(items.length))),
        items.length ? h("ul.rail-list", items) : emptyState(emptyText, true)
      );

    const pins = ((s && s.pinned_ids) || []).map((sid) =>
      railItem(sid, notes[sid], [inspectBtn(sid), h("button.icon-btn", { type: "button", "aria-label": `${sid} 핀 해제`, data: { action: "ind-act", act: "unpin", sid } }, icon("close"))])
    );
    const rejects = ((s && s.rejected_ids) || []).map((sid) =>
      railItem(sid, notes[sid], [inspectBtn(sid), h("button.icon-btn", { type: "button", "aria-label": `${sid} 반례 해제`, data: { action: "ind-act", act: "unreject", sid } }, icon("close"))])
    );
    const queue = ((s && s.physical_check_queue) || []).map((q) => railItem(q.specimen_id, q.reason, [inspectBtn(q.specimen_id)]));

    setKids(
      $("#ind-rail"),
      h(
        "div.rail-brief",
        h("div.row.row--between", h("span.eyebrow", "현재 브리프"), s ? badge(IND_COND[s.condition] || s.condition, "", true) : null),
        h("p.rail-brief__text", brief || "아직 브리프가 없습니다."),
        cfg.keep_terms.length || cfg.avoid_terms.length
          ? h(
              "div.chips",
              { style: { "margin-top": "8px" } },
              cfg.keep_terms.map((t) => h("span.chip.chip--keep.chip--static", t)),
              cfg.avoid_terms.map((t) => h("span.chip.chip--avoid.chip--static", t))
            )
          : null
      ),
      section("긍정 사례", "var(--sage)", pins, "핀한 시편이 없습니다."),
      section("제외 반례", "var(--clay)", rejects, "제외한 반례가 없습니다."),
      section("실물 확인 대기열", "var(--ochre)", queue, "실물 확인 대기 중인 시편이 없습니다.")
    );
  }

  function renderNextRibbon() {
    const ribbon = $("#ind-next-ribbon");
    if (!ribbon) return;
    const s = A.session;
    const search = A.search;
    if (!s && !search) {
      ribbon.hidden = true;
      setKids(ribbon);
      return;
    }
    const pairCount = indCondition() === "free_compare" ? (A.freeSel.length === 2 ? 1 : 0) : A.pairs.length;
    const judgments = (s && s.pair_judgments) || [];
    const trials = (s && s.transfer_trials) || [];
    const completedTrials = trials.some((t) => Object.keys(t.judgments || {}).length > 0);
    let tag = "NEXT";
    let msg = "";
    let cta = null;
    if (A.view === "explore" && A.stale) {
      tag = "SYNC";
      msg = "핀·반례를 반영하려면 근거 반영 재검색을 눌러 순위를 업데이트하세요.";
      cta = h("button.btn.btn--sm.btn--ochre", { type: "button", data: { action: "ind-search" } }, icon("refresh"), "근거 반영 재검색");
    } else if (A.view === "explore" && pairCount > 0 && judgments.length === 0) {
      tag = "STEP 02";
      msg = "다음 단계: 1:1 대비에서 두 시편 중 하나를 고르면 AI가 숨은 선택 기준을 정리해 줍니다.";
      cta = h("button.btn.btn--sm.btn--primary", { type: "button", data: { action: "ind-view", view: "compare" } }, "1:1 대비 열기");
    } else if (A.view === "compare" && judgments.length === 0 && pairCount > 0) {
      tag = "STEP 02";
      msg = "이유를 한 줄 적고 A(단축키 1) 또는 B(단축키 2)를 고르면 잠긴 AI 가설이 공개됩니다.";
    } else if (A.view === "compare" && judgments.length >= 1 && trials.length === 0) {
      tag = "STEP 03";
      msg = "기준이 잡혔다면 점수 없는 경계 시편으로 내 판단이 일관적인지 확인해 보세요.";
      cta = h("button.btn.btn--sm.btn--primary", { type: "button", data: { action: "ind-view", view: "verify" } }, "블라인드 검증 열기");
    } else if (A.view === "verify" && completedTrials) {
      tag = "EXPORT";
      msg = "일관성 검증이 기록되었습니다. 팀 공유·핸드오프용 CMF 브리프를 내려받을 수 있습니다.";
      cta = h("button.btn.btn--sm.btn--primary", { type: "button", data: { action: "ind-export", format: "md" } }, icon("download"), "브리프 .md 저장");
    } else {
      ribbon.hidden = true;
      setKids(ribbon);
      return;
    }
    ribbon.hidden = false;
    if (CLEAN) {
      const plain = {
        SYNC: ["표시한 내용 반영", "다시 정렬"],
        "STEP 02": A.view === "compare"
          ? ["더 가까운 쪽 선택 (이유는 선택 사항)", null]
          : ["좋아요/아님 표시 후 둘씩 비교", "둘씩 비교"],
        "STEP 03": ["처음 보는 시편으로 기준 확인", "기준 확인"],
        EXPORT: ["기준 정리 완료", "브리프 저장"],
      }[tag] || [msg, null];
      if (cta && plain[1]) {
        const ic = cta.querySelector("svg");
        setKids(cta, ic, plain[1]);
      }
      setKids(ribbon, h("p.next-ribbon__text", h("span.next-ribbon__label", "다음"), plain[0]), cta);
      return;
    }
    setKids(ribbon, h("p.next-ribbon__text", h("span.next-ribbon__tag", tag), msg), cta);
  }

  function renderInd() {
    renderIndHeader();
    renderNextRibbon();
    renderIndChips();
    renderIndSignals();
    renderPairStage();
    renderHypothesis();
    renderTray();
    renderTransfer();
    renderRail();
  }

  // ---- Track A actions -------------------------------------------------------
  async function submitPairChoice(choice) {
    const pair = activePair();
    if (!pair) return;
    const reason = A.pairDraft.reason.trim();
    if (!reason) {
      toast("선택 이유를 먼저 적어주세요. 이유가 기록된 뒤에 AI 가설이 공개됩니다.", "error");
      const input = $("#ind-pair-reason");
      if (input) input.focus();
      return;
    }
    try {
      const sid = await ensureIndSession();
      const res = await api(`/api/ind/sessions/${enc(sid)}/judge-pair`, {
        method: "POST",
        body: {
          first_id: pair.first_id,
          second_id: pair.second_id,
          choice,
          reason,
          visual_focus_note: A.pairDraft.note,
          visual_focus_point: A.focus,
          // Free-compare pairs send empty strings so the server computes the real contrast hypothesis.
          ai_hypothesis: pair.hypothesis_text || "",
          confounds_warning: pair.confounds_warning || "",
        },
      });
      A.revealedJid = res.judgment.judgment_id;
      A.freeSel = [];
      A.focus = null;
      A.pairDraft = { key: "", reason: "", note: "" };
      A.pairCursor = 0;
      applyIndView(res.view);
      toast("선택이 기록되었습니다. 공개된 AI 가설을 검토하세요.", "ok");
      const hyp = $("#ind-hyp");
      if (hyp && hyp.firstElementChild) hyp.firstElementChild.scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch (err) {
      toast(`쌍 판단 실패: ${err.message}`, "error");
    }
  }

  async function reviewHypothesis(jid, status) {
    const input = $(`[data-role="hyp-edit"][data-jid="${CSS.escape(jid)}"]`);
    try {
      const res = await api(`/api/ind/sessions/${enc(A.sessionId)}/hypothesis`, {
        method: "POST",
        body: { judgment_id: jid, status, edited_hypothesis: input ? input.value : "" },
      });
      applyIndView(res.view, { keepSearch: true });
      toast(status === "user_approved" ? "가설을 승인했습니다." : status === "user_edited" ? "수정한 가설을 저장했습니다." : "가설을 거절했습니다.", "ok");
    } catch (err) {
      toast(`가설 검토 오류: ${err.message}`, "error");
    }
  }

  async function addTerm(kind, value) {
    const term = value.trim();
    if (!term) return;
    const cfg = indCfg();
    if (kind === "unsure") {
      if (!cfg.unsure_notes.includes(term)) cfg.unsure_notes.push(term);
      if (A.sessionId) await runIndSearch();
      else renderInd();
      return;
    }
    if (A.sessionId) {
      await indAction(kind === "keep" ? "add_keep_term" : "add_avoid_term", { term });
    } else {
      const list = kind === "keep" ? cfg.keep_terms : cfg.avoid_terms;
      if (!list.includes(term)) list.push(term);
      renderInd();
    }
  }

  async function removeTerm(kind, term) {
    const cfg = indCfg();
    if (kind === "unsure") {
      cfg.unsure_notes = cfg.unsure_notes.filter((t) => t !== term);
      if (A.sessionId) await runIndSearch();
      else renderInd();
      return;
    }
    if (A.sessionId) {
      await indAction(kind === "keep" ? "remove_keep_term" : "remove_avoid_term", { term });
    } else {
      const key = kind === "keep" ? "keep_terms" : "avoid_terms";
      cfg[key] = cfg[key].filter((t) => t !== term);
      renderInd();
    }
  }

  async function setFacet(kind, key, value) {
    const cfg = indCfg();
    const bucket = kind === "keep" ? cfg.keep_facets : cfg.avoid_facets;
    if (value === null) delete bucket[key];
    else bucket[key] = value;
    if (A.sessionId) await runIndSearch();
    else renderInd();
  }

  async function judgeTransfer(trialId, choice) {
    try {
      const view = await api(`/api/ind/sessions/${enc(A.sessionId)}/transfer`, {
        method: "POST",
        body: {
          action: "judge",
          trial_id: trialId,
          actor_role: A.transferRole[trialId] || "self",
          choice,
          reason: A.transferReason[trialId] || "",
        },
      });
      A.transferReason[trialId] = "";
      applyIndView(view, { keepSearch: true });
      toast(`${trialId} · ${ROLE_LABEL[A.transferRole[trialId] || "self"]} 판단을 기록했습니다.`, "ok");
    } catch (err) {
      toast(`전이 검증 오류: ${err.message}`, "error");
    }
  }

  // =========================================================================
  // 6. Track B — Team Shared Criteria Studio
  // =========================================================================

  const emptyRuleForm = () => ({ rule_id: "", scope: "", statement: "", include: "", exclude: "", pos: "", ce: "", deferred: "" });

  const B = {
    sessionId: null,
    view: null,
    viewer: null,
    step: 1,
    shieldFor: null,
    drafts: {},
    picker: [],
    pickerQuery: "",
    memberRows: [
      { id: "M1", name: "디자이너 A", role: "CMF" },
      { id: "M2", name: "디자이너 B", role: "ID" },
      { id: "M3", name: "디자이너 C", role: "PM" },
    ],
    revealLatency: null,
    gt: {},
    diagNotes: {},
    ruleForm: emptyRuleForm(),
  };

  const grpCondition = () => ($('input[name="grp-condition"]:checked') || {}).value || "blind_reveal_diagnostic_rules";
  const memberOf = (mid) => (B.view ? B.view.members.find((m) => m.member_id === mid) : null);
  const memberName = (mid) => {
    const m = memberOf(mid);
    return m ? m.display_name : mid;
  };

  function getDraft(mid) {
    if (!B.drafts[mid]) {
      const sub = (B.view && B.view.submissions && B.view.submissions[mid]) || null;
      const preds = {};
      for (const [target, p] of Object.entries((sub && sub.peer_predictions) || {})) {
        preds[target] = { picks: (p.predicted_picks || []).join(", "), conf: Math.round((p.confidence ?? 0.6) * 100) };
      }
      B.drafts[mid] = {
        brief: sub ? sub.brief_text || "" : "",
        constraints: sub ? (sub.must_constraints || []).join(", ") : "",
        personal: sub ? [...(sub.personal_picks || [])] : [],
        project: sub ? [...(sub.project_fit_picks || [])] : [],
        reasons: sub ? { ...(sub.reasons || {}) } : {},
        preds,
      };
    }
    return B.drafts[mid];
  }

  let grpPollTimer = null;
  let grpPollSig = "";

  function grpStateSignature(v) {
    if (!v) return "";
    const trials = (v.transfer_trials || []).map((t) => (t.submitted_members || []).join(",")).join("|");
    return `${(v.submitted_members || []).join(",")}::${Boolean(v.revealed)}::${Boolean(v.transfer_revealed)}::${trials}`;
  }

  function updateGrpPrivacyBadges() {
    const v = B.view;
    if (!v) return;
    const submitted = (v.submitted_members || []).includes(B.viewer);
    const priv = $("#grp-privacy");
    if (priv) {
      setKids(
        priv,
        v.revealed ? badge("동시 공개됨", "sage") : badge("공개 전 · 타인 응답 비공개", "slate"),
        submitted ? badge("제출됨", "sage") : badge("미제출", "", true)
      );
    }
  }

  function stopGrpPolling() {
    if (grpPollTimer) {
      clearInterval(grpPollTimer);
      grpPollTimer = null;
    }
  }

  function ensureGrpPolling() {
    const v = B.view;
    const needPoll = Boolean(
      v && B.sessionId && v.auth_role === "member" && (!v.revealed || !v.transfer_revealed)
    );
    if (!needPoll) {
      stopGrpPolling();
      return;
    }
    if (grpPollTimer) return;
    grpPollTimer = setInterval(async () => {
      if ($("#track-grp").hidden || !B.sessionId) return;
      try {
        const next = await fetchGrp();
        const sig = grpStateSignature(next);
        if (sig === grpPollSig) return;
        const wasRevealed = Boolean(B.view && B.view.revealed);
        const wasTransferRevealed = Boolean(B.view && B.view.transfer_revealed);
        if (!wasRevealed && next.revealed) {
          B.step = 3;
          setGrpView(next);
          toast("진행자가 동시 공개 및 2×2 진단을 열었습니다.", "ok");
        } else if (!wasTransferRevealed && next.transfer_revealed) {
          B.step = 5;
          setGrpView(next);
          toast("독립 심사 집계가 공개되었습니다.", "ok");
        } else if (B.step === 2 && !next.revealed) {
          B.view = next;
          grpPollSig = sig;
          renderMembersBar();
          updateGrpPrivacyBadges();
        } else {
          setGrpView(next);
        }
      } catch (_) {
        /* transient poll error ignored */
      }
    }, 4000);
  }

  async function fetchGrp() {
    const q = B.viewer ? `?viewer=${enc(B.viewer)}` : "";
    return api(`/api/grp/sessions/${enc(B.sessionId)}${q}`);
  }

  function setGrpView(view) {
    B.view = view;
    B.sessionId = view.session_id;
    grpPollSig = grpStateSignature(view);
    localStorage.setItem(LS_GRP, view.session_id);
    rememberCards(view.referenced_cards);
    const re = view.rule_evaluation || {};
    rememberCards([...(re.rule_ranked_candidates || []), ...(re.rule_breakers || [])].map((r) => r.card));
    if (view.auth_role === "member" && view.viewer_id) B.viewer = view.viewer_id;
    else if (!B.viewer || !memberOf(B.viewer)) B.viewer = view.members[0] ? view.members[0].member_id : null;
    renderGrp();
    ensureGrpPolling();
  }

  async function grpPost(endpoint, body) {
    const res = await api(`/api/grp/sessions/${enc(B.sessionId)}/${endpoint}`, { method: "POST", body });
    setGrpView(await fetchGrp());
    return res;
  }

  async function loadGrp(sid, { quiet = false } = {}) {
    B.sessionId = sid;
    B.viewer = AUTH.lockedMember || null;
    B.drafts = {};
    B.shieldFor = null;
    B.gt = {};
    B.diagNotes = {};
    B.revealLatency = null;
    B.ruleForm = emptyRuleForm();
    const first = await api(`/api/grp/sessions/${enc(sid)}`);
    B.viewer =
      first.auth_role === "member" && first.viewer_id
        ? first.viewer_id
        : first.members[0]
        ? first.members[0].member_id
        : null;
    const view = B.viewer && first.auth_role !== "member" ? await fetchGrp() : first;
    $("#grp-project-brief").value = view.project_brief || "";
    $("#grp-constraints").value = (view.required_constraints || []).join(", ");
    $$('input[name="grp-condition"]').forEach((r) => (r.checked = r.value === view.condition));
    B.memberRows = view.members.map((m) => ({ id: m.member_id, name: m.display_name, role: m.role }));
    B.step = view.revealed ? 3 : 2;
    setGrpView(view);
    if (!quiet) toast(`팀 세션 ${sid}을(를) 이어서 엽니다.`, "ok");
  }

  // ---- Stepper ----------------------------------------------------------------
  function stepAvailable(n) {
    const v = B.view;
    if (n === 1) return !(v && v.auth_role === "member");
    if (!v) return false;
    if (n <= 3) return true;
    return Boolean(v.revealed);
  }

  function stepDone(n) {
    const v = B.view;
    if (!v) return false;
    if (n === 1) return true;
    if (n === 2) return v.submitted_members.length >= v.members.length;
    if (n === 3) return v.revealed;
    if (n === 4) return (v.rules || []).some((r) => r.status === "team_approved");
    if (n === 5) return v.transfer_revealed;
    return false;
  }

  function renderStepper() {
    if (!stepAvailable(B.step)) B.step = B.view ? 2 : 1;
    $$("#grp-stepper .step").forEach((btn) => {
      const n = Number(btn.dataset.step);
      btn.disabled = !stepAvailable(n);
      btn.classList.toggle("is-current", n === B.step);
      btn.classList.toggle("is-done", n !== B.step && stepDone(n));
      btn.setAttribute("aria-current", n === B.step ? "step" : "false");
      const num = $(".step__num", btn);
      setKids(num, n !== B.step && stepDone(n) ? icon("check") : String(n));
    });
    $$("[data-step-panel]").forEach((panel) => (panel.hidden = Number(panel.dataset.stepPanel) !== B.step));
  }

  function renderGrpHead() {
    const v = B.view;
    const box = $("#grp-head-session");
    if (!v) {
      setKids(box, h("span.session-tag", "팀 세션 없음 · 1단계에서 시작"));
      return;
    }
    setKids(
      box,
      badge(GRP_COND[v.condition] || v.condition, "slate"),
      h("span.session-tag", { style: { "margin-left": "0" } }, `TEAM ${v.session_id}`),
      h("button.btn.btn--sm", { type: "button", disabled: !v.revealed, title: v.revealed ? "" : "동시 공개 후 내보낼 수 있습니다", data: { action: "grp-export", format: "md" } }, icon("download"), "결정 기록 .md"),
      h("button.btn.btn--sm", { type: "button", disabled: !v.revealed, title: v.revealed ? "" : "동시 공개 후 내보낼 수 있습니다", data: { action: "grp-export", format: "json" } }, icon("download"), ".json")
    );
    const sel = $("#grp-session-select");
    if ($$("option", sel).some((o) => o.value === v.session_id)) sel.value = v.session_id;
  }

  function renderMembersBar() {
    const bar = $("#grp-members-bar");
    const v = B.view;
    if (!v || B.step === 1) {
      bar.hidden = true;
      return;
    }
    bar.hidden = false;
    const submitted = new Set(v.submitted_members || []);
    const isMemberLocked = v.auth_role === "member";
    setKids(
      bar,
      h("span.eyebrow", { style: { "margin-right": "6px" } }, isMemberLocked ? (CLEAN ? "내 화면" : "참가자 고정 뷰") : CLEAN ? "지금 보는 사람" : v.revealed ? "검토자" : "현재 화면 사용자"),
      v.members.map((m) => {
        const cls = ["button.member", m.member_id === B.viewer && "is-active", submitted.has(m.member_id) && "is-submitted"].filter(Boolean).join(".");
        return h(
          cls,
          {
            type: "button",
            disabled: isMemberLocked && m.member_id !== B.viewer,
            "aria-pressed": String(m.member_id === B.viewer),
            data: { action: "grp-member", mid: m.member_id },
            title: isMemberLocked && m.member_id !== B.viewer ? "참가자 전용 링크에서는 전환할 수 없습니다" : submitted.has(m.member_id) ? "제출 완료" : "미제출",
          },
          h("span.member__avatar", m.member_id.slice(0, 3)),
          h("span", m.display_name),
          h("span.member__role", m.role),
          h("span.member__state", submitted.has(m.member_id) ? icon("check") : null)
        );
      }),
      h(
        "span.hint",
        { style: { "margin-left": "auto" } },
        v.revealed ? "공개 완료" : isMemberLocked ? `제출 ${submitted.size}/${v.members.length} · 자동 동기화` : `제출 ${submitted.size}/${v.members.length}`
      )
    );
  }

  function renderMemberRows() {
    setKids(
      $("#grp-member-rows"),
      B.memberRows.map((row, idx) =>
        h(
          "div.member-row",
          h("input.input.input--sm.mono", { type: "text", value: row.id, placeholder: "ID", "aria-label": `구성원 ${idx + 1} ID`, data: { role: "member-field", idx, field: "id" } }),
          h("input.input.input--sm", { type: "text", value: row.name, placeholder: "이름", "aria-label": `구성원 ${idx + 1} 이름`, data: { role: "member-field", idx, field: "name" } }),
          h("input.input.input--sm", { type: "text", value: row.role, placeholder: "역할", "aria-label": `구성원 ${idx + 1} 역할`, data: { role: "member-field", idx, field: "role" } }),
          h("button.icon-btn", { type: "button", "aria-label": `구성원 ${idx + 1} 삭제`, data: { action: "grp-member-remove", idx } }, icon("close"))
        )
      )
    );
  }

  function shieldView() {
    const m = memberOf(B.shieldFor);
    return h(
      "div.shield",
      h("span.shield__icon", icon("eyeoff")),
      h("h3", `${m ? m.display_name : B.shieldFor} 차례입니다`),
      h("p", "블라인드 보호 화면입니다. 다른 구성원은 화면에서 눈을 돌려 주세요. 전환하면 이 구성원 본인의 응답만 표시됩니다."),
      h(
        "div.row",
        h("button.btn.btn--primary", { type: "button", data: { action: "shield-confirm" } }, `${m ? m.display_name : B.shieldFor}(으)로 전환`),
        h("button.btn", { type: "button", data: { action: "shield-cancel" } }, "취소")
      )
    );
  }

  // ---- Step 2 · submission ----------------------------------------------------
  /** Team edition step 2: read the brief, write your reading, pick specimens alone. */
  function renderSubmitClean() {
    const v = B.view;
    const box = $("#grp-submit");
    const me = memberOf(B.viewer);
    if (!me) {
      setKids(box, h("p.quiet-empty.quiet-empty--block", "위에서 이름을 고르세요."));
      return;
    }
    const d = getDraft(B.viewer);
    const submitted = v.submitted_members.includes(B.viewer);
    setKids($("#grp-submit-sub"), `${me.display_name}${me.role ? ` (${me.role})` : ""}`);
    setKids($("#grp-privacy"), h(`span.state-word${submitted ? ".is-done" : ""}`, submitted ? "제출함" : "아직 제출 전"));

    const pickRow = (label, kind, ids) =>
      h(
        "div.sheet-row",
        h("div.sheet-row__k", label, h("span.sheet-row__n", String(ids.length))),
        h(
          "div.sheet-row__v",
          ids.length
            ? ids.map((sid) => {
                const c = cardCache.get(sid) || {};
                return h(
                  "span.pick-tag",
                  h("span", cleanName(c.name) || tagCode(sid)),
                  h("span.pick-tag__code", tagCode(sid)),
                  h("button.pick-tag__x", { type: "button", "aria-label": `${tagCode(sid)} 빼기`, data: { action: "pick-remove", kind, sid } }, "×")
                );
              })
            : h("span.form-row__help", "오른쪽 목록에서 고르세요.")
        )
      );

    const allPicks = unique([...d.project, ...d.personal]);
    const peers = v.members.filter((m) => m.member_id !== B.viewer);
    const tokens = v.auth_role === "facilitator" ? v.member_tokens || null : null;
    const invite =
      tokens && !v.revealed
        ? h(
            "details.invite-clean",
            h("summary", "각자 기기로 참여할 링크"),
            h("p.section-note", "각자 자기 링크로 열면 다른 사람의 응답은 서버에서부터 보이지 않습니다."),
            v.members.map((m) => {
              const url = `${window.location.origin}/team?session=${enc(v.session_id)}&member=${enc(m.member_id)}&token=${enc(tokens[m.member_id])}${isGrpLocked() ? "&study_lock=1" : ""}`;
              return h("div.invite-clean__row", h("span", m.display_name), h("button.btn.btn--sm", { type: "button", data: { action: "copy-invite", url, name: m.display_name } }, "링크 복사"));
            })
          )
        : null;

    const left = h(
      "div.submit-clean__form",
      v.revealed ? h("p.section-note.section-note--warn", "이미 함께 열어본 뒤입니다. 여기서 고치면 3단계에서 ‘다시 비교’를 눌러야 반영됩니다.") : null,
      invite,
      h("h3.reveal-section.reveal-section--first", "프로젝트"),
      h("div.sheet-row", h("div.sheet-row__k", "브리프"), h("div.sheet-row__v.submit-clean__brief", v.project_brief || "없음")),
      (v.required_constraints || []).length ? h("div.sheet-row", h("div.sheet-row__k", "필수 조건"), h("div.sheet-row__v", v.required_constraints.join(", "))) : null,
      h("h3.reveal-section", "내 생각"),
      h(
        "div.form-row",
        h("label.form-row__k", { for: "grp-brief-input" }, "내 해석", h("span.form-row__req", "필수")),
        h("div.form-row__v", h("textarea.textarea", { id: "grp-brief-input", rows: "3", placeholder: "예: 차분하고 따뜻한 질감, 은은한 유광. 병원 기구 같은 차가움은 피함", data: { role: "grp-brief" }, value: d.brief }))
      ),
      h(
        "div.form-row",
        h("label.form-row__k", { for: "grp-must-input" }, "더할 조건"),
        h("div.form-row__v", h("input.input", { id: "grp-must-input", type: "text", placeholder: "예: 반사 적게, 금속 냉기 완화", data: { role: "grp-constraints" }, value: d.constraints }), h("span.form-row__help", "선택 사항, 쉼표로 구분"))
      ),
      h("h3.reveal-section", "고른 시편", h("span.reveal-section__n", String(allPicks.length))),
      pickRow("프로젝트에 맞음", "project", d.project),
      pickRow("내 취향", "personal", d.personal),
      allPicks.length
        ? h(
            "div.reason-clean",
            allPicks.map((sid) => {
              const c = cardCache.get(sid) || {};
              return h(
                "div.form-row",
                h("label.form-row__k", { for: `grp-reason-${sid}` }, cleanName(c.name) || tagCode(sid)),
                h("div.form-row__v", h("input.input", { id: `grp-reason-${sid}`, type: "text", value: d.reasons[sid] || "", placeholder: "고른 이유", data: { role: "grp-reason", sid } }))
              );
            })
          )
        : null,
      peers.length
        ? h(
            "details.predict-clean",
            h("summary", "다른 사람이 고를 시편 예측 (선택)"),
            peers.map((p) => {
              const pred = d.preds[p.member_id] || { picks: "", conf: 60 };
              return h(
                "div.form-row",
                h("label.form-row__k", { for: `pred-${p.member_id}` }, p.display_name),
                h(
                  "div.form-row__v",
                  h("input.input", { id: `pred-${p.member_id}`, type: "text", value: pred.picks, placeholder: "예: 가전:011, 뷰티:005", data: { role: "pred-picks", target: p.member_id } }),
                  h(
                    "div.predict-clean__conf",
                    h("span.form-row__help", "확신"),
                    h("input", { type: "range", min: "0", max: "100", value: String(pred.conf), "aria-label": `${p.display_name} 예측 확신`, data: { role: "pred-conf", target: p.member_id } }),
                    h("span", { data: { confLabel: p.member_id } }, `${pred.conf}%`)
                  )
                )
              );
            })
          )
        : null,
      h(
        "div.rule-form__actions",
        h("button.btn.btn--primary.btn--lg", { type: "button", data: { action: "grp-submit" } }, submitted ? "고친 내용 제출" : "제출"),
        h("span.form-row__help", "제출해도 다른 사람에게는 함께 열기 전까지 보이지 않습니다.")
      )
    );

    const right = h(
      "aside.picker.picker--clean",
      h("div.picker-clean__head", h("h3.reveal-section.reveal-section--first", "시편", h("span.reveal-section__n", { id: "grp-picker-count" }, ""))),
      h("div.picker__search", icon("search"), h("input.input", { type: "search", value: B.pickerQuery, placeholder: "이름이나 느낌으로 찾기", "aria-label": "시편 찾기", data: { role: "picker-q" } })),
      h("div.picker-grid", { id: "grp-picker-grid" })
    );

    setKids(box, h("div.submit-clean", left, right));
    renderPickerGrid();
  }

  function renderSubmit() {
    if (CLEAN) return renderSubmitClean();
    const v = B.view;
    const box = $("#grp-submit");
    const me = memberOf(B.viewer);
    if (!me) {
      setKids(box, emptyState("구성원을 선택하세요."));
      return;
    }
    const d = getDraft(B.viewer);
    const submitted = v.submitted_members.includes(B.viewer);
    setKids($("#grp-submit-sub"), `${me.display_name} · ${me.role}`);
    setKids($("#grp-privacy"), v.revealed ? badge("동시 공개됨", "sage") : badge("공개 전 · 타인 응답 비공개", "slate"), submitted ? badge("제출됨", "sage") : badge("미제출", "", true));

    const pickBox = (title, kind, ids, tone) =>
      h(
        "div.pick-box",
        h("div.pick-box__head", h("span.eyebrow", title), h("span.mono.muted", String(ids.length))),
        ids.length
          ? h(
              "div.chips",
              ids.map((sid) =>
                h(`span.chip.chip--${tone}`, h("span.mono", sid), h("button.chip__x", { type: "button", "aria-label": `${sid} 선택 해제`, data: { action: "pick-remove", kind, sid } }, "✕"))
              )
            )
          : h("p.hint", "오른쪽 시편 목록에서 고르세요.")
      );

    const allPicks = unique([...d.project, ...d.personal]);
    const peers = v.members.filter((m) => m.member_id !== B.viewer);
    const tokens = v.auth_role === "facilitator" ? v.member_tokens || null : null;
    const inviteStrip =
      tokens && !v.revealed
        ? h(
            "div.invite-strip",
            h("div.row.row--between", h("span.eyebrow", "멀티 기기 블라인드 참여 링크"), h("span.hint", "각자 브라우저에서 열면 다른 구성원 응답이 서버 차원에서 격리됩니다")),
            h(
              "div.invite-strip__rows",
              v.members.map((m) => {
                const tok = tokens[m.member_id];
                const url = `${window.location.origin}/?track=grp&session=${enc(v.session_id)}&member=${enc(m.member_id)}&token=${enc(tok)}${isGrpLocked() ? "&study_lock=1" : ""}`;
                return h(
                  "div.invite-row",
                  h("span.badge.badge--plain", `${m.display_name} (${m.member_id})`),
                  h("span.invite-row__url.mono", { title: url }, url),
                  h("button.btn.btn--sm", { type: "button", data: { action: "copy-invite", url, name: m.display_name } }, "링크 복사")
                );
              })
            )
          )
        : null;

    setKids(
      box,
      v.revealed ? callout("slate", icon("alert"), h("span", "이미 동시 공개된 세션입니다. 제출을 수정하면 3단계에서 ‘재진단’을 실행해야 진단에 반영됩니다.")) : null,
      inviteStrip,
      v.project_brief || (v.required_constraints || []).length
        ? h(
            "div.stack.stack--tight",
            { style: { margin: "0 0 18px" } },
            h("span.eyebrow", "공통 프로젝트 브리프"),
            h("p.compare__brief", v.project_brief || "(브리프 없음)"),
            (v.required_constraints || []).length ? h("div.chips", v.required_constraints.map((c) => h("span.chip.chip--unsure.chip--static", c))) : null
          )
        : null,
      h(
        "div.submit-layout",
        h(
          "div.stack.stack--loose",
          h(
            "div.field",
            h("label.field__label", { for: "grp-brief-input" }, "내 브리프 해석 · 판단 원문"),
            h("textarea.textarea", { id: "grp-brief-input", rows: "4", placeholder: "내가 해석한 감성 기준과 피해야 할 인상을 적으세요", data: { role: "grp-brief" }, value: d.brief })
          ),
          h(
            "div.field",
            h("label.field__label", { for: "grp-must-input" }, "내가 추가한 필수 제약 · 쉼표 구분"),
            h("input.input", { id: "grp-must-input", type: "text", placeholder: "예: 2도 이하 반사, 금속 냉기 완화", data: { role: "grp-constraints" }, value: d.constraints })
          ),
          h("div.pick-summary", pickBox("개인 선호", "personal", d.personal, "slate"), pickBox("프로젝트 적합", "project", d.project, "keep")),
          allPicks.length
            ? h(
                "div.field",
                h("span.field__label", "시편별 선택 이유"),
                h(
                  "div.reason-list",
                  allPicks.map((sid) =>
                    h(
                      "div.reason-row",
                      h("span.mono", sid),
                      h("input.input.input--sm", { type: "text", value: d.reasons[sid] || "", placeholder: `${sid}을(를) 고른 이유`, "aria-label": `${sid} 선택 이유`, data: { role: "grp-reason", sid } })
                    )
                  )
                )
              )
            : null,
          peers.length
            ? h(
                "div.field",
                h("span.field__label", "상대 선택 예측 · Brier 교정용"),
                h("p.hint", "상대가 ‘프로젝트 적합’으로 고를 시편 ID를 예측하고 확신도를 정하세요. 비워 두면 예측에서 제외됩니다."),
                h(
                  "div",
                  peers.map((p) => {
                    const pred = d.preds[p.member_id] || { picks: "", conf: 60 };
                    return h(
                      "div.pred-row",
                      h("div", h("div", p.display_name), h("div.hint.mono", p.member_id)),
                      h("input.input.input--sm.mono", { type: "text", value: pred.picks, placeholder: "가전:011, 뷰티:005", "aria-label": `${p.display_name} 예상 선택`, data: { role: "pred-picks", target: p.member_id } }),
                      h(
                        "div.pred-row__conf",
                        h("input", { type: "range", min: "0", max: "100", value: String(pred.conf), "aria-label": `${p.display_name} 예측 확신도`, data: { role: "pred-conf", target: p.member_id } }),
                        h("span.mono", { data: { confLabel: p.member_id } }, `${pred.conf}%`)
                      )
                    );
                  })
                )
              )
            : null,
          h("button.btn.btn--primary.btn--lg", { type: "button", data: { action: "grp-submit" } }, icon("lock"), submitted ? "비공개 제출 수정 저장" : "비공개 제출 저장")
        ),
        h(
          "aside.picker",
          h(
            "div.row.row--between",
            h("span.eyebrow", "시편 라이브러리"),
            h("span.hint.mono", { id: "grp-picker-count" }, "")
          ),
          h(
            "div.picker__search",
            icon("search"),
            h("input.input", { type: "search", value: B.pickerQuery, placeholder: "ID, 이름, 감성어로 검색", "aria-label": "시편 검색", data: { role: "picker-q" } })
          ),
          h("div.picker-grid", { id: "grp-picker-grid" })
        )
      )
    );
    renderPickerGrid();
  }

  function renderPickerGrid() {
    const grid = $("#grp-picker-grid");
    if (!grid || !B.viewer) return;
    const d = getDraft(B.viewer);
    const pSet = new Set(d.personal);
    const fSet = new Set(d.project);
    const count = $("#grp-picker-count");
    if (count) count.textContent = `${B.picker.length}개`;
    if (!B.picker.length) {
      setKids(grid, emptyState("일치하는 시편이 없습니다.", true));
      return;
    }
    if (CLEAN) {
      setKids(
        grid,
        B.picker.map((item) => {
          const sid = item.specimen_id;
          const picked = pSet.has(sid) || fSet.has(sid);
          return h(
            `div.pick-clean${picked ? ".is-picked" : ""}`,
            h("button.pick-clean__media", { type: "button", data: { action: "inspect", sid, ctx: "grp" }, title: "자세히 보기" }, frame(item, { small: true })),
            h("div.pick-clean__meta", h("span.pick-clean__name", cleanName(item.name) || tagCode(sid)), h("span.thumb__code", tagCode(sid)), h("span.pick-clean__text", item.affective_text || "")),
            h(
              "div.pick-clean__toggles",
              h(`button.choice-btn${fSet.has(sid) ? ".is-on" : ""}`, { type: "button", "aria-pressed": String(fSet.has(sid)), data: { action: "pick-toggle", kind: "project", sid } }, "프로젝트"),
              h(`button.choice-btn${pSet.has(sid) ? ".is-on" : ""}`, { type: "button", "aria-pressed": String(pSet.has(sid)), data: { action: "pick-toggle", kind: "personal", sid } }, "내 취향")
            )
          );
        })
      );
      return;
    }
    setKids(
      grid,
      B.picker.map((item) => {
        const sid = item.specimen_id;
        const picked = pSet.has(sid) || fSet.has(sid);
        return h(
          `div.pick-card${picked ? ".is-picked" : ""}`,
          h("button.thumb", { type: "button", data: { action: "inspect", sid, ctx: "grp" }, title: `${sid} 근거 상세` }, frame(item, { small: true })),
          h("div.pick-card__meta", h("div.spec__id", sid), h("div.pick-card__text", item.name ? `${item.name} — ${item.affective_text}` : item.affective_text)),
          h(
            "div.pick-card__toggles",
            h(`button.btn.btn--sm.btn--slate${pSet.has(sid) ? ".is-on" : ""}`, { type: "button", "aria-pressed": String(pSet.has(sid)), data: { action: "pick-toggle", kind: "personal", sid } }, pSet.has(sid) ? "✓ 개인 선호" : "개인 선호"),
            h(`button.btn.btn--sm.btn--sage${fSet.has(sid) ? ".is-on" : ""}`, { type: "button", "aria-pressed": String(fSet.has(sid)), data: { action: "pick-toggle", kind: "project", sid } }, fSet.has(sid) ? "✓ 프로젝트" : "프로젝트 적합")
          )
        );
      })
    );
  }

  async function loadPicker(query) {
    try {
      const res = await api(`/api/specimens?q=${enc(query)}&limit=60`);
      B.picker = res.specimens || [];
      rememberCards(B.picker);
      renderPickerGrid();
    } catch (err) {
      toast(`시편 목록 오류: ${err.message}`, "error");
    }
  }
  const loadPickerDebounced = debounce(loadPicker, 220);

  async function submitMember() {
    const d = getDraft(B.viewer);
    if (!d.project.length) {
      toast("‘프로젝트 적합’ 시편을 1개 이상 고르세요.", "error");
      return;
    }
    const picks = new Set([...d.personal, ...d.project]);
    const reasons = {};
    for (const [sid, text] of Object.entries(d.reasons)) if (picks.has(sid) && String(text).trim()) reasons[sid] = String(text).trim();
    const peer_predictions = {};
    for (const [target, pred] of Object.entries(d.preds)) {
      const list = splitList(pred.picks);
      if (list.length) peer_predictions[target] = { predicted_picks: list, confidence: Number(pred.conf ?? 60) / 100 };
    }
    try {
      await grpPost("submit", {
        member_id: B.viewer,
        brief_text: d.brief.trim(),
        personal_picks: d.personal,
        project_fit_picks: d.project,
        must_constraints: splitList(d.constraints),
        reasons,
        peer_predictions,
      });
      const v = B.view;
      const pending = v.members.filter((m) => !v.submitted_members.includes(m.member_id));
      toast(
        pending.length ? `${memberName(B.viewer)}의 비공개 응답을 저장했습니다. 다음: ${pending[0].display_name}` : "모든 구성원이 제출했습니다. 3단계에서 동시 공개하세요.",
        "ok"
      );
    } catch (err) {
      toast(`제출 오류: ${err.message}`, "error");
    }
  }

  // ---- Step 3 · reveal & diagnosis -------------------------------------------
  function quadrant(d) {
    const hasSem = d.semantic_similarity !== null && d.semantic_similarity !== undefined;
    // The server's verdict wins (it also counts a shared word used for different specimens).
    const byType = {
      aligned: [true, true],
      same_words_different_picks: [true, false],
      different_words_same_picks: [false, true],
      different_words_different_picks: [false, false],
    }[d.divergence_type];
    const wordsSame = byType ? byType[0] : Number(d.lexical_similarity) >= LEX_SAME || (hasSem && Number(d.semantic_similarity) >= 0.64);
    const picksSame = byType ? byType[1] : Number(d.pick_jaccard) >= PICK_SAME;
    const cell = (ws, ps, label) => h(`div.quad__cell${ws === wordsSame && ps === picksSame ? ".is-hit" : ""}`, label);
    return h(
      "div",
      h(
        "div.quad",
        { role: "img", "aria-label": `언어 ${wordsSame ? "유사" : "상이"}, 선택 ${picksSame ? "일치" : "불일치"}` },
        h("div.quad__axis-y", "같은 말"),
        cell(true, true, "정렬"),
        cell(true, false, "가짜 합의"),
        h("div.quad__axis-y", "다른 말"),
        cell(false, true, "가짜 이견"),
        cell(false, false, "실제 이견"),
        h("div"),
        h("div.quad__axis-x", "같은 선택"),
        h("div.quad__axis-x", "다른 선택")
      ),
      h("p.quad__caption", hasSem ? `어휘 ≥ ${LEX_SAME} · 의미 ≥ 0.64 · 선택 ≥ ${PICK_SAME}` : `어휘 ≥ ${LEX_SAME} · 선택 ≥ ${PICK_SAME}`)
    );
  }

  /** Team edition thumbnail: photo + specimen name instead of the catalog id. */
  function cleanThumb(sid, ctx = "grp") {
    const card = cardCache.get(sid) || { specimen_id: sid };
    return h(
      "button.thumb.thumb--clean",
      { type: "button", data: { action: "inspect", sid, ctx }, title: "자세히 보기" },
      frame(card, { small: true }),
      h("span.thumb__name", cleanName(card.name) || sid),
      h("span.thumb__code", tagCode(sid))
    );
  }

  /** Team edition diagnosis: type, where the two split, the specimens, a boundary pair to check. */
  function cleanDiagnosisCard(d, queueIds) {
    const meta = DIVERGENCE[d.divergence_type] || { label: d.divergence_type, tone: "" };
    const a = memberName(d.member_a);
    const b = memberName(d.member_b);
    const ts = (d.shared_term_splits || [])[0];
    const splits = ((d.lexicon_bridge && d.lexicon_bridge.divergent_facets) || []).filter((df) => FACET_KO[df.facet] && df.facet !== "카테고리");
    const bp = d.boundary_pair;
    const confirmations = Object.entries(d.confirmations || {});
    const picks = (label, ids) => (ids && ids.length ? h("div.diag-clean__picks", h("span.diag-clean__who", label), h("div.thumbs", ids.map((sid) => cleanThumb(sid)))) : null);
    return h(
      `article.diag-clean${meta.tone ? `.diag-clean--${meta.tone}` : ""}`,
      h("div.diag-clean__head", h("h4.diag-clean__type", meta.label), h("span.diag-clean__sub", meta.sub), h("span.diag-clean__pair", `${a}, ${b}`)),
      h(
        "dl.diag-clean__split",
        ts ? [h("dt", "같은 단어"), h("dd", h("b", `‘${ts.term}’`))] : null,
        ts ? [h("dt", "가리킨 것"), h("dd", h("span", `${a}: ${ts.member_a_values.join(", ")}`), h("span", `${b}: ${ts.member_b_values.join(", ")}`))] : null,
        splits.filter((df) => !(ts && df.facet === "외관느낌")).map((df) => [h("dt", FACET_KO[df.facet]), h("dd", h("span", `${a}: ${facetShort(df.member_a)}`), h("span", `${b}: ${facetShort(df.member_b)}`))])
      ),
      h("div.diag-clean__grid", picks(`${a}만`, d.only_a_picks), picks(`${b}만`, d.only_b_picks), picks("공통", d.shared_picks)),
      bp
        ? h(
            "div.diag-clean__boundary",
            h("p.diag-clean__label", "경계 시편"),
            h("div.thumbs", cleanThumb(bp.first_id), cleanThumb(bp.second_id)),
            h(
              "div.row",
              [bp.first_id, bp.second_id].map((sid) =>
                h(
                  `button.link-btn${queueIds.has(sid) ? ".is-on" : ""}`,
                  { type: "button", disabled: queueIds.has(sid), data: { action: "grp-physical", sid, reason: `${d.diagnosis_id} 경계 실물 확인` } },
                  queueIds.has(sid) ? `${cleanName((cardCache.get(sid) || {}).name) || sid} 추가됨` : `+ ${cleanName((cardCache.get(sid) || {}).name) || sid} 실물 확인`
                )
              )
            )
          )
        : null,
      confirmations.length
        ? h("ul.diag-clean__confirm", confirmations.map(([mid, c]) => h("li", `${memberName(mid)}: ${(APPROVAL[c.status] || [c.status])[0]}`, c.note ? `. ${c.note}` : "")))
        : null,
      h(
        "div.diag__review",
        h("input.input.input--sm", { type: "text", value: B.diagNotes[d.diagnosis_id] || "", placeholder: "메모 (선택)", "aria-label": "진단 메모", data: { role: "diag-note", diag: d.diagnosis_id } }),
        h("button.btn.btn--sm", { type: "button", data: { action: "diag-confirm", diag: d.diagnosis_id, status: "user_approved" } }, "맞아요"),
        h("button.btn.btn--sm", { type: "button", data: { action: "diag-confirm", diag: d.diagnosis_id, status: "user_edited" } }, "부분 동의"),
        h("button.btn.btn--sm", { type: "button", data: { action: "diag-confirm", diag: d.diagnosis_id, status: "user_rejected" } }, "아니에요"),
        h("button.btn.btn--sm.btn--primary", { type: "button", data: { action: "diag-draft", diag: d.diagnosis_id } }, "규칙 초안")
      )
    );
  }

  function diagnosisCard(d, queueIds) {
    if (CLEAN) return cleanDiagnosisCard(d, queueIds);
    const meta = DIVERGENCE[d.divergence_type] || { label: d.divergence_type, sub: "", tone: "" };
    const [apLabel, apTone] = APPROVAL[d.approval_state] || [d.approval_state, ""];
    const bp = d.boundary_pair;
    const pickChips = (label, ids, tone) =>
      ids && ids.length ? h("div.row", h("span.hint", label), ids.map((sid) => h(`button.chip.chip--${tone}.chip--static`, { type: "button", data: { action: "inspect", sid, ctx: "grp" } }, h("span.mono", sid)))) : null;
    const confirmations = Object.entries(d.confirmations || {});
    return h(
      `article.diag${meta.tone ? `.diag--${meta.tone}` : ""}`,
      quadrant(d),
      h(
        "div.stack",
        h(
          "div.row",
          badge(meta.label, meta.tone),
          h("span.hint", meta.sub),
          h("span.mono.muted", `${d.diagnosis_id} · ${memberName(d.member_a)} vs ${memberName(d.member_b)}`),
          h("span", { style: { "margin-left": "auto" } }, badge(apLabel, apTone))
        ),
        h("p", d.summary),
        h(
          "div.diag__metrics",
          h("span", "어휘 유사도 ", h("b", fmtNum(d.lexical_similarity, 2))),
          d.semantic_similarity !== null && d.semantic_similarity !== undefined
            ? h("span", "의미 유사도 ", h("b", fmtNum(d.semantic_similarity, 2)))
            : null,
          h("span", "선택 일치도 ", h("b", fmtNum(d.pick_jaccard, 2))),
          h("span", "이유 유사도 ", h("b", fmtNum(d.reason_similarity, 2))),
          d.similarity_method === "semantic_embedding" ? badge("임베딩 보강", "slate", true) : null
        ),
        pickChips("공통", d.shared_picks, "keep"),
        pickChips(`${memberName(d.member_a)}만`, d.only_a_picks, "slate"),
        pickChips(`${memberName(d.member_b)}만`, d.only_b_picks, "unsure"),
        (d.scope_aspect_conflicts || []).length
          ? h(
              "div.nlp-box.nlp-box--clay",
              h("span.eyebrow", "부위 · 극성 구조 충돌 (NLP)"),
              d.scope_aspect_conflicts.map((c) => h("p.nlp-box__line", c.summary))
            )
          : null,
        d.lexicon_bridge && d.lexicon_bridge.translation_note
          ? h(
              "div.nlp-box.nlp-box--slate",
              h("span.eyebrow", "화용 지시체 다리 · Lexicon Bridge"),
              h("p.nlp-box__line", d.lexicon_bridge.translation_note),
              (d.lexicon_bridge.divergent_facets || []).length
                ? h(
                    "div.chips",
                    d.lexicon_bridge.divergent_facets.map((df) =>
                      h("span.chip.chip--unsure.chip--static", `${df.facet}: ${df.member_a} vs ${df.member_b}`)
                    )
                  )
                : null
            )
          : null,
        (d.shared_term_splits || []).length
          ? h(
              "div.nlp-box.nlp-box--clay",
              h("span.eyebrow", "같은 단어, 다른 시편 · 카탈로그 근거"),
              d.shared_term_splits.map((ts) =>
                h(
                  "p.nlp-box__line",
                  `‘${ts.term}’ — ${d.member_a}: ${ts.member_a_values.join(" / ")} · ${d.member_b}: ${ts.member_b_values.join(" / ")} (카탈로그 ${ts.catalog_specimens_using_term}개 시편이 이 단어를 서로 다른 외관·소재에 사용)`
                )
              )
            )
          : null,
        bp
          ? h(
              "div.diag__boundary",
              thumbButton(bp.first_id, "grp"),
              thumbButton(bp.second_id, "grp"),
              h(
                "div.stack.stack--tight",
                h("span.eyebrow", "경계 대비 시편 · Boundary Object"),
                h("p", { style: { "font-size": "0.8125rem" } }, bp.hypothesis_text),
                callout("", icon("alert"), h("span", "단독 사진 기반 · 적용 맥락은 가정입니다. 실물로 확인하세요.")),
                h(
                  "div.row",
                  [bp.first_id, bp.second_id].map((sid) =>
                    h(
                      `button.btn.btn--sm.btn--ochre${queueIds.has(sid) ? ".is-on" : ""}`,
                      { type: "button", disabled: queueIds.has(sid), data: { action: "grp-physical", sid, reason: `${d.diagnosis_id} 경계 실물 확인` } },
                      icon("scan"),
                      queueIds.has(sid) ? `${sid} 대기 중` : `${sid} 팀 실물 확인`
                    )
                  )
                )
              )
            )
          : null,
        confirmations.length
          ? h(
              "ul.stack.stack--tight",
              confirmations.map(([mid, c]) => {
                const [l, t] = APPROVAL[c.status] || [c.status, ""];
                return h("li.row", h("span", memberName(mid)), badge(l, t), c.note ? h("span.hint", c.note) : null);
              })
            )
          : null,
        h(
          "div.diag__review",
          h("input.input.input--sm", { type: "text", value: B.diagNotes[d.diagnosis_id] || "", placeholder: `${memberName(B.viewer)}의 확인·수정 메모`, "aria-label": "진단 메모", data: { role: "diag-note", diag: d.diagnosis_id } }),
          h("button.btn.btn--sm.btn--sage", { type: "button", data: { action: "diag-confirm", diag: d.diagnosis_id, status: "user_approved" } }, "동의"),
          h("button.btn.btn--sm.btn--slate", { type: "button", data: { action: "diag-confirm", diag: d.diagnosis_id, status: "user_edited" } }, "수정 메모"),
          h("button.btn.btn--sm.btn--clay", { type: "button", data: { action: "diag-confirm", diag: d.diagnosis_id, status: "user_rejected" } }, "거절"),
          h("button.btn.btn--sm.btn--ochre", { type: "button", data: { action: "diag-draft", diag: d.diagnosis_id } }, icon("spark"), "AI 규칙 초안")
        )
      )
    );
  }

  function renderReveal() {
    const v = B.view;
    const box = $("#grp-reveal");
    const aside = $("#grp-reveal-aside");
    const submitted = v.submitted_members || [];

    if (!v.revealed) {
      setKids(aside);
      const isMemberLocked = v.auth_role === "member";
      setKids(
        box,
        h(
          "div.reveal-cta",
          h(
            "div",
            h("h3", "동시 공개 준비"),
            h("p.hint", `${submitted.length}/${v.members.length}명 제출 · 최소 2명이 제출해야 공개할 수 있습니다. 공개 후에는 모든 응답과 2×2 정렬 진단이 함께 보입니다.`),
            h(
              "div.row",
              { style: { "margin-top": "12px" } },
              v.members.map((m) => badge(`${m.display_name} ${submitted.includes(m.member_id) ? "✓" : "대기"}`, submitted.includes(m.member_id) ? "sage" : "", !submitted.includes(m.member_id)))
            )
          ),
          isMemberLocked
            ? h("span.badge.badge--ochre", "진행자가 동시 공개를 열 때까지 대기 중 (자동 동기화)")
            : h("button.btn.btn--primary.btn--lg", { type: "button", disabled: submitted.length < 2, data: { action: "grp-reveal" } }, icon("eye"), "동시 공개 및 2×2 진단")
        )
      );
      return;
    }

    setKids(
      aside,
      B.revealLatency !== null ? h("span.badge.badge--plain.mono", `진단 ${B.revealLatency} ms`) : null,
      v.auth_role === "member"
        ? null
        : h("button.btn.btn--sm", { type: "button", data: { action: "grp-reveal" }, title: "제출이 바뀌었을 때 진단을 다시 계산합니다" }, icon("refresh"), "재진단")
    );

    const peer = v.peer_prediction_metrics || {};
    const rows = peer.per_prediction || [];
    const queue = v.physical_check_queue || [];
    const queueIds = new Set(queue.map((q) => q.specimen_id));
    const diags = v.diagnosis_items || [];

    if (CLEAN) {
      // Order: real splits first, then the rest; members' answers side by side above.
      const rank = { same_words_different_picks: 0, different_words_different_picks: 1, same_picks_different_reasons: 2, different_words_same_picks: 3, aligned: 4 };
      const ordered = [...diags].sort((x, y) => (rank[x.divergence_type] ?? 9) - (rank[y.divergence_type] ?? 9));
      setKids(aside, v.auth_role === "member" ? null : h("button.btn.btn--sm", { type: "button", data: { action: "grp-reveal" }, title: "제출이 바뀌었을 때 다시 비교합니다" }, icon("refresh"), "다시 비교"));
      setKids(
        box,
        h("h3.reveal-section.reveal-section--first", "각자 고른 시편", h("span.reveal-section__n", String(Object.keys(v.submissions || {}).length) + "명")),
        h(
          "div.reveal-cols",
          v.members
            .filter((m) => v.submissions[m.member_id])
            .map((m) => {
              const sub = v.submissions[m.member_id];
              return h(
                "div.reveal-col",
                h("div.reveal-col__who", h("strong", m.display_name), h("span", m.role)),
                h("p.reveal-col__brief", `“${sub.brief_text || "(설명 없음)"}”`),
                (sub.project_fit_picks || []).length ? h("div.thumbs", sub.project_fit_picks.map((sid) => cleanThumb(sid))) : h("p.hint", "고른 시편 없음")
              );
            })
        ),
        h("h3.reveal-section", "차이", h("span.reveal-section__n", String(ordered.length))),
        ordered.length ? h("div.diag-list", ordered.map((d) => diagnosisCard(d, queueIds))) : emptyState("비교할 구성원 쌍이 없습니다."),
        queue.length
          ? [
              h("h3.reveal-section", "실물 확인", h("span.reveal-section__n", String(queue.length))),
              h("div.thumbs", queue.map((q) => cleanThumb(q.specimen_id))),
            ]
          : null
      );
      return;
    }

    setKids(
      box,
      h(
        "div.kpis",
        kpi("상호 예측 수", String(peer.total_predictions || 0)),
        kpi("상대 선택 적중률 · ≥1개", fmtPct(peer.hit_rate)),
        kpi("예측 Jaccard 평균", fmtPct(peer.mean_jaccard)),
        kpi("Brier · 낮을수록 정확", fmtNum(peer.mean_brier), peer.mean_jaccard_brier !== null && peer.mean_jaccard_brier !== undefined ? `Jaccard Brier ${fmtNum(peer.mean_jaccard_brier)}` : null),
        kpi("진단 쌍", String(diags.length))
      ),
      rows.length
        ? h(
            "details",
            { style: { "margin-top": "10px" } },
            h("summary.hint", `예측별 상세 · ${rows.length}건`),
            h(
              "div.table-wrap",
              { style: { "margin-top": "8px" } },
              h(
                "table.table",
                h("thead", h("tr", ["예측자", "대상", "예측", "실제", "확신도", "적중", "Brier"].map((t) => h("th", t)))),
                h(
                  "tbody",
                  rows.map((r) =>
                    h(
                      "tr",
                      h("td", memberName(r.predictor_id)),
                      h("td", memberName(r.target_id)),
                      h("td.num", (r.predicted_picks || []).join(", ") || "-"),
                      h("td.num", (r.actual_picks || []).join(", ") || "-"),
                      h("td.num", fmtPct(r.confidence)),
                      h("td.num", r.hit ? "✓" : "–"),
                      h("td.num", fmtNum(r.brier_score))
                    )
                  )
                )
              )
            )
          )
        : null,
      h("h3.panel__title", { style: { "margin-top": "26px" } }, "구성원별 공개 응답"),
      h(
        "div.compare",
        v.members
          .filter((m) => v.submissions[m.member_id])
          .map((m) => {
            const sub = v.submissions[m.member_id];
            const reasons = Object.entries(sub.reasons || {});
            return h(
              "div.compare__col",
              h("div.row", h("span.member__avatar", m.member_id.slice(0, 3)), h("strong", m.display_name), h("span.hint", m.role)),
              h("p.compare__brief", sub.brief_text || "(원문 미입력)"),
              h("span.eyebrow", "프로젝트 적합"),
              (sub.project_fit_picks || []).length ? h("div.thumbs", sub.project_fit_picks.map((sid) => thumbButton(sid, "grp"))) : h("p.hint", "없음"),
              h("span.eyebrow", "개인 선호"),
              (sub.personal_picks || []).length ? h("div.thumbs", sub.personal_picks.map((sid) => thumbButton(sid, "grp"))) : h("p.hint", "없음"),
              (sub.must_constraints || []).length ? h("div.chips", sub.must_constraints.map((c) => h("span.chip.chip--unsure.chip--static", c))) : null,
              reasons.length ? h("ul.stack.stack--tight", reasons.map(([sid, r]) => h("li.hint", h("span.mono", sid), ` — ${r}`))) : null
            );
          })
      ),
      h("h3.panel__title", { style: { "margin-top": "28px" } }, "2×2 정렬 진단"),
      diags.length ? h("div.diag-list", diags.map((d) => diagnosisCard(d, queueIds))) : emptyState("진단할 구성원 쌍이 없습니다."),
      h("h3.panel__title", { style: { "margin-top": "28px" } }, `팀 실물 확인 대기열 · ${queue.length}`),
      queue.length
        ? h(
            "ul.rail-list",
            { style: { "margin-top": "10px" } },
            queue.map((q) => railItem(q.specimen_id, `${q.reason} · ${memberName(q.actor_id)}`, [h("button.icon-btn", { type: "button", "aria-label": `${q.specimen_id} 근거 상세`, data: { action: "inspect", sid: q.specimen_id, ctx: "grp" } }, icon("eye"))]))
          )
        : emptyState("경계 대비 시편에서 ‘팀 실물 확인’을 누르면 여기에 쌓입니다.", true)
    );
  }

  // ---- Step 4 · rules ---------------------------------------------------------
  function ruleGroups(rules) {
    const groups = new Map();
    for (const r of rules) {
      if (!groups.has(r.rule_id)) groups.set(r.rule_id, []);
      groups.get(r.rule_id).push(r);
    }
    return Array.from(groups.values())
      .map((list) => list.sort((x, y) => Number(y.version) - Number(x.version)))
      .sort((x, y) => String(y[0].updated_at).localeCompare(String(x[0].updated_at)));
  }

  function ruleVersionHint() {
    const rules = (B.view && B.view.rules) || [];
    const id = B.ruleForm.rule_id.trim();
    if (!id) {
      const next = `R-${String(new Set(rules.map((r) => r.rule_id)).size + 1).padStart(2, "0")}`;
      return `신규 규칙 ${next} · v1 생성`;
    }
    const versions = rules.filter((r) => r.rule_id === id).map((r) => Number(r.version));
    if (!versions.length) return `신규 ID ${id} · v1 생성`;
    const max = Math.max(...versions);
    return `${id} · v${max} → v${max + 1} 새 버전 (이전 버전은 보관)`;
  }

  /** "가전 011" or "가전:011" -> "가전:011" so participants can type the code printed on the tag. */
  function normSid(x) {
    return String(x || "").trim().replace(/^(\S+?)\s*[:\s]\s*(\d+)$/, "$1:$2");
  }

  /** Remember catalog cards that arrive inside server payloads so thumbnails can show photo and name. */
  function rememberCard(card) {
    if (card && card.specimen_id && !cardCache.has(card.specimen_id)) cardCache.set(card.specimen_id, card);
  }

  const RULE_WORD = { ai_draft: "초안", team_approved: "팀 승인", superseded: "이전 버전" };

  /** Team edition step 4: write a rule, keep the team's rules, see which specimens they let through. */
  function renderRulesClean() {
    const v = B.view;
    const f = B.ruleForm;
    const rules = v.rules || [];
    const groups = ruleGroups(rules);
    const nextId = `R-${String(new Set(rules.map((r) => r.rule_id)).size + 1).padStart(2, "0")}`;
    const editing = f.rule_id.trim();
    const row = (key, label, opts = {}) =>
      h(
        "div.form-row",
        h("label.form-row__k", { for: `rule-${key}` }, label, opts.req ? h("span.form-row__req", "필수") : null),
        h(
          "div.form-row__v",
          opts.textarea
            ? h("textarea.textarea", { id: `rule-${key}`, rows: "3", placeholder: opts.placeholder || "", value: f[key], data: { role: "rule-field", field: key } })
            : h("input.input", { id: `rule-${key}`, type: "text", placeholder: opts.placeholder || "", value: f[key], data: { role: "rule-field", field: key } }),
          opts.help ? h("span.form-row__help", opts.help) : null
        )
      );

    const editor = h(
      "section.rule-form",
      h(
        "div.rule-form__head",
        h("h3.reveal-section.reveal-section--first", editing ? `${editing} 고치기` : "새 규칙", h("span.reveal-section__n", editing ? "저장하면 새 버전" : nextId))
      ),
      row("statement", "규칙", { req: true, textarea: true, placeholder: "예: 넓은 전면은 강한 광택을 피하고, 손잡이는 은은한 유광까지 허용" }),
      row("scope", "적용 부위", { placeholder: "예: 손잡이" }),
      row("include", "맞는 느낌", { placeholder: "예: 은은한, 무광", help: "쉼표로 구분" }),
      row("exclude", "피할 느낌", { placeholder: "예: 번쩍임, 병원", help: "쉼표로 구분" }),
      row("pos", "맞는 예", { placeholder: "예: 가전 011", help: "시편 번호" }),
      row("ce", "안 맞는 예", { placeholder: "예: 가전 047", help: "시편 번호" }),
      row("deferred", "보류할 때", { placeholder: "예: 실물 촉감 확인 전" }),
      h(
        "div.rule-form__actions",
        h("button.btn.btn--primary", { type: "button", data: { action: "rule-save", status: "team_approved" } }, "팀 규칙으로 승인"),
        h("button.btn", { type: "button", data: { action: "rule-save", status: "ai_draft" } }, "초안 저장"),
        h("button.link-btn", { type: "button", data: { action: "rule-clear" } }, editing ? "새로 쓰기" : "비우기")
      )
    );

    const ruleCard = (versions) => {
      const r = versions[0];
      const word = RULE_WORD[r.status] || r.status;
      const facts = [
        ["적용 부위", r.scope],
        ["맞는 느낌", (r.include_keywords || []).join(", ")],
        ["피할 느낌", (r.exclude_keywords || []).join(", ")],
        ["맞는 예", (r.positive_ids || []).map(tagCode).join(", ")],
        ["안 맞는 예", (r.counterexample_ids || []).map(tagCode).join(", ")],
        ["보류할 때", r.deferred_reason],
      ].filter(([, x]) => x);
      return h(
        `article.rule-clean.rule-clean--${r.status}`,
        h(
          "div.rule-clean__head",
          h("span.rule-clean__id", r.rule_id),
          h("span.rule-clean__status", word),
          h("span.rule-clean__by", `${r.author === "ai_draft" ? "AI 제안" : memberName(r.author)}, ${r.version}번째 버전`)
        ),
        h("p.rule-clean__text", r.statement),
        facts.length ? h("dl.rule-clean__facts", facts.map(([k, x]) => [h("dt", k), h("dd", x)])) : null,
        h(
          "div.rule-clean__actions",
          r.status === "ai_draft" ? h("button.btn.btn--sm.btn--primary", { type: "button", data: { action: "rule-approve", uid: r.version_uid } }, "승인") : null,
          h("button.btn.btn--sm", { type: "button", data: { action: "rule-load", uid: r.version_uid } }, "고치기")
        )
      );
    };

    const list = h(
      "section.rule-list",
      h("h3.reveal-section.reveal-section--first", "팀 규칙", h("span.reveal-section__n", String(groups.length))),
      groups.length
        ? groups.map(ruleCard)
        : h("p.quiet-empty", "아직 없습니다. 왼쪽에 직접 쓰거나, 함께 열어보기의 차이 카드에서 ‘규칙 초안’을 누르세요.")
    );

    const re = v.rule_evaluation || {};
    const ra = v.rule_alignment_audit || {};
    const ranked = re.rule_ranked_candidates || [];
    const breakers = re.rule_breakers || [];
    const missed = ra.unaddressed_member_claims || [];
    const clashes = ra.rule_contradictions || [];
    const approvedN = re.approved_rule_count || 0;
    const hit = (item, breaker) => {
      rememberCard(item.card);
      const ok = item.matched_rules || [];
      const bad = item.violated_rules || [];
      return h(
        "div.rule-hit",
        cleanThumb(item.specimen_id),
        h(
          "p.rule-hit__why",
          ok.length ? h("span", `맞음 ${ok.join(", ")}`) : null,
          bad.length ? h("span.rule-hit__bad", `${breaker ? "걸림" : "어긋남"} ${bad.join(", ")}`) : null
        )
      );
    };

    const check = approvedN
      ? h(
          "section.rule-check",
          h("h3.reveal-section", "규칙에 맞는 시편", h("span.reveal-section__n", String(ranked.length))),
          ranked.length ? h("div.rule-hits", ranked.slice(0, 8).map((it) => hit(it, false))) : h("p.quiet-empty", "승인한 규칙에 맞는 시편이 없습니다."),
          h("h3.reveal-section", "경계 시편", h("span.reveal-section__n", String(breakers.length))),
          h("p.section-note", "맞는 조건과 피할 조건에 함께 걸리는 시편입니다. 규칙을 다듬을 때 먼저 보세요."),
          breakers.length ? h("div.rule-hits", breakers.slice(0, 8).map((it) => hit(it, true))) : h("p.quiet-empty", "없습니다."),
          missed.length || clashes.length
            ? [
                h("h3.reveal-section", "놓친 의견", h("span.reveal-section__n", String(missed.length + clashes.length))),
                h(
                  "ul.missed-list",
                  missed.slice(0, 6).map((u) =>
                    h("li", h("span.missed-list__who", memberName(u.member_id)), h("span", `‘${u.clause_text}’`), u.scope ? h("span.missed-list__where", u.scope) : null)
                  ),
                  clashes.map((c) => h("li", h("span.missed-list__who", "충돌"), h("span", `${c.rule_a}, ${c.rule_b}: ${(c.conflict_terms || []).join(", ")}`)))
                ),
              ]
            : null
        )
      : h("section.rule-check", h("p.quiet-empty", "규칙을 하나 이상 승인하면, 그 규칙에 맞는 시편과 경계 시편이 여기에 나옵니다."));

    setKids($("#grp-rules"), h("div.rules-clean", editor, list), check);
  }

  /** Team edition step 5: each member judges unseen specimens alone; results open together. */
  function renderTransferClean() {
    const v = B.view;
    const tm = v.transfer_metrics || {};
    const trials = v.transfer_trials || [];
    const isMemberLocked = v.auth_role === "member";
    const revealed = Boolean(v.transfer_revealed);
    const genBtn = $('[data-action="gt-gen"]');
    if (genBtn) {
      genBtn.hidden = isMemberLocked;
      genBtn.textContent = trials.length ? "시편 더 뽑기" : "시편 뽑기";
    }
    const revealBtn = $("#gt-reveal-btn");
    revealBtn.hidden = isMemberLocked;
    revealBtn.disabled = isMemberLocked || revealed || !trials.length;
    revealBtn.textContent = revealed ? "공개됨" : "결과 공개";

    const approvedRules = [];
    for (const versions of ruleGroups(v.rules || [])) if (versions[0].status === "team_approved") approvedRules.push(versions[0]);
    const perSpecimen = new Map((tm.per_specimen || []).map((p) => [p.trial_id, p]));
    const mine = trials.filter((t) => (t.judgments || {})[B.viewer]).length;
    const constraints = v.required_constraints || [];

    const status = h(
      "dl.transfer-status",
      h("dt", "시편"),
      h("dd", `${trials.length}개`),
      h("dt", `${memberName(B.viewer)} 판단`),
      h("dd", `${mine}/${trials.length}`),
      revealed
        ? [h("dt", "판단 일치"), h("dd", fmtPct(tm.pairwise_agreement_rate) || "계산 전"), h("dt", "필수 조건 충족"), h("dd", fmtPct(tm.constraint_satisfaction_rate) || "계산 전")]
        : [h("dt", "공개"), h("dd", "공개 전에는 서로의 판단이 보이지 않습니다")]
    );

    const trialCard = (t) => {
      rememberCard(t.card);
      const card = cardCache.get(t.specimen_id) || { specimen_id: t.specimen_id };
      const own = (t.judgments || {})[B.viewer];
      const d = gtDraft(t.trial_id);
      const stat = perSpecimen.get(t.trial_id);
      const media = h(
        "button.gt-clean__media",
        { type: "button", data: { action: "inspect", sid: t.specimen_id, ctx: "grp" }, title: "자세히 보기" },
        frame(card),
        h("span.gt-clean__name", cleanName(card.name) || t.specimen_id),
        h("span.thumb__code", tagCode(t.specimen_id))
      );
      if (revealed) {
        return h(
          "article.gt-clean",
          media,
          h(
            "dl.gt-clean__rows",
            Object.entries(t.judgments || {}).map(([mid, j]) => [
              h("dt", memberName(mid)),
              h("dd", h(`span.gt-verdict.gt-verdict--${j.decision}`, DECISION_LABEL[j.decision] || j.decision), j.constraints_met ? null : h("span.gt-clean__warn", "필수 조건 미충족"), j.reason ? h("span.gt-clean__reason", j.reason) : null),
            ]),
            h("dt", "일치"),
            h("dd", stat ? `${fmtPct(stat.pairwise_agreement)} (${stat.judgments_count}명)` : "2명 이상 판단하면 계산됩니다")
          )
        );
      }
      return h(
        `article.gt-clean${own ? ".is-done" : ""}`,
        media,
        h(
          "div.gt-clean__rows",
          approvedRules.length
            ? h(
                "div.sheet-row",
                h("div.sheet-row__k", "적용한 규칙"),
                h(
                  "div.sheet-row__v",
                  approvedRules.map((r) =>
                    h("label.check", { title: r.statement }, h("input", { type: "checkbox", checked: d.rules.includes(r.rule_id), data: { role: "gt-rule", trial: t.trial_id, rule: r.rule_id } }), h("span", r.rule_id))
                  )
                )
              )
            : null,
          h(
            "div.sheet-row",
            h("div.sheet-row__k", "필수 조건"),
            h(
              "div.sheet-row__v",
              h("label.check", h("input", { type: "checkbox", checked: d.met, data: { role: "gt-met", trial: t.trial_id } }), h("span", constraints.length ? `충족 (${constraints.join(", ")})` : "충족"))
            )
          ),
          h(
            "div.sheet-row",
            h("label.sheet-row__k", { for: `gt-r-${t.trial_id}` }, "이유"),
            h("div.sheet-row__v", h("input.input", { id: `gt-r-${t.trial_id}`, type: "text", value: d.reason, placeholder: "선택 사항", data: { role: "gt-reason", trial: t.trial_id } }))
          ),
          h(
            "div.sheet-row",
            h("div.sheet-row__k", "판단"),
            h(
              "div.sheet-row__v.gt-clean__choices",
              DECISIONS.map(([value, label]) =>
                h(`button.choice-btn${own && own.decision === value ? ".is-on" : ""}`, { type: "button", "aria-pressed": String(Boolean(own && own.decision === value)), data: { action: "gt-judge", trial: t.trial_id, decision: value } }, label)
              )
            )
          )
        )
      );
    };

    setKids(
      $("#grp-transfer"),
      status,
      trials.length ? h("div.gt-clean-list", trials.map(trialCard)) : h("p.quiet-empty.quiet-empty--block", "‘시편 뽑기’를 누르면 팀이 아직 보지 않은 시편 4개가 나옵니다."),
      h(
        "div.record-clean",
        h("span", "결정 기록"),
        h("span.record-clean__hint", "규칙, 차이, 판단을 한 문서로 저장합니다."),
        h("button.btn.btn--sm", { type: "button", data: { action: "grp-export", format: "md" } }, icon("download"), "내려받기")
      )
    );
  }

  function renderRules() {
    if (CLEAN) return renderRulesClean();
    const v = B.view;
    const f = B.ruleForm;
    const rules = v.rules || [];
    const field = (key, label, opts = {}) =>
      h(
        "div.field",
        h("label.field__label", { for: `rule-${key}` }, label),
        opts.textarea
          ? h("textarea.textarea", { id: `rule-${key}`, rows: "3", placeholder: opts.placeholder || "", value: f[key], data: { role: "rule-field", field: key } })
          : h(`input.input${opts.mono ? ".mono" : ""}`, { id: `rule-${key}`, type: "text", placeholder: opts.placeholder || "", value: f[key], list: opts.list || null, data: { role: "rule-field", field: key } })
      );

    const editor = h(
      "div.rule-editor",
      h("div.row.row--between", h("strong", "규칙 편집기"), h("span.version-hint", { id: "grp-rule-hint" }, icon("layers"), ruleVersionHint())),
      h("div.rule-editor__grid", field("rule_id", "규칙 ID · 빈칸이면 신규", { placeholder: "예: R-01", mono: true, list: "grp-rule-id-list" }), field("scope", "적용 범위", { placeholder: "예: 넓은 전면 vs 손잡이" })),
      h("datalist", { id: "grp-rule-id-list" }, unique(rules.map((r) => r.rule_id)).map((id) => h("option", { value: id }))),
      field("statement", "조건부 판단 기준 · 필수", { textarea: true, placeholder: "예: 넓은 전면은 강한 광택을 피하고, 손잡이는 은은한 유광까지 허용" }),
      h("div.rule-editor__grid", field("include", "포함 키워드 · 쉼표", { placeholder: "은은한, 무광" }), field("exclude", "제외 키워드 · 쉼표", { placeholder: "번쩍임, 병원" })),
      h("div.rule-editor__grid", field("pos", "긍정 시편 ID · 쉼표", { mono: true, placeholder: "가전:011" }), field("ce", "반례 시편 ID · 쉼표", { mono: true, placeholder: "가전:047" })),
      field("deferred", "보류 조건 · 예외 사유", { placeholder: "예: 실물 촉감 확인 전 보류" }),
      h(
        "div.row",
        h("button.btn.btn--ochre", { type: "button", data: { action: "rule-save", status: "ai_draft" } }, icon("spark"), "AI 초안으로 저장"),
        h("button.btn.btn--primary", { type: "button", data: { action: "rule-save", status: "team_approved" } }, icon("check"), "팀 승인 저장"),
        h("button.btn.btn--quiet", { type: "button", data: { action: "rule-clear" } }, "비우기")
      )
    );

    const history = rules.length
      ? ruleGroups(rules).map((versions) =>
          h(
            "div.rule-group",
            versions.map((r, idx) => {
              const [label, tone] = RULE_STATUS[r.status] || [r.status, ""];
              const latest = idx === 0 && r.status !== "superseded";
              const metaRow = (k, val) => (val ? [h("dt", k), h("dd", val)] : []);
              return h(
                `div.rule${r.status === "superseded" ? ".is-superseded" : ""}`,
                h("div.row", h("strong.mono", `${r.rule_id} v${r.version}`), badge(label, tone, !tone), h("span.hint", `작성 ${r.author === "ai_draft" ? "AI 초안" : memberName(r.author)}`)),
                h("p.rule__statement", r.statement),
                h(
                  "dl.rule__meta",
                  metaRow("적용 범위", r.scope),
                  metaRow("포함", (r.include_keywords || []).join(", ")),
                  metaRow("제외", (r.exclude_keywords || []).join(", ")),
                  metaRow("긍정 시편", (r.positive_ids || []).join(", ")),
                  metaRow("반례 시편", (r.counterexample_ids || []).join(", ")),
                  metaRow("보류 사유", r.deferred_reason)
                ),
                latest
                  ? h(
                      "div.row",
                      { style: { "margin-top": "10px" } },
                      h("button.btn.btn--sm", { type: "button", data: { action: "rule-load", uid: r.version_uid } }, "편집기로 불러오기 (v+1)"),
                      r.status === "ai_draft" ? h("button.btn.btn--sm.btn--sage", { type: "button", data: { action: "rule-approve", uid: r.version_uid } }, icon("check"), "팀 기준으로 승인 (v+1)") : null
                    )
                  : null
              );
            })
          )
        )
      : emptyState("아직 규칙이 없습니다. 3단계 진단 카드의 ‘AI 규칙 초안’이나 편집기로 시작하세요.");

    const re = v.rule_evaluation || {};
    const ra = v.rule_alignment_audit || {};
    const unaddressedClaims = ra.unaddressed_member_claims || [];
    const ruleContradictions = ra.rule_contradictions || [];
    const semanticBreakers = ra.semantic_rule_breakers || [];
    const ranked = re.rule_ranked_candidates || [];
    const breakers = re.rule_breakers || [];
    const miniSpec = (item, breaker) =>
      h(
        "div.mini-spec",
        thumbButton(item.specimen_id, "grp"),
        h(
          "div.stack.stack--tight",
          h("div.row", h("span.spec__id", item.specimen_id), breaker ? null : badge(`점수 ${item.rule_score}`, "slate", true)),
          h("p.mini-spec__text", (item.card && item.card.affective_text) || ""),
          breaker ? h("p.hint", { style: { color: "var(--clay)" } }, item.reason) : null,
          h(
            "div.chips",
            (item.matched_rules || []).map((r) => h("span.chip.chip--keep.chip--static", `부합 ${r}`)),
            (item.violated_rules || []).map((r) => h("span.chip.chip--avoid.chip--static", `위반 ${r}`)),
            (item.scope_matched_rules || []).map((r) => h("span.chip.chip--slate.chip--static", `범위 일치 ${r}`)),
            (item.scope_unverified_rules || []).map((r) => h("span.chip.chip--unsure.chip--static", `범위 미확인 ${r}`))
          ),
          (item.matched_keywords || []).length || (item.violated_keywords || []).length
            ? h("p.hint", [(item.matched_keywords || []).length ? `+ ${item.matched_keywords.join(", ")}` : "", (item.violated_keywords || []).length ? `  − ${item.violated_keywords.join(", ")}` : ""].join(""))
            : null
        )
      );

    setKids(
      $("#grp-rules"),
      v.condition !== "blind_reveal_diagnostic_rules"
        ? callout("slate", icon("alert"), h("span", `현재 조건(${GRP_COND[v.condition] || v.condition})은 진단·규칙 처치가 포함되지 않은 비교 조건입니다. 규칙 기록은 가능하지만 분석 시 구분하세요.`))
        : null,
      h("div.rules-layout", { style: { "margin-top": "14px" } }, editor, h("div", h("div.row.row--between", { style: { "margin-bottom": "10px" } }, h("strong", "규칙 버전 이력"), h("span.hint", `${unique(rules.map((r) => r.rule_id)).length}개 규칙 · ${rules.length}개 버전`)), history)),
      h(
        "div.rule-eval",
        h(
          "div.rule-eval__col.rule-eval__col--sage",
          h("div.row.row--between", h("strong", "규칙 부합 후보"), h("span.hint", `승인 규칙 ${re.approved_rule_count || 0}개 기준`)),
          ranked.length ? ranked.map((item) => miniSpec(item, false)) : emptyState("팀 승인된 규칙이 아직 없습니다 — 승인된 규칙만 평가에 쓰입니다.", true)
        ),
        h(
          "div.rule-eval__col.rule-eval__col--clay",
          h("div.row.row--between", h("strong", { style: { color: "var(--clay)" } }, "규칙 경계 반례 · Rule-Breakers"), h("span.hint", "긍정 조건과 예외 조건에 동시에 걸리는 시편")),
          breakers.length ? breakers.map((item) => miniSpec(item, true)) : emptyState("승인된 규칙을 깨는 경계 반례가 없습니다.", true)
        )
      ),
      (unaddressedClaims.length || ruleContradictions.length || semanticBreakers.length)
        ? h(
            "div.nlp-audit",
            h("div.row.row--between", h("strong", "NLP 규칙 누락 · 모순 감사 (Pluralistic Audit)"), h("span.hint", `미반영 ${unaddressedClaims.length} · 모순 ${ruleContradictions.length} · 잠재 반례 ${semanticBreakers.length}`)),
            ruleContradictions.length
              ? h("div.nlp-box.nlp-box--clay", ruleContradictions.map((c) => h("p.nlp-box__line", c.message)))
              : null,
            unaddressedClaims.length
              ? h(
                  "div.nlp-box.nlp-box--ochre",
                  h("span.eyebrow", "규칙에서 누락된 구성원 회피/부위 조건"),
                  unaddressedClaims.slice(0, 5).map((u) => h("p.nlp-box__line", u.warning))
                )
              : null,
            semanticBreakers.length
              ? h(
                  "div.nlp-box.nlp-box--slate",
                  h("span.eyebrow", "의미 충돌 경계 시편"),
                  semanticBreakers.map((sb) => h("p.nlp-box__line", `${sb.specimen_id}: ${sb.reason}`))
                )
              : null
          )
        : null
    );
  }

  async function saveRule(status) {
    const f = B.ruleForm;
    if (!f.statement.trim()) {
      toast("조건부 판단 기준 문장을 입력하세요.", "error");
      const el = $("#rule-statement");
      if (el) el.focus();
      return;
    }
    try {
      await grpPost("rules", {
        action: "upsert",
        rule_id: f.rule_id.trim() || null,
        scope: f.scope.trim(),
        statement: f.statement.trim(),
        include_keywords: splitList(f.include),
        exclude_keywords: splitList(f.exclude),
        positive_ids: splitList(f.pos).map(normSid),
        counterexample_ids: splitList(f.ce).map(normSid),
        deferred_reason: f.deferred.trim(),
        status,
        author: B.viewer || "team",
      });
      B.ruleForm = emptyRuleForm();
      renderGrp();
      toast(status === "team_approved" ? "팀 공동 규칙으로 승인 저장했습니다." : "AI 초안 규칙으로 저장했습니다.", "ok");
    } catch (err) {
      toast(`규칙 저장 오류: ${err.message}`, "error");
    }
  }

  // ---- Step 5 · blind transfer ------------------------------------------------
  function gtDraft(trialId) {
    if (!B.gt[trialId]) B.gt[trialId] = { reason: "", met: true, rules: [] };
    return B.gt[trialId];
  }

  function renderTransferGrp() {
    if (CLEAN) return renderTransferClean();
    const v = B.view;
    const tm = v.transfer_metrics || {};
    const traj = v.alignment_trajectory || {};
    const trials = v.transfer_trials || [];
    const isMemberLocked = v.auth_role === "member";
    const genBtn = $('[data-action="gt-gen"]');
    if (genBtn) genBtn.hidden = isMemberLocked;
    const revealBtn = $("#gt-reveal-btn");
    revealBtn.hidden = isMemberLocked;
    revealBtn.disabled = isMemberLocked || Boolean(v.transfer_revealed) || !trials.length;
    revealBtn.textContent = v.transfer_revealed ? "집계 공개됨" : "독립 심사 집계 공개";

    const approvedRules = [];
    for (const versions of ruleGroups(v.rules || [])) if (versions[0].status === "team_approved") approvedRules.push(versions[0]);
    const perSpecimen = new Map((tm.per_specimen || []).map((p) => [p.trial_id, p]));
    const me = memberOf(B.viewer);

    const trialCard = (t) => {
      const card = cardCache.get(t.specimen_id) || { specimen_id: t.specimen_id };
      const own = (t.judgments || {})[B.viewer];
      const d = gtDraft(t.trial_id);
      const locked = Boolean(v.transfer_revealed);
      const stat = perSpecimen.get(t.trial_id);
      return h(
        "article.gt-trial",
        h("div.stack.stack--tight", h("button.thumb", { type: "button", data: { action: "inspect", sid: t.specimen_id, ctx: "grp" } }, frame(card, { tag: t.trial_id })), h("span.spec__id", t.specimen_id)),
        h(
          "div.stack",
          h("div.row", h("strong", card.name || t.specimen_id), joinBadge(card), badge("점수·타인 의견 숨김", "", true)),
          h("p.spec__text", card.affective_text || ""),
          own ? h("div.row", badge(`내 판단 · ${DECISION_LABEL[own.decision] || own.decision}`, own.decision === "accept" ? "sage" : own.decision === "reject" ? "clay" : "ochre"), own.reason ? h("span.hint", own.reason) : null) : null,
          locked
            ? h(
                "div.stack.stack--tight",
                h(
                  "div.chips",
                  Object.entries(t.judgments || {}).map(([mid, j]) =>
                    h(`span.chip.chip--static.chip--${j.decision === "accept" ? "keep" : j.decision === "reject" ? "avoid" : "unsure"}`, `${memberName(mid)} · ${DECISION_LABEL[j.decision] || j.decision}${j.constraints_met ? "" : " · 제약 미충족"}`)
                  )
                ),
                stat ? h("span.hint", `쌍별 일치율 ${fmtPct(stat.pairwise_agreement)} · ${stat.judgments_count}명`) : h("span.hint", "2명 이상 판단한 시편만 일치율이 계산됩니다."),
                t.auto_constraint_audit
                  ? h(
                      "div.row",
                      t.auto_constraint_audit.status === "violated"
                        ? badge(`자동 제약 감사 · 충돌 (${[...(t.auto_constraint_audit.violated_terms || []), ...(t.auto_constraint_audit.violated_rules || [])].join(", ")})`, "clay")
                        : t.auto_constraint_audit.status === "ok"
                        ? badge("자동 제약 감사 · 충돌 없음", "sage")
                        : badge("자동 제약 감사 · 일부 결측", "ochre")
                    )
                  : null
              )
            : h("span.hint", `제출 ${(t.submitted_members || []).length}/${v.members.length}명`),
          locked
            ? null
            : h(
                "div.stack.stack--tight",
                approvedRules.length
                  ? h(
                      "div.row",
                      h("span.hint", "적용한 규칙"),
                      approvedRules.map((r) =>
                        h("label.check", { title: r.statement }, h("input", { type: "checkbox", checked: d.rules.includes(r.rule_id), data: { role: "gt-rule", trial: t.trial_id, rule: r.rule_id } }), h("span.mono", r.rule_id))
                      )
                    )
                  : null,
                h("label.check", h("input", { type: "checkbox", checked: d.met, data: { role: "gt-met", trial: t.trial_id } }), h("span", "사전 필수 제약 충족")),
                h("input.input.input--sm", { type: "text", value: d.reason, placeholder: "독립 판단 근거", "aria-label": `${t.trial_id} 판단 근거`, data: { role: "gt-reason", trial: t.trial_id } }),
                h(
                  "div.gt-decisions",
                  DECISIONS.map(([value, label, cls]) =>
                    h(`button.btn.btn--sm.${cls}${own && own.decision === value ? ".is-on" : ""}`, { type: "button", data: { action: "gt-judge", trial: t.trial_id, decision: value } }, label)
                  )
                )
              )
        )
      );
    };

    setKids(
      $("#grp-transfer"),
      h(
        "div.kpis",
        kpi("심사 시편", String(tm.specimens_total ?? trials.length)),
        kpi("2인 이상 판단 시편", v.transfer_revealed ? String(tm.paired_specimens || 0) : null),
        kpi("독립 판단 쌍별 일치율", fmtPct(tm.pairwise_agreement_rate)),
        kpi("제약 충족률", fmtPct(tm.constraint_satisfaction_rate)),
        traj.pragmatic_specificity !== undefined ? kpi("규칙 구체성(범위/예외)", fmtNum(traj.pragmatic_specificity, 2), traj.surface_lexical_overlap !== null && traj.surface_lexical_overlap !== undefined ? `표면 어휘 겹침 ${fmtNum(traj.surface_lexical_overlap, 2)}` : null) : null
      ),
      v.transfer_revealed
        ? callout("sage", icon("eye"), h("span", "집계가 공개되었습니다. 모든 구성원의 판단과 일치율을 볼 수 있으며, 추가 판단은 잠겼습니다."))
        : callout("slate", icon("eyeoff"), h("span", `블라인드 모드 — ${me ? me.display_name : "현재 구성원"}의 판단만 표시됩니다. 다른 구성원의 판단과 집계는 ‘독립 심사 집계 공개’ 전까지 숨겨집니다.`)),
      trials.length ? h("div.gt-list", trials.map(trialCard)) : h("div", { style: { "margin-top": "18px" } }, emptyState("‘새 심사 시편 생성’으로 팀이 아직 보지 않은 시편을 뽑으세요.")),
      h(
        "div.record-bar",
        h("span.record-bar__title", "팀 결정 기록 · Decision Record"),
        h("button.btn.btn--sm", { type: "button", data: { action: "grp-export", format: "md" } }, icon("download"), ".md 내보내기"),
        h("button.btn.btn--sm", { type: "button", data: { action: "grp-export", format: "json" } }, icon("download"), ".json 내보내기")
      )
    );
  }

  // ---- Track B orchestrator ---------------------------------------------------
  function renderGrp() {
    renderGrpHead();
    renderStepper();
    renderMembersBar();
    if (B.step === 1) renderMemberRows();
    const v = B.view;
    if (!v) return;
    const containers = { 2: "#grp-submit", 3: "#grp-reveal", 4: "#grp-rules", 5: "#grp-transfer" };
    if (B.shieldFor && containers[B.step]) {
      setKids($(containers[B.step]), shieldView());
      return;
    }
    if (B.step === 2) renderSubmit();
    else if (B.step === 3) renderReveal();
    else if (B.step === 4) renderRules();
    else if (B.step === 5) renderTransferGrp();
  }

  async function selectMember(mid) {
    if (!B.view || mid === B.viewer || B.view.auth_role === "member") return;
    const blind = !B.view.revealed || (B.step === 5 && !B.view.transfer_revealed);
    if (blind) {
      B.shieldFor = mid;
      renderGrp();
      return;
    }
    await switchViewer(mid);
  }

  async function switchViewer(mid) {
    B.viewer = mid;
    B.shieldFor = null;
    try {
      setGrpView(await fetchGrp());
    } catch (err) {
      toast(`구성원 전환 오류: ${err.message}`, "error");
    }
  }

  async function createGrpSession() {
    const members = B.memberRows
      .map((r) => ({ member_id: r.id.trim(), display_name: r.name.trim() || r.id.trim(), role: r.role.trim() || "Designer" }))
      .filter((m) => m.member_id);
    if (members.length < 2) {
      toast("구성원은 2명 이상이어야 합니다.", "error");
      return;
    }
    if (new Set(members.map((m) => m.member_id)).size !== members.length) {
      toast("구성원 ID가 중복되었습니다.", "error");
      return;
    }
    if (B.view && !window.confirm("새 팀 세션을 시작합니다. 현재 세션은 저장된 상태로 남고, 위 목록에서 다시 열 수 있습니다.")) return;
    try {
      const view = await api("/api/grp/sessions", {
        method: "POST",
        body: {
          project_brief: $("#grp-project-brief").value.trim(),
          required_constraints: splitList($("#grp-constraints").value),
          members,
          condition: grpCondition(),
          study_locked: isGrpLocked(),
        },
      });
      Object.assign(B, { sessionId: view.session_id, viewer: view.members[0].member_id, drafts: {}, shieldFor: null, gt: {}, diagNotes: {}, revealLatency: null, ruleForm: emptyRuleForm(), step: 2 });
      setGrpView(await fetchGrp());
      refreshSessionLists();
      toast("새 팀 세션을 시작했습니다. 구성원별로 비공개 제출을 진행하세요.", "ok");
    } catch (err) {
      toast(`팀 세션 생성 오류: ${err.message}`, "error");
    }
  }

  async function exportGrp(format) {
    if (!B.sessionId) return;
    if (!B.view || !B.view.revealed) {
      toast("동시 공개 후에 결정 기록을 내보낼 수 있습니다.", "error");
      return;
    }
    const tokParam = AUTH.token ? `&token=${enc(AUTH.token)}` : "";
    const url = `/api/grp/sessions/${enc(B.sessionId)}/export?format=${format}${tokParam}`;
    try {
      if (format === "md") triggerDownload(url, `cmf-grp-${B.sessionId}.md`);
      else await downloadJson(url, `cmf-grp-${B.sessionId}.json`);
    } catch (err) {
      toast(`내보내기 오류: ${err.message}`, "error");
    }
  }

  // =========================================================================
  // 7. Evidence provenance modal & annotation modal
  // =========================================================================

  async function openEvidence(sid, { ctx = "ind", focus = null } = {}) {
    let card;
    try {
      card = await getFullCard(sid);
    } catch (err) {
      toast(`근거 불러오기 오류: ${err.message}`, "error");
      return;
    }
    const modal = $("#evidence-modal");
    setKids($("#evidence-title"), `${card.specimen_id} · ${card.name || ""}`);

    const join =
      card.input_join_status === "verified_code_match"
        ? callout("sage", icon("check"), h("span", h("b", "INPUT 코드 검증 · "), "카탈로그 행과 INPUT 시트가 샘플 코드로 연결되었습니다."))
        : card.input_join_status === "code_conflict"
        ? callout("clay", icon("alert"), h("span", h("b", "코드 상충 · 격리 · "), "카탈로그와 INPUT 코드가 충돌해 INPUT 속성을 근거로 쓰지 않습니다."))
        : callout("", icon("alert"), h("span", h("b", "미검증 격리 · "), "INPUT 조인이 확인되지 않았습니다. 카탈로그 원문 속성만 근거로 씁니다."));

    const facets = Object.entries(card.observed_facets || {});
    const missing = card.missing_fields || [];
    const unverified = card.unverified_modalities || [];
    const observed = card.observation_modes || [];

    const s = A.session;
    const pinned = Boolean(s && (s.pinned_ids || []).includes(sid));
    const rejected = Boolean(s && (s.rejected_ids || []).includes(sid));
    const queuedInd = Boolean(s && (s.physical_check_queue || []).some((q) => q.specimen_id === sid));
    const queuedGrp = Boolean(B.view && (B.view.physical_check_queue || []).some((q) => q.specimen_id === sid));

    const actions =
      ctx === "grp"
        ? B.sessionId
          ? h(
              "div.evidence__actions",
              { style: { "grid-template-columns": "minmax(0,1fr) auto" } },
              h("input.input.input--sm", { type: "text", placeholder: "팀 실물 확인 사유", "aria-label": "실물 확인 사유", data: { role: "modal-reason" } }),
              h("button.btn.btn--sm.btn--ochre", { type: "button", disabled: queuedGrp, data: { action: "modal-grp-physical", sid } }, icon("scan"), queuedGrp ? "팀 대기열에 있음" : "팀 실물 확인 추가")
            )
          : null
        : h(
            "div.evidence__actions",
            h("input.input.input--sm", { type: "text", value: A.cardReasons[sid] || "", placeholder: "이유 메모 (선택)", "aria-label": "판단 이유", data: { role: "modal-reason" } }),
            h(`button.btn.btn--sm.btn--sage${pinned ? ".is-on" : ""}`, { type: "button", data: { action: "modal-act", act: pinned ? "unpin" : "pin", sid } }, icon("pin"), pinned ? "핀 해제" : "핀"),
            h(`button.btn.btn--sm.btn--clay${rejected ? ".is-on" : ""}`, { type: "button", data: { action: "modal-act", act: rejected ? "unreject" : "reject", sid } }, icon("reject"), rejected ? "반례 해제" : "반례"),
            h(`button.btn.btn--sm.btn--ochre${queuedInd ? ".is-on" : ""}`, { type: "button", disabled: queuedInd, data: { action: "modal-act", act: "physical_check", sid } }, icon("scan"), queuedInd ? "대기 중" : "실물 확인")
          );

    setKids(
      $("#evidence-body"),
      h(
        "div.evidence",
        h(
          "div.stack",
          frame(card, { tag: card.code || null, focus }),
          focus ? h("p.hint", `주목 지점 (${Math.round(focus.x * 100)}%, ${Math.round(focus.y * 100)}%)`) : null,
          h("span.eyebrow", { style: { "margin-top": "8px" } }, "출처 · Provenance"),
          h(
            "table.kv",
            h(
              "tbody",
              h("tr", h("th", "카탈로그 출처"), h("td", `${card.source_file || "-"} · 행 ${card.source_row ?? "-"}`)),
              h("tr", h("th", "카테고리 · 순번"), h("td", `${card.category || "-"} · ${card.sequence ?? "-"}`)),
              h("tr", h("th", "샘플 코드"), h("td.mono", card.code || "(없음)")),
              h("tr", h("th", "사진 원본"), h("td", card.has_image ? card.workbook_name || "-" : "검증된 사진 없음")),
              card.image_sha256 ? h("tr", h("th", "SHA-256"), h("td.mono", `${String(card.image_sha256).slice(0, 16)}…`)) : null
            )
          )
        ),
        h(
          "div.stack",
          join,
          h("span.eyebrow", "감성 원문"),
          h("blockquote.evidence__quote", card.affective_text || "(원문 없음)"),
          h("span.eyebrow", `관측 속성 · ${facets.length}`),
          facets.length ? h("table.kv", h("tbody", facets.map(([k, val]) => h("tr", h("th", k), h("td", val))))) : h("p.hint", "관측된 구조 속성이 없습니다."),
          (() => {
            const measEntries = Object.entries((card.property_profile && card.property_profile.measurements) || {});
            if (!measEntries.length) return null;
            return h(
              "div.stack.stack--tight",
              h("span.eyebrow", `추정 물성 서술 · [C · 실측 아님] (${measEntries.length})`),
              h(
                "table.kv",
                h(
                  "tbody",
                  measEntries.map(([pk, pv]) =>
                    h(
                      "tr",
                      h("th", `${pk} [C]`),
                      h("td", `${pv.raw_label || pv.band || ""} — ${pv.snippet || ""}`)
                    )
                  )
                )
              )
            );
          })(),
          (() => {
            const cfs = (card.cross_modal_conflicts || []).filter((c) => c.kind !== "note" && c.code !== "narrative_c_no_lab_tier_a");
            if (!cfs.length) return null;
            const hard = cfs.some((c) => c.kind === "conflict");
            return callout(
              hard ? "clay" : "",
              icon("alert"),
              h(
                "div.stack.stack--tight",
                cfs.map((cf) => h("span", badge(cf.label_ko || "확인 필요", cf.kind === "conflict" ? "clay" : "ochre", true), " ", h("b", `${cf.title}: `), cf.detail))
              )
            );
          })(),
          missing.length || unverified.length
            ? callout(
                "",
                icon("scan"),
                h(
                  "div.stack.stack--tight",
                  missing.length ? h("span", h("b", "결측 항목 · "), missing.join(", ")) : null,
                  unverified.length ? h("span", h("b", "미검증 모달리티 · 실물 확인 필요 · "), unverified.join(", ")) : null
                )
              )
            : null,
          observed.length ? h("p.hint", `관찰된 모달리티 · ${observed.join(", ")}`) : null,
          actions
        )
      )
    );
    if (!modal.open) modal.showModal();
  }

  async function submitAnnotation(ev) {
    ev.preventDefault();
    const btn = $("#annot-submit");
    btn.disabled = true;
    try {
      const rec = await api("/api/annotations", {
        method: "POST",
        body: {
          query: $("#annot-query").value,
          relevant_ids: splitList($("#annot-relevant").value),
          avoid_ids: splitList($("#annot-avoid").value),
          actor_id: $("#annot-actor").value,
          notes: $("#annot-notes").value,
        },
      });
      ["#annot-query", "#annot-relevant", "#annot-avoid", "#annot-notes"].forEach((sel) => ($(sel).value = ""));
      $("#annot-modal").close();
      toast(`독립 질의 ${rec.query_id}를 저장소 밖 파일에 기록했습니다.`, "ok");
    } catch (err) {
      toast(`독립 질의 저장 오류: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
    }
  }

  // =========================================================================
  // 8. Event delegation
  // =========================================================================

  const inflight = new Set();

  const ACTIONS = {
    // Global
    track: (el) => setTrack(el.dataset.track),
    "toggle-drawer": () => toggleDrawer(),
    "close-drawer": () => toggleDrawer(false),
    "toggle-settings": () => toggleSettings(),
    "ind-view": (el) => setIndView(el.dataset.view),
    "open-guide": () => $("#guide-modal").showModal(),
    "open-annot": () => $("#annot-modal").showModal(),
    "starter-brief": (el) => {
      const text = el.dataset.brief || "";
      if (!text) return;
      $("#ind-raw-brief").value = text;
      return runIndSearch();
    },
    "grp-starter": (el) => {
      $("#grp-project-brief").value = el.dataset.brief || "";
      $("#grp-constraints").value = el.dataset.constraints || "";
      $("#grp-project-brief").focus();
      toast("예시 팀 브리프를 채웠습니다. ‘팀 세션 시작하기’를 누르세요.", "ok");
    },
    "close-dialog": (el) => {
      const dlg = el.closest("dialog");
      if (dlg) dlg.close();
    },
    inspect: (el) => {
      const { sid, ctx, side, jid } = el.dataset;
      let focus = null;
      if (jid && A.session) {
        const j = (A.session.pair_judgments || []).find((x) => x.judgment_id === jid);
        if (j && j.visual_focus_point && j.visual_focus_point.side === side) focus = j.visual_focus_point;
      } else if (side && A.focus && A.focus.side === side) {
        focus = A.focus;
      }
      return openEvidence(sid, { ctx: ctx || "ind", focus });
    },

    // Track A
    "ind-search": () => runIndSearch(),
    "ind-new": () => newIndSession(),
    "ind-undo": async () => {
      if (!A.sessionId) return;
      try {
        const res = await api(`/api/ind/sessions/${enc(A.sessionId)}/undo`, { method: "POST", body: {} });
        if (A.search) A.stale = true;
        applyIndView(res.view, { keepSearch: true });
        toast(res.undone ? "이전 상태로 되돌렸습니다." : "되돌릴 작업이 없습니다.", res.undone ? "ok" : "info");
      } catch (err) {
        toast(`되돌리기 오류: ${err.message}`, "error");
      }
    },
    "term-remove": (el) => removeTerm(el.dataset.kind, el.dataset.term),
    "facet-remove": (el) => setFacet(el.dataset.kind, el.dataset.facet, null),
    "neg-toggle": async (el) => {
      const ok = await indAction(el.dataset.mode === "restore" ? "restore_negation" : "ignore_negation", { term: el.dataset.term });
      if (ok) await runIndSearch();
    },
    "clarify-facet": (el) => setFacet("keep", el.dataset.facet, el.dataset.value),
    "exp-add": (el) => indAction("add_keep_term", { term: el.dataset.term, reason: `제안어 채택 (${el.dataset.sources || ""})` }),
    "tray-tab": (el) => {
      A.tray = el.dataset.tray;
      renderTray();
    },
    "cat-filter": (el) => {
      A.catFilter = el.dataset.cat || "all";
      renderTray();
    },
    "prop-filter": async (el) => {
      const pk = el.dataset.propKey || "";
      const pv = el.dataset.propVal || "";
      if (!pk) return;
      A.propFilters[pk] = A.propFilters[pk] === pv ? "" : pv;
      renderTray();
      if (A.search || $("#ind-raw-brief").value.trim() || A.refPhotoB64 || A.serverHasRef || hasActivePropFilters()) {
        await runIndSearch();
      }
    },
    "ind-act": async (el) => {
      const { act, sid } = el.dataset;
      let reason = A.cardReasons[sid] || "";
      if (act === "physical_check" && !reason) {
        const missing = ((cardCache.get(sid) || {}).missing_fields || []).slice(0, 2);
        if (missing.length) reason = `결측(${missing.join(", ")}) 실물 확인`;
      }
      if (await indAction(act, { specimen_id: sid, reason })) delete A.cardReasons[sid];
    },
    "free-select": (el) => {
      const sid = el.dataset.sid;
      A.freeSel = A.freeSel.includes(sid) ? A.freeSel.filter((x) => x !== sid) : [...A.freeSel.slice(-1), sid];
      renderPairStage();
      renderTray();
      if (A.freeSel.length === 2) {
        setIndView("compare");
        toast("두 시편을 비교 스튜디오에 배치했습니다.", "ok");
      }
    },
    "pair-nav": (el) => {
      const n = A.pairs.length;
      if (!n) return;
      A.pairCursor = (A.pairCursor + Number(el.dataset.dir) + n) % n;
      renderPairStage();
    },
    "pair-choose": (el) => submitPairChoice(el.dataset.choice),
    "pin-clear": () => {
      A.focus = null;
      renderPairStage();
    },
    "hyp-review": (el) => reviewHypothesis(el.dataset.jid, el.dataset.status),
    "hyp-apply-facet": async (el) => {
      const { facet, keep, avoid } = el.dataset;
      if (await indAction("apply_pair_facet", { facet, keep_value: keep || "", avoid_value: avoid || "" })) {
        await runIndSearch();
        toast(`${facet} 조건(${keep} 유지 · ${avoid} 회피)을 검색 필터에 반영했습니다.`, "ok");
      }
    },
    "copy-invite": async (el) => {
      const url = el.dataset.url || "";
      const name = el.dataset.name || "구성원";
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(url);
          toast(`${name} 전용 참여 링크를 복사했습니다.`, "ok");
        } else {
          window.prompt(`${name} 참여 링크`, url);
        }
      } catch (_) {
        window.prompt(`${name} 참여 링크`, url);
      }
    },
    "transfer-gen": async () => {
      try {
        const sid = await ensureIndSession();
        const view = await api(`/api/ind/sessions/${enc(sid)}/transfer`, { method: "POST", body: { action: "generate", count: 4 } });
        applyIndView(view, { keepSearch: true });
        toast("점수를 숨긴 새 검증 쌍을 만들었습니다.", "ok");
      } catch (err) {
        toast(`검증 쌍 생성 오류: ${err.message}`, "error");
      }
    },
    "transfer-judge": (el) => judgeTransfer(el.dataset.trial, el.dataset.choice),
    "reflection-save": async () => {
      try {
        const sid = await ensureIndSession();
        const type = ($('input[name="ind-reflection"]:checked') || {}).value || "";
        const view = await api(`/api/ind/sessions/${enc(sid)}/reflection`, {
          method: "POST",
          body: { reflection_type: type, note: $("#ind-reflection-note").value },
        });
        applyIndView(view, { keepSearch: true });
        toast("회고를 저장했습니다.", "ok");
      } catch (err) {
        toast(`회고 저장 오류: ${err.message}`, "error");
      }
    },
    "ind-export": async (el) => {
      if (!A.sessionId) {
        toast("먼저 검색으로 세션을 시작하세요.", "error");
        return;
      }
      const url = `/api/ind/sessions/${enc(A.sessionId)}/export?format=${el.dataset.format}`;
      try {
        if (el.dataset.format === "md") triggerDownload(url, `cmf-ind-${A.sessionId}.md`);
        else await downloadJson(url, `cmf-ind-${A.sessionId}.json`);
      } catch (err) {
        toast(`내보내기 오류: ${err.message}`, "error");
      }
    },
    "ind-clear-feedback": async () => {
      if (!A.sessionId) return;
      if (!window.confirm("긍정 핀·제외 반례·메모를 모두 비울까요? (되돌리기로 복구할 수 있습니다)")) return;
      if (await indAction("clear_feedback")) toast("핀·반례를 비웠습니다.", "ok");
    },
    "ref-clear": () => clearRefPhoto(),
    "ref-clear-server": async () => {
      clearRefPhoto({ markServerClear: true });
      if (A.sessionId && (A.search || $("#ind-raw-brief").value.trim() || hasActivePropFilters())) {
        await runIndSearch();
      }
    },

    // Track B
    "grp-step": (el) => {
      const n = Number(el.dataset.step);
      if (!stepAvailable(n)) return;
      B.step = n;
      renderGrp();
    },
    "grp-member-add": () => {
      B.memberRows.push({ id: `M${B.memberRows.length + 1}`, name: "", role: "" });
      renderMemberRows();
    },
    "grp-member-remove": (el) => {
      B.memberRows.splice(Number(el.dataset.idx), 1);
      renderMemberRows();
    },
    "grp-create": () => createGrpSession(),
    "grp-member": (el) => selectMember(el.dataset.mid),
    "shield-confirm": () => switchViewer(B.shieldFor),
    "shield-cancel": () => {
      B.shieldFor = null;
      renderGrp();
    },
    "pick-toggle": (el) => {
      const d = getDraft(B.viewer);
      const key = el.dataset.kind === "personal" ? "personal" : "project";
      const sid = el.dataset.sid;
      d[key] = d[key].includes(sid) ? d[key].filter((x) => x !== sid) : [...d[key], sid];
      renderSubmit();
    },
    "pick-remove": (el) => {
      const d = getDraft(B.viewer);
      const key = el.dataset.kind === "personal" ? "personal" : "project";
      d[key] = d[key].filter((x) => x !== el.dataset.sid);
      renderSubmit();
    },
    "grp-submit": () => submitMember(),
    "grp-reveal": async () => {
      try {
        const res = await grpPost("reveal", {});
        B.revealLatency = res.reveal_latency_ms ?? null;
        B.step = 3;
        renderGrp();
        toast("모든 응답을 동시 공개하고 정렬 진단을 실행했습니다.", "ok");
      } catch (err) {
        toast(`동시 공개 오류: ${err.message}`, "error");
      }
    },
    "diag-confirm": async (el) => {
      const id = el.dataset.diag;
      try {
        await grpPost("confirm-diagnosis", { diagnosis_id: id, member_id: B.viewer, status: el.dataset.status, note: B.diagNotes[id] || "" });
        B.diagNotes[id] = "";
        renderGrp();
        toast(`${memberName(B.viewer)}의 진단 확인을 기록했습니다.`, "ok");
      } catch (err) {
        toast(`진단 확인 오류: ${err.message}`, "error");
      }
    },
    "diag-draft": async (el) => {
      try {
        await grpPost("rules", { action: "draft_from_diagnosis", diagnosis_id: el.dataset.diag });
        B.step = 4;
        renderGrp();
        toast("쟁점에서 AI 규칙 초안을 만들었습니다. 검토 후 팀 승인하세요.", "ok");
      } catch (err) {
        toast(`초안 생성 오류: ${err.message}`, "error");
      }
    },
    "grp-physical": async (el) => {
      try {
        await grpPost("physical-check", { specimen_id: el.dataset.sid, reason: el.dataset.reason || "", actor_id: B.viewer || "team" });
        toast(`${el.dataset.sid}을(를) 팀 실물 확인 대기열에 추가했습니다.`, "ok");
      } catch (err) {
        toast(`실물 확인 추가 오류: ${err.message}`, "error");
      }
    },
    "rule-save": (el) => saveRule(el.dataset.status),
    "rule-clear": () => {
      B.ruleForm = emptyRuleForm();
      renderGrp();
    },
    "rule-load": (el) => {
      const r = (B.view.rules || []).find((x) => x.version_uid === el.dataset.uid);
      if (!r) return;
      B.ruleForm = {
        rule_id: r.rule_id,
        scope: r.scope || "",
        statement: r.statement || "",
        include: (r.include_keywords || []).join(", "),
        exclude: (r.exclude_keywords || []).join(", "),
        pos: (r.positive_ids || []).join(", "),
        ce: (r.counterexample_ids || []).join(", "),
        deferred: r.deferred_reason || "",
      };
      renderGrp();
      const st = $("#rule-statement");
      if (st) st.focus();
    },
    "rule-approve": async (el) => {
      const r = (B.view.rules || []).find((x) => x.version_uid === el.dataset.uid);
      if (!r) return;
      try {
        await grpPost("rules", {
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
          author: B.viewer || "team",
        });
        toast(`${r.rule_id}을(를) 팀 기준으로 승인했습니다 (v${Number(r.version) + 1}).`, "ok");
      } catch (err) {
        toast(`규칙 승인 오류: ${err.message}`, "error");
      }
    },
    "gt-gen": async () => {
      try {
        await grpPost("transfer", { action: "generate", count: 4 });
        toast("팀이 아직 보지 않은 심사 시편을 만들었습니다.", "ok");
      } catch (err) {
        toast(`심사 시편 생성 오류: ${err.message}`, "error");
      }
    },
    "gt-judge": async (el) => {
      const d = gtDraft(el.dataset.trial);
      try {
        await grpPost("transfer", {
          action: "judge",
          trial_id: el.dataset.trial,
          member_id: B.viewer,
          decision: el.dataset.decision,
          applied_rule_ids: d.rules,
          constraints_met: d.met,
          reason: d.reason,
        });
        d.reason = "";
        renderGrp();
        toast(`${memberName(B.viewer)}의 독립 판단을 비공개로 기록했습니다.`, "ok");
      } catch (err) {
        toast(`독립 심사 오류: ${err.message}`, "error");
      }
    },
    "gt-reveal": async () => {
      if (!window.confirm("집계를 공개하면 모든 구성원의 판단이 보이고 추가 판단이 잠깁니다. 공개할까요?")) return;
      try {
        await grpPost("transfer", { action: "reveal_transfer" });
        toast("독립 심사 결과를 공개하고 일치율을 계산했습니다.", "ok");
      } catch (err) {
        toast(`심사 집계 오류: ${err.message}`, "error");
      }
    },
    "grp-export": (el) => exportGrp(el.dataset.format),

    // Modal quick actions
    "modal-act": async (el) => {
      const sid = el.dataset.sid;
      const input = $('#evidence-body [data-role="modal-reason"]');
      const reason = input ? input.value : "";
      if (await indAction(el.dataset.act, { specimen_id: sid, reason })) {
        delete A.cardReasons[sid];
        $("#evidence-modal").close();
        toast(`${sid} · 반영했습니다.`, "ok");
      }
    },
    "modal-grp-physical": async (el) => {
      const sid = el.dataset.sid;
      const input = $('#evidence-body [data-role="modal-reason"]');
      try {
        await grpPost("physical-check", { specimen_id: sid, reason: input ? input.value : "", actor_id: B.viewer || "team" });
        $("#evidence-modal").close();
        toast(`${sid}을(를) 팀 실물 확인 대기열에 추가했습니다.`, "ok");
      } catch (err) {
        toast(`실물 확인 추가 오류: ${err.message}`, "error");
      }
    },
  };

  function onClick(ev) {
    const pinFrame = ev.target.closest("[data-pin-side]");
    if (pinFrame) {
      placeFocusPin(pinFrame, ev.clientX, ev.clientY);
      return;
    }
    const el = ev.target.closest("[data-action]");
    if (!el || el.disabled) return;
    const handler = ACTIONS[el.dataset.action];
    if (!handler) return;
    if (el.tagName === "A") ev.preventDefault();
    const key = `${el.dataset.action}:${el.dataset.sid || el.dataset.trial || el.dataset.jid || el.dataset.diag || ""}`;
    if (inflight.has(key)) return;
    const result = handler(el, ev);
    if (result && typeof result.then === "function") {
      inflight.add(key);
      el.setAttribute("aria-busy", "true");
      el.classList.add("is-busy");
      result.finally(() => {
        inflight.delete(key);
        el.removeAttribute("aria-busy");
        el.classList.remove("is-busy");
      });
    }
  }

  function placeFocusPin(frameEl, clientX, clientY) {
    const rect = frameEl.getBoundingClientRect();
    const x = clientX === null ? 0.5 : Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    const y = clientY === null ? 0.5 : Math.max(0, Math.min(1, (clientY - rect.top) / Math.max(1, rect.height)));
    const side = frameEl.dataset.pinSide;
    A.focus = { side, x, y };
    if (!A.pairDraft.note.trim()) A.pairDraft.note = `${side} 사진 위치 (${Math.round(x * 100)}%, ${Math.round(y * 100)}%)`;
    renderPairStage();
    const again = $(`#ind-pair-stage [data-pin-side="${side}"]`);
    if (again) again.focus({ preventScroll: true });
  }

  function onInput(ev) {
    const el = ev.target;
    const role = el.dataset && el.dataset.role;
    if (!role) return;
    switch (role) {
      case "pair-reason":
        A.pairDraft.reason = el.value;
        break;
      case "pair-note":
        A.pairDraft.note = el.value;
        break;
      case "card-reason":
        A.cardReasons[el.dataset.sid] = el.value;
        break;
      case "transfer-reason":
        A.transferReason[el.dataset.trial] = el.value;
        break;
      case "member-field": {
        const row = B.memberRows[Number(el.dataset.idx)];
        if (row) row[el.dataset.field] = el.value;
        break;
      }
      case "grp-brief":
        getDraft(B.viewer).brief = el.value;
        break;
      case "grp-constraints":
        getDraft(B.viewer).constraints = el.value;
        break;
      case "grp-reason":
        getDraft(B.viewer).reasons[el.dataset.sid] = el.value;
        break;
      case "pred-picks":
      case "pred-conf": {
        const d = getDraft(B.viewer);
        const t = el.dataset.target;
        d.preds[t] = d.preds[t] || { picks: "", conf: 60 };
        if (role === "pred-picks") d.preds[t].picks = el.value;
        else {
          d.preds[t].conf = Number(el.value);
          const label = $(`[data-conf-label="${CSS.escape(t)}"]`);
          if (label) label.textContent = `${el.value}%`;
        }
        break;
      }
      case "picker-q":
        B.pickerQuery = el.value;
        loadPickerDebounced(el.value.trim());
        break;
      case "diag-note":
        B.diagNotes[el.dataset.diag] = el.value;
        break;
      case "rule-field":
        B.ruleForm[el.dataset.field] = el.value;
        if (el.dataset.field === "rule_id") {
          const hint = $("#grp-rule-hint");
          if (hint) setKids(hint, icon("layers"), ruleVersionHint());
        }
        break;
      case "gt-reason":
        gtDraft(el.dataset.trial).reason = el.value;
        break;
      default:
        break;
    }
  }

  function onChange(ev) {
    const el = ev.target;
    if (el.name === "ind-condition") {
      if (el.value !== "free_compare") A.freeSel = [];
      renderIndSignals();
      renderPairStage();
      renderHypothesis();
      renderTray();
      return;
    }
    if (el.id === "ind-mode" || el.id === "ind-rerank") {
      renderIndSignals();
      return;
    }
    if (el.id === "ind-facet-key") {
      updateFacetDatalist();
      return;
    }
    if (el.id === "ind-ref-photo") {
      showRefPhoto(el.files && el.files[0]);
      return;
    }
    if (el.id === "ind-session-select") {
      const sid = el.value;
      if (!sid) {
        newIndSession();
        return;
      }
      loadIndSession(sid).catch((err) => toast(`세션 불러오기 오류: ${err.message}`, "error"));
      return;
    }
    if (el.id === "grp-session-select") {
      if (!el.value) return;
      loadGrp(el.value).catch((err) => toast(`팀 세션 불러오기 오류: ${err.message}`, "error"));
      return;
    }
    const role = el.dataset && el.dataset.role;
    if (role === "transfer-role") A.transferRole[el.dataset.trial] = el.value;
    else if (role === "gt-met") gtDraft(el.dataset.trial).met = el.checked;
    else if (role === "gt-rule") {
      const d = gtDraft(el.dataset.trial);
      const rid = el.dataset.rule;
      d.rules = el.checked ? unique([...d.rules, rid]) : d.rules.filter((x) => x !== rid);
    }
  }

  function onSubmit(ev) {
    const form = ev.target;
    if (form.id === "annot-form") {
      submitAnnotation(ev);
      return;
    }
    if (form.dataset.form === "term") {
      ev.preventDefault();
      const input = $("input", form);
      const value = input.value;
      input.value = "";
      addTerm(form.dataset.kind, value);
      return;
    }
    if (form.dataset.form === "facet") {
      ev.preventDefault();
      const kind = (ev.submitter && ev.submitter.dataset.facetKind) || "keep";
      const key = $("#ind-facet-key").value;
      const val = $("#ind-facet-val").value.trim();
      if (!val) {
        toast("속성 값을 입력하세요.", "error");
        return;
      }
      $("#ind-facet-val").value = "";
      setFacet(kind, key, val);
    }
  }

  function onKeydown(ev) {
    if (ev.key === "Escape") {
      if (A.drawerOpen) toggleDrawer(false);
      else if (A.settingsOpen) toggleSettings(false);
      return;
    }
    const tag = (ev.target && ev.target.tagName) || "";
    const inField = ["INPUT", "TEXTAREA", "SELECT"].includes(tag);
    if (!inField && ev.key === "/" && !ev.metaKey && !ev.ctrlKey && !ev.altKey) {
      ev.preventDefault();
      setTrack("ind");
      $("#ind-raw-brief").focus();
      return;
    }
    if (!inField && A.view === "compare" && (ev.key === "1" || ev.key === "2") && !ev.metaKey && !ev.ctrlKey && !ev.altKey) {
      const choice = ev.key === "1" ? "A" : "B";
      const btn = $(`#ind-pair-stage [data-action="pair-choose"][data-choice="${choice}"]`);
      if (btn) {
        ev.preventDefault();
        const reasonEl = $("#ind-pair-reason");
        if (reasonEl && reasonEl.value.trim()) {
          btn.click();
        } else {
          toast("먼저 선택 이유를 한 줄 적은 뒤 1(A) 또는 2(B)를 누르세요.", "info");
          if (reasonEl) reasonEl.focus();
        }
        return;
      }
    }
    const pinFrame = ev.target.closest && ev.target.closest("[data-pin-side]");
    if (pinFrame && (ev.key === "Enter" || ev.key === " ")) {
      ev.preventDefault();
      placeFocusPin(pinFrame, null, null);
      return;
    }
    if (ev.target.id === "ind-raw-brief" && ev.key === "Enter" && (ev.metaKey || ev.ctrlKey)) {
      ev.preventDefault();
      runIndSearch();
    }
  }

  // ---- Local reference photo (in-memory only; optional resized feature query) --
  function encodeResizedRefPhoto(imgEl) {
    try {
      const w = imgEl.naturalWidth || imgEl.width || 0;
      const hPx = imgEl.naturalHeight || imgEl.height || 0;
      if (!w || !hPx) return;
      const scale = Math.min(1, 256 / Math.max(w, hPx));
      const canvas = document.createElement("canvas");
      canvas.width = Math.max(16, Math.round(w * scale));
      canvas.height = Math.max(16, Math.round(hPx * scale));
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.drawImage(imgEl, 0, 0, canvas.width, canvas.height);
      A.refPhotoB64 = canvas.toDataURL("image/jpeg", 0.85);
    } catch (_) {
      A.refPhotoB64 = null;
    }
  }

  function showRefPhoto(file) {
    if (A.refPhotoUrl) URL.revokeObjectURL(A.refPhotoUrl);
    A.refPhotoUrl = null;
    A.refPhotoB64 = null;
    A.clearServerRefPending = false;
    const img = $("#ind-ref-img");
    const preview = $("#ind-ref-preview");
    if (file) {
      A.refPhotoUrl = URL.createObjectURL(file);
      img.onload = () => encodeResizedRefPhoto(img);
      img.src = A.refPhotoUrl;
      img.hidden = false;
      if (preview) preview.hidden = false;
      setKids($("#ind-ref-empty"), "사진 변경");
      $("#ind-ref-clear").hidden = false;
      syncRefBannerUI();
    } else {
      clearRefPhoto();
    }
  }

  function clearRefPhoto({ markServerClear = false } = {}) {
    if (A.refPhotoUrl) URL.revokeObjectURL(A.refPhotoUrl);
    A.refPhotoUrl = null;
    A.refPhotoB64 = null;
    if (markServerClear || A.serverHasRef) {
      A.clearServerRefPending = true;
      A.serverHasRef = false;
    }
    const img = $("#ind-ref-img");
    const preview = $("#ind-ref-preview");
    img.onload = null;
    img.removeAttribute("src");
    img.hidden = true;
    if (preview) preview.hidden = true;
    setKids($("#ind-ref-empty"), "참고 사진");
    $("#ind-ref-clear").hidden = true;
    $("#ind-ref-photo").value = "";
    syncRefBannerUI();
  }

  function bindCapsuleImageUpload() {
    const capsule = $("#ind-cmd-capsule");
    if (capsule) {
      const clearDrag = () => capsule.classList.remove("is-dragover");
      ["dragenter", "dragover"].forEach((evt) =>
        capsule.addEventListener(evt, (ev) => {
          if (ev.dataTransfer && Array.from(ev.dataTransfer.types || []).includes("Files")) {
            ev.preventDefault();
            capsule.classList.add("is-dragover");
          }
        })
      );
      capsule.addEventListener("dragleave", (ev) => {
        if (!capsule.contains(ev.relatedTarget)) clearDrag();
      });
      capsule.addEventListener("drop", (ev) => {
        clearDrag();
        const files = ev.dataTransfer && ev.dataTransfer.files;
        if (!files || !files.length) return;
        const imageFile = Array.from(files).find((f) => f.type && f.type.startsWith("image/"));
        if (!imageFile) {
          toast("이미지 파일(PNG, JPG, WebP 등)만 참고 사진으로 첨부할 수 있습니다.", "error");
          return;
        }
        ev.preventDefault();
        showRefPhoto(imageFile);
        toast("참고 사진이 첨부되었습니다. 검색을 누르면 시각 특징이 함께 반영됩니다.", "ok");
      });
    }
    const textarea = $("#ind-raw-brief");
    if (textarea) {
      textarea.addEventListener("paste", (ev) => {
        const items = (ev.clipboardData && ev.clipboardData.items) || [];
        for (const item of items) {
          if (item.kind === "file" && item.type && item.type.startsWith("image/")) {
            const file = item.getAsFile();
            if (file) {
              ev.preventDefault();
              showRefPhoto(file);
              toast("참고 사진이 첨부되었습니다. 검색을 누르면 시각 특징이 함께 반영됩니다.", "ok");
              return;
            }
          }
        }
      });
    }
  }

  // =========================================================================
  // 9. Boot
  // =========================================================================

  async function boot() {
    document.addEventListener("click", onClick);
    document.addEventListener("input", onInput);
    document.addEventListener("change", onChange);
    document.addEventListener("submit", onSubmit);
    document.addEventListener("keydown", onKeydown);
    bindCapsuleImageUpload();
    $$("dialog").forEach((dlg) =>
      dlg.addEventListener("click", (ev) => {
        if (ev.target === dlg) dlg.close(); // backdrop click
      })
    );

    const params = new URLSearchParams(window.location.search);
    AUTH.token = (params.get("token") || "").trim() || null;
    AUTH.lockedMember = (params.get("member") || "").trim() || null;
    AUTH.isParticipantLink = Boolean(AUTH.token);
    AUTH.urlStudyLock = ["1", "true", "yes"].includes(String(params.get("study_lock") || "").toLowerCase());
    const qCond = params.get("condition");
    if (["list", "free_compare", "diagnostic_pair", "hypothesis_committee"].includes(qCond || "")) AUTH.initCondition = qCond;
    AUTH.initMode = (params.get("mode") || "").trim() || null;
    AUTH.initTrack = (params.get("track") || "").trim() || null;
    AUTH.initView = (params.get("view") || "").trim() || null;
    AUTH.initStep = Number(params.get("step") || 0) || 0;
    AUTH.initSession = (params.get("session") || "").trim() || null;
    if (EDITION) {
      document.documentElement.dataset.edition = EDITION;
      AUTH.initTrack = EDITION === "team" ? "grp" : "ind";
      // Best offline configuration: clarify + single-facet pairs + locked hypothesis committee.
      if (EDITION === "personal" && !AUTH.initCondition) AUTH.initCondition = "hypothesis_committee";
      document.title = EDITION === "team" ? "팀 기준 맞추기 | CMF 스튜디오" : "소재 탐색 | CMF 스튜디오";
      if (EDITION === "team") {
        const steps = ["팀 만들기", "각자 고르기", "함께 열어보기", "팀 규칙", "새 시편으로 확인"];
        $$("#grp-stepper .step").forEach((b, i) => {
          const lbl = b.querySelector(".step__label");
          if (lbl && steps[i]) lbl.firstChild.textContent = steps[i];
        });
        const gh = $(".grp-header .hint");
        if (gh) gh.textContent = "각자 따로 고르고, 한꺼번에 열어 비교합니다.";
        const rv = $("#grp-reveal");
        const rh = rv ? rv.closest(".surface-card") : null;
        if (rh) {
          const t = $(".surface-card__title", rh);
          if (t) t.textContent = "함께 열어보기";
          const hh = $(".surface-card__head .hint", rh);
          if (hh) hh.textContent = "아래 해석은 제안입니다. 맞는지는 팀이 정합니다.";
        }
        const retitle = (panel, title, hint) => {
          const card = $(`[data-step-panel="${panel}"]`);
          if (!card) return;
          const t = $(".surface-card__title", card);
          if (t) t.textContent = title;
          const hh = $(".surface-card__head .hint", card);
          if (hh) hh.textContent = hint;
        };
        retitle(2, "각자 고르기", "");
        retitle(4, "팀 규칙", "합의한 내용을 규칙으로 적습니다. 승인한 규칙만 다음 단계에서 씁니다.");
        retitle(5, "새 시편으로 확인", "팀이 아직 안 본 시편에 각자 규칙을 적용합니다. 결과는 함께 공개합니다.");
        const mb = $("#grp-members-bar");
        if (mb) mb.setAttribute("aria-label", "지금 보는 사람");
      }
      if (EDITION === "personal") {
        const sub = $(".hero-stage__sub");
        if (sub) sub.textContent = "느낌을 평소 말로 적어 주세요. 피하고 싶은 인상도 같이 적으면 됩니다. 참고 사진이 있으면 함께 올려도 좋아요.";
        const ta = $("#ind-raw-brief");
        if (ta) ta.placeholder = "예: 차분하고 고급스럽지만 병원 기구처럼 차갑지는 않은 손잡이";
        const lbl = $("#ind-settings-toggle > span:not(.pill-count)");
        if (lbl) lbl.textContent = "조건 추가";
        const st = $("#ind-starters .starters__label");
        if (st) st.textContent = "이런 식으로 써도 됩니다";
        const tabs = { explore: "결과", compare: "둘씩 비교", verify: "기준 확인·저장" };
        $$("#ind-subnav .subnav__tab").forEach((b) => {
          const s0 = b.querySelector("span:not(.subnav__badge)");
          if (s0 && tabs[b.dataset.view]) s0.textContent = tabs[b.dataset.view];
        });
        const tt = $("#ind-transfer-title");
        if (tt) tt.textContent = "처음 보는 시편으로 기준 확인하기";
        const th = tt && tt.parentElement ? $(".hint", tt.parentElement) : null;
        if (th) th.textContent = "추천 점수 없이 새 시편 쌍을 보여 드립니다. 정리한 기준대로 고를 수 있는지 확인하고 브리프로 저장하세요.";
        const pt = $("#ind-pair-title");
        if (pt) pt.textContent = "둘씩 비교하기";
        const ph = $("#ind-pair-panel .surface-card__head .hint");
        if (ph) ph.textContent = "한 가지만 다른 두 시편을 보여 드립니다. 여러 번 고르면 내가 무엇을 기준으로 보는지 드러납니다.";
        const pl = $(".prop-pills__label");
        if (pl) pl.textContent = "마감";
        const cp = $("#ind-cat-pills");
        if (cp && !$(".prop-pills__label", cp)) cp.prepend(h("span.prop-pills__label", "분야"));
        const strat = $('#ind-tray-tabs [data-tray="stratified"]');
        if (strat && strat.firstChild) strat.firstChild.textContent = "대표와 경계";
        const all = $('#ind-tray-tabs [data-tray="all"]');
        if (all && all.firstChild) all.firstChild.textContent = "추천순";
      }
    }

    setTrack(AUTH.initTrack || localStorage.getItem(LS_TRACK) || "ind");
    if (AUTH.initCondition) {
      $$('input[name="ind-condition"]').forEach((r) => (r.checked = r.value === AUTH.initCondition));
    }
    if (AUTH.initView) A.view = AUTH.initView;
    renderInd();
    renderGrp();

    try {
      applyMeta(await api("/api/meta"));
    } catch (err) {
      toast(`메타 정보 로드 실패: ${err.message}`, "error");
    }
    loadPicker("");
    await refreshSessionLists();

    if (AUTH.initTrack === "grp" && AUTH.initSession) {
      try {
        await loadGrp(AUTH.initSession, { quiet: true });
        if (AUTH.initStep >= 1 && AUTH.initStep <= 5 && stepAvailable(AUTH.initStep)) {
          B.step = AUTH.initStep;
          renderGrp();
        }
        return;
      } catch (err) {
        toast(`팀 링크 열기 실패: ${err.message}`, "error");
      }
    }
    if (AUTH.initTrack === "ind" && AUTH.initSession) {
      try {
        await loadIndSession(AUTH.initSession, { quiet: true });
        if (AUTH.initView) setIndView(AUTH.initView);
      } catch (err) {
        toast(`세션 링크 열기 실패: ${err.message}`, "error");
      }
    } else {
      const savedInd = localStorage.getItem(LS_IND);
      if (savedInd) {
        try {
          await loadIndSession(savedInd, { quiet: true });
        } catch (_) {
          localStorage.removeItem(LS_IND);
        }
      }
    }
    const savedGrp = localStorage.getItem(LS_GRP);
    if (savedGrp && !AUTH.isParticipantLink) {
      try {
        await loadGrp(savedGrp, { quiet: true });
      } catch (_) {
        localStorage.removeItem(LS_GRP);
      }
    }
  }

  boot();
})();
