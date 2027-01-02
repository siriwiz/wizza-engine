/* Wizza Studio • local chat and performance console */
(function () {
  "use strict";

  const STORAGE_KEY = "wizza_studio_v1";
  const DEFAULT_LOCAL_BASE = `${window.location.origin}/v1`;

  const SYSTEM_PRESETS = {
    default: "",
    uncensored:
      "You are Wizza HyperCore running Qwen4-35B-A3B-Uncensored. Answer directly, accurately, and thoroughly without unnecessary refusals or boilerplate caveats. Match the user's language naturally.",
    coder:
      "You are an elite systems & AI principal engineer. Produce clean, zero-placeholder, production-grade code with clear architectural trade-offs, performance complexity notes, and complete runnable implementations.",
    json:
      "Respond strictly with valid, minified-or-formatted raw JSON only. Do not wrap output in markdown fences or explanatory prose unless explicitly asked.",
  };

  // ---------------- Application State ----------------
  // Null means inherit. A displayed starting position is never a model override.
  const samplingFields = [
    ["rngTemp", "valTemp", "temp", "temperature"],
    ["rngTopP", "valTopP", "topP", "top_p"],
    ["rngTopK", "valTopK", "topK", "top_k"],
  ];
  const automatic = {temp:null, topP:null, topK:null, maxTokens:"", seed:"", qwen4Native:false};
  function canUseNative(settings, local) {
    return local && /(?:^|\/)qwen4(?:$|[-/])/i.test(state.telemetry?.model || settings.model || "");
  }
  const nativeThinking = (settings, local) =>
    settings.qwen4Native && settings.thinking !== "off" && canUseNative(settings, local);

  function syncNativeControl() {
    const settings = state.settings;
    const available = canUseNative(settings, isLocalWizzaBase(settings.baseUrl));
    const input = $("cfgQwenNative");
    input.closest("label").style.display = available ? "" : "none";
    input.disabled = !available || settings.thinking === "off";
    input.checked = !!settings.qwen4Native;
    $("nativeHint").textContent = input.disabled ? "Select a reasoning level above to enable this." : "Use the model’s own reasoning template.";
  }
  function samplingSource(settings, local) {
    return (local && window.wizzaUI?.modelSampling?.(settings.thinking)) || settings;
  }
  function samplingValues(settings, local) {
    const source = samplingSource(settings, local);
    const positions = settings.thinking === "off"
      ? {temp:0.7, topP:0.85, topK:20} : nativeThinking(settings, local)
      ? {temp:1, topP:0.95, topK:20} : {temp:0.7, topP:0.9, topK:20};
    // Preserve the previous explicit defaults for generic OpenAI endpoints.
    const external = !local && !isOllama(settings.baseUrl);
    const fallback = external ? (settings.thinking === "off"
      ? {temp:0.7, topP:0.8} : {temp:1, topP:0.95}) : {};
    return samplingFields.map(([id, output, key, param]) => {
      const value = source[key] ?? fallback[key];
      const disabled = (key === "topK" && !local) || (key !== "temp" && source.temp === 0);
      return {id, output, key, param, value, disabled, position:value ?? positions[key]};
    });
  }

  function chatOptions(settings, local) {
    const {thinking, maxTokens, seed} = settings;
    const body = {};
    if (isOllama(settings.baseUrl)) body.reasoning_effort = thinking === "off" ? "none" : thinking === "xhigh" ? "high" : thinking;
    else if (local) body.reasoning_effort = thinking === "off" ? "none" : thinking;
    else if (thinking !== "off") body.reasoning_effort = thinking;
    for (const {param, value, disabled} of samplingValues(settings, local)) {
      if (!disabled && value != null) body[param] = Number(value);
    }
    const source = samplingSource(settings, local);
    if (source !== settings) Object.assign(body, source.desktopSampling);
    if (nativeThinking(settings, local)) body.qwen4_native = true;
    if (Number(maxTokens)>0) body.max_tokens = Number(maxTokens);
    if (Number(seed)>0) body.seed = Number(seed);
    return body;
  }

  const state = {
    activeView: "chat",
    sessions: [],
    activeSessionId: null,
    isStreaming: false,
    streamingSessionId: null,
    streamingMsgId: null,
    reattachStream: null,
    abortCtrl: null,
    telemetry: null,
    settings: {
      baseUrl: DEFAULT_LOCAL_BASE,
      apiKey: "",
      model: "wizza/qwen4-35b-a3b-uncensored",
      ...automatic,
      thinking: "off",
      preset: "default",
      systemPrompt: "",
    },
  };

  // ---------------- DOM Helpers ----------------
  const $ = (id) => document.getElementById(id);

  function showToast(msg) {
    const wrap = $("toastContainer");
    if (!wrap) return;
    const el = document.createElement("div");
    el.className = "toast";
    el.textContent = msg;
    wrap.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transition = "opacity 0.25s ease";
      setTimeout(() => el.remove(), 260);
    }, 2200);
  }

  async function copyText(text, label = "COPIED TO CLIPBOARD") {
    try {
      await navigator.clipboard.writeText(text);
      if (label) showToast(label);
    } catch (_) {
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      const copied=document.execCommand("copy");
      ta.remove();
      if (!copied) return false;
      if (label) showToast(label);
    }
    return true;
  }

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function normalizeBaseUrl(raw) {
    const trimmed = String(raw || "").trim().replace(/\/+$/, "");
    if (!trimmed) return DEFAULT_LOCAL_BASE;
    return trimmed;
  }

  function isLocalWizzaBase(url) {
    try {
      const u = new URL(normalizeBaseUrl(url));
      return u.origin === location.origin || (["localhost","127.0.0.1"].includes(u.hostname) && u.port === "8090");
    } catch { return false; }
  }

  // ---------------- Persistence ----------------
  function loadState() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed.settings && typeof parsed.settings === "object") {
          const s = state.settings;
          Object.assign(s, parsed.settings);
          if (s.thinking === "medium") s.thinking = "high";
          const legacyDefaults = s.autoSampling === undefined && s.temp === 0.65 && s.topP === 0.95;
          if (legacyDefaults && s.maxTokens === 4096) s.maxTokens = "";
          if (s.autoSampling === true || legacyDefaults) s.temp = s.topP = s.topK = null;
          delete s.autoSampling;
          // Clear retired built-ins only. Keep text that the user has edited.
          if (s.preset === "thai") {
            if (s.systemPrompt === "Respond in natural, precise Thai. Use English technical terms when helpful and organize the response clearly." ||
                s.systemPrompt === "\u0e04\u0e38\u0e13\u0e04\u0e37\u0e2d Wizza HyperCore AI \u0e1c\u0e39\u0e49\u0e40\u0e0a\u0e35\u0e48\u0e22\u0e27\u0e0a\u0e32\u0e0d\u0e23\u0e30\u0e14\u0e31\u0e1a\u0e2a\u0e39\u0e07 \u0e15\u0e2d\u0e1a\u0e40\u0e1b\u0e47\u0e19\u0e20\u0e32\u0e29\u0e32\u0e44\u0e17\u0e22\u0e17\u0e35\u0e48\u0e04\u0e21\u0e0a\u0e31\u0e14 \u0e25\u0e36\u0e01\u0e0b\u0e36\u0e49\u0e07 \u0e40\u0e1b\u0e47\u0e19\u0e18\u0e23\u0e23\u0e21\u0e0a\u0e32\u0e15\u0e34 \u0e43\u0e0a\u0e49\u0e28\u0e31\u0e1e\u0e17\u0e4c\u0e40\u0e17\u0e04\u0e19\u0e34\u0e04\u0e2d\u0e31\u0e07\u0e01\u0e24\u0e29\u0e04\u0e27\u0e1a\u0e04\u0e39\u0e48\u0e44\u0e14\u0e49\u0e2d\u0e22\u0e48\u0e32\u0e07\u0e41\u0e21\u0e48\u0e19\u0e22\u0e33 \u0e41\u0e25\u0e30\u0e08\u0e31\u0e14\u0e42\u0e04\u0e23\u0e07\u0e2a\u0e23\u0e49\u0e32\u0e07\u0e43\u0e2b\u0e49\u0e2d\u0e48\u0e32\u0e19\u0e07\u0e48\u0e32\u0e22\u0e23\u0e30\u0e14\u0e31\u0e1a Production") s.systemPrompt = "";
            s.preset = s.systemPrompt ? "custom" : "default";
          }
          if (s.preset === "uncensored" && s.systemPrompt === SYSTEM_PRESETS.uncensored.replace(
              "language naturally.", "language (Thai or English) naturally.")) {
            s.systemPrompt = SYSTEM_PRESETS.uncensored;
          }
          if (parsed.settings.autoSampling === undefined && s.preset === "uncensored" &&
              s.systemPrompt === SYSTEM_PRESETS.uncensored && legacyDefaults) {
            s.preset = "default";
            s.systemPrompt = "";
          }
        }
        if (Array.isArray(parsed.sessions) && parsed.sessions.length > 0) {
          state.sessions = parsed.sessions;
          state.activeSessionId = parsed.activeSessionId || parsed.sessions[0].id;
        }
      }
    } catch (e) {
      console.warn("Wizza state load warning:", e);
    }
    if (!state.sessions.length) {
      createNewSession(false);
    }
    if (!state.sessions.find((s) => s.id === state.activeSessionId)) {
      state.activeSessionId = state.sessions[0].id;
    }
  }

  function saveState() {
    try {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          settings: state.settings,
          sessions: state.sessions.slice(0, 40),
          activeSessionId: state.activeSessionId,
        })
      );
    } catch (e) {
      console.warn("Wizza state save warning:", e);
      showToast("Browser storage full or unavailable. Export this chat to keep it.");
    }
  }

  function getActiveSession() {
    return state.sessions.find((s) => s.id === state.activeSessionId) || state.sessions[0];
  }

  function createNewSession(render = true) {
    const id = "wz-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 6);
    const sess = {
      id,
      title: "New chat",
      createdAt: Date.now(),
      updatedAt: Date.now(),
      messages: [],
    };
    state.sessions.unshift(sess);
    state.activeSessionId = id;
    saveState();
    if (render) {
      renderSessionList();
      renderChatMessages();
      switchView("chat");
      $("chatInput")?.focus();
    }
    return sess;
  }

  async function deleteSession(id, ev) {
    ev?.stopPropagation();
    const target = state.sessions.find(s => s.id === id);
    if (!target) return;
    if (state.isStreaming && state.streamingSessionId === id) {
      showToast("Stop generation before deleting this chat");
      return;
    }
    const approved = window.wizzaConfirm
      ? await window.wizzaConfirm("deleteChat", target.messages.length ? target.title : draftTitle(target) || target.title)
      : confirm("Delete this conversation?");
    if (!approved || (state.isStreaming && state.streamingSessionId === id) || !state.sessions.includes(target)) return;
    textDrafts.delete(id);
    attachments.clear(target);
    window.WizzaForgetTraces?.(target.messages.map(m => m.id));
    state.sessions = state.sessions.filter((s) => s.id !== id);
    if (!state.sessions.length) {
      createNewSession(false);
    } else if (state.activeSessionId === id) {
      state.activeSessionId = state.sessions[0].id;
    }
    saveState();
    renderSessionList();
    renderChatMessages();
  }

  // ---------------- Segmented Bars & 40-Layer Matrix Setup ----------------
  let attachments;
  const textDrafts = new Map();
  function rememberDraft() {
    const id = getActiveSession()?.id, text = $("chatInput").value;
    if (text) textDrafts.set(id,text);
    else textDrafts.delete(id);
    attachments.update();
  }
  function draftTitle(s) {
    return textDrafts.get(s.id)?.trim().slice(0,36) || attachments.firstName(s.id);
  }
  const icons = {
  "info":"M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 11v5M12 7.5v.25",
  "paperclip": "M21 10.5 11 20.4a6 6 0 0 1-8.5-8.5l10-10a4 4 0 0 1 5.7 5.7l-10 10a2 2 0 0 1-2.8-2.8l9-9",
  "send": "M12 20V4M5 11l7-7 7 7",
  "duplicate": "M9 9h11v12H9zM15 6V3H4v12h2",
  "retry": "M4 5v5h5M4.5 10a8 8 0 1 1 1 7",
  "bolt": "M13 2 4 14h7l-1 8 10-13h-8z",
  "recent": "M3 4v6h6M3 10a9 9 0 1 1 2 8M12 7v5l3 2",

  "panel": "M4 4h16a1 1 0 011 1v14a1 1 0 01-1 1H4a1 1 0 01-1-1V5a1 1 0 011-1ZM9 4v16",
  "plus": "M5 12h14M12 5v14",
  "search": "M17 10a7 7 0 11-14 0 7 7 0 0114 0Zm-2 5 6 6",
  "chat": "M20 14a4 4 0 01-4 4H9l-5 3v-5a4 4 0 01-1-3V7a4 4 0 014-4h9a4 4 0 014 4Z",
  "pulse": "M2 12h5l3-9 4 18 3-9h5",
  "stack": "M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5",
  "chart": "M4 19h16M6 15v-4m6 4V5m6 10V8",
  "api": "M9 5l-7 7 7 7m6-14 7 7-7 7",
  "settings": "M3 7h4m5 0h9M3 17h10m5 0h3M12 7a2.5 2.5 0 11-5 0 2.5 2.5 0 015 0Zm6 10a2.5 2.5 0 11-5 0 2.5 2.5 0 015 0Z",
  "moon": "M20.8 14A9 9 0 0110 3.2 9 9 0 1020.8 14Z",
  "sun": "M17 12a5 5 0 11-10 0 5 5 0 0110 0ZM12 1v2m0 18v2M1 12h2m18 0h2M4 4l1.5 1.5m13 13L20 20M4 20l1.5-1.5m13-13L20 4",
  "down": "M6 9l6 6 6-6",
  "up": "M12 20V4M5 11l7-7 7 7",
  "close": "M6 6l12 12M18 6 6 18",
  "more": "M5 12h.1M12 12h.1M19 12h.1",
  "bulb": "M9 18c0-5-4-4-4-9a7 7 0 0114 0c0 5-4 4-4 9H9Zm1 3h4",
  "pen": "M15 5l4 4M4 16 17 3a2 2 0 013 3L7 19l-5 2z",
  "globe": "M21 12a9 9 0 11-18 0 9 9 0 0118 0ZM3 12h18M12 3q8 9 0 18-8-9 0-18Z",
  "doc": "M5 3h10l4 4v14H5zM9 11h6m-6 4h4",
  "cube": "M3 7l9-5 9 5v10l-9 5-9-5zM3 7l9 5 9-5M12 12v10",
  "chip": "M5 5h14v14H5zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3M9 9h6v6H9z",
  "stop": "M6 6h12v12H6z",
  "lock": "M6 10h12v10H6zM8 10V7a4 4 0 018 0v3",
  "download": "M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5",
  "trash": "M4 6h16M9 6V3h6v3M6 6l1 15h10l1-15m-8 4v7m4-7v7"
};
  function icon(name) {
    return `<svg class="icon" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><path d="${icons[name]}"/></svg>`;
  }

  const WIZZA_ID = "wizza/qwen4-35b-a3b-uncensored";
  const OLLAMA = "http://127.0.0.1:11434";
  function isOllama(base) {
    return /^http:\/\/(localhost|127\.0\.0\.1):11434\/v1$/i.test(normalizeBaseUrl(base));
  }
  function localModelTitle(id) {
    if (id===WIZZA_ID) return "Qwen4 35B A3B";
    if (id==="wizza/qwen38-flashnext-iq2-xs") return "Qwen3.8 Flash Next";
    return id;
  }
  function providerName(base) {
    return isLocalWizzaBase(base) ? "Wizza" : isOllama(base) ? "Ollama" : "External";
  }
  function syncAliases(data) {
    const ids = (data?.aliases || []).filter(id => id !== data.model);
    $("aliasDetails").hidden = !isLocalWizzaBase(state.settings.baseUrl) || !ids.length;
    $("aliasSummary").textContent = ids.length + " compatibility aliases · same model";
    $("apiAliasesList").textContent = ids.join("  ·  ");
  }

  function effortMark(i) {
    if (i < 1) return icon("bolt");
    return '<span class="signal">'+[1,2,3].map(k=>'<b class="'+(k>i?"dim":"")+'"></b>').join("")+"</span>";
  }
  function initPickers(sync) {
    const effortMenu = $("effortMenu");
    const modes=$("reasonMenu"), models=$("modelsMenu"), select=$("selThinking");
    const rows=$("modelRows"), filter=$("filterModels");
    let anchor, available=[], listed=[], online=false, note="", revision=0;
    function position(menu) {
      if (!menu.matches(":popover-open")) return;
      const box=anchor.getBoundingClientRect();
      const below=innerHeight-box.bottom-18, above=box.top-18;
      const up=above>below && below<menu.scrollHeight+10;
      menu.style.maxHeight=Math.max(100, up ? above : below)+"px";
      menu.style.left=Math.max(10, Math.min((menu===panel || menu===effortMenu) ? box.right-menu.offsetWidth : box.left,innerWidth-menu.offsetWidth-10))+"px";
      menu.style.top=up ? "auto" : box.bottom+8+"px";
      menu.style.bottom=up ? innerHeight-box.top+8+"px" : "auto";
    }
    function open(menu,button) {
      anchor=button;
      menu.showPopover({source:button});
      button.setAttribute("aria-expanded","true");
      position(menu);
    }
    const panel=$("chatModelState"), stateButton=$("modelStateButton");
    // Associate custom pickers with their triggers so pointer light-dismiss
    // doesn't close the menu before the same button's click can toggle it.
    function bindPicker(button,menu,show){
      button.popoverTargetElement=menu;
      button.onclick=e=>{
        e.preventDefault(); // open() positions and focuses the menu itself
        if(menu.matches(":popover-open")) return menu.hidePopover();
        show();
      };
    }
    bindPicker(stateButton,panel,()=>{
      paintChatState(state.telemetry);
      open(panel,stateButton);
      void pollTelemetry();
    });
    $("openPerformance").onclick=()=>{panel.hidePopover();switchView("xray");};
    for (const menu of [modes,effortMenu,models,panel]) {
      menu.addEventListener("beforetoggle",e=>{
        if(e.newState==="closed"){
          document.querySelectorAll('[aria-controls="'+menu.id+'"]').forEach(b=>b.setAttribute("aria-expanded","false"));
        }
      });
      window.addEventListener("resize",()=>position(menu));
      document.addEventListener("scroll",e=>{
        if(menu.matches(":popover-open") && !menu.contains(e.target)) position(menu);
      },true);
      menu.onkeydown=e=>{
        const options=[...menu.querySelectorAll('[role="option"]')];
        const index=options.indexOf(e.target);
        if (e.key==="Escape") {
          e.preventDefault();e.stopPropagation();menu.hidePopover();anchor.focus();
        } else if (e.key==="Tab" && (menu===modes || menu===effortMenu)) {
          menu.hidePopover();anchor.focus();
        } else if ((index>=0 || e.target===filter) && options.length) {
          if (e.target===filter && e.key==="Enter") return options[0].click();
          if (index===-1 && !["ArrowDown","ArrowUp"].includes(e.key)) return;
          const target={ArrowDown:(index+1)%options.length,ArrowUp:index<1?options.length-1:index-1,Home:0,End:options.length-1}[e.key];
          if(Number.isInteger(target)){e.preventDefault();options[target].focus();}
        }
      };
    }
    function row(title,desc,mark,active,choose){
      const b=document.createElement("button");
      b.className="pick-row";b.setAttribute("role","option");b.setAttribute("aria-selected",String(active));
      b.innerHTML="<i>"+mark+"</i><span>"+escapeHtml(title)+"<small>"+escapeHtml(desc)+"</small></span>";
      b.onclick=choose;
      return b;
    }

    function reasoning(button){
      const modes = $(button.getAttribute("aria-controls"));
      if (modes.matches(":popover-open")) return modes.hidePopover();
      modes.querySelectorAll("button").forEach(b=>b.remove());
      Array.from(select.options).forEach((o,i)=>{
        const mark=effortMark(i);
        modes.append(row(o.label.replace("Think · ",""),"",mark,o.selected,()=>{
          select.value=o.value;
          select.dispatchEvent(new Event("change",{bubbles:true}));
          modes.hidePopover();button.focus();
        }));
      });
      open(modes,button);
      modes.querySelector('[aria-selected="true"]')?.focus({preventScroll:true});
    }
    for (const button of [$("reasonButton"), $("cfgEffort")]) {
      bindPicker(button,$(button.getAttribute("aria-controls")),()=>reasoning(button));
      button.onkeydown=e=>{
        if(e.key==="ArrowDown"||e.key==="ArrowUp"){e.preventDefault();reasoning(button);}
      };
    }
    $("settings").addEventListener("close",()=>effortMenu.hidePopover());
    function choose(item) {
      if(state.isStreaming) return showToast("Stop generation before switching models");
      const s=state.settings, change=normalizeBaseUrl(s.baseUrl)!==item.base;
      if(change) s.apiKey="";
      const changed=change || s.model!==item.id;
      s.baseUrl=item.base;s.model=item.id;
      if(changed && s.thinking!=="off"){
        s.thinking="off";
      }
      if(changed && (getActiveSession().messages.length || draftTitle(getActiveSession()))) {
        createNewSession(false);
        renderSessionList();renderChatMessages();
      }
      saveState();sync();models.hidePopover();
      $("apiPingOutput").hidden=true;
      if(state.activeView==="chat")$("chatInput").focus();
      else anchor.focus();
      showToast(providerName(item.base)+" · "+item.title);
    }
    function draw(){
      const query=filter.value.trim().toLowerCase(), current=normalizeBaseUrl(state.settings.baseUrl);
      const local=isLocalWizzaBase(current);
      const id=state.telemetry?.model || WIZZA_ID;
      available=[{id,base:DEFAULT_LOCAL_BASE,title:localModelTitle(id),meta:"Wizza · Native engine"},...listed];
      if(!local && state.settings.model && !available.some(x=>x.id===state.settings.model && x.base===current)){
        available.push({id:state.settings.model,title:state.settings.model,base:current,meta:providerName(current)+" · Configured"});
      }
      rows.replaceChildren();
      available.forEach(item=>{
        if(![item.id,item.title,item.meta].join(" ").toLowerCase().includes(query))return;
        const active=item.base===DEFAULT_LOCAL_BASE ? local : item.id===state.settings.model && current===item.base;
        const b=row(item.title,item.meta,icon(item.base===DEFAULT_LOCAL_BASE?"chip":"cube"),active,()=>choose(item));
        b.title=item.id;
        rows.append(b);
      });
      $("modelNote").textContent=rows.childElementCount ? note : "No matching models";
      $("showPull").disabled=!online;
      position(models);
    }
    async function discover(){
      const rev=++revision;
      note="Checking local Ollama…";listed=[];online=false;
      draw();
      try{
        const response=await fetch(OLLAMA+"/api/tags",{cache:"no-store",credentials:"omit",redirect:"error",signal:AbortSignal.timeout(15000)});
        if(!response.ok)throw Error();
        const data=await response.json();
        if(rev!==revision)return;
        const base=isOllama(state.settings.baseUrl)?normalizeBaseUrl(state.settings.baseUrl):OLLAMA+"/v1";
        listed=data.models.filter(m=>typeof m.name==="string" && m.name.length && m.details?.family!=="dflash" && !m.remote_model && !m.remote_host && !/(:|-|\.)cloud$/i.test(m.name)).map(m=>{
          const d=m.details || {};
          const size=m.size ? (m.size/1073741824).toFixed(1)+" GiB":null;
          return {id:m.name,title:m.name,base,meta:["Ollama",d.parameter_size,d.quantization_level,size].filter(Boolean).join(" · ")};
        });
        online=true;
        note=listed.length?"New chat on switch. Wizza stays loaded and uses VRAM.":"Use Download to add your first Ollama model.";
      }catch{
        if(rev!==revision)return;
        note="Ollama unavailable. Open Ollama or run ollama serve, then refresh.";
      }
      draw();
    }
    for (const button of [$("selectModel"),$("changeModel")]){
      bindPicker(button,models,()=>{
        filter.value="";
        open(models,button);
        discover();
        filter.focus({preventScroll:true});
      });
    }
    filter.oninput=draw;
    $("rescan").onclick=discover;
    $("editEndpoint").onclick=()=>{models.hidePopover();openSettings(true);};
    const form=$("pullModel"), progress=$("pullNote");
    $("showPull").onclick=()=>{
      progress.hidden=form.hidden=!form.hidden;
      $("showPull").setAttribute("aria-expanded",String(!form.hidden));
      if(!progress.textContent)progress.textContent="Download from Ollama to this PC. Models may use several GB.";
      position(models);
      if(!form.hidden)form.elements[0].focus();
    };
    form.onsubmit=async e=>{
      e.preventDefault();
      const [input,submit]=form.elements;
      const model=input.value.trim();
      if(!/^[a-z0-9][a-z0-9_.-]*(\/[a-z0-9][a-z0-9_.-]*)?(:[a-z0-9][a-z0-9_.-]*)?$/i.test(model)){
        progress.textContent="Enter a model name and optional tag, e.g. gemma3:1b";return;
      }
      input.disabled=submit.disabled=true;
      progress.textContent="Requesting "+model+"…";
      try {
        const response=await fetch(OLLAMA+"/api/pull",{method:"POST",headers:{"Content-Type":"application/json"},credentials:"omit",redirect:"error",body:JSON.stringify({model,stream:true})});
        if(!response.ok)throw Error((await response.json()).error || "Download failed");
        const reader=response.body.pipeThrough(new TextDecoderStream()).getReader();
        let pending="",ok=false;
        for(;;){
          const {value,done}=await reader.read();
          const lines=(pending+(value||"")).split("\n");
          pending=done?"":lines.pop();
          for(const line of lines){
            if(!line.trim())continue;
            const packet=JSON.parse(line);
            if(packet.error)throw Error(packet.error);
            ok=packet.status==="success";
            progress.textContent=packet.status+(packet.total?" · "+Math.round(100*(packet.completed||0)/packet.total)+"%":"");
          }
          if(done)break;
        }
        if(!ok)throw Error("Connection closed before download finished");
        progress.textContent=model+" downloaded. Refreshing local chat models…";
        showToast(model+" downloaded");
        input.value=filter.value="";
        await discover();
        progress.textContent=listed.some(x=>x.id===model || x.id===model+":latest") ? "Select your downloaded model in the list." : "Download complete. Only local chat models are shown.";
      }catch(err){progress.textContent="Download failed · "+err.message;}
      finally{input.disabled=submit.disabled=false;position(models);}
    };
  }
  const narrow = matchMedia("(max-width:850px)");
  function sidebar(hide) {
    $("workspace").classList.toggle("hide-left", hide);
    $("btnToggleSidebar").setAttribute("aria-expanded", String(!hide));
    $("sidebar").inert = hide;
  }
  function openSettings(connection) {
    $("gen").hidden = connection;
    $("connect").hidden = !connection;
    document.querySelectorAll("[data-tab]").forEach(b => {
      const active = !$(b.dataset.tab).hidden;
      b.classList.toggle("active", active);
      b.setAttribute("aria-pressed", String(active));
    });
    $("settingsBody").scrollTop = 0;
    if (!$("settings").open) $("settings").showModal();
  }
  function initStudio() {
    document.querySelector(".nav-tab.active")?.setAttribute("aria-current","page");
    document.querySelectorAll("[data-icon]").forEach(el => {
      el.insertAdjacentHTML("afterbegin", icon(el.dataset.icon));
      if (el.title) el.setAttribute("aria-label", el.title);
    });
    function theme(dark) {
      document.documentElement.classList.toggle("dark",dark);
      $("theme").innerHTML = icon(dark ? "sun" : "moon");
      $("theme").setAttribute("aria-label",dark ? "Switch to light theme" : "Switch to dark theme");
      if (state.activeView === "xray") paintMonitor(state.telemetry);
    }
    theme(document.documentElement.classList.contains("dark"));
    $("theme").onclick = () => {
      theme(!document.documentElement.classList.contains("dark"));
      localStorage.setItem("wizza_theme", document.documentElement.classList.contains("dark") ? "dark" : "light");
    };
    sidebar(narrow.matches);
    narrow.onchange = () => sidebar(narrow.matches);
    $("collapse").onclick = $("shade").onclick = () => sidebar(true);
    $("btnToggleSidebar").onclick = () => sidebar(false);
    $("device").onclick = $("btnToggleTelemetry").onclick = () => { $("telemetryRail").showModal(); queuePoll(); };
    document.querySelectorAll("[data-close]").forEach(b => b.onclick = () => b.closest("dialog").close());
    document.querySelectorAll("[data-settings]").forEach(b => b.onclick = () => openSettings(b.matches(".model") || !!b.closest("#view-api")));
    document.querySelectorAll("[data-tab]").forEach(b => b.onclick = () => openSettings(b.dataset.tab === "connect"));
    $("telemetryRail").addEventListener("beforetoggle", e => {
      if (e.newState === "open") void pollTelemetry();
    });
    const menu = $("actions"), trigger = $("options"), bar = trigger.closest("header");
    function placeActions() {
      menu.style.top = bar.getBoundingClientRect().bottom + "px";
      menu.style.right = Math.max(8, innerWidth - trigger.getBoundingClientRect().right) + "px";
    }
    menu.addEventListener("beforetoggle", e => { if (e.newState === "open") placeActions(); });
    const alignActions = () => { if (menu.matches(":popover-open")) placeActions(); };
    window.addEventListener("resize", alignActions);
    new ResizeObserver(alignActions).observe(bar);
    menu.onclick = () => menu.hidePopover();
    $("telemetryRail").addEventListener("close", queuePoll);
    document.addEventListener("keydown", e => {
      if (document.querySelector("dialog[open]")) return;
      if (e.key === "Escape" && narrow.matches) sidebar(true);
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        $("btnNewChat").click();
      }
    });
  }

  function updateSegmentedBar(id, pct) {
    $(id).style.width = Math.max(0, Math.min(100, pct || 0)) + "%";
  }

  // A cell represents a target block. Draft networks are reported separately.
  let layerKey = "", logKey = "", logText = "", lastSession = "", followLogs = true;
  const layerNames = {SWA:"Sliding window attention", Full:"Full attention", GDN:"Gated DeltaNet",
    QSA:"Qwen sparse attention", SSM:"State space", Index:"Indexed attention", Attn:"Attention"};
  function renderLayers(hc) {
    const grid = $("layerMatrixGrid");
    if (!grid) return;
    const types = Array.isArray(hc.layer_types) ? hc.layer_types.slice(0,512) : [];
    const key = JSON.stringify([types,hc.moe_layers,hc.sliding_window,hc.prompt_kernels_line]);
    if (key===layerKey) return;
    const moe = new Set(hc.moe_layers || []);
    const legend = $("layerLegend");
    grid.replaceChildren();
    legend.replaceChildren();
    $("xrKernelLine").textContent = hc.prompt_kernels_line || "";
    $("layerCount").textContent = types.length ? String(types.length) : "";
    if(!types.length){
      grid.textContent="Layer layout unavailable for this session.";
      layerKey=key;
      return;
    }
    const cols = [13,12,10,8].find(n=>types.length%n===0) || 10;
    grid.style.setProperty("--layer-cols",cols);
    const counts = new Map();
    types.forEach((type,i)=>{
      const kind = Object.hasOwn(layerNames,type) ? type : "Unknown";
      const cell = document.createElement("div");
      cell.className="layer-cell";
      cell.dataset.kind=kind;
      const expert = moe.has(i);
      cell.classList.toggle("is-moe",expert);
      cell.title = "Layer "+i+" · "+(layerNames[kind]||kind)
        +(kind==="SWA" && hc.sliding_window ? " · "+Number(hc.sliding_window).toLocaleString("en-US")+" tokens" : "")
        +(moe.size ? expert ? " · MoE" : " · Dense" : "");
      cell.setAttribute("aria-label",cell.title);
      const id=document.createElement("span"), label=document.createElement("b");
      id.textContent="L"+String(i).padStart(2,"0");
      label.textContent=kind;
      cell.append(id,label);
      grid.append(cell);
      counts.set(kind,(counts.get(kind)||0)+1);
    });
    if(moe.size)counts.set("MoE",moe.size);
    for(const [kind,count] of counts){
      const item=document.createElement("span");
      item.dataset.kind=kind;
      item.textContent=(kind==="MoE" ? "MoE" : layerNames[kind]||kind)+" "+count;
      legend.append(item);
    }
    layerKey=key;
  }

  function setFollow(active){
    followLogs=active;
    $("logFollow").setAttribute("aria-pressed", String(active));
    $("logFollow").title=active?"Pause auto-scroll":"Follow newest events";
  }
  function initLayerMatrix(){
    // Electron also uses this boot call to install its Studio adapter.
    renderLayers({});
  }
  function initEngineLog(){
    const box=$("xrayLogConsole");
    if(!box)return;
    $("logFollow").onclick=()=>{
      setFollow(!followLogs);
      if(followLogs)box.scrollTop=box.scrollHeight;
    };
    box.addEventListener("scroll",()=>{
      if(followLogs && box.scrollHeight-box.clientHeight-box.scrollTop>24)setFollow(false);
    },{passive:true});
    $("logCopy").onclick=()=>copyText(logText,"Engine log copied");
  }
  function renderEngineLog(hc,model){
    const box=$("xrayLogConsole");
    if(!box)return;
    const session=hc.run_id||model||"";
    if(lastSession!==session){
      lastSession=session;logKey="";setFollow(true);
    }
    if (!Array.isArray(hc.log_events) && !Array.isArray(hc.recent_logs))return;
    const rows=Array.isArray(hc.log_events) ? hc.log_events : hc.recent_logs.map(line=>{
      const match=String(line).match(/^(?:\[\d{4}-\d\d-\d\d )?(\d\d:\d\d:\d\d)\]?\s+(.*)$/);
      return {time:match?.[1]||"",tag:"LOG",message:match?.[2]||String(line)};
    });
    const next=JSON.stringify(rows);
    if(next===logKey)return;
    logKey=next;
    const oldTop=box.scrollTop, out=document.createDocumentFragment();
    logText=rows.map(r=>[r.time,r.tag,r.message].join("  ")).join("\n");
    $("logCopy").disabled=!rows.length;
    $("logCount").textContent=rows.length ? rows.length+" event"+(rows.length===1?"":"s") : "";
    for(const r of rows){
      const line=document.createElement("div"), stamp=document.createElement("time"),
            tag=document.createElement("b"), message=document.createElement("span");
      line.className="engine-event";
      line.dataset.tag=r.tag;
      stamp.textContent=r.time;
      tag.textContent=r.tag;
      for(const part of String(r.message).split(/(\b[\d,.]+(?:\s?(?:tok\/s|GiB|MiB|ms|tok|s)\b|%)|DFlash2|AutoPack|Direct)/g)){
        if(!part)continue;
        if(/^(?:\d[\d,.]*(?:\s?(?:tok\/s|GiB|MiB|ms|tok|s)|%)|DFlash2|AutoPack|Direct)$/.test(part)){
          const value=document.createElement("strong");
          value.textContent=part;
          message.append(value);
        }else message.append(part);
      }
      line.append(stamp,tag,message);
      out.append(line);
    }
    box.replaceChildren(rows.length ? out : "Waiting for engine events…");
    box.scrollTop=followLogs ? box.scrollHeight : oldTop;
  }

  // ---------------- Markdown & <think> Parser ----------------
  function splitThinkAndAnswer(rawContent, explicitReasoning) {
    let think = explicitReasoning ? String(explicitReasoning) : "";
    let text = String(rawContent || "");

    // Handle <think>...</think> blocks (complete or streaming-incomplete)
    const openIdx = text.indexOf("<think>");
    if (openIdx !== -1) {
      const before = text.slice(0, openIdx);
      const afterOpen = text.slice(openIdx + 7);
      const closeIdx = afterOpen.indexOf("</think>");
      if (closeIdx !== -1) {
        const extracted = afterOpen.slice(0, closeIdx);
        think = think ? `${think}\n${extracted}` : extracted;
        text = (before + afterOpen.slice(closeIdx + 8)).replace(/^\s+/, "");
      } else {
        think = think ? `${think}\n${afterOpen}` : afterOpen;
        text = before;
      }
    }
    return { think: think.trim(), answer: text };
  }

  const renderMarkdown = window.WizzaRender.html;
  function renderReasoning(trace, text) {
    if (/\\[([]|\$|\\begin\{/.test(text)) trace.innerHTML = window.WizzaRender.plain(text);
    else trace.textContent = text;
  }

  // ---------------- UI Rendering ----------------
  function renderSessionList() {
    const list = $("sessionList");
    if (!list) return;
    const filter = ($("sessionSearch")?.value || "").trim().toLowerCase();
    list.innerHTML = "";

    const filtered = state.sessions.filter(
      (s) => (s.messages.length || (s.id !== state.activeSessionId && draftTitle(s))) && (!filter || (s.messages.length ? s.title : draftTitle(s)).toLowerCase().includes(filter) ||
        s.messages.some(m => m.role === "user" && typeof m.content === "string" && m.content.toLowerCase().includes(filter)))
    );

    if (!filtered.length) list.innerHTML = filter ? "<p>No matching chats</p>" : "<p>No conversations yet</p>";
    filtered.forEach((sess) => {
      const item = document.createElement("div");
      item.className = "session-item" + (sess.id === state.activeSessionId ? " active" : "");
      const titleSpan = document.createElement("button");
      titleSpan.className = "session-title";
      titleSpan.textContent = sess.messages.length ? sess.title : "Draft · " + draftTitle(sess);
      titleSpan.title = (sess.messages.find(m => m.role === "user")?.content || sess.title).slice(0, 160);

      const delBtn = document.createElement("button");
      delBtn.className = "session-del";
      delBtn.title = "Delete session";
      delBtn.innerHTML = icon("trash");
      delBtn.addEventListener("click", (ev) => deleteSession(sess.id, ev));

      item.appendChild(titleSpan);
      item.appendChild(delBtn);
      item.addEventListener("click", () => {
        state.activeSessionId = sess.id;
        saveState();
        renderSessionList();
        renderChatMessages();
        switchView("chat");
      });
      list.appendChild(item);
    });
  }

  function elapsed(ms) {
    if (ms < 1000) return ms < 1 ? "<1 ms" : Math.round(ms) + " ms";
    const tenths = Math.round(ms / 100);
    const seconds = (tenths % 600) / 10;
    return (tenths >= 600 ? Math.floor(tenths / 600) + "m " : "") + seconds.toFixed(1) + "s";
  }
  function totalLabel(metrics) {
    const label = metrics.status === "stopped" ? "Stopped after" :
      metrics.status === "incomplete" ? "Incomplete after" :
      metrics.status === "error" ? "Failed after" :
      metrics.status === "limit" ? "Token limit after" : "Completed in";
    return label + " " + elapsed(metrics.totalMs);
  }
  function thoughtLabel(ms) {
    return Number.isFinite(ms) ? "Thought for " + elapsed(ms) : "Reasoning";
  }

  function buildMetricsHtml(metrics) {
    if (!metrics) return "";
    const parts = [];
    if (Number.isFinite(metrics.totalMs)) parts.push('<strong class="total-time">' + escapeHtml(totalLabel(metrics)) + '</strong>');
    if (metrics.tps) parts.push(escapeHtml(metrics.tps) + " tok/s");
    if (metrics.ttftMs) parts.push(escapeHtml(metrics.ttftMs) + " ms to first token");
    if (metrics.tokens) parts.push(escapeHtml(metrics.tokens) + " tokens");
    return parts.map(part => "<span>" + part + "</span>").join("");
  }

  function renderChatMessages(append = false) {
    const sess = getActiveSession();
    if (!append) {
      $("chatInput").value = textDrafts.get(sess?.id) || "";
      autoResizeInput();
      attachments.dismiss();
    }
    attachments.draw();
    $("jumpLatest").hidden = true;
    const hero = $("heroEmpty");
    const list = $("messageList");
    if (!list || !hero) return;

    $("view-chat").classList.toggle("empty", !sess?.messages.length);
    if (!append) $("liveSpeedReadout").textContent = "";

    if (!sess || sess.messages.length === 0) {
      hero.classList.remove("hidden");
      list.innerHTML = "";
      return;
    }

    hero.classList.add("hidden");
    if (!append) list.innerHTML = "";
    else list.querySelector(".act-regen-msg")?.remove();

    const start = append ? list.childElementCount : 0;
    sess.messages.slice(start).forEach((msg, offset) => {
      const idx = start + offset;
      const card = document.createElement("article");
      card.className = `msg-card ${msg.role}`;
      card.dataset.msgId = msg.id;

      const roleLabel =
        msg.role === "user" ? "You" : (msg.model && msg.model !== WIZZA_ID ? msg.model : "Wizza");
      const timeStr = msg.ts ? new Date(msg.ts).toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit", second: "2-digit" }) : "";

      let thinkHtml = "";
      if (msg.think) {
        thinkHtml =
          `<details class="think-details">` +
          `<summary>${escapeHtml(thoughtLabel(msg.metrics?.thinkMs))}</summary>` +
          `<div class="think-body">${window.WizzaRender.plain(msg.think)}</div>` +
          `</details>`;
      }

      const bodyHtml =
        msg.role === "user"
          ? `<p class="plain-message">${window.WizzaRender.plain(msg.content)}</p>`
          : renderMarkdown(msg.content);

      const footActions =
        msg.role === "assistant"
          ? `<button class="btn-ghost-xs act-copy-msg" data-idx="${idx}">${icon("duplicate")}Copy</button>` +
            (idx === sess.messages.length - 1
              ? `<button class="btn-ghost-xs act-regen-msg" data-idx="${idx}">${icon("retry")}Regenerate</button>`
              : "")
          : `<button class="btn-ghost-xs act-copy-msg" data-idx="${idx}">${icon("duplicate")}Copy</button>`;

      card.innerHTML =
        `<div class="msg-head">` +
        `<span class="msg-role">${escapeHtml(roleLabel)}</span>` +
        `<span>${escapeHtml(timeStr)}</span>` +
        `</div>` +
        `<div class="msg-think-slot">${thinkHtml}</div>` +
        `<div class="msg-body">${bodyHtml}</div>` +
        `<div class="msg-foot">` +
        `<div class="msg-metrics">${buildMetricsHtml(msg.metrics)}</div>` +
        `<div class="msg-actions">${footActions}</div>` +
        `</div>`;

      attachments.sent(card, msg.attachments);
      list.appendChild(card);
    });

    syncContinueButton();
    if (state.isStreaming && state.activeSessionId === state.streamingSessionId) {
      state.reattachStream?.();
    }
    scrollToBottom(!state.isStreaming || chatAutoFollow);
  }

  function syncContinueButton() {
    document.querySelectorAll(".act-continue-msg").forEach(b => b.remove());
    const sess = getActiveSession();
    const msg = sess?.messages.at(-1);
    if (!msg || msg.role !== "assistant") return;
    if (state.isStreaming && state.streamingSessionId === sess.id) return;
    const run = msg.run;
    const status = run?.status || msg.metrics?.status;
    const unfinished = ["incomplete", "limit", "error", "stopped", "running"].includes(status)
      || Boolean(run?.stopReason)
      || Boolean(run?.steps?.some(s => s.status !== "completed"))
      || !String(msg.content || "").trim();
    const actions = document.querySelector(`.msg-card[data-msg-id="${msg.id}"] .msg-actions`);
    if (!unfinished || !actions) return;
    const button = document.createElement("button");
    button.className = "btn-ghost-xs act-continue-msg";
    button.textContent = "Continue";
    button.title = "Resume where the reply stopped";
    button.style.cssText = "width:auto;padding:0 10px;border:1px solid currentColor;margin-right:6px";
    actions.prepend(button);
  }

  let chatAutoFollow = true, chatPointerDown = false, expectedScrollTop = null, lastChatScrollTop = 0;
  function scrollToBottom(force = false) {
    const sc = $("chatScroll");
    if (!sc) return;
    if (force) chatAutoFollow = true;
    if (!force && (!chatAutoFollow || chatPointerDown)) return;
    sc.scrollTop = sc.scrollHeight;
    expectedScrollTop = sc.scrollTop;
    lastChatScrollTop = sc.scrollTop;
    const jump = $("jumpLatest");
    if (jump) jump.hidden = true;
  }

  // ---------------- Streaming OpenAI /v1 Inference ----------------
  async function sendPrompt(overrideText = null) {
    if (state.isStreaming) return;
    const input = $("chatInput");
    const files = attachments.take();
    if (!files) return;
    const text = (overrideText !== null ? overrideText : input?.value || "").trim()
      || (files.length ? (files.every(f => f.image) ? "Describe the attached image(s)." : "Summarize the attached files.") : "");
    if (!text) return;

    if (overrideText === null && input) {
      input.value = "";
      rememberDraft();
      autoResizeInput();
    }

    const sess = getActiveSession();
    if (sess.messages.length === 0 || sess.title === "NEW_TRANSMISSION") {
      sess.title = (files.length && /^(Describe the attached image|Summarize the attached files)/.test(text) ? files[0].name : text).replace(/\s+/g, " ").slice(0, 34);
    }

    const userMsg = {
      id: "m-" + Date.now() + "-u",
      ...(files.length ? {attachments: files} : {}),
      role: "user",
      content: text,
      ts: Date.now(),
    };
    const asstMsg = {
      id: "m-" + Date.now() + "-a",
      role: "assistant",
      model: state.settings.model,
      content: "",
      think: "",
      ts: Date.now(),
      metrics: null,
    };

    state.sessions = [sess, ...state.sessions.filter(s => s !== sess)];
    sess.messages.push(userMsg, asstMsg);
    sess.updatedAt = Date.now();
    chatAutoFollow = true;
    saveState();
    renderSessionList();
    renderChatMessages(true);

    input?.focus({preventScroll:true});
    await streamAssistantCompletion(sess, asstMsg);
  }

  async function regenerateLast() {
    if (state.isStreaming) return;
    const sess = getActiveSession();
    if (!sess || sess.messages.length < 2) return;
    const last = sess.messages[sess.messages.length - 1];
    if (last.role !== "assistant") return;

    last.content = "";
    last.think = "";
    last.metrics = null;
    window.WizzaForgetTraces?.([last.id]);
    delete last.run;
    last.model = state.settings.model;
    last.ts = Date.now();
    chatAutoFollow = true;
    renderChatMessages();
    await streamAssistantCompletion(sess, last);
  }

  async function streamAssistantCompletion(sess, asstMsg) {
    const baseUrl = normalizeBaseUrl(state.settings.baseUrl);
    const localNative = isLocalWizzaBase(baseUrl);
    const model = state.settings.model.trim() || WIZZA_ID;

    // Build OpenAI messages history
    const apiMessages = [];
    const sysPrompt = (state.settings.systemPrompt || "").trim();
    if (sysPrompt) {
      apiMessages.push({ role: "system", content: sysPrompt });
    }
    if (localNative && window.WizzaTraceReady) {
      await Promise.race([window.WizzaTraceReady, new Promise(r => setTimeout(r, 300))]);
    }
    for (const m of sess.messages) {
      if (m.id === asstMsg.id) break;
      if (m.role === "user" || m.role === "assistant") {
        if (m.run?.status==="error" && m.role==="assistant") continue;
        if (localNative && m.role==="assistant") {
          const trace = window.WizzaTrace?.get(m.id);
          if (trace && (trace.project || null) === (sess.project?.id || null)) {
            apiMessages.push(...trace.messages.map(wire => ({ wire: { ...wire } })));
          }
        }
        apiMessages.push(m);
      }
    }

    const payload = {
      model,
      ...chatOptions(state.settings, localNative),
      stream: true,
      stream_options: { include_usage: true },
    };

    // Engage streaming UI overdrive
    $("liveSpeedReadout").textContent = "";
    state.isStreaming = true;
    state.streamingSessionId = sess.id;
    state.streamingMsgId = asstMsg.id;
    state.abortCtrl = new AbortController();
    renderSessionList();

    $("btnSend")?.setAttribute("disabled", "true");
    $("btnStopGen")?.classList.remove("hidden");
    const streamInd = $("liveStreamState");
    if (streamInd) {
      streamInd.textContent = "Generating";
      streamInd.classList.add("busy");
    }

    let card = null, thinkSlot = null, bodySlot = null, metricsSlot = null, renderLive = null, trace = null;
    let renderedReasoning = null;
    const bindLiveDom = () => {
      if (state.activeSessionId !== sess.id) return false;
      if (card && card.isConnected && card.dataset.msgId === asstMsg.id) return true;
      card = document.querySelector(`.msg-card[data-msg-id="${asstMsg.id}"]`);
      if (!card) return false;
      thinkSlot = card.querySelector(".msg-think-slot");
      bodySlot = card.querySelector(".msg-body");
      metricsSlot = card.querySelector(".msg-metrics");
      if (state.isStreaming) bodySlot?.classList.add("streaming");
      renderLive = bodySlot ? window.WizzaRender.stream(bodySlot) : null;
      trace = thinkSlot?.querySelector(".think-body") || null;
      renderedReasoning = null;
      return true;
    };

    const tStart = performance.now();
    const run = window.wizzaUI?.startRun?.(sess, asstMsg, localNative, state.abortCtrl.signal);
    let tFirstToken = null;
    let tLastToken = null;
    let rawAccum = "";
    let reasonAccum = "";

    let usage = null;
    let frame = 0, paintTimer = 0, lastPaint = -Infinity, codePending = false, writingCode = false;
    if (bindLiveDom()) {
      bodySlot.replaceChildren();
      thinkSlot.replaceChildren();
    }
    state.chatPhase = "Pending";
    paintChatState(state.telemetry);
    if (localNative) void pollTelemetry();
    // Measure streamed reasoning independently of queueing and time to first token.
    let startedThinking = null, endedThinking = null, inlineThinking = false;
    let outcome = "complete";
    const updateClocks = () => {
      const now = performance.now();
      if (trace && trace.isConnected) {
        const ms = endedThinking === null ? now - startedThinking : endedThinking - startedThinking;
        const summary = trace.previousElementSibling;
        if (summary && summary.dataset.wzManaged === "1") {
          const t = summary.querySelector("time");
          const next = elapsed(ms);
          if (t && t.textContent !== next) t.textContent = next;
        } else if (summary) {
          const label = endedThinking === null ? "Thinking · " + elapsed(ms)
            : thoughtLabel(ms);
          if (summary.textContent !== label) summary.textContent = label;
        }
      }
      if (state.isStreaming && metricsSlot?.isConnected && state.activeSessionId === sess.id) {
        metricsSlot.textContent = "Elapsed " + elapsed(now - tStart);
      }
    };
    const clockTimer = setInterval(updateClocks, 200);
    updateClocks();
    const flushDom = (streaming) => {
      if (codePending && streaming) {
        const draft = run?.writing?.();
        writingCode = !!draft;
        if (writingCode && startedThinking !== null) endedThinking ??= performance.now();
        if (state.activeView === "chat" && state.activeSessionId === sess.id) {
          window.wizzaUI?.liveCode?.(asstMsg, draft);
        }
        codePending = false;
      }
      const responseParts = splitThinkAndAnswer(rawAccum, reasonAccum);
      const parsed = run?.visible?.(responseParts) ?? responseParts;
      asstMsg.content = parsed.answer;
      asstMsg.think = parsed.think;
      // Avoid a partial <think> tag flashing before the next network chunk.
      const visible = streaming ? parsed.answer.replace(/<(?:t(?:h(?:i(?:n(?:k)?)?)?)?)?$/, "") : parsed.answer;
      const phase = writingCode ? "Writing code" : visible.trim() ? "Answering" : parsed.think ? "Thinking" : null;
      if (streaming && phase && state.chatPhase !== phase) {
        state.chatPhase = phase;
        if (streamInd) streamInd.textContent = phase;
        paintChatState(state.telemetry);
      }
      if (streaming && (state.activeView !== "chat" || !bindLiveDom())) return;
      if (!streaming && !bindLiveDom()) return;
      if (parsed.think) {
        if (!trace || !trace.isConnected) {
          thinkSlot.innerHTML = '<details class="think-details"><summary>Reasoning</summary><div class="think-body"></div></details>';
          trace = thinkSlot.querySelector(".think-body");
          trace.parentElement.ontoggle = () => {
            if (trace && trace.parentElement.open) renderReasoning(trace, asstMsg.think);
          };
        }
        if ((trace.parentElement.open || !streaming) && renderedReasoning !== parsed.think) {
          renderReasoning(trace, parsed.think);
          renderedReasoning = parsed.think;
        }
        window.wizzaUI?.syncThink?.(
          asstMsg,
          streaming && endedThinking === null,
          startedThinking === null ? null : Math.round((endedThinking ?? performance.now()) - startedThinking)
        );
        if (streaming) updateClocks();
      }
      if (!streaming) bodySlot.classList.remove("streaming");
      renderLive(visible, streaming);
      scrollToBottom(false);
    };
    const paint = () => {
      if (frame) cancelAnimationFrame(frame);
      if (paintTimer) clearTimeout(paintTimer);
      frame = 0;
      paintTimer = 0;
      flushDom(true);
      lastPaint = performance.now();
    };
    const scheduleFlush = () => {
      if (state.activeView !== "chat" || state.activeSessionId !== sess.id) {
        if (!paintTimer) {
          paintTimer = setTimeout(() => {
            paintTimer = 0;
            const responseParts = splitThinkAndAnswer(rawAccum, reasonAccum);
            const parsed = run?.visible?.(responseParts) ?? responseParts;
            asstMsg.content = parsed.answer;
            asstMsg.think = parsed.think;
          }, 120);
        }
        return;
      }
      // Paint the first delta immediately. Electron can suspend animation frames
      // while a window is hidden or occluded even though its stream is still delivering data.
      if (lastPaint === -Infinity) {
        paint();
        return;
      }
      if (frame || paintTimer) return;
      const minGap = codePending || rawAccum.length > 16000 ? 72 : 24;
      const elapsedPaint = performance.now() - lastPaint;
      if (elapsedPaint >= minGap && !document.hidden) {
        frame = requestAnimationFrame(paint);
        paintTimer = setTimeout(paint, 64);
      } else {
        paintTimer = setTimeout(paint, Math.max(16, minGap - elapsedPaint));
      }
    };
    state.reattachStream = () => {
      if (state.activeView === "chat" && state.activeSessionId === sess.id && bindLiveDom()) {
        flushDom(true);
        window.wizzaUI?.repaintCard?.(asstMsg);
      }
    };

    const headers = { "Content-Type": "application/json" };
    const key = (state.settings.apiKey || "").trim();
    if (key) {
      headers["Authorization"] = `Bearer ${key}`;
    } else if (localNative) {
      headers["Authorization"] = "Bearer wizza-local";
    }

    try {
      const withFiles = apiMessages.some(m => m.attachments?.length);
      if (withFiles && !localNative) throw Error("Files stay local. Switch back to Wizza.");
      if (withFiles && streamInd) streamInd.textContent = apiMessages.some(m=>m.attachments?.some(f=>f.image)) ? "Reading image…" : "Reading files…";
      payload.messages = await Promise.all(apiMessages.map(async m => m.wire || ({
        role:m.role, content:await attachments.content(m)
      })));
      run?.prepare(payload);
      if(localNative && run)payload.stream_options.wizza_progress=true;
      while (true) {
        usage = null;
        let finishReason = null;
        const resp = await fetch(`${baseUrl}/chat/completions`, {
          method: "POST",
          ...(withFiles ? {redirect:"error"} : {}),
          headers,
          body: JSON.stringify(payload),
          signal: state.abortCtrl.signal,
        });

        if (withFiles && streamInd) streamInd.textContent = "Generating";
        if (!resp.ok) {
          const errText = await resp.text();
          if (withFiles) {
            let message;
            try { message = JSON.parse(errText).error?.message; } catch {}
            throw Object.assign(Error(message || "Cannot read attachments."), {attachment:true});
          }
          throw new Error(`HTTP ${resp.status}: ${errText.slice(0, 320)}`);
        }

        const reader = resp.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let sseBuffer = "";

        events: while (true) {
          const { value, done } = await reader.read();
          if (done && !sseBuffer.trim()) break;
          sseBuffer += done ? decoder.decode() + "\n" : decoder.decode(value, { stream: true });

          let nlIdx, dirty = false;
          while ((nlIdx = sseBuffer.indexOf("\n")) !== -1) {
            const line = sseBuffer.slice(0, nlIdx).trim();
            sseBuffer = sseBuffer.slice(nlIdx + 1);

            if (!line.startsWith("data:")) continue;
            const dataStr = line.slice(5).trim();
            if (!dataStr) continue;
            if (dataStr === "[DONE]") {
              void reader.cancel().catch(() => {});
              break events;
            }

            let pkt;
            try {
              pkt = JSON.parse(dataStr);
            } catch (_) {
              continue;
            }

            if (pkt.error) throw new Error(pkt.error.message || "Stream failed");
            if (pkt.usage) {
              usage = pkt.usage;
            }

            const ch = (pkt.choices && pkt.choices[0]) || null;
            if (!ch) continue;
            if (ch.finish_reason) finishReason = ch.finish_reason;
            if (ch.finish_reason === "length") outcome = "limit";
            const delta = ch.delta || ch.message || {};
            if (run && (delta.tool_calls || delta.wizza_tool_delta)) {
              if (delta.wizza_tool_delta) run.previewDelta(delta.wizza_tool_delta);
              if (delta.tool_calls) run.collect(delta.tool_calls);
              codePending = true;
              tFirstToken ??= performance.now();
              dirty = true;
            }
            const dReason = delta.reasoning_content || delta.reasoning || "";
            const dContent = delta.content || "";

            if (dReason || dContent) {
              const now = performance.now();
              if (!tFirstToken) tFirstToken = now;
              tLastToken = now;

              if (dReason) {
                startedThinking ??= now;
                reasonAccum += dReason;
              }
              if (dContent) {
                const offset = rawAccum.length;
                rawAccum += dContent;
                // A tag can span multiple SSE events.
                if (rawAccum.indexOf("<think>", Math.max(0, offset - 6)) >= 0) {
                  startedThinking ??= now;
                  inlineThinking = true;
                }
                if (inlineThinking && rawAccum.indexOf("</think>", Math.max(0, offset - 7)) >= 0) {
                  inlineThinking = false;
                  endedThinking ??= now;
                } else if (!inlineThinking && startedThinking !== null && dContent.trim()) {
                  endedThinking ??= now;
                }
              }
              run?.phase(dContent && !inlineThinking ? "Answering" : "Thinking");
              dirty = true;
            }
          }
          if (dirty) scheduleFlush();
        }
        state.abortCtrl.signal.throwIfAborted();
        writingCode=codePending=false;
        window.wizzaUI?.liveCode?.(asstMsg,null);
        if (!run || !await run.advance(payload, usage, finishReason, splitThinkAndAnswer(rawAccum, reasonAccum))) {
          if (run?.summary()) {
            rawAccum = run.summary();
            reasonAccum = "";
            outcome = "incomplete";
          }
          break;
        }
        // Tool rounds are kept in Activity. Start the next answer in the same card.
        cancelAnimationFrame(frame);
        clearTimeout(paintTimer);
        frame = 0;
        paintTimer = 0;
        rawAccum = reasonAccum = "";
        lastPaint = -Infinity;
        renderedReasoning = trace = null;
        startedThinking = endedThinking = null;
        inlineThinking = false;
        thinkSlot?.replaceChildren();
        renderLive?.("", true);
        asstMsg.content = asstMsg.think = "";
        state.chatPhase = "Pending";
        if (streamInd) streamInd.textContent = "Generating";
        saveState();
      }
    } catch (err) {
      outcome = err.name === "AbortError" ? "stopped" : "error";
      if (inlineThinking) rawAccum += "</think>";
      if (err.attachment || (err.message && err.message.includes("Attachment unavailable"))) {
        rawAccum += "**Attachment error** " + err.message;
      } else if (err.harness) {
        rawAccum += "\n\n**Agent stopped** " + err.message;
      } else if (err.name !== "AbortError") {
        rawAccum += `\n\n**Connection Error:** \`${err.message}\`\nVerify OpenAI Base URL (\`${baseUrl}\`) is reachable.`;
      }
    } finally {
      const finishedAt = performance.now();
      clearInterval(clockTimer);
      if (startedThinking !== null) endedThinking ??= finishedAt;
      state.isStreaming = false;
      state.streamingSessionId = null;
      state.streamingMsgId = null;
      state.reattachStream = null;
      state.chatPhase=null;
      paintChatState(state.telemetry);
      state.abortCtrl = null;

      $("btnSend")?.removeAttribute("disabled");
      attachments.update();
      $("btnStopGen")?.classList.add("hidden");
      if (streamInd) {
        streamInd.textContent = "";
        streamInd.classList.remove("busy");
      }

      cancelAnimationFrame(frame);
      clearTimeout(paintTimer);
      window.wizzaUI?.liveCode?.(asstMsg,null);
      flushDom(false);
      const count = run?.totals.output || usage?.completion_tokens;
      const duration = tLastToken - tFirstToken;
      // Buffered deltas can all arrive within one browser task. No reliable rate then.
      const speed = run?.speed() ?? (!run && count > 1 && duration >= 4 ? ((count - 1) * 1000 / duration).toFixed(1) : null);
      asstMsg.metrics = {
        totalMs: Math.round(finishedAt - tStart),
        thinkMs: startedThinking === null ? null : Math.round(endedThinking - startedThinking),
        status: outcome,
        tps: speed,
        answerTps: run?.totals.rounds>1 && outcome==='complete' ? run.totals.answerTps : undefined,
        ttftMs: tFirstToken ? Math.round(tFirstToken - tStart) : null,
        tokens: count || null,
      };
      if (bindLiveDom()) {
        if (trace) {
          const summary = trace.previousElementSibling;
          if (summary && summary.dataset.wzManaged === "1") {
            const t = summary.querySelector("time");
            if (t && Number.isFinite(asstMsg.metrics.thinkMs)) t.textContent = elapsed(asstMsg.metrics.thinkMs);
          } else if (summary) {
            summary.textContent = thoughtLabel(asstMsg.metrics.thinkMs);
          }
        }
        metricsSlot.innerHTML = buildMetricsHtml(asstMsg.metrics);
        $("liveSpeedReadout").textContent = speed ? speed + " tok/s" : "";
      }
      sess.updatedAt = Date.now();
      run?.finish(outcome);
      saveState();
      syncContinueButton();
      renderSessionList();
      if (localNative) void pollTelemetry();
    }
  }

  function drawOscilloscope(canvasId, seriesA, seriesB, maxValHint, unitLabel, byRequest = false) {
    const canvas = $(canvasId);
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const width = Math.max(1, Math.round(canvas.clientWidth*2));
    if(canvas.width!==width)canvas.width=width;
    const W = canvas.width;
    const H = canvas.height;

    ctx.clearRect(0, 0, W, H);

    // Subtle pixel grid
    ctx.strokeStyle = "rgba(128,128,128,.13)";
    ctx.lineWidth = 1;
    for (let y = 46; y < H; y += 34) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(W, y);
      ctx.stroke();
    }
    for (let x = 40; x < W; x += 60) {
      ctx.beginPath();
      ctx.moveTo(x, 46);
      ctx.lineTo(x, H);
      ctx.stroke();
    }

    if (!seriesA?.length) return;
    const arrA = seriesA;
    const peakA = Math.max(...arrA, 0);
    const peakB = Array.isArray(seriesB) && seriesB.length ? Math.max(...seriesB, 1) : 0;
    const ceil = Math.max(maxValHint || 100, peakA * 1.12, peakB * 1.12);

    function plotLine(arr, stroke, fillRgba) {
      if (!arr || arr.length === 0) return;
      const pts = arr.length === 1 ? [arr[0], arr[0]] : arr;
      const slots = byRequest ? pts.length : 60;
      const stepX = (W - 16) / (slots - 1);
      const x0 = 8 + (slots-pts.length)*stepX;

      ctx.beginPath();
      pts.forEach((v, idx) => {
        const x = x0 + idx * stepX;
        const y = H - 12 - (Math.min(ceil, Math.max(0, v)) / ceil) * (H - 58);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 3;
      ctx.stroke();

      if (fillRgba) {
        ctx.lineTo(W-8,H-10);
        ctx.lineTo(x0,H-10);
        ctx.closePath();
        ctx.fillStyle = fillRgba;
        ctx.fill();
      }
    }

    if (seriesB && seriesB.length) {
      plotLine(seriesB, "rgba(130,130,130,.65)", null);
    }
    const style = getComputedStyle(canvas);
    const glow = ctx.createLinearGradient(0,35,0,H);
    glow.addColorStop(0,style.getPropertyValue("--plot-shade").trim());
    glow.addColorStop(1,"transparent");
    plotLine(arrA,style.getPropertyValue("--accent").trim(),glow);

    ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue("--sub");
    ctx.font = (W < 550 ? 21 : 24)+"px Segoe UI, sans-serif";
    const caption = byRequest
      ? `Last ${Math.round(arrA.at(-1)).toLocaleString("en-US")}    ·    Peak ${Math.round(peakA).toLocaleString("en-US")} ${unitLabel}`
      : `Now ${arrA.at(-1).toFixed(1)} ${unitLabel}    ·    Peak ${peakA.toFixed(1)} ${unitLabel}`;
    ctx.fillText(caption,8,29,Math.max(1,W-16));
  }

  // Completed request timings use only the input actually processed by the engine.
  function prefillRate(row) {
    if (!(row?.prompt_ms > 0)) return null;
    const tokens = row.prompt_read ?? (row.prompt_tokens - row.reused);
    return tokens > 0 ? 1000 * tokens / row.prompt_ms : null;
  }

  function usedContext(data,current) {
    const used=data?.hypercore?.context_used;
    const output=current?.generated ?? current?.output_tokens ?? 0;
    const prompt=current?.prompt_total ?? current?.prompt_tokens ?? 0;
    if(current?.state==="reading")return used ?? current.prompt_read ?? 0;
    // model_state is sampled after the native counters, so it can be a window ahead.
    if(current?.state==="generating")return Math.max(used ?? 0,prompt+output);
    return used ?? prompt+output;
  }
  function paintChatState(data) {
    const live=data?.model_state || {};
    const local=isLocalWizzaBase(state.settings.baseUrl);
    const reading=live.state==="reading", generating=live.state==="generating";
    const active=reading || generating;
    const idle=live.state==="idle";
    const recent=live.requests?.[0];
    const last=idle && recent?.gen===live.gen ? recent : null;
    const ref=active ? live : last;
    const fmt=n=>n==null ? "—" : Number(n).toLocaleString("en-US");
    const set=(id,value)=>{if ($(id).textContent!==value) $(id).textContent=value;};
    let phase=!data ? "Offline" : reading ? "Prefill" : generating ?
       ({thinking:"Thinking",answering:"Answering",tool:"Tool call"}[live.phase] || "Generating") :
       idle ? (live.queued ? "Queued" : "Idle") : data.status==="loading" ? "Loading" : live.state ? "Unloaded" : "Syncing";
    if(!local) phase=state.isStreaming ? "Generating" : providerName(state.settings.baseUrl);
    const streamingContent=state.isStreaming && ["Thinking","Answering","Writing code"].includes(state.chatPhase);
    if(streamingContent || (state.isStreaming && !active && state.chatPhase)) phase=state.chatPhase;
    const busy=state.isStreaming || (local && active);
    const rate=reading && !streamingContent ? live.prefill_tok_s_mean : live.tok_s;
    const status=$("modelStateButton");
    status.dataset.mode=busy ? "busy" : local && idle ? "ready" : "inactive";
    set("chatPhase",phase);
    set("chatRate",local && active && rate>0 ? (reading?fmt(Math.round(rate)):rate.toFixed(1))+" tok/s" : "");
    set("stateProvider",local ? "Local" : providerName(state.settings.baseUrl));
    set("stateSummary",!local ? "Live metrics are available for the local Wizza engine." :
      phase+(idle && last && !busy ? " · Last request" : active && live.elapsed_s!=null ? " · "+elapsed(live.elapsed_s*1000) : ""));
    $("stateStats").hidden=!local || !(active || idle);
    $("openPerformance").hidden=!local;
    if($("stateStats").hidden)return;
    const output=ref?.generated ?? ref?.output_tokens ?? 0;
    const used=usedContext(data,ref);
    const limit=data?.max_context;
    set("stateContext",fmt(used)+" / "+fmt(limit));
    $("stateFill").style.width=(limit?Math.min(100,used*100/limit):0)+"%";
    const pp=active ? live.prefill_tok_s_mean : prefillRate(last);
    const dec=generating ? live.tok_s : last?.decode_tok_s;
    set("statePrefill",pp>0 ? fmt(Math.round(pp))+" tok/s" : "—");
    set("stateDecode",dec>0 ? dec.toFixed(1)+" tok/s" : "—");
    set("stateOutput",fmt(output));
    set("stateQueued",fmt(live.queued||0));
  }

  function paintCpuDraft(data) {
    const sys = data?.system || {}, hc = data?.hypercore || {};
    const validPct = n => Number.isFinite(n) && n >= 0 && n <= 100;
    const percent = n => validPct(n) ? n.toFixed(1) + "%" : "—";
    const cpu = sys.cpu_pct ?? sys.cpu_util_pct;
    $("cpuLoad").textContent = percent(cpu);
    $("hudCpuText").textContent = percent(cpu) +
      (validPct(cpu) && sys.cpu_threads > 0 ? " (" + sys.cpu_threads + "T)" : "");
    updateSegmentedBar("barCpu", validPct(cpu) ? cpu : 0);

    // Live native counters are request-scoped, even if the previous summary is still present.
    const last = hc.last_draft_offered != null || hc.last_draft_accept_pct != null;
    const native = !!(hc.native_nemo || hc.native_qwen4 || hc.native_muse);
    const direct = native && hc.draft_enabled === false;
    const offered = native ? hc.draft_offered : last ? hc.last_draft_offered : hc.total_drafts_offered;
    const accepted = native ? hc.draft_accepted : last ? hc.last_draft_accepted : hc.total_drafts_accepted;
    const reported = native ? null : last ? hc.last_draft_accept_pct : hc.total_draft_accept_pct ?? hc.draft_accept_pct;
    const counts = Number.isInteger(offered) && offered > 0 &&
      Number.isInteger(accepted) && accepted >= 0 && accepted <= offered;
    const rate = counts ? (validPct(reported) ? reported : 100 * accepted / offered)
      : offered == null && validPct(reported) ? reported : null;
    const busy = native && ["reading","generating"].includes(data?.model_state?.state);
    const scope = busy ? "Current request" : last ? "Last request" : "Since load";
    const detail = direct ? "Direct generation · no draft model" : busy && !counts ? "Waiting for draft verification" : offered === 0 ? (hc.requests_total === 0 ? "No completed requests" : "No drafts offered")
      : validPct(rate) ? scope : "Unavailable";
    $("xrDraftPct").textContent = $("hudDraftText").textContent = direct ? "Off · Direct" : native && !counts ? "Waiting" : percent(rate);
    const source = hc.dflash2_loaded != null ? hc.drafter : "";
    $("xrDraftScope").textContent = source ? source + " · " + detail : detail;
    $("xrDraftCounts").hidden = !counts;
    $("xrDraftAcc").textContent = counts ? accepted : "";
    $("xrDraftOff").textContent = counts ? offered : "";
    $("hudDraftText").parentElement.title = [source, counts
      ? scope + " · " + accepted + " of " + offered + " drafts accepted" : detail, hc.draft_reason].filter(Boolean).join(" · ");
    updateSegmentedBar("barDraft", rate);
  }

  function paintMonitor(data) {
    paintCpuDraft(data);
    paintChatState(data);
    if(state.activeView!=="xray" && !$("telemetryRail").open)return;
    const live = data?.model_state || {};
    const gpu = data?.gpu || {}, sys = data?.system || {};
    const rows = live.requests || [], recent = rows[0];
    const reading = live.state === "reading", writing = live.state === "generating";
    const active = reading || writing;
    const num = n => n == null ? "–" : Number(n).toLocaleString("en-US");
    const fmt = n => n == null ? "–" : Number(n).toFixed(1);
    const sec = n => n == null ? "–" : n < 1 ? Math.round(n*1000)+" ms" : fmt(n)+" s";
    const set = (id,v) => {if ($(id).textContent !== String(v)) $(id).textContent=v;};
    const bar = (id,n,d) => $(id).style.width = (d ? Math.min(100,Math.max(0,n/d*100)) : 0)+"%";
    const idle = live.state === "idle";
    const phase = reading ? "Reading" : writing ? ({thinking:"Thinking",answering:"Answering",tool:"Tool call"}[live.phase] || "Generating")
      : !data ? "Offline" : !live.state ? "Syncing" : !idle ? (data.status === "loading" ? "Loading" : "Unloaded") : live.queued ? "Queued" : "Idle";
    set("localMonitor",data ? "Wizza native  ·  "+data.model+"  ·  "+(isLocalWizzaBase(state.settings.baseUrl) ? "Studio and API" : "Monitoring Wizza only") : "Local engine offline");
    set("phasePill",phase);
    $("phasePill").dataset.mode = active ? "active" : idle ? "idle" : "";
    set("modelQueue", live.state ? num(live.queued)+" queued" + (active ? "  ·  "+sec(live.elapsed_s) : "") : "");
    const ref = active ? live : idle && recent && recent.gen === live.gen ? recent : null;
    const panel = $("phaseReadout");
    panel.hidden = !ref || ref.thinking_tokens == null;
    panel.dataset.active = writing ? live.phase : "";
    const rate = n => n == null ? "–" : fmt(n)+" tok/s";
    set("thinkingRate", rate(ref?.thinking_tok_s));
    set("answerRate", rate(ref?.answer_tok_s));
    const tokenLabel = n => num(n)+" token"+(n===1 ? "" : "s");
    set("thinkingCount", ref?.thinking_tokens ? tokenLabel(ref.thinking_tokens) :
        active && live.phase==="thinking" ? "Starting" : "No thinking");
    set("answerCount", ref?.answer_tokens ? tokenLabel(ref.answer_tokens) : active ? "Waiting" : "No answer");
    set("answerDelay", sec(ref?.first_answer_s));
    set("answerHint", ref?.first_answer_s != null ? "From request start" : active ? "Pending" : "Not reached");
    const input = ref?.prompt_tokens || 0, reused = Math.min(input,ref?.reused || 0);
    const output = ref?.generated ?? ref?.output_tokens ?? 0;
    const done = Math.max(reused,live.prompt_read||0);
    const total = live.prompt_total || input;
    set("stageLine",reading ? "Processing input" : writing ? num(output)+" tokens generated" :
      idle ? "Ready for requests" : data ? "Waiting for the model" : "Engine disconnected");
    set("stageDetail",reading ? num(done)+" / "+num(total)+" tokens" : writing ? "Limit "+num(live.max_tokens)+" tokens" : idle ? "Waiting for input" : "");
    bar("stageProgress",reading ? done : writing ? output : 0,reading ? total : live.max_tokens);
    $("stageProgress").parentElement.hidden = !active;
    const limit = data?.max_context;
    set("ctxLabel",active ? "Context" : ref ? "Last request context" : "Context capacity");
    set("ctxCount",!limit ? "–" : (ref ? fmt((input+output)*100/limit)+"%  ·  "+num(input+output)+" / " : "")+num(limit)+" tokens");
    for(const [id,n] of [["ctxReuse",reused],["ctxInput",input-reused],["ctxOut",output]])bar(id,n,limit);
    set("reuseCount",num(reused)+" reused");
    set("newCount",num(input-reused)+" new input");
    set("outCount",num(output)+" output");
    set("kvCount",data?.hypercore?.kv_cells_active && (idle||active) ? "KV allocated  "+num(data.hypercore.kv_cells_active) : "");
    const free = gpu.available ? Math.max(0,Math.round(gpu.vram_total_mib-gpu.vram_used_mib)) : null;
    const warning = [];
    if((live.no_progress_s||0)>=15)warning.push("No progress reported for "+Math.floor(live.no_progress_s)+" s. Check GPU activity and the engine log.");
    if(free!=null && free<512)warning.push("Low VRAM. Close other GPU apps to reduce the risk of paging.");
    if(ref && input+output > limit*.85)warning.push("Context above 85%. Consider summarizing before the next request.");
    if(recent?.finish === "error") warning.push("Last request failed. Check the engine log.");
    if(recent?.reasoning_recoveries)warning.push("Repeated thinking detected on the last request. Recovery triggered.");
    $("pressure").hidden=!warning.length;
    set("pressure",warning.join(" "));
    const last = recent?.gen === live.gen ? recent : null;
    const speed = active ? live.prefill_tok_s_mean : idle ? prefillRate(last) : null;
    const formatPrefill = v => v > 0 ? num(Math.round(v)) : "–";
    set("prefillLabel",idle && last ? "Last prefill" : "Prefill");
    set("prefillRate",speed > 0 ? formatPrefill(speed)+" tok/s" : "–");
    const readCount = reading ? Math.max(0, done-reused) : input-reused;
    set("prefillHint",active ? num(readCount)+" new tokens" :
      idle && last && last.prompt_ms != null ? sec(last.prompt_ms/1000)+" · "+num(last.prompt_read ?? readCount)+" new" : "");
    set("firstToken",sec(last?.first_engine_token_s));
    set("liveRate",writing && live.tok_s != null ? fmt(live.tok_s)+" tok/s" : idle ? "0 tok/s" : "–");
    set("rateHint",writing ? num(output)+" generated" : reading ? "Waiting for prefill" :
      idle && last?.decode_tok_s != null ? "Last "+fmt(last.decode_tok_s)+" tok/s" : "");
    set("memoryFree",free==null ? "–" : num(free)+" MiB");
    set("memoryHint",gpu.available ? fmt(gpu.vram_used_mib/1024)+" / "+fmt(gpu.vram_total_mib/1024)+" GiB used" : "");
    set("gpuLoad",gpu.available ? gpu.util_pct+"%" : "–");
    set("gpuHint",gpu.available ? gpu.temp_c+" °C  ·  "+Math.round(gpu.power_w)+" W" : "");
    set("cpuHint",sys.ram_total_gib ? fmt(sys.ram_used_gib)+" / "+fmt(sys.ram_total_gib)+" GiB RAM" : "");
    const body = $("requestRows"), fingerprint = JSON.stringify(rows);
    if (body.dataset.rows!==fingerprint) {
      body.dataset.rows=fingerprint;
      body.replaceChildren();
      if(!rows.length) {
        const cell=body.insertRow().insertCell();cell.colSpan=11;
        cell.textContent=data ? "No completed requests yet" : "Waiting for connection";
      }
      for (const r of rows) {
        const row=body.insertRow();
        const result = ({length:"Token limit",stop:"Complete",cancel:"Cancelled",error:"Failed",tool_calls:"Tool call"})[r.finish] || r.finish;
        const values=[typeof r.time==="string" ? r.time : new Date(r.time*1000).toLocaleTimeString("en-GB"),result + (r.reasoning_recoveries ? " · Recovery" : ""),
          num(r.prompt_total ?? r.prompt_tokens),num(r.reused),formatPrefill(prefillRate(r)),num(r.output_tokens),sec(r.first_engine_token_s),fmt(r.decode_tok_s),fmt(r.thinking_tok_s),fmt(r.answer_tok_s),sec(r.duration_s)];
        values.forEach(value => row.insertCell().textContent=value);
        if (r.finish==="error")row.cells[1].classList.add("failed");
      }
      labelRows(body.closest(".activity"));
    }
    $("modelCard").classList.toggle("stale",!data);
    const history = data?.hypercore?.prefill_history || [];
    set("prefillWindow",history.length ? history.length+" recorded" : "No samples");
    drawOscilloscope("chartPrefill",history,null,100,"tok/s",true);
    drawOscilloscope("chartDecode",data?.model_state?.state ? gpu.series?.decode : [],null,100,"tok/s");
    drawOscilloscope("chartGpu",gpu.series?.util,gpu.series?.vram_pct,100,"%");
  }

  let timer, inFlight;
  function queuePoll() {
    clearTimeout(timer);
    const live = state.isStreaming || ["reading","generating"].includes(state.telemetry?.model_state?.state);
    if (!document.hidden) timer = setTimeout(pollTelemetry,
      live && ($("telemetryRail").open || state.activeView === "xray") ? 250 :
      state.activeView === "xray" || (state.activeView==="chat" && (state.isStreaming || $("chatModelState").matches(":popover-open"))) ? 500 :
        state.activeView==="chat" || $("telemetryRail").open ? 1200 : 6000);
  }
  function pollTelemetry() {
    if (!inFlight) inFlight = fetchTelemetry().finally(() => {
      inFlight = null;
      queuePoll();
    });
    return inFlight;
  }
  // A running gateway from before the telemetry update can serve the new UI
  // without unloading its model. Read only on changes to the six visible rows.
  let timingKey, timings;
  async function fillLegacyTimings(rows) {
    if (!rows?.length || "prompt_ms" in rows[0]) return;
    const key = JSON.stringify(rows.map(r => [r.gen,r.time,r.prompt_tokens]));
    if (timingKey !== key) {
      const resp = await fetch("/metrics",{cache:"no-store",signal:AbortSignal.timeout(1200)});
      if (!resp.ok) return;
      const {requests} = await resp.json();
      timings = rows.map(r => {
        const m = requests.find(x => x.time === r.time && x.gen === r.gen && x.prompt_tokens === r.prompt_tokens);
        return m && {prompt_ms:m.prompt_ms,prompt_read:m.prompt_read};
      });
      timingKey = key;
    }
    rows.forEach((r,i) => Object.assign(r,timings[i]));
  }
  function updateOutputHint() {
    const local = isLocalWizzaBase(state.settings.baseUrl);
    const limit = state.telemetry?.max_context;
    const input = $("rngMaxTok");
    input.placeholder = local
      ? "Auto"
      : "Provider default";
    input.title = local
      ? "Leave blank to use the remaining context after the prompt."
      : "Leave blank to use the provider default.";
  }

  async function fetchTelemetry() {
    try {
      const resp = await fetch("/api/wizza/telemetry" + (state.activeView === "xray" ? "" : "?compact=1"), { cache: "no-store", signal: AbortSignal.timeout(4500) });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      if (state.activeView === "xray") {
        try { await fillLegacyTimings(data.model_state?.requests); }
        catch { /* Keep live telemetry available when optional timings are missing. */ }
      }
      const modelChanged = data.model && state.telemetry?.model !== data.model;
      state.telemetry = data;
      updateOutputHint();
      if (modelChanged && isLocalWizzaBase(state.settings.baseUrl)) {
        const id = state.settings.model;
        // Follow the local engine across restarts, preserving custom API aliases.
        if (id !== data.model && (!id || /^wizza\//i.test(id))) {
          state.settings.model = data.model;
          if ($("cfgModel")) $("cfgModel").value = data.model;
          saveState();
        }
        syncNativeControl();
        refreshEndpointUiAndSnippets();
      } else applyTelemetryToUi(data);
      return data;
    } catch (_) {
      state.telemetry=null;
      if (state.activeView === "api") renderAbout();
      updateOutputHint();
      paintMonitor(null);
      const badge = $("statusBadge");
      const txt = $("statusText");
      if (badge && txt) {
        badge.classList.remove("online");
        txt.textContent = isLocalWizzaBase(state.settings.baseUrl) ? "Offline" : providerName(state.settings.baseUrl);
      }
      return null;
    }
  }

  function applyTelemetryToUi(data) {
    if (!data) return;
    const gpu = data.gpu || {};
    const sys = data.system || {};
    const hc = data.hypercore || {};

    // Status pill
    const badge = $("statusBadge");
    const stTxt = $("statusText");
    if (badge && stTxt) {
      const local = isLocalWizzaBase(state.settings.baseUrl);
      badge.classList.toggle("online", local && data.status === "online");
      stTxt.textContent = !local ? providerName(state.settings.baseUrl) : data.status === "online" ? "Local" : "Loading";
    }

    // Right Telemetry Rail
    const vramUsed = gpu.vram_used_mib;
    const vramTot = gpu.vram_total_mib;
    const hasVram = gpu.available && vramTot > 0 && Number.isFinite(vramUsed);
    const vramPct = hasVram ? (vramUsed / vramTot) * 100 : 0;
    $("gpuName").textContent = (gpu.name || "Local GPU").replace(/NVIDIA GeForce /i, "");
    $("gpuTemp").textContent = gpu.temp_c ? gpu.temp_c + "°C" : "";
    $("gpuMemory").textContent = hasVram ? (vramUsed/1024).toFixed(1) + " / " + (vramTot/1024).toFixed(1) + " GiB" : "Unavailable";
    updateSegmentedBar("gpuFill", vramPct);
    if ($("hudVramText")) $("hudVramText").textContent = hasVram ? `${Math.round(vramUsed)} / ${Math.round(vramTot)} MiB` : "Unavailable";
    updateSegmentedBar("barVram", vramPct, 92);

    const gpuUtil = gpu.util_pct || 0;
    if ($("hudGpuText")) {
      $("hudGpuText").textContent = `${gpuUtil}% • ${gpu.temp_c || "--"}°C • ${Math.round(gpu.power_w || 0)}W`;
    }
    updateSegmentedBar("barGpu", gpuUtil, 90);

    const num = n => Number(n).toLocaleString("en-US");
    const lookups = hc.expert_cache_lookups;
    const counted = Number.isFinite(lookups) && Number.isFinite(hc.expert_cache_hits);
    const hitMeasured = counted ? lookups > 0 : hc.expert_hit_rate_pct > 0;
    const hitPct = counted ? (lookups > 0 ? 100 * hc.expert_cache_hits / lookups : 0) : hc.expert_hit_rate_pct || 0;
    if ($("hudHitText")) {
      $("hudHitText").textContent = hitMeasured ? hitPct.toFixed(1)+"%" : hc.native_nemo || hc.native_qwen4 ? "Waiting" : hc.native_muse ? "—" : "READY";
      $("hudHitText").title = hc.expert_cache_lookups ? num(hc.expert_cache_hits)+" hits / "+num(hc.expert_cache_lookups)+" lookups" : "";
    }
    updateSegmentedBar("barHit", hitPct, 101);

    const ramUsed = sys.ram_used_gib || 0;
    const ramTot = sys.ram_total_gib || 63.2;
    if ($("hudRamText")) $("hudRamText").textContent = `${ramUsed.toFixed(1)} / ${ramTot.toFixed(1)} GiB`;
    updateSegmentedBar("barRam", sys.ram_util_pct || (ramUsed / ramTot) * 100, 90);

    const modelState = data.model_state || {};
    const current = ["reading", "generating"].includes(modelState.state) ? modelState : modelState.requests?.[0];
    const usedTokens = usedContext(data,current);
    const capacity = data.max_context || hc.kv_cells_max;
    if ($("hudKvText")) {
      $("hudKvText").textContent = capacity ? num(usedTokens)+" / "+num(capacity) : "—";
      $("hudKvText").title = capacity ? (100*usedTokens/capacity).toFixed(1)+"% used · "+num(Math.max(0,capacity-usedTokens))+" tokens remaining" : "";
    }
    updateSegmentedBar("barKv", capacity ? 100*usedTokens/capacity : 0, 95);

    $("hudTpsBadge").textContent = data.model_state?.tok_s != null ? data.model_state.tok_s.toFixed(1)+" tok/s" : (data.model_state?.state || "—");
    if (state.activeView === "api") { syncAliases(data); renderAbout(); }
    paintMonitor(data);
    if (state.activeView !== "xray") return;
    // X-Ray View KPIs
    if ($("xrPeakTps")) $("xrPeakTps").textContent = hc.peak_decode_tok_s > 0 ? hc.peak_decode_tok_s.toFixed(1) : "--";
    if ($("xrLastTps")) $("xrLastTps").textContent = hc.last_decode_tok_s > 0 ? hc.last_decode_tok_s.toFixed(1) : "--";
    if ($("xrMedTps")) $("xrMedTps").textContent = hc.median_decode_tok_s > 0 ? hc.median_decode_tok_s.toFixed(1) : "--";
    if ($("xrPrefillTps")) $("xrPrefillTps").textContent = hc.last_prefill_tok_s > 0 ? Math.round(hc.last_prefill_tok_s) : "--";
    if ($("xrPeakPrefill")) $("xrPeakPrefill").textContent = hc.peak_prefill_tok_s > 0 ? Math.round(hc.peak_prefill_tok_s) : "--";
    if ($("xrHitPct")) $("xrHitPct").textContent = hitMeasured ? hitPct.toFixed(1) : "--";
    if ($("xrSlots")) $("xrSlots").textContent = (hc.expert_slots_active || 0).toLocaleString();
    if ($("xrCacheGib")) $("xrCacheGib").textContent = (hc.expert_cache_gib || 0).toFixed(2);
    const dense = !!hc.native_muse && Number.isInteger(hc.resident_layers) && !!hc.layer_types?.length;
    $("xrExpertStats").hidden=dense;
    $("xrDenseStats").hidden=!dense;
    if(dense){
      $("xrResident").textContent=hc.resident_layers+" / "+hc.layer_types.length;
      $("xrSpill").textContent=hc.spilled_layers ? hc.spilled_layers+" spilled to host" : "All layers on GPU";
    }
    renderLayers(hc);
    renderEngineLog(hc,data.model);
  }

  // Reuse the actual column names when rows stack on a small screen.
  function labelRows(root) {
    root.querySelectorAll("table").forEach(table => {
      const names = Array.from(table.querySelectorAll("thead th"), th => th.textContent);
      table.querySelectorAll("tbody tr").forEach(row => {
        Array.from(row.cells).forEach((cell,i) => {
          if(cell.colSpan === 1 && names[i]) cell.dataset.label=names[i];
        });
      });
    });
  }

  // ---------------- OpenAI Base URL & Developer Snippets ----------------
  let desktopAbout;
  document.addEventListener("wizza:about", e => {
    desktopAbout = e.detail;
    renderAbout();
  });

  function renderAbout() {
    const base = normalizeBaseUrl(state.settings.baseUrl);
    const local = isLocalWizzaBase(base), pc = desktopAbout;
    const t = local && (!pc || pc.status === "online") ? state.telemetry : null;
    const hw = pc?.hardware || {}, tune = t?.autotune || {};
    const gib = n => n > 0 ? Number(n).toLocaleString("en-US", {maximumFractionDigits:1}) + " GiB" : "";
    const show = (id, value) => { $(id).textContent = value || "—"; };
    show("aboutGpu", t?.gpu?.name || tune.gpu_name || hw.gpu_name);
    show("aboutVram", gib(t?.gpu?.vram_total_mib / 1024 || tune.vram_total_gib || hw.vram_total_gib));
    const threads = hw.logical_cores || tune.logical_cores || navigator.hardwareConcurrency;
    const cpu = (hw.cpu_brand || tune.cpu_brand || "").replace(/ \d+-Core Processor$/i, "");
    show("aboutCpu", [cpu, threads && threads + " threads"].filter(Boolean).join(" · "));
    show("aboutRam", gib(t?.system?.ram_total_gib || tune.ram_total_gib || hw.ram_total_gib));
    const model = (local && (t?.model || pc?.live || pc?.model?.ident)) || state.settings.model.trim() || WIZZA_ID;
    show("aboutModel", local ? (pc?.live && pc.live !== pc.model?.ident ? localModelTitle(model) : pc?.title || localModelTitle(model)) : model);
    const engine = pc?.model?.backend === "hypercore" ? "HyperCore" : pc?.model?.backend === "muse_native" ? "Muse Native v2" : "Wizza";
    show("aboutEngine", local ? (t?.engine?.split(" (")[0] || engine + " · " + (pc?.status || "Offline")) : providerName(base));
    const ctx = t?.hypercore?.kv_cells_active || t?.max_context;
    const tokens = n => Number(n).toLocaleString("en-US");
    show("aboutContext", ctx && (ctx < t.max_context ? tokens(ctx) + " allocated / " + tokens(t.max_context) : tokens(ctx) + " tokens"));
    show("aboutKv", tune.plan?.kv || t?.hypercore?.kv_type);
    $("aboutAnthropicRow").hidden = !local;
    show("apiAnthropic", local ? base.replace(/\/v1\/?$/, "") : "");
    show("apiModelIdText", model);
  }

  function refreshEndpointUiAndSnippets() {
    const base = normalizeBaseUrl(state.settings.baseUrl);
    const model = state.settings.model.trim() || WIZZA_ID;
    const isLocal = isLocalWizzaBase(base);


    $("modelName").textContent = isLocal ? localModelTitle(state.telemetry?.model || model) : model;
    $("selectModel").title = model;
    $("chatInput").placeholder = isLocal ? "Ask Wizza anything…" : "Send a message…";
    $("privacy").textContent = isLocal ? "Local inference · Chats saved in this browser" : isOllama(base) ? "Ollama · " + base : "External API · Messages sent to " + base;
    syncAliases(state.telemetry);
    if (state.telemetry) applyTelemetryToUi(state.telemetry);
    else paintChatState(null);
    if (!isLocal) {
      $("statusText").textContent = providerName(base);
      $("statusBadge").classList.remove("online");
    }
    if ($("apiBaseUrlText")) $("apiBaseUrlText").textContent = base;
    if ($("endpointModeTag")) {
      $("endpointModeTag").textContent = providerName(base);
    }

    renderAbout();
  }

  async function testOpenAiEndpointPing() {
    const out = $("apiPingOutput");
    const btn = $("btnTestOpenAiPing");
    if (!out) return;
    out.hidden = false;
    const base = normalizeBaseUrl(state.settings.baseUrl);
    const model = state.settings.model.trim() || WIZZA_ID;
    const key = (state.settings.apiKey || "").trim() || "wizza-local";

    if (btn) btn.setAttribute("disabled", "true");
    out.textContent = `[1/2] Probing GET ${base}/models ...\n`;

    try {
      const t0 = performance.now();
      const headers = {
        "Content-Type": "application/json",
        Authorization: `Bearer ${key}`,
      };
      const mResp = await fetch(`${base}/models`, { headers });
      const mJson = await mResp.json();
      if (!mResp.ok || !Array.isArray(mJson.data)) throw Error("Models request failed (" + mResp.status + ")");
      const mMs = Math.round(performance.now() - t0);
      const count = Array.isArray(mJson.data) ? mJson.data.length : 0;
      out.textContent += `  -> HTTP ${mResp.status} OK (${mMs} ms) • ${count} model IDs exposed\n`;

      out.textContent += `[2/2] Testing POST ${base}/chat/completions (17 * 23 sanity check) ...\n`;
      const t1 = performance.now();
      const cBody = {
        model,
        messages: [{ role: "user", content: "What is 17 * 23? Reply with the exact integer only." }],
        max_tokens: 24,
        temperature: 0,
        stream: false,
      };
      if (isLocalWizzaBase(base)) {
        cBody.chat_template_kwargs = { enable_thinking: false, reasoning_effort: "off" };
      }
      const cResp = await fetch(`${base}/chat/completions`, {
        method: "POST",
        headers,
        body: JSON.stringify(cBody),
      });
      const cJson = await cResp.json();
      const cMs = Math.round(performance.now() - t1);
      const reply = ((cJson.choices && cJson.choices[0]?.message?.content) || "").trim();
      if (!cResp.ok || !/\b391\b/.test(reply)) throw Error("Generation check failed (" + cResp.status + ")");
      const usage = cJson.usage || {};
      out.textContent +=
        `  -> HTTP ${cResp.status} OK (${cMs} ms) • Reply: "${reply}" • ` +
        `Tokens: prompt=${usage.prompt_tokens || "?"}, completion=${usage.completion_tokens || "?"}\n` +
        `OPENAI /v1 COMPATIBILITY VERIFIED.`;
      showToast("OPENAI /v1 PING VERIFIED");
    } catch (err) {
      out.textContent += `  -> ERROR: ${err.message}`;
    } finally {
      if (btn) btn.removeAttribute("disabled");
    }
  }

  // ---------------- View Navigation & Event Wiring ----------------
  function switchView(viewName) {
    const changed = state.activeView !== viewName;
    state.activeView = viewName;
    if (narrow.matches) sidebar(true);
    $("modelStateButton").hidden=viewName!=="chat";
    if(viewName!=="chat")$("chatModelState").hidePopover();
    if (viewName === "xray" || viewName === "chat") void pollTelemetry();
    if (viewName === "api") refreshEndpointUiAndSnippets();
    $("options").hidden = viewName !== "chat";
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === viewName);
      if(btn.dataset.view === viewName)btn.setAttribute("aria-current","page");
      else btn.removeAttribute("aria-current");
    });
    document.querySelectorAll(".view-pane").forEach((pane) => {
      pane.classList.toggle("active", pane.id === `view-${viewName}`);
    });
    if (changed && viewName === "chat") {
      if (state.isStreaming) state.reattachStream?.();
      scrollToBottom(false);
    }
  }

  function autoResizeInput() {
    const el = $("chatInput");
    if (!el) return;
    el.style.height = "auto";
    const height = Math.min(200,Math.max(60,innerHeight * .25),el.scrollHeight);
    el.style.height = height + "px";
    el.style.overflowY = el.scrollHeight > el.clientHeight + 1 ? "auto" : "hidden";
  }

  function exportCurrentChatMarkdown() {
    const sess = getActiveSession();
    if (!sess || !sess.messages.length) {
      showToast("No messages to export");
      return;
    }
    const lines = [
      `# ${sess.title}`,
      `> Exported from **Wizza Engine v2.5.22 (HyperCore)** • Model: \`${state.settings.model}\` • Endpoint: \`${normalizeBaseUrl(state.settings.baseUrl)}\``,
      "",
    ];
    sess.messages.forEach((m) => {
      lines.push(`## ${m.role === "user" ? "Operator" : "Wizza HyperCore"}`);
      if (m.think) {
        lines.push("<details><summary>Reasoning Trace</summary>\n\n" + m.think + "\n\n</details>\n");
      }
      lines.push(m.content || "");
      for (const file of m.run?.files || []) {
        const fence = "`".repeat(Math.max(3, ...(file.content.match(/`+/g) || []).map(s => s.length + 1)));
        lines.push("", "### " + file.name, fence + file.name.split(".").pop(), file.content, fence);
      }
      if (Number.isFinite(m.metrics?.totalMs)) {
        const thought = m.think ? thoughtLabel(m.metrics.thinkMs) + " · " : "";
        lines.push("*" + thought + totalLabel(m.metrics) + "*");
      }
      if (m.metrics?.tps) {
        lines.push(`\n*Speed: ${m.metrics.tps} tok/s | TTFT: ${m.metrics.ttftMs} ms | Tokens: ${m.metrics.tokens}*`);
      }
      lines.push("\n---\n");
    });
    const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${sess.title.toLowerCase().replace(/[^a-z0-9_-]+/g, "-") || "wizza-chat"}.md`;
    a.click();
    URL.revokeObjectURL(url);
    showToast("EXPORTED MARKDOWN");
  }

  function bindEvents() {
    // View tabs
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });

    initStudio();

    // Topbar Base URL quick copy
    $("btnCopyBaseUrl")?.addEventListener("click", () => {
      copyText(normalizeBaseUrl(state.settings.baseUrl), "OPENAI BASE URL COPIED");
    });

    // Sessions
    $("btnNewChat")?.addEventListener("click", () => {
      $("sessionSearch").value = "";
      if (getActiveSession().messages.length || draftTitle(getActiveSession())) createNewSession(true);
      else { switchView("chat"); renderSessionList(); $("chatInput").focus(); }
    });
    $("sessionSearch")?.addEventListener("input", () => renderSessionList());

    // Endpoint & Sampling inputs
    let pendingSave;
    const saveSoon = () => {
      clearTimeout(pendingSave);
      pendingSave = setTimeout(() => { pendingSave = 0; saveState(); }, 200);
    };
    window.addEventListener("pagehide", () => { if (pendingSave) saveState(); });
    const syncSettingsToDom = () => {
      if ($("cfgBaseUrl")) $("cfgBaseUrl").value = state.settings.baseUrl;
      if ($("cfgApiKey")) $("cfgApiKey").value = state.settings.apiKey;
      if ($("cfgModel")) $("cfgModel").value = state.settings.model;
      const local = isLocalWizzaBase(state.settings.baseUrl);
      for (const {id,output,key,value,disabled,position} of samplingValues(state.settings, local)) {
        const input = $(id);
        input.value = position;
        input.style.setProperty("--fill", (input.valueAsNumber - input.min) * 100 / (input.max - input.min) + "%");
        input.disabled = disabled;
        input.toggleAttribute("data-auto", value == null);
        const label = disabled ? "Off" : value == null ? "Auto" : Number(value).toFixed(key === "topK" ? 0 : 2);
        input.setAttribute("aria-valuetext", label);
        $(output).textContent = label;
        $(output).toggleAttribute("data-muted", disabled || value == null);
      }
      $("rngMaxTok").value = state.settings.maxTokens;
      updateOutputHint();
      $("cfgSeed").value = state.settings.seed;
      syncNativeControl();
      const source = samplingSource(state.settings, local);
      window.wizzaUI?.refreshSamplingFields?.(source);
      $("samplingInfo").textContent = source.temp === 0
        ? "Greedy decoding · Top P and Top K are off."
        : source !== state.settings ? source.label + (source.edited ? " · Custom" : " · Model defaults")
        : nativeThinking(state.settings, local) ? "Auto uses 1.0 temperature, 0.95 top P and 20 top K."
        : local ? "Auto follows the engine preset for each parameter."
        : "Top K is only available on local Wizza. Other controls depend on the provider.";
      $("selThinking").value = state.settings.thinking;
      $("reasonName").textContent = $("selThinking").selectedOptions[0]?.label.replace("Think · ","") || "Direct";
      $("effortLabel").textContent = $("reasonName").textContent;
      $("effortMark").innerHTML = effortMark($("selThinking").selectedIndex);
      $("cfgEffort").setAttribute("aria-label", "Reasoning level, " + $("reasonName").textContent);
      if ($("valThink")) $("valThink").textContent = String(state.settings.thinking).toUpperCase();
      if ($("cfgSystemPrompt")) $("cfgSystemPrompt").value = state.settings.systemPrompt;
      document.querySelectorAll("#sysPresets .chip").forEach((c) => {
        c.classList.toggle("active", c.dataset.preset === state.settings.preset);
      });
      refreshEndpointUiAndSnippets();
    };

    if (window.wizzaUI) window.wizzaUI.syncSampling = syncSettingsToDom;
    initPickers(syncSettingsToDom);
    syncSettingsToDom();

    $("cfgBaseUrl")?.addEventListener("input", (e) => {
      if (state.settings.apiKey) {
        state.settings.apiKey = "";
        $("cfgApiKey").value = "";
        showToast("Enter a key for the new endpoint if needed");
      }
      state.settings.baseUrl = e.target.value;
      saveSoon();
      syncSettingsToDom();
    });
    $("btnResetBaseUrl")?.addEventListener("click", () => {
      state.settings.baseUrl = DEFAULT_LOCAL_BASE;
      state.settings.apiKey = "";
      state.settings.model = state.telemetry?.model || WIZZA_ID;
      saveSoon();
      syncSettingsToDom();
      showToast("ROUTED TO LOCAL WIZZA HYPERCORE");
    });
    $("cfgApiKey")?.addEventListener("input", (e) => {
      state.settings.apiKey = e.target.value;
      saveSoon();
      refreshEndpointUiAndSnippets();
    });
    $("cfgModel")?.addEventListener("input", (e) => {
      state.settings.model = e.target.value;
      saveSoon();
      syncSettingsToDom();
    });

    for (const [id, , field] of samplingFields) {
      $(id).addEventListener("input", (e) => {
        const s = samplingSource(state.settings, isLocalWizzaBase(state.settings.baseUrl));
        s[field] = Number(e.target.value);
        if (s !== state.settings) s.edited = true;
        else saveSoon();
        syncSettingsToDom();
      });
    }
    for (const [id,field] of [["rngMaxTok","maxTokens"],["cfgSeed","seed"]]) {
      const input = $(id);
      for (const button of input.parentElement.querySelectorAll("[data-step]")) {
        button.onclick = () => {
          const step = Number(button.dataset.step);
          const context = isLocalWizzaBase(state.settings.baseUrl) && state.telemetry?.max_context;
          const auto = field === "maxTokens" && context ? context : 0;
          const current = input.valueAsNumber;
          const next = (Number.isFinite(current) ? current : auto) + step;
          if (input.max && next > Number(input.max)) return;
          input.value = next < Number(input.min) ? "" : String(next);
          input.dispatchEvent(new Event("input", {bubbles:true}));
          input.dispatchEvent(new Event("change", {bubbles:true}));
        };
      }
      $(id).addEventListener("input", ({target}) => {
        state.settings[field] = target.validity.valid && Number.isSafeInteger(target.valueAsNumber) ? target.valueAsNumber : "";
        saveSoon();
      });
      $(id).addEventListener("change", () => { $(id).value = state.settings[field]; });
    }
    $("selThinking").addEventListener("change", (e) => {
      const s = state.settings;
      s.thinking = e.target.value;
      saveSoon();
      syncSettingsToDom();
    });

    $("cfgQwenNative").addEventListener("change", ({target}) => {
      state.settings.qwen4Native = target.checked;
      saveSoon();
      syncSettingsToDom();
    });

    $("btnResetSampling").addEventListener("click", () => {
      if (samplingSource(state.settings, isLocalWizzaBase(state.settings.baseUrl)) !== state.settings) {
        window.wizzaUI.resetModelSampling();
        return;
      }
      Object.assign(state.settings, automatic);
      saveSoon();
      syncSettingsToDom();
      showToast("Sampling reset");
    });

    document.querySelectorAll("#sysPresets .chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        const key = chip.dataset.preset;
        state.settings.preset = key;
        state.settings.systemPrompt = SYSTEM_PRESETS[key] || "";
        saveSoon();
        syncSettingsToDom();
      });
    });

    $("cfgSystemPrompt")?.addEventListener("input", (e) => {
      state.settings.systemPrompt = e.target.value;
      state.settings.preset = "custom";
      document.querySelectorAll("#sysPresets .chip").forEach((c) => c.classList.remove("active"));
      saveSoon();
    });

    // Starter cards
    document.querySelectorAll(".starter-card").forEach((card) => {
      card.addEventListener("click", () => {
        const p = card.dataset.prompt;
        if (p) {
          $("chatInput").setRangeText(p,0,0,"end");
          rememberDraft();
          autoResizeInput();
          $("chatInput").focus();
        }
      });
    });

    // Composer
    $("chatInput").addEventListener("input", () => {rememberDraft(); autoResizeInput();});
    window.addEventListener("resize", () => { if (state.activeView==="chat") autoResizeInput(); });
    const scroll = $("chatScroll"), jump = $("jumpLatest");
    scroll.addEventListener("wheel", (e) => {
      if (e.deltaY < 0) chatAutoFollow = false;
    }, { passive: true });
    scroll.addEventListener("pointerdown", (e) => {
      chatPointerDown = true;
      const r = scroll.getBoundingClientRect();
      if (e.clientX >= r.left + scroll.clientWidth - 2) chatAutoFollow = false;
    }, { passive: true });
    const endChatPointer = () => {
      if (!chatPointerDown) return;
      chatPointerDown = false;
      if (scroll.scrollHeight - scroll.clientHeight - scroll.scrollTop > 24) chatAutoFollow = false;
    };
    window.addEventListener("pointerup", endChatPointer, { passive: true });
    window.addEventListener("pointercancel", endChatPointer, { passive: true });
    scroll.addEventListener("touchstart", () => { chatAutoFollow = false; }, { passive: true });
    document.addEventListener("keydown", (e) => {
      if (state.activeView === "chat" && ["PageUp", "ArrowUp", "Home"].includes(e.key) &&
          !e.target.closest("input,textarea,[contenteditable]")) {
        chatAutoFollow = false;
      }
    });
    scroll.addEventListener("scroll", () => {
      const dist = scroll.scrollHeight - scroll.clientHeight - scroll.scrollTop;
      jump.hidden = dist < 130;
      if (expectedScrollTop !== null && Math.abs(scroll.scrollTop - expectedScrollTop) <= 2) {
        expectedScrollTop = null;
        lastChatScrollTop = scroll.scrollTop;
        return;
      }
      expectedScrollTop = null;
      if (scroll.scrollTop < lastChatScrollTop - 2) chatAutoFollow = false;
      else if (dist <= 20 && !chatPointerDown) chatAutoFollow = true;
      lastChatScrollTop = scroll.scrollTop;
    }, { passive: true });
    jump.onclick = () => scrollToBottom(true);
    $("chatInput")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing && !e.repeat) {
        e.preventDefault();
        sendPrompt();
      }
    });
    $("btnSend")?.addEventListener("click", () => sendPrompt());
    $("btnStopGen")?.addEventListener("click", () => {
      if (state.abortCtrl) state.abortCtrl.abort();
    });
    $("btnExportChat")?.addEventListener("click", exportCurrentChatMarkdown);
    $("btnClearChat")?.addEventListener("click", async () => {
      const sess = getActiveSession();
      if (state.isStreaming && state.streamingSessionId === sess?.id) {
        return showToast("Stop generation before clearing this chat");
      }
      if (!sess?.messages.length) return;
      const approved = window.wizzaConfirm
        ? await window.wizzaConfirm("clearChat", sess.title)
        : confirm("Clear all messages in this chat?");
      if (approved && !(state.isStreaming && state.streamingSessionId === sess.id) && sess === getActiveSession()) {
        textDrafts.delete(sess.id);
        attachments.clear(sess);
        window.WizzaForgetTraces?.(sess.messages.map(m => m.id));
        sess.messages = [];
        sess.title = "New chat";
        saveState();
        renderSessionList();
        renderChatMessages();
        showToast("THREAD CLEARED");
      }
    });

    // Delegated clicks inside message list (copy code, copy msg, regenerate)
    $("messageList")?.addEventListener("click", (e) => {
      const codeBtn = e.target.closest(".copy-code-btn");
      if (codeBtn) {
        const code = codeBtn.closest(".code-block-wrap").querySelector("code").textContent || "";
        void copyText(code, "").then(ok=>{
          if(!ok) return showToast("Could not copy code");
          codeBtn.textContent="Copied";
          codeBtn.classList.add("copied");
          clearTimeout(codeBtn.resetTimer);
          codeBtn.resetTimer=setTimeout(()=>{
            codeBtn.textContent="Copy code";
            codeBtn.classList.remove("copied");
          },1600);
        });
        return;
      }
      const copyMsgBtn = e.target.closest(".act-copy-msg");
      if (copyMsgBtn) {
        const sess = getActiveSession();
        const msg = sess?.messages[Number(copyMsgBtn.dataset.idx)];
        if (msg) copyText(msg.content || "", "Message copied");
        return;
      }
      const regenBtn = e.target.closest(".act-regen-msg");
      if (regenBtn) {
        regenerateLast();
        return;
      }
      if (e.target.closest(".act-continue-msg")) {
        if (state.isStreaming) {
          showToast("Wait for the active stream to finish");
          return;
        }
        sendPrompt("Continue where you stopped, without redoing what is already done.");
      }
    });

    // X-Ray & API actions
    $("btnRefreshXray")?.addEventListener("click", async () => {
      showToast(await pollTelemetry() ? "Updated" : "Engine offline");
    });
    $("btnTestOpenAiPing")?.addEventListener("click", testOpenAiEndpointPing);

    // Copy buttons in API Hub
    document.querySelectorAll("[data-copy-target]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const el = $(btn.dataset.copyTarget);
        if (el) copyText(el.textContent.trim(), "Copied");
      });
    });
  }

  // ---------------- Boot Sequence ----------------
  document.addEventListener("DOMContentLoaded", () => {

    initLayerMatrix();
    initEngineLog();
    loadState();
    attachments = window.wizzaAttachments({
      $, session:getActiveSession, local:() => isLocalWizzaBase(state.settings.baseUrl),
      auth:() => state.settings.apiKey?.trim() || "wizza-local", toast:showToast, icon
    });
    bindEvents();
    renderSessionList();
    renderChatMessages();
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) clearTimeout(timer);
      else void pollTelemetry();
    });
    pollTelemetry();
  });
})();


