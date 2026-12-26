// Files stay in this browser's IndexedDB. Only the local Wizza endpoint receives their content.
window.wizzaAttachments = function ({ $, session, local, auth, toast, icon }) {
  const tray = $("fileTray"), picker = $("filePicker"), view = $("view-chat");
  const drafts = new Map(), pending = new Map();
  const MiB = 1024 * 1024;
  let db;
  function access(method, key, data) {
    db ??= new Promise((resolve, reject) => {
      const req = indexedDB.open("wizza-studio-files", 1);
      req.onupgradeneeded = () => req.result.createObjectStore("files");
      req.onerror = () => reject(req.error);
      req.onsuccess = () => resolve(req.result);
    });
    return db.then(connection => new Promise((resolve, reject) => {
      const tx = connection.transaction("files", method === "get" ? "readonly" : "readwrite");
      const store = tx.objectStore("files");
      const req = method === "put" ? store.put(data, key) : store[method](key);
      tx.oncomplete = () => resolve(req.result);
      tx.onabort = () => reject(tx.error);
    }));
  }
  async function read(item) {
    const data = pending.get(item.id) ?? await access("get", item.id);
    if (!data) throw new Error("Attachment unavailable. Start a new chat and reattach the file.");
    return data;
  }
  async function photo(file) {
    const bitmap = await createImageBitmap(file).catch(()=>{ throw Error("This image could not be opened."); });
    const canvas = document.createElement("canvas");
    const scale = Math.min(1, 1536 / Math.max(bitmap.width, bitmap.height));
    canvas.width = Math.max(1, Math.round(bitmap.width * scale));
    canvas.height = Math.max(1, Math.round(bitmap.height * scale));
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "white";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    bitmap.close();
    return canvas.toDataURL("image/jpeg", .93);
  }
  async function extract(file, item) {
    if (!file.size || file.size > 12 * MiB) throw Error("Choose a non-empty file up to 12 MiB.");
    if (item.image) return photo(file);
    if (["pdf","docx","pptx","xlsx"].includes(item.ext)) {
      if (!local()) throw Error("Switch back to local Wizza to read documents.");
      const res = await fetch("/api/wizza/attachments", {
        method:"POST", body:file, headers:{"X-Wizza-Attachment":item.ext, Authorization:"Bearer " + auth()}
      });
      const body = await res.json();
      if (!res.ok) throw Error(body.error?.message || "Could not read document.");
      return body.text;
    }
    if (file.size > MiB) throw Error("Text files must be under 1 MiB and 150,000 characters.");
    if (!(file.type.startsWith("text/") ||
        /^(txt|log|md|mdx|jsonl?|csv|tsv|xml|srt|sql|toml|ini|ya?ml|html?|css|jsx?|mjs|cjs|tsx?|py|cpp|cc|h|hpp|cs|rs|go|rb|sh|ps1|java|c|vue|php|kt|lua|swift|tex|r|dart|conf|cfg|svg)$/.test(item.ext)))
      throw Error("Use an image, PDF, Office file or UTF-8 text/code file.");
    let text;
    try { text = new TextDecoder("utf-8", {fatal:true}).decode(await file.arrayBuffer()); }
    catch { throw Error("Use UTF-8 text or export the file as PDF."); }
    if (!text.trim() || text.includes("\0")) throw Error("Choose a readable UTF-8 file.");
    if (text.length > 150000) throw Error("Split text into files under 150,000 characters.");
    return text;
  }
  const files = () => drafts.get(session()?.id) || [];
  function element(name, cls, text) {
    const el = document.createElement(name);
    el.className = cls;
    if (text) el.textContent = text;
    return el;
  }
  const modal = $("filePreview"), stage = $("fileContents"), notice = $("fileNotice");
  let sequence = 0, gallery = [], selected = 0;
  function dismiss() { notice.hidden = true; }
  function warn(text) {
    notice.querySelector("span").textContent = text;
    notice.hidden = false;
  }
  notice.querySelector("button").onclick = dismiss;
  async function preview(item, list) {
    const ticket = ++sequence;
    gallery = list.filter(f=>!f.busy);
    selected = gallery.indexOf(item);
    try {
      const content = await read(item);
      if (sequence !== ticket) return;
      const target = item.image ? element("img","") : element("pre","",content);
      if (item.image) { target.src = content; target.alt = item.name; target.onclick = () => $("fileZoom").click(); }
      $("fileTitle").textContent = item.name;
      $("filePosition").textContent = (selected+1)+" / "+gallery.length;
      $("fileNext").disabled = selected===gallery.length-1;
      $("filePrev").disabled = selected===0;
      $("fileZoom").hidden = !item.image;
      $("fileZoom").textContent = "Actual size";
      stage.classList.remove("zoomed");
      stage.replaceChildren(target);
      stage.scrollTo(0,0);
      if (!modal.open) modal.showModal();
    } catch (err) { toast(err.message); }
  }
  $("fileZoom").onclick = () => {
    $("fileZoom").textContent = stage.classList.toggle("zoomed") ? "Fit image" : "Actual size";
  };
  $("filePrev").onclick = () => preview(gallery[selected-1],gallery);
  $("fileNext").onclick = () => preview(gallery[selected+1],gallery);
  modal.onkeydown = e => {
    if (e.key==="ArrowLeft") $("filePrev").click();
    if (e.key==="ArrowRight") $("fileNext").click();
  };
  modal.onclick = e => {
    if (e.target!==modal) return;
    const r=modal.getBoundingClientRect();
    if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom) modal.close();
  };
  function chip(item, list, remove) {
    const chip = element("div","file-chip");
    const open = element("button","file-open");
    open.type = "button";
    open.disabled = item.busy;
    chip.classList.toggle("picture",item.image);
    chip.classList.toggle("loading-file",!!item.busy);
    open.setAttribute("aria-label","Preview "+item.name);
    open.title = item.name;
    open.onclick = () => preview(item,list);
    const badge = element("span","file-icon");
    badge.innerHTML = icon("doc");
    if (!item.image) badge.dataset.type = item.ext;
    if (item.busy) badge.classList.add("reading");
    else if (item.image) {
      const img = element("img","");
      img.alt = "";
      read(item).then(data => { img.src = data; badge.replaceChildren(img); }).catch(() => {});
    }
    const info = element("span","file-info");
    const size = item.size < MiB ? Math.max(1,Math.round(item.size/1024))+" KB" : (item.size/MiB).toFixed(1)+" MB";
    info.append(element("b","",item.name), element("small","",item.busy ? "Reading…" :
      (item.image ? "Image" : item.ext.toUpperCase().slice(0,8))+" · "+size));
    open.append(badge,info);
    chip.append(open);
    if (remove) {
      const button = element("button","file-remove");
      button.type = "button";
      button.setAttribute("aria-label","Remove "+item.name);
      button.innerHTML = icon("close");
      button.onclick = remove;
      chip.append(button);
    }
    return chip;
  }
  function update() {
    const hasText = $("chatInput").value.trim();
    const busy = files().some(item=>item.busy);
    $("btnSend").classList.toggle("ready",!busy && !!(hasText || files().length));
    $("btnSend").setAttribute("aria-disabled",String(busy || !(hasText || files().length)));
    tray.setAttribute("aria-busy",String(busy));
  }
  function draw() {
    update();
    const list = files();
    tray.replaceChildren(...list.map(item => chip(item, list, () => {
      list.splice(list.indexOf(item),1);
      pending.delete(item.id);
      $("chatInput").focus();
      draw();
    })));
    view.classList.toggle("has-files",!!list.length);
    if (!list.length) tray.scrollLeft=0;
    if (!list.some(f=>f.image && f.busy)) $("visionProgress").hidden=true;
  }
  async function add(selection) {
    if (!local()) return toast("Switch to Local Wizza to attach files.");
    dismiss();
    const chat = session();
    const list = files();
    drafts.set(chat.id, list);
    const queued = [];
    for (const file of selection) {
      if (list.length >= 8) { toast("Up to 8 files per message."); break; }
      if (list.some(x=>x.name===file.name && x.size===file.size && x.modified===file.lastModified)) {
        warn(file.name+" is already attached."); continue;
      }
      const ext = file.name.split(".").pop().toLowerCase();
      const image = /^image\/(png|jpe?g|gif|webp|bmp)$/i.test(file.type) || /^(png|jpe?g|webp|gif|bmp)$/.test(ext);
      const id = Array.from(crypto.getRandomValues(new Uint8Array(16)),x=>x.toString(16).padStart(2,"0")).join("");
      const item = {modified:file.lastModified, name:file.name, id, ext, size:file.size, busy:true, image};
      queued.push({file,item});
      list.push(item);
    }
    draw();
    tray.scrollLeft = tray.scrollWidth;
    $("chatInput").focus();
    let setup;
    async function ready() {
      const health = async () => {
        const res = await fetch("/health", {cache:"no-store",signal:AbortSignal.timeout(8000)});
        if (!res.ok) throw Error("Cannot reach local Wizza.");
        return res.json();
      };
      const state = await health();
      if (state.images) return;
      if (!state.vision_setup) throw Error(state.vision_error || "Choose Qwen4 35B A3B to use images.");
      const progress = bytes => {
        if (session().id !== chat.id || !list.some(f => f.image && f.busy)) return;
        $("visionProgress").hidden = false;
        $("visionProgress").textContent = bytes >= 899283104 ? "Checking image reader…" :
          "Preparing image reader · " + Math.floor(bytes/1000000) + " / 899 MB";
      };
      progress(state.vision_bytes || 0);
      let active = true;
      const ticker = setInterval(async () => {
        try { const state = await health(); if (active) progress(state.vision_bytes || 0); } catch {}
      },1000);
      try {
        if (!local()) throw Error("Switch back to local Wizza.");
        const res = await fetch("/api/wizza/vision", {method:"POST",
          headers:{"X-Wizza-Attachment":"vision", Authorization:"Bearer "+auth()}});
        if (!res.ok) throw Error((await res.json()).error.message);
      } finally {
        active = false;
        clearInterval(ticker);
        if (session().id===chat.id) $("visionProgress").hidden = true;
      }
    }
    for (const {file,item} of queued) {
      if (!list.includes(item)) continue;
      try {
        const data = await extract(file,item);
        if (!list.includes(item)) continue;
        if (item.image) {
          setup ??= ready();
          await setup;
          if (!list.includes(item)) continue;
        }
        pending.set(item.id,data);
        item.busy = false;
      } catch (err) {
        if (list.includes(item)) {
          list.splice(list.indexOf(item),1);
          const message = item.name + " · " + err.message;
          if (session().id===chat.id) warn(message);
          else toast(message);
        }
      }
      draw();
    }
  }
  $("attachFiles").onclick = () => picker.click();
  picker.onchange = () => { add(Array.from(picker.files)); picker.value = ""; };
  $("closePreview").onclick = () => $("filePreview").close();
  modal.onclose = () => { ++sequence; stage.replaceChildren(); gallery=[]; };
  function inChat() {
    return view.classList.contains("active") && !document.querySelector("dialog[open]");
  }
  document.addEventListener("paste", e => {
    if (!inChat() || e.defaultPrevented || !e.clipboardData?.files.length ||
        e.target.closest?.("input:not(#chatInput),[contenteditable=true]")) return;
    e.preventDefault();
    add(Array.from(e.clipboardData.files));
  });
  let dragTimer;
  const endDrag = () => { clearTimeout(dragTimer); view.classList.remove("file-drop"); };
  document.addEventListener("dragover", e => {
    if (!e.dataTransfer.types.includes("Files")) return;
    e.preventDefault();
    if (!inChat()) return;
    clearTimeout(dragTimer);
    dragTimer = setTimeout(endDrag,350);
    e.dataTransfer.dropEffect = "copy";
    view.classList.add("file-drop");
  });
  window.addEventListener("blur",endDrag);
  document.addEventListener("dragend",endDrag);
  document.addEventListener("drop", e => {
    endDrag();
    if (!e.dataTransfer.files.length) return;
    e.preventDefault();
    if(inChat()) add(Array.from(e.dataTransfer.files));
  });
  tray.addEventListener("wheel",e=>{
    if (e.deltaY && !e.deltaX && tray.scrollWidth>tray.clientWidth) {
      e.preventDefault(); tray.scrollLeft+=e.deltaY;
    }
  },{passive:false});
  return {
    draw, update, dismiss,
    firstName:id=>drafts.get(id)?.[0]?.name,
    sent(card, items) {
      if (!items?.length) return;
      const group = element("div","file-list sent-files");
      group.append(...items.map(item => chip(item,items)));
      card.querySelector(".msg-body").before(group);
    },
    take() {
      const list = files();
      const history = session().messages.flatMap(m => m.attachments || []);
      if ((list.length || history.length) && !local()) {
        toast("Attachments stay local. Switch to Wizza or start a new chat.");
        return null;
      }
      if (list.some(x => x.busy)) { toast("Wait for files to finish reading."); return null; }
      if (history.concat(list).filter(f => f.image).length > 8) {
        toast("Up to 8 images per chat. Remove images or start a new chat."); return null;
      }
      for (const item of list) {
        access("put",item.id,pending.get(item.id)).then(() => pending.delete(item.id))
          .catch(() => toast("Local storage unavailable. File available until reload."));
      }
      dismiss();
      drafts.delete(session().id);
      return list;
    },
    clear(chat) {
      if (!chat) return;
      for (const item of (drafts.get(chat.id) || []).splice(0)) pending.delete(item.id);
      drafts.delete(chat.id);
      for (const item of chat.messages.flatMap(m => m.attachments || [])) {
        pending.delete(item.id);
        access("delete",item.id).catch(() => {});
      }
    },
    async content(message) {
      if (!message.attachments?.length) return message.content;
      if (!local()) throw Error("Attachments are available only in local Wizza.");
      const parts = [];
      for (const item of message.attachments) {
        const data = await read(item);
        if (item.image) parts.push({type:"image_url",image_url:{url:data}});
        else {
          const clean = s => s.replaceAll("<|","< |");
          parts.push({type:"text",text:"\n[Attached document "+clean(JSON.stringify(item.name))+"]\n"+
            clean(data)+"\n[End of document]\n"});
        }
      }
      parts.push({type:"text",text:message.content});
      return parts;
    }
  };
};
