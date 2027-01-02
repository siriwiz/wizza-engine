// Profile-local counters only. Never store message bodies, filenames, URLs or credentials.
(() => {
  const valid = n => Number.isSafeInteger(n) && n >= 0;
  const amount = n => valid(n) ? n : null;
  const positive = n => Number.isFinite(+n) && +n>0 ? +n : null;
  const day = date => {
    const d = new Date(date);
    return d.getFullYear()*10000 + (d.getMonth()+1)*100 + d.getDate();
  };
  // Calendar arithmetic uses local noon, including DST boundaries.
  function shift(key, days) {
    return day(new Date(Math.floor(key/10000), Math.floor(key/100)%100-1, key%100+days, 12));
  }
  function read(session, msg, live, fallback, local) {
    if (msg?.role !== 'assistant' || !msg.metrics || !positive(msg.ts)) return;
    if (!live && msg.usageEntry?.id) return msg.usageEntry;
    const m=msg.metrics, totals=msg.run?.totals;
    const row = {
      id: live ? crypto.randomUUID() : session + '/' + msg.id + '/' + msg.ts,
      ts: live ? Date.now() : msg.ts,
      model: String(live?.model || fallback || msg.model || 'Unknown').trim().slice(0,256) || 'Unknown',
      local: local ?? msg.run?.local ?? null, status:m.status || 'complete',
      input:null, output:amount(m.tokens), cached:0, cacheInput:0,
      tps:positive(m.tps), first:amount(m.ttftMs), ms:amount(m.totalMs),
      rounds:amount(totals?.rounds) || 1
    };
    if (live?.rounds.length) {
      row.rounds=live.rounds.length;
      for (const key of ['prompt_tokens','completion_tokens']) {
        const counts=live.rounds.map(u=>u?.[key]).filter(valid);
        if (counts.length) row[key==='prompt_tokens'?'input':'output']=counts.reduce((a,b)=>a+b,0);
      }
      for (const u of live.rounds) {
        const cached=u?.prompt_tokens_details?.cached_tokens;
        if (valid(cached) && valid(u.prompt_tokens)) {
          row.cached+=Math.min(u.prompt_tokens,cached);
          row.cacheInput+=u.prompt_tokens;
        }
      }
      row.partial=live.rounds.some(u=>!valid(u?.prompt_tokens)||!valid(u?.completion_tokens));
    } else if (totals && (totals.input || totals.output)) {
      row.input=amount(totals.input);
      row.output=amount(totals.output) ?? row.output;
      row.cacheInput=Math.min(amount(totals.cacheInput)||0,row.input||0);
      row.cached=Math.min(amount(totals.cached)||0,row.cacheInput);
    }
    return row;
  }
  function summarize(rows) {
    let input=0,output=0,cached=0,cacheInput=0,rounds=0,tps=0,nt=0,first=0,nf=0,partial=0;
    const days=new Set();
    let inputKnown=false,outputKnown=false;
    for (const r of rows) {
      days.add(day(r.ts));
      inputKnown ||= r.input!=null; outputKnown ||= r.output!=null;
      input+=r.input||0; output+=r.output||0;
      cached+=r.cached; cacheInput+=r.cacheInput; rounds+=r.rounds;
      if (r.tps!=null) { tps+=r.tps; nt++; }
      if (r.first!=null) { first+=r.first; nf++; }
      if (r.partial || r.input==null || r.output==null) partial++;
    }
    return {inputKnown,outputKnown,totalKnown:inputKnown||outputKnown,input,output,total:input+output,count:rows.length,days:days.size,rounds,partial,
      cached,cacheInput,cache:cacheInput ? cached/cacheInput : null,
      speed:nt?tps/nt:null, first:nf?first/nf:null};
  }
  const rows=new Map();
  let db, failed=false, ready, cutoff=0;
  const notify=()=>window.dispatchEvent(new Event('wizza-usage-changed'));
  function unavailable() { failed=true; notify(); }
  function write(entries,reset=false) {
    if (!db) return;
    try {
      const tx=db.transaction('usage','readwrite'), store=tx.objectStore('usage');
      if (reset) { store.clear(); store.put({id:'cutoff',ts:cutoff}); }
      for (const entry of entries) store.put(entry);
      tx.onabort=unavailable;
    } catch { unavailable(); }
  }
  function open() {
    return new Promise((resolve,reject)=>{
      const req=indexedDB.open('wizza.desktop.stats',1);
      req.onupgradeneeded=()=>req.result.createObjectStore('usage',{keyPath:'id'});
      req.onerror=()=>reject(req.error);
      req.onsuccess=()=>{
        db=req.result;
        const all=db.transaction('usage').objectStore('usage').getAll();
        all.onsuccess=()=>resolve(all.result);
        all.onerror=()=>reject(all.error);
      };
    });
  }
  function importHistory(sessions) {
    if (ready) return ready;
    ready=open().catch(()=>{failed=true;return [];}).then(entries=>{
      for (const entry of entries) {
        if (entry.id==='cutoff') cutoff=entry.ts;
        else rows.set(entry.id,entry);
      }
      const added=[];
      for (const s of sessions) for (const msg of s.messages || []) {
        const item=read(s.id,msg);
        if (item && item.ts>cutoff && !rows.has(item.id)) {
          rows.set(item.id,item); added.push(item);
        }
      }
      if (added.length) write(added);
      notify();
    });
    return ready;
  }
  function record(session,msg,live,fallback,local) {
    // Keep chat saving independent of the optional statistics database.
    try {
      const entry=read(session,msg,live,fallback,local);
      if (!entry) return;
      msg.usageEntry=entry;
      Promise.resolve(ready).then(()=>{
        if (entry.ts<=cutoff) return;
        rows.set(entry.id,entry); write([entry]); notify();
      });
    } catch { unavailable(); }
  }
  function reset() {
    cutoff=Date.now();
    rows.clear(); write([],true); notify();
  }
  const api={day,shift,summarize,read,record,reset,importHistory,
    snapshot:()=>[...rows.values()].sort((a,b)=>b.ts-a.ts), failed:()=>failed};
  if (typeof module!=='undefined') module.exports=api;
  else window.wizzaUsage=api;
})();
