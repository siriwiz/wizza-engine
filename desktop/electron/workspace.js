document.addEventListener('DOMContentLoaded', () => {
  'use strict';
  const ui=window.wizzaUI, $=id=>document.getElementById(id);
  const chat=$('view-chat'), list=$('messageList'), dock=chat.querySelector('.dock');
  const shapes={
    code:'m7 7-5 5 5 5m10-10 5 5-5 5M14 4l-4 16',
    eye:'M2 12Q12 -3 22 12Q12 27 2 12zM9 12a3 3 0 1 0 6 0 3 3 0 1 0-6 0',
    tiles:'M4 4h6v6H4zM14 14h6v6h-6z',
    pencil:'M4 20l4-1L21 6l-3-3L5 16zM14 7l3 3',
    git:'M6 3a2 2 0 1 0 0 4 2 2 0 1 0 0-4M6 7v10m0 0a2 2 0 1 0 0 4 2 2 0 1 0 0-4m0-2q12 0 12-8m0-4a2 2 0 1 0 0 4 2 2 0 1 0 0-4',
    terminal:'M3 4h18v16H3zM7 8l3 3-3 3',
    reply:'M4 5h16M4 11h13M4 18h7',
    bulb:'M9 21h6M9 17v-2a7 7 0 1 1 6 0v2z',
    globe:'M3 12a9 9 0 1 1 18 0 9 9 0 1 1-18 0M3 12h18M12 3q-8 9 0 18 8-9 0-18',
    folder:'M3 18V5h6l3 3h9v3M3 19l3-7h16l-3 7z',
    search:'M10 4a6 6 0 1 0 0 12 6 6 0 1 0 0-12m4.5 10.5 6 6',
    error:'M12 3a9 9 0 1 0 0 18 9 9 0 1 0 0-18M12 8v5m0 3h.01',
    memory:'M12 6a4 4 0 0 0-8 1 5 5 0 0 0 0 9 4 4 0 0 0 8 2V6a4 4 0 0 1 8 1 5 5 0 0 1 0 9 4 4 0 0 1-8 2',
    chat:'M7 18l-4 3V6a3 3 0 0 1 3-3h12a3 3 0 0 1 3 3v9a3 3 0 0 1-3 3H7Z',
    agent:'M12 7V3m-1 0h2M8 7h8a4 4 0 0 1 4 4v5a4 4 0 0 1-4 4H8a4 4 0 0 1-4-4v-5a4 4 0 0 1 4-4ZM1.5 12v3m21-3v3M9 12v3m6-3v3',
    plan:'m3 6 1.5 1.5L8 4m3 2h10M3 12l1.5 1.5L8 10m3 2h10M4 18h2m5 0h10',
    activity:'M2 12h5l3-8 4 16 3-8h5',
    preview:'M5 4h14a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2zM3 9h18M7 6.5h.2M10 6.5h.2',
    close:'M6 6l12 12M18 6 6 18',down:'m6 9 6 6 6-6',done:'m4 12 5 5L20 6',
    file:'M5 3h9l5 5v13H5zM14 3v6h5M9 13h6m-6 4h4',
    speed:'M14 2 4 14h7l-1 8 10-12h-7z',
    cache:'M4 6a8 3.5 0 1 0 16 0 8 3.5 0 1 0-16 0v12a8 3.5 0 0 0 16 0V6M4 12a8 3.5 0 0 0 16 0',
    copy:'M8 8h12v13H8zM4 16V3h12',download:'M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5',
    reload:'M20 8a9 9 0 1 0 .5 7M20 3v6h-6',phone:'M6 2h12v20H6zM11 19h2',
    expand:'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',
    collapse:'M9 3v6H3m12-6v6h6M3 15h6v6m6 0v-6h6'
  };
  const icon=k=>'<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+shapes[k]+'"/></svg>';
  const button=(id,label,key,text='')=>'<button type="button" id="'+id+'" title="'+label+'" aria-label="'+label+'">'+icon(key)+(text?'<span>'+text+'</span>':'')+'</button>';
  const el=(tag,text,cls)=>Object.assign(document.createElement(tag),{textContent:text,className:cls||''});
  const footKey=k=>'<button id="wz-'+k+'">'+(k==='context'?'<i></i>':icon(k))+'<strong></strong>'+(k==='speed'?'':'<span></span>')+'</button>';
  $('options').insertAdjacentHTML('beforebegin',button('wz-preview','Show preview tabs','preview'));
  document.body.insertAdjacentHTML('beforeend',
    '<div id="wz-menu" popover role="dialog" aria-label="Workspace folder"><strong>Workspace folder</strong><div id="wz-recent"></div>'+
    button('wz-browse','Open project file','preview','Open project file…')+
    button('wz-choose','Choose folder','folder','Choose folder…')+button('wz-disconnect','Disconnect folder','close','Disconnect folder')+
    '</div>'+
    '<dialog id="wz-browser"><form method="dialog"><div><strong>Project files</strong>'+button('wz-dismiss','Close','close')+'</div><input id="wz-filter" placeholder="Filter files" aria-label="Filter files"><section></section></form></dialog>'+
    '<dialog id="wz-review"><form method="dialog"><h3></h3><p></p><div class="wz-review-tabs" hidden></div><div class="wz-review-body"><div class="wz-before"><b>Before</b><pre></pre></div><div class="wz-after"><b>Proposed file</b><pre></pre></div></div><footer><button value="cancel" autofocus>Decline</button><button value="apply">Save changes</button></footer></form></dialog>');
  dock.insertAdjacentHTML('afterbegin','<details id="wz-todo" hidden><summary>'+icon('plan')+'<b>To-dos</b><span role="status"></span>'+icon('down')+'</summary><ol></ol></details>');
  dock.querySelector('.composer').insertAdjacentHTML('afterend',
    '<div id="wz-footer"><div><button id="wz-folder" aria-label="Choose workspace folder" aria-haspopup="dialog" popovertarget="wz-menu">'+icon('folder')+'<span>Connect workspace</span>'+icon('down')+'</button>'+
    '</div><div id="wz-usage" role="group" aria-label="Chat usage">'+['speed','cache','context'].map(footKey).join('')+'</div></div>');
  document.querySelector('#workspace main>header').insertAdjacentHTML('afterend',
    '<div id="wz-preview-header" class="wz-heading" hidden>'+
    '<div id="wz-tabs" role="tablist" aria-label="Open previews"></div>'+
    button('wz-expand','Expand workspace','expand')+button('wz-close','Close workspace','close')+'</div>'+
    '<aside id="wz-panel" hidden aria-label="Chat workspace"><div id="wz-canvas"><div class="wz-toolbar">'+
    '<div class="wz-modes"><button id="wz-render" title="Preview in sandbox">'+icon('eye')+'Preview</button><button id="wz-source">'+icon('code')+'Code</button></div>'+
    '<button id="wz-file-trigger" popovertarget="wz-files">'+icon('folder')+'Files'+icon('down')+'</button><div popover id="wz-files" aria-label="All preview files"></div>'+
    button('wz-cdn','Trusted CDNs enabled — click to disable','globe')+button('wz-phone','Mobile width','phone')+button('wz-reload','Reload preview','reload')+
    button('wz-copy','Copy source','copy')+button('wz-save','Save file','download')+'</div>'+
    '<div id="wz-stage"></div>'+
    '<div id="wz-preview-alert" class="wz-preview-alert" role="alert" hidden><span></span><button type="button" id="wz-alert-cdn" hidden>Allow CDNs &amp; reload</button><button type="button" id="wz-alert-dismiss">Dismiss</button></div></div></aside>');
  window.WizzaTools.mount({ui,icon,el,button});
  const panel=$('wz-panel'), todo=$('wz-todo'), picker=$('wz-files'), stage=$('wz-stage'), agent=$('wz-agent'), alertBar=$('wz-preview-alert');
  let current, active, items=[], selected, mode='preview', tab='', planOwner, agentOn=true, allowCdn=true;
  let activePreviewFrame=null, activePreviewToken='', previewSeq=0;
  try { agentOn=localStorage.getItem('wizza.agent')!=='off'; } catch {}
  try { allowCdn=localStorage.getItem('wizza.preview.cdn')!=='off'; } catch {}
  const stopPreviewServer=()=>{if(ui.local())window.wizzaHost?.project?.('preview_stop','').catch?.(()=>{});};
  function syncCdnButton(){
    const b=$('wz-cdn');
    if(!b)return;
    b.setAttribute('aria-pressed',String(allowCdn));
    b.title=allowCdn?'Trusted CDNs enabled (Three.js, fonts, CSS) — click to disable':'Offline sandbox — click to allow trusted CDNs';
    b.setAttribute('aria-label',b.title);
  }
  function hideAlert(){
    if(!alertBar)return;
    alertBar.hidden=true;
    alertBar.querySelector('span').textContent='';
    $('wz-alert-cdn').hidden=true;
  }
  function showAlert(msg,{offerCdn=false}={}){
    if(!alertBar)return;
    alertBar.querySelector('span').textContent=String(msg||'');
    $('wz-alert-cdn').hidden=!(offerCdn && !allowCdn);
    alertBar.hidden=false;
  }
  syncCdnButton();
  window.addEventListener('message',event=>{
    const data=event.data;
    if(!data || !activePreviewFrame || event.source!==activePreviewFrame.contentWindow)return;
    if(data.__wzPreviewEvent!=='error' && data.__wzPreviewEvent!=='csp')return;
    if(!activePreviewToken || data.token!==activePreviewToken)return;
    const prefix=data.__wzPreviewEvent==='csp'?'Blocked external resource: ':'Preview error: ';
    showAlert(prefix+String(data.message||''),{offerCdn:data.__wzPreviewEvent==='csp'});
  });
  const folder=$('wz-folder'), menu=$('wz-menu');
  const project=(action,id)=>window.wizzaHost.project(action,id);
  let choosing=false;
  const manual=new Map(), browser=$('wz-browser');
  $('wz-dismiss').onclick=()=>browser.close();
  async function previewProject(name) {
    const session=ui.session(), projectId=session.project?.id;
    if(!projectId || !ui.local())return;
    const response=await window.wizzaHost.project('publish_artifact',projectId,{path:name});
    if(session!==ui.session() || session.project?.id!==projectId)return;
    if(response.error)return ui.toast(response.error);
    const id='project/'+projectId+'/'+name;
    manual.set(id,{...response.file,id,projectId});
    rebuildFiles();
    showFile(id);
  }
  $('wz-browse').onclick=async()=>{
    menu.hidePopover();
    const session=ui.session(), id=session.project?.id;
    if(!id || !ui.local())return;
    const response=await window.wizzaHost.project('list_files',id,{path:'.',recursive:true});
    if(session!==ui.session() || session.project?.id!==id)return;
    if(response.error)return ui.toast(response.error);
    const field=$('wz-filter'), list=browser.querySelector('section');
    field.value='';
    field.oninput=()=>{
      const matches=response.items.filter(name=>name.toLowerCase().includes(field.value.toLowerCase()));
      list.replaceChildren(...matches.map(name=>{
        const b=el('button','');
        b.type='button';
        b.innerHTML=icon('file');
        b.append(el('span',name));
        b.onclick=()=>{browser.close();void previewProject(name);};
        return b;
      }));
      if(!matches.length)list.append(el('p','No matching text files.'));
    };
    field.oninput();
    browser.showModal();
    field.focus();
  };
  function folderState() {
    const linked=ui.session().project?.folder;
    folder.querySelector('span').textContent=linked||'Connect workspace';
    folder.title=linked||'Choose workspace folder';
    folder.disabled=ui.streaming()||choosing;
    $('wz-disconnect').hidden=!linked;
    $('wz-browse').hidden=!linked || !ui.local();
    $('wz-browse').disabled=ui.streaming();
    $('wz-choose').disabled=!ui.local()||ui.streaming();
  }
  function connect(value) {
    if(ui.streaming() || (value && !ui.local()))return;
    const session=ui.session();
    if(session.project?.id!==value?.id){
      manual.clear();
      stopPreviewServer();
      ui.closeWorkspace();
      rebuildFiles();
    }
    if(value) {
      session.project=value;
      agentOn=true;
      try{localStorage.setItem('wizza.agent','on');}catch{}
    } else delete session.project;
    ui.persist();
    ui.refreshSessionList();
    menu.hidePopover();
    syncAgent();
  }
  menu.ontoggle=async()=>{
    const opened=menu.matches(':popover-open');
    folder.setAttribute('aria-expanded',String(opened));
    if(!opened)return;
    const response=await project('recent');
    $('wz-recent').replaceChildren(...(response.recent||[]).slice(0,6).map(p=>{
      const b=el('button','');
      b.innerHTML=icon('folder');
      const text=el('span','');
      text.append(el('b',p.folder.split(/[\\/]/).at(-1)),el('small',p.folder));
      b.append(text);
      if(p.id===ui.session().project?.id)b.insertAdjacentHTML('beforeend',icon('done'));
      b.title=p.folder;
      b.disabled=!ui.local();
      b.onclick=()=>connect(p);
      return b;
    }));
  };
  async function chooseFolder(onSelected){
    if(choosing||ui.streaming())return ui.toast('Wait for the current task to finish.');
    if(!ui.local())return ui.toast('Connect to the local engine to use a workspace folder.');
    const session=ui.session();
    choosing=true;
    folderState();
    try {
      const data=await project('choose');
      if(data.error)ui.toast(data.error);
      if(data.project && session===ui.session() && !ui.streaming())onSelected(data.project);
    }catch{ui.toast('Could not open the workspace folder.');}
    finally{choosing=false;folderState();}
  }
  ui.chooseFolder=chooseFolder;
  $('wz-choose').onclick=()=>chooseFolder(connect);
  $('wz-disconnect').onclick=()=>connect(null);
  function review(proposal,signal) {
    return new Promise(resolve=>{
      const dialog=$('wz-review');
      const folderPath=ui.session().project.folder;
      const old=dialog.querySelector('.wz-before');
      const next=dialog.querySelector('.wz-after');
      const tabs=dialog.querySelector('.wz-review-tabs');
      const apply=dialog.querySelector('[value=apply]');
      const titleEl=dialog.querySelector('h3');
      const pathEl=dialog.querySelector('p');
      tabs.hidden=true;
      tabs.replaceChildren();
      apply.classList.remove('wz-danger');
      old.querySelector('b').textContent='Before';
      next.querySelector('b').textContent='Proposed file';
      if(proposal.kind==='delete'){
        titleEl.textContent='Delete file';
        pathEl.textContent=folderPath+'\\'+proposal.name;
        old.hidden=false;
        old.querySelector('b').textContent='File to delete';
        old.querySelector('pre').textContent=proposal.before||'';
        next.hidden=true;
        next.querySelector('pre').textContent='';
        apply.textContent='Delete file';
        apply.classList.add('wz-danger');
      }else if(proposal.kind==='move'){
        titleEl.textContent='Move file';
        pathEl.textContent=folderPath+'\\'+proposal.from+' → '+proposal.name;
        old.hidden=true;
        old.querySelector('pre').textContent='';
        next.hidden=false;
        next.querySelector('b').textContent='File contents';
        next.querySelector('pre').textContent=proposal.before||'';
        apply.textContent='Move file';
      }else if(proposal.kind==='patch_set' && Array.isArray(proposal.files)){
        titleEl.textContent='Review changes ('+proposal.files.length+' files)';
        const show=idx=>{
          const entry=proposal.files[idx];
          pathEl.textContent=folderPath+'\\'+entry.name;
          old.hidden=false;
          next.hidden=false;
          old.querySelector('pre').textContent=entry.before||'';
          next.querySelector('pre').textContent=entry.after||'';
          [...tabs.children].forEach((b,i)=>b.setAttribute('aria-pressed',String(i===idx)));
        };
        tabs.hidden=false;
        proposal.files.forEach((entry,i)=>{
          const b=el('button',entry.name);
          b.type='button';
          b.onclick=()=>show(i);
          tabs.append(b);
        });
        show(0);
        apply.textContent='Save all changes';
      }else{
        titleEl.textContent=proposal.before===null?'Create file':'Review changes';
        pathEl.textContent=folderPath+'\\'+proposal.name;
        old.hidden=proposal.before===null;
        next.hidden=false;
        old.querySelector('pre').textContent=proposal.before||'';
        next.querySelector('pre').textContent=proposal.after||'';
        apply.textContent='Save changes';
      }
      const stop=()=>dialog.close('cancel');
      signal.addEventListener('abort',stop,{once:true});
      dialog.returnValue='';
      dialog.onclose=()=>{
        signal.removeEventListener('abort',stop);
        tabs.replaceChildren();
        tabs.hidden=true;
        dialog.querySelectorAll('pre').forEach(p=>p.textContent='');
        resolve(dialog.returnValue==='apply' && !signal.aborted);
      };
      dialog.showModal();
    });
  }
  const plain=$('wz-chat'), modeButton=$('wz-chat-mode'), modeMenu=$('wz-mode-menu');
  for(const [trigger,popup] of [[modeButton,modeMenu],[$('wz-tools'),$('wz-tool-menu')]]){
    popup.ontoggle=()=>{
      const open=popup.matches(':popover-open');
      trigger.setAttribute('aria-expanded',String(open));
      if(open)popup.querySelector('[aria-pressed=true]:enabled')?.focus({preventScroll:true});
    };
    popup.onkeydown=e=>{
      if(!['ArrowUp','ArrowDown','Home','End'].includes(e.key))return;
      const list=[...popup.querySelectorAll('button:enabled')];
      if(!list.length)return;
      e.preventDefault();
      const i=list.indexOf(document.activeElement);
      const next=e.key==='Home'?0:e.key==='End'?list.length-1:(i+(e.key==='ArrowDown'?1:-1)+list.length)%list.length;
      list[next].focus();
    };
  }
  function syncAgent() {
    folderState();
    const local=ui.local(), running=ui.streaming(), enabled=local&&agentOn;
    agent.disabled=running||!local;
    plain.disabled=running;
    $('wz-disconnect').disabled=running;
    plain.setAttribute('aria-pressed',String(!enabled));
    agent.setAttribute('aria-pressed',String(enabled));
    modeButton.disabled=running||!local;
    const name=enabled?'Agent':'Chat';
    if(modeButton.dataset.mode!==name){
      modeButton.dataset.mode=name;
      modeButton.innerHTML=icon(enabled?'agent':'chat')+'<span>'+name+'</span>'+icon('down');
      modeButton.setAttribute('aria-label','Chat mode: '+name);
    }
    if(!local)modeButton.title='Agent tools require local Wizza';
    else if(modeButton.hasAttribute('title'))modeButton.removeAttribute('title');
    chat.classList.toggle('wz-local',local);
    window.WizzaTools.refresh(ui.session(),local,enabled);
  }
  function setAgent(on){
    if(modeMenu.matches(':popover-open')){modeMenu.hidePopover();modeButton.focus();}
    if(ui.streaming()||!ui.local()||agentOn===on)return;
    agentOn=on;
    try { localStorage.setItem('wizza.agent',on?'on':'off'); } catch {}
    syncAgent();
  }
  plain.onclick=()=>setAgent(false);
  agent.onclick=()=>setAgent(true);
  ui.startRun=(session,msg,local,signal)=>{
    menu.hidePopover();
    $('wz-tool-menu').hidePopover();
    modeMenu.hidePopover();
    active=msg;
    paintPlan();
    syncAgent();
    return window.WizzaHarness.start(session,msg,local,local && agentOn,changed,ui.contextLength,signal,review);
  };
  function changed(msg) {
    const event=msg.run.events.at(-1);
    if (msg.run.status!=='running') active=null;
    const card=list.querySelector('.msg-card[data-msg-id="'+msg.id+'"]');
    if (card && ui.session().messages.includes(msg)) {
      if ((event.tool==='publish_artifact' || event.tool==='edit_artifact' || event.tool==='create_file' || event.tool==='apply_patch' || event.tool==='apply_patch_set' || event.tool==='delete_file' || event.tool==='move_file') && !event.pending || !active) rebuildFiles();
      if (event.tool==='update_plan' && !event.pending || !active) paintPlan();
      paintCard(msg,card);
      ui.scrollChat?.(false);
    }
    if (msg.run.status!=='running') {
      const cards=[...list.children];
      ui.session().messages.forEach((m,i)=>{
        if(m.role==='assistant' && m.run?.checkpoints?.length && cards[i])paintEdits(m,cards[i]);
      });
    }
    ui.refreshUsage(ui.telemetry());
  }
  const short=n=>n==null?'—':n<1000?String(n):new Intl.NumberFormat('en-US',{notation:'compact',maximumFractionDigits:1}).format(n).replace('K','k');
  const full=n=>n==null?'—':n.toLocaleString('en-US');
  function usageButton(key,primary,secondary,title) {
    const b=$('wz-'+key);
    b.title=title;
    b.setAttribute('aria-label',title);
    b.querySelector('strong').textContent=primary;
    if(key!=='speed')b.querySelector('span').textContent=short(secondary);
  }
  ui.refreshUsage=data=>{
    syncAgent();
    let total=0, cache=0, input=0, context, limit, rate;
    for (const m of ui.session().messages) {
      if (m.role!=='assistant') continue;
      const t=m.run?.totals;
      total+=t?t.input+t.output:m.metrics?.tokens||0;
      cache+=t?.cached||0;
      input+=t?.cacheInput||0;
      if (t?.context!=null) {context=t.context;limit=t.limit;}
      if (m.metrics?.tps) rate=Number(m.metrics.tps);
    }
    const live=active?.run.local && data?.model_state;
    if (live && ['generating','reading'].includes(live.state)) {
      if (live.tok_s>0) rate=live.tok_s;
      context=ui.usedContext(data,live);
      limit=data.max_context;
    }
    const pct=limit && context!=null?Math.min(100,context*100/limit):null;
    usageButton('speed',rate?Math.round(rate)+'/s':'—/s',total,'Decode · '+(rate?rate.toFixed(1):'—')+' tok/s · '+full(total)+' tokens in this chat');
    usageButton('cache',input?Math.round(cache*100/input)+'%':'—',input?cache:null,'Prompt cache · '+full(cache)+' reused / '+full(input)+' reported input tokens');
    usageButton('context',pct==null?'—':Math.round(pct)+'%',context,'Context · '+full(context)+' / '+full(limit)+' tokens');
    $('wz-context').style.setProperty('--used',(pct||0)+'%');
    $('wz-context').classList.toggle('warn',pct>=85);

  };
  $('wz-speed').onclick=$('wz-cache').onclick=()=>ui.local()?$('btnToggleTelemetry').click():ui.showSettings(true);
  $('wz-context').onclick=()=>ui.showSettings(false);
  $('chatInput').addEventListener('input',paintPlan);
  function paintPlan() {
    const latest=ui.session().messages.at(-1);
    const m=!$('chatInput').value.trim() && latest?.role==='assistant' && latest.run?.steps?.length ? latest : null;
    todo.hidden=!m;
    if (!m) {planOwner=null;todo.open=false;todo.querySelector('ol').replaceChildren();return;}
    const steps=m.run.steps, done=steps.filter(s=>s.status==='completed').length;
    if (planOwner!==m || done===steps.length) todo.open=done!==steps.length;
    planOwner=m;
    todo.querySelector('summary span').textContent=done+' of '+steps.length+' complete';
    todo.querySelector('ol').replaceChildren(...steps.map(step=>{
      const live=step.status==='in_progress' && m===active;
      const row=el('li','',live?'now':step.status);
      const dot=el('i','');
      if (step.status==='completed') dot.innerHTML=icon('done');
      row.append(dot,el('span',step.title),el('small',live?'In progress':step.status==='in_progress'?'Unfinished':step.status==='completed'?'Done':'Pending'));
      return row;
    }));
    const now=todo.querySelector('.now');
    if (todo.open && now) todo.querySelector('ol').scrollTop=now.offsetTop-todo.querySelector('ol').offsetTop-24;
  }
  function groupTools(events) {
    const rows=[];
    let reads=[];
    function flush() {
      if(reads.length<3) rows.push(...reads);
      else rows.push({
        label:'Explored '+reads.length+' reads & searches',tool:'read_file',children:reads,
        detail:reads.map(e=>e.detail).join(', '),duration:reads.reduce((n,e)=>n+e.duration,0)
      });
      reads=[];
    }
    for(const e of events) {
      if(!e.error && !e.pending && ['read_file','list_files','search_files','glob_files','find_symbol','code_outline'].includes(e.tool))reads.push(e);
      else {flush();rows.push(e);}
    }
    flush();
    return rows;
  }
  const activities={
    update_plan:['plan','Updating plan'],publish_artifact:['preview','Preparing preview'],
    read_artifact:['file','Reading preview'],edit_artifact:['pencil','Editing preview'],
    search_web:['globe','Searching the web'],read_web_page:['globe','Reading web page'],
    list_files:['folder','Listing files'],glob_files:['search','Matching files'],
    search_files:['search','Searching files'],find_symbol:['search','Finding symbol'],
    code_outline:['file','Reading code outline'],read_files:['copy','Reading files'],
    read_file:['file','Reading file'],read_tool_output:['file','Reading output'],
    create_file:['pencil','Creating file'],make_directory:['folder','Creating folder'],
    apply_patch:['pencil','Editing file'],apply_patch_set:['pencil','Editing files'],
    move_file:['folder','Moving file'],delete_file:['close','Deleting file'],
    check_diagnostics:['code','Checking syntax'],inspect_preview:['eye','Inspecting preview'],
    run_node_check:['terminal','Running Node check'],run_command:['terminal','Running PowerShell'],
    start_project_job:['terminal','Starting background job'],list_project_jobs:['terminal','Listing jobs'],
    job_status:['terminal','Reading job status'],stop_project_job:['terminal','Stopping job'],
    git_status:['git','Checking Git status'],git_history:['git','Reading Git history'],
    git_diff:['git','Reviewing changes']
  };
  const toolIcon=name=>activities[name]?.[0]||(name?.startsWith('mcp_')?'agent':'activity');
  function statusOf(event){
    const tool=event?.tool||event?.preparing;
    if(tool){
      const title=activities[tool]?.[1]||event.label;
      const detail=event.detail==='Current request'?'':event.detail;
      return [toolIcon(tool),title,detail];
    }
    switch(event?.label){
      case 'Thinking':case 'Thought':return ['bulb','Thinking'];
      case 'Writing code':return ['code','Writing code',event.detail];
      case 'Answering':case 'Finalizing':return ['reply','Answering'];
      case 'Reading attachments':return ['copy',event.label,event.detail];
      case 'Waiting for model':return ['tiles','Working'];
      default:return ['reload',event?.label||'Working'];
    }
  }
  function activityMark(key){
    const mark=el('span','','wz-mark');
    mark.dataset.icon=key;
    mark.innerHTML=icon(key);
    const svg=mark.firstElementChild;
    if(key==='tiles'){
      svg.innerHTML=[3,13,13,3].map((x,i)=>'<rect x="'+x+'" y="'+(i<2?3:13)+'" width="8" height="8" rx="1.8" fill="currentColor" stroke="none" style="--index:'+i+'"/>').join('');
    }else if(key==='bulb'){
      svg.insertAdjacentHTML('beforeend','<path class="wz-rays" d="M12 1v1M2 4l1 1m18-1-1 1M1 11h1m20 0h1"/>');
    }else if(key==='terminal'||key==='reply'){
      svg.insertAdjacentHTML('beforeend','<path class="wz-cursor" d="'+(key==='reply'?'M15 16v4':'M12 16h5')+'"/>');
    }
    return mark;
  }
  let clock;
  function updateProcess(section,live,event,count){
    let summary=section.querySelector(':scope > summary');
    if(!summary){
      summary=el('summary','','wz-process');
      summary.append(el('span',''),el('strong',''),el('time',''),el('small',''));
      summary.insertAdjacentHTML('beforeend',icon('down'));
      section.prepend(summary);
    }
    const [key,title,detail]=live?statusOf(event):['activity','Activity'];
    const [,label,time,aside]=summary.children;
    function show(){
      const mark=summary.firstElementChild;
      if(mark.dataset.icon!==key)mark.replaceWith(activityMark(key));
      if(label.textContent!==title)summary.shownAt=performance.now();
      label.textContent=title;
      aside.textContent=live?(detail||''):(count?String(count):'');
      aside.title=aside.textContent;
    }
    // Keep fast calls legible without delaying the next real action or the final state.
    clearTimeout(summary.defer);
    const remaining=320-(performance.now()-summary.shownAt);
    if(live && key==='tiles' && remaining>0)summary.defer=setTimeout(show,remaining);
    else show();
    section.classList.toggle('is-live',live);
    if(live){
      if(clock?.element===time)return;
      clearInterval(clock?.id);
      const start=performance.now()-(event?.ms||0);
      const tick=()=>{
        if(!time.isConnected){clearInterval(timer);return;}
        const s=Math.floor((performance.now()-start)/1000);
        time.textContent=s<60?s+'s':Math.floor(s/60)+'m '+s%60+'s';
      };
      const timer=setInterval(tick,1000);
      clock={id:timer,element:time};
      time.textContent='0s';
    }else{
      if(clock?.element===time){clearInterval(clock.id);clock=null;}
      time.textContent='';
    }
  }
  function formatDur(ms) {
    if (!Number.isFinite(ms) || ms < 0) return '';
    return ms < 1 ? '<1ms' : ms < 1000 ? Math.round(ms) + 'ms' : ms < 60000 ? (ms / 1000).toFixed(1) + 's' : Math.floor(ms / 60000) + 'm ' + Math.floor(ms % 60000 / 1000) + 's';
  }
  function formatThinkDur(ms) {
    if (!Number.isFinite(ms) || ms < 0) return '';
    return ms < 60000 ? (ms / 1000).toFixed(1) + 's' : Math.floor(ms / 60000) + 'm ' + Math.floor(ms % 60000 / 1000) + 's';
  }
  function toolRow(e) {
    const row=el('details','','wz-row');
    if(e.kind==='thought') {
      row.className='wz-row wz-thought';
      row.dataset.key='thought:'+(e.ms||0)+':'+e.detail.length;
      const head=el('summary','');
      head.innerHTML=icon('bulb');
      const snippet=e.detail.replace(/\s+/g,' ').trim().slice(0,130);
      const small=el('small',snippet);
      small.title=snippet;
      head.append(el('span','Thought'),small);
      if(Number.isFinite(e.duration))head.append(el('time',formatThinkDur(e.duration)));
      head.insertAdjacentHTML('beforeend',icon('down'));
      const body=el('div','','wz-thought-body');
      body.innerHTML=window.WizzaRender.plain(e.detail);
      row.append(head,body);
      return row;
    }
    if(e.kind==='recovery') {
      row.className='wz-row wz-recovery';
      row.dataset.key='recovery:'+(e.ms||0);
      const head=el('summary','');
      head.innerHTML=icon('reload');
      head.append(el('span',e.label),el('small',e.detail.slice(0,120)));
      head.insertAdjacentHTML('beforeend',icon('down'));
      row.append(head,el('pre',e.detail));
      return row;
    }
    row.dataset.key=(e.children?'batch:':'tool:')+e.tool+':'+(e.ms||0)+':'+(e.detail||'').slice(0,40);
    row.classList.toggle('failed',!!e.error);
    const head=el('summary','');
    const key=toolIcon(e.tool);
    row.classList.toggle('pending',!!e.pending);
    head.innerHTML=icon(key);
    head.append(el('span',e.label));
    if(e.sources?.length)head.append(el('b',String(e.sources.length)));
    if(e.children)head.append(el('b',String(e.children.length)));
    const detail=el('small',e.detail||'');
    detail.title=e.detail||'';
    head.append(detail);
    const time=e.pending?'Running':formatDur(e.duration);
    head.append(el('time',time));
    head.insertAdjacentHTML('beforeend',icon(e.pending?'activity':e.error?'error':'done')+icon('down'));
    row.append(head);
    if(e.tool==='search_web' && Array.isArray(e.sources) && e.sources.length){
      const sources=el('div','','wz-sources');
      for(const source of e.sources){
        let url;
        try{url=new URL(source.url);}catch{continue;}
        if(!/^https?:$/.test(url.protocol)||url.username||url.password||url.port)continue;
        const link=el('a','');
        link.href=url.href;
        link.title=url.href;
        link.target='_blank';
        link.rel='noopener noreferrer';
        link.append(el('small',url.hostname),el('strong',source.title));
        if(source.description)link.append(el('span',source.description));
        sources.append(link);
      }
      row.append(sources);
    }else if(e.tool==='read_web_page' && e.sourceUrl){
      const sources=el('div','','wz-sources');
      try{
        const url=new URL(e.sourceUrl);
        if(/^https?:$/.test(url.protocol)&&!url.username&&!url.password&&!url.port){
          const link=el('a','');
          link.href=url.href;link.title=url.href;link.target='_blank';link.rel='noopener noreferrer';
          link.append(el('small',url.hostname),el('strong',e.sourceTitle||url.href));
          sources.append(link);
        }
      }catch{}
      row.append(sources);
    }else if(e.children)row.append(...e.children.map(toolRow));
    else row.append(el('pre',e.output||e.detail||'Working…'));
    return row;
  }
  function syncThinkSlot(m,card,liveThinking=false,thinkMs=null) {
    card ||= list.querySelector('.msg-card[data-msg-id="'+m.id+'"]');
    if(!card || card.dataset.msgId!==m.id)return;
    const slot=card.querySelector('.msg-think-slot');
    if(!slot)return;
    const section=card.querySelector('.wz-events');
    const events=m.run?.events||[];
    const actions=events.filter(e=>e.tool || e.kind==='thought' || e.kind==='recovery');
    const duplicated=Boolean(m.think) && events.some(e=>e.kind==='thought' && e.detail===m.think);
    const details=slot.querySelector('.think-details');
    if(!m.think || duplicated) {
      slot.hidden=true;
      if(section)section.classList.remove('wz-think-only');
      if(details?.dataset.autoOpened==='1'){
        details.open=false;
        delete details.dataset.autoOpened;
      }
      return;
    }
    slot.hidden=false;
    if(!details)return;
    const summary=details.querySelector(':scope > summary');
    if(summary){
      if(summary.dataset.wzManaged!=='1'){
        summary.dataset.wzManaged='1';
        summary.innerHTML=icon('bulb')+'<span>Thought</span><small></small><time></time>'+icon('down');
      }
      const snippet=m.think.replace(/\s+/g,' ').trim().slice(0,130);
      const small=summary.querySelector('small');
      if(small && small.textContent!==snippet){
        small.textContent=snippet;
        small.title=snippet;
      }
      const time=summary.querySelector('time');
      const durMs=Number.isFinite(thinkMs)?thinkMs:m.metrics?.thinkMs;
      if(time){
        const dur=formatThinkDur(durMs);
        if(time.textContent!==dur)time.textContent=dur;
      }
    }
    const thinkOnlyLive=m===active && !actions.length && Boolean(m.think);
    if(section)section.classList.toggle('wz-think-only',thinkOnlyLive);
    if(thinkOnlyLive){
      if(!details.open){
        details.open=true;
        details.dataset.autoOpened='1';
      }
      const body=details.querySelector(':scope > .think-body');
      if(body && liveThinking && !body.textContent && m.think){
        body.innerHTML=window.WizzaRender.plain(m.think);
      }
    }else if(details.dataset.autoOpened==='1'){
      details.open=false;
      delete details.dataset.autoOpened;
    }
  }
  ui.syncThink=(m,liveThinking=false,thinkMs=null)=>{
    const card=list.querySelector('.msg-card[data-msg-id="'+m.id+'"]');
    if(!card || card.dataset.msgId!==m.id)return;
    if(m.run && !card.querySelector('.wz-events'))paintCard(m,card);
    else syncThinkSlot(m,card,liveThinking,thinkMs);
  };
  ui.repaintCard=m=>{
    const card=list.querySelector('.msg-card[data-msg-id="'+m.id+'"]');
    if(!card)return;
    paintCard(m,card);
    paintPlan();
    rebuildFiles();
  };
  function paintCard(m,card) {
    card ||= list.querySelector('.msg-card[data-msg-id="'+m.id+'"]');
    if (!card || card.dataset.msgId!==m.id) return;
    let bar=card.querySelector('.wz-trace');
    const events=m.run?.events||[], actions=events.filter(e=>e.tool || e.kind==='thought' || e.kind==='recovery');
    const slot=card.querySelector('.msg-think-slot');
    if(!m.run && !m.think)return;
    if (!bar) {
      bar=el('div','','wz-trace');
      card.querySelector('.msg-body').before(bar);
    }
    if(m!==active){
      const edits=card.querySelector('.wz-edits');
      if(edits)edits.before(bar);
      else card.querySelector('.msg-foot').before(bar);
    }
    bar.hidden=m!==active && !actions.length && !m.think;
    let section=bar.querySelector('.wz-events');
    if(!section){
      section=el('details','','wz-events');
      section.open=document.documentElement.dataset.activity==='open';
      bar.append(section);
    }
    const openKeys=new Set([...section.querySelectorAll('.wz-row[open]')].map(e=>e.dataset.key).filter(Boolean));
    updateProcess(section,m===active,events.at(-1),actions.filter(e=>e.tool).length);
    for(const child of [...section.children])if(child!==section.firstElementChild && child!==slot)child.remove();
    if(slot.parentElement!==section)section.append(slot);
    slot.before(...groupTools(actions).map(toolRow));
    syncThinkSlot(m,card,m===active && events.at(-1)?.label==='Thinking');
    for(const [key,label] of [['memory','Memory used'],['skills','Skills loaded']]) {
      if(!m.run?.[key]?.length)continue;
      const extra=el('details','','wz-row wz-extra'), head=el('summary','');
      extra.dataset.key='extra:'+key;
      head.innerHTML=icon(key==='skills'?'plan':'memory');
      head.append(el('span',label),el('b',String(m.run[key].length)));
      head.insertAdjacentHTML('beforeend',icon('down'));
      extra.append(head,el('pre',m.run[key].join('\n')));
      section.append(extra);
    }
    section.querySelectorAll('.wz-row').forEach(row=>{if(row.dataset.key && openKeys.has(row.dataset.key))row.open=true;});
    paintEdits(m,card);
  }
  async function runRevert(m,card,cpIds,singlePath,force=false){
    const projectId=m.run?.projectId;
    if(!projectId || ui.streaming() || ui.session().project?.id!==projectId)return;
    if(!force){
      const ok=await window.wizzaConfirm(singlePath?'revertFile':'rewindTurn',singlePath||cpIds.length+' checkpoints');
      if(!ok)return;
    }
    const multi=!singlePath || cpIds.length>1;
    const action=multi?'rewind_turn':'revert_checkpoint';
    const payload=multi?{checkpointIds:cpIds,force}:{checkpointId:cpIds[0],force};
    const res=await window.wizzaHost.project(action,projectId,payload);
    if(res?.conflict && !force){
      const label=singlePath||((res.paths||[]).join(', '));
      const overwrite=await window.wizzaConfirm('forceRevert',label);
      if(!overwrite)return;
      return runRevert(m,card,cpIds,singlePath,true);
    }
    if(res?.error)return ui.toast(res.error);
    const done=new Set(multi?(res.checkpointIds||[]):[res.checkpointId]);
    for(const cp of m.run.checkpoints||[])if(done.has(cp.id))cp.reverted=true;
    ui.persist();
    paintCard(m,card);
    rebuildFiles();
    ui.toast(singlePath?'Reverted '+singlePath:'Rewound '+(res.count||done.size)+' change(s)');
  }
  function paintEdits(m,card){
    const cps=m.run?.checkpoints;
    let box=card.querySelector('.wz-edits');
    if(!cps?.length){box?.remove();return;}
    const groups=new Map();
    for(const cp of cps){
      let g=groups.get(cp.path);
      if(!g){g={path:cp.path,kind:cp.kind,added:0,removed:0,ids:[],reverted:true};groups.set(cp.path,g);}
      g.added+=cp.added||0;
      g.removed+=cp.removed||0;
      g.kind=cp.kind;
      g.ids.push(cp.id);
      if(!cp.reverted)g.reverted=false;
    }
    const rows=[...groups.values()];
    const activeIds=cps.filter(c=>!c.reverted).map(c=>c.id);
    const totalAdd=rows.reduce((n,r)=>n+r.added,0);
    const totalDel=rows.reduce((n,r)=>n+r.removed,0);
    const canAct=!ui.streaming() && ui.local() && ui.session().project?.id===m.run.projectId;
    const wasOpen=box?.open??false;
    if(!box){
      box=el('details','','wz-edits');
      card.querySelector('.msg-foot').before(box);
    }
    box.open=wasOpen;
    const head=el('summary','');
    head.innerHTML=icon('pencil');
    head.append(el('span','Edited '+rows.length+(rows.length===1?' file':' files')));
    const stats=el('span','','wz-diff-stats');
    stats.append(el('b','+'+totalAdd,'wz-add'),el('b','-'+totalDel,'wz-del'));
    head.append(stats);
    if(activeIds.length && canAct){
      const rewind=el('button','Rewind turn','wz-rewind');
      rewind.type='button';
      rewind.onclick=e=>{e.preventDefault();e.stopPropagation();void runRevert(m,card,activeIds,null);};
      head.append(rewind);
    }
    head.insertAdjacentHTML('beforeend',icon('down'));
    const body=el('div','','wz-edit-list');
    const kindLabel={create:'Created',edit:'Modified',delete:'Deleted',move:'Moved'};
    for(const r of rows){
      const line=el('div','','wz-edit-row'+(r.reverted?' is-reverted':''));
      line.append(el('span',r.path,'wz-edit-path'));
      line.append(el('small',r.reverted?'Reverted':(kindLabel[r.kind]||'Changed')));
      const d=el('span','','wz-diff-stats');
      d.append(el('b','+'+r.added,'wz-add'),el('b','-'+r.removed,'wz-del'));
      line.append(d);
      if(r.kind!=='delete' && !r.reverted && canAct){
        const openBtn=el('button','Open','wz-edit-btn');
        openBtn.type='button';
        openBtn.onclick=()=>void previewProject(r.path);
        line.append(openBtn);
      }
      if(!r.reverted && canAct){
        const revBtn=el('button','Revert','wz-edit-btn wz-revert');
        revBtn.type='button';
        revBtn.onclick=()=>void runRevert(m,card,[...r.ids].reverse(),r.path);
        line.append(revBtn);
      }
      body.append(line);
    }
    box.replaceChildren(head,body);
  }
  function highlighted(file) {
    const lang=file.name.split('.').at(-1).replace(/[^a-z0-9]/ig,'') || 'txt';
    const fence='~'.repeat(Math.max(3,...(file.content.match(/~+/g)||[]).map(t=>t.length+1)));
    const host=el('div','');
    host.innerHTML=window.WizzaRender.html(fence+lang+'\n'+file.content+'\n'+fence);
    return host.querySelector('pre')||el('pre',file.content);
  }
  ui.liveCode=(msg,file)=>{
    const card=list.querySelector('.msg-card[data-msg-id="'+msg.id+'"]');
    if(!card || card.dataset.msgId!==msg.id)return;
    let box=card.querySelector('.wz-writing');
    if(!file){
      box?.remove();
      card.classList.remove('wz-writing-now');
      return;
    }
    const body=card.querySelector('.msg-body');
    if(!box){
      box=el('section','','wz-writing');
      const title=el('div','');
      title.innerHTML=icon('code');
      title.append(el('strong',''),el('span','Writing…'));
      box.append(title,el('pre',''));
      body.after(box);
      card.classList.add('wz-writing-now');
    }
    const label=file.name.replace(/[\r\n]/g,' ').slice(0,160);
    const text=file.content.slice(-5000).split('\n').slice(-80).join('\n');
    const old=box.querySelector('pre');
    const follow=old.scrollHeight-old.scrollTop-old.clientHeight<24;
    const top=old.scrollTop, left=old.scrollLeft;
    box.querySelector('strong').textContent=label;
    const ext=/\.([a-z0-9]{1,12})$/i.exec(label)?.[1]||'txt';
    const pre=highlighted({name:'draft.'+ext,content:text});
    old.replaceWith(pre);
    pre.scrollTop=follow?pre.scrollHeight:top;
    pre.scrollLeft=left;
  };
  function paintArtifacts(card,files) {
    let shelf=card.querySelector('.wz-artifacts');
    if (!files.length) {shelf?.remove();return;}
    if (!shelf) {
      shelf=el('div','','wz-artifacts');
      card.querySelector('.msg-body').after(shelf);
    }
    const existing=[...shelf.children];
    files.forEach((file,i)=>{
      if(existing[i]?.fileId===file.id && existing[i]?.source===file.content)return;
      const html=/\.html?$/i.test(file.name);
      const box=el('section','','wz-artifact');
      box.fileId=file.id;
      box.source=file.content;
      const top=el('div','','wz-artifact-bar'), name=el('strong','');
      name.innerHTML=icon(html?'code':'file');
      name.append(el('span',file.name));
      name.title=file.name;
      top.append(name);
      box.append(top);
      if(html) {
        const inline=el('button',''),area=el('div','','wz-inline');
        area.hidden=true;
        inline.innerHTML=icon('eye')+'<span>Preview</span>';
        inline.onclick=()=>{
          area.hidden=!area.hidden;
          inline.setAttribute('aria-expanded',String(!area.hidden));
          inline.querySelector('span').textContent=area.hidden?'Preview':'Hide preview';
          area.replaceChildren();
          if(!area.hidden)area.append(previewFrame(file));
        };
        top.append(inline);
        box.append(area);
      }
      const openButton=el('button','','wz-open');
      openButton.innerHTML=icon('preview')+'Open preview';
      openButton.onclick=()=>showFile(file.id);
      top.append(openButton);
      const source=el('details','','wz-artifact-source');
      source.append(el('summary','View source'));
      source.ontoggle=()=>{
        if(!source.open || source.querySelector('pre'))return;
        const copy=el('button','Copy code');
        copy.onclick=async()=>{try{await navigator.clipboard.writeText(file.content);ui.toast('Code copied');}catch{ui.toast('Clipboard unavailable');}};
        source.append(copy,highlighted(file));
      };
      box.append(source);
      if(existing[i])existing[i].replaceWith(box);else shelf.append(box);
    });
    existing.slice(files.length).forEach(node=>node.remove());
  }
  function empty(key,title,body) {
    const box=el('div','','wz-empty');
    box.innerHTML=icon(key);
    box.append(el('b',title),el('p',body));
    return box;
  }
  function rebuildFiles() {
    const next=[];
    const cards=[...list.children];
    ui.session().messages.forEach((m,index)=>{
      if(m.role!=='assistant') return;
      (m.run?.files||[]).forEach((f,i)=>next.push({...f,id:m.id+'/file/'+i}));
      const card=cards[index];
      if(!card)return;
      const mine=()=>next.filter(f=>f.id.startsWith(m.id+'/') && (f.id.includes('/file/') || /\.html?$/i.test(f.name)));
      if(active===m) {paintArtifacts(card,mine());return;}
      card.querySelectorAll('.msg-body .code-block-wrap').forEach((block,i)=>{
        const lang=block.querySelector('.code-block-bar span')?.textContent?.trim().toLowerCase() || 'txt';
        const content=block.querySelector('code')?.textContent;
        if(!content) return;
        const ext=({javascript:'js',typescript:'ts',markdown:'md',python:'py'})[lang] ||
          (/^(html?|svg|css|js|ts|json|csv|md|xml|py)$/.test(lang)?lang:/^\s*(?:<!doctype html|<html)/i.test(content)?'html':/^\s*<svg/i.test(content)?'svg':'txt');
        const id=m.id+'/block/'+i;
        next.push({id,name:'Snippet '+(next.length+1)+'.'+ext,content});
        if(/^html?$/.test(ext)) {block.hidden=true;return;}
        const bar=block.querySelector('.code-block-bar');
        if(bar && !bar.querySelector('.wz-view')) {
          const b=el('button','Preview','wz-view');
          b.onclick=()=>showFile(id);
          bar.querySelector('span').after(b);
        }
      });
      if (!next.some(f=>f.id.startsWith(m.id+'/')) && /^\s*(?:<!doctype html|<html\b|<svg\b)/i.test(m.content)) {
        next.push({id:m.id+'/raw',name:/^\s*<svg/i.test(m.content)?'Image.svg':'Page.html',content:m.content});
      }
      const body=card.querySelector('.msg-body');
      body.hidden=next.some(f=>f.id===m.id+'/raw');
      paintArtifacts(card,mine());
    });
    next.push(...manual.values());
    // A code example in a final reply should not displace that reply's saved page.
    const preferred=files=>{
      const last=files.at(-1);
      if(!last?.id.includes('/block/'))return last;
      const prefix=last.id.split('/block/')[0]+'/file/';
      return files.findLast(f=>f.id.startsWith(prefix) && /\.html?$/i.test(f.name))||last;
    };
    const old=preferred(items);
    items=next;
    const latest=preferred(items);
    $('wz-preview').hidden=!latest || ui.current().view!=='chat';
    picker.replaceChildren(...items.map(f=>{
      const b=el('button','');
      b.innerHTML=icon(/\.html?$/i.test(f.name)?'globe':'file');
      b.append(el('span',f.name));
      b.onclick=()=>{picker.hidePopover();showFile(f.id);};
      return b;
    }));
    const keep=items.find(f=>f.id===selected?.id);
    const choice=keep && (old?.id===latest?.id || selected?.id!==old?.id)?keep:latest;
    const changed=choice?.id!==selected?.id || choice?.content!==selected?.content;
    selected=choice;
    if(changed) {
      mode='preview';
      if(tab==='preview')paintPreview();
    } else if(tab==='preview') {
      paintTabs();
      [...picker.children].forEach((b,i)=>b.setAttribute('aria-pressed',String(items[i]===selected)));
    }
  }
  let opened=[];
  function paintTabs() {
    opened=opened.filter(id=>items.some(f=>f.id===id));
    if(selected && !opened.includes(selected.id))opened.push(selected.id);
    const tabs=$('wz-tabs');
    tabs.replaceChildren(...opened.map(id=>{
      const f=items.find(f=>f.id===id);
      const group=el('div','');
      const b=el('button','');
      b.innerHTML=icon(/\.html?$/i.test(f.name)?'globe':'file');
      b.setAttribute('role','tab');
      b.setAttribute('aria-selected',String(f===selected));
      b.tabIndex=f===selected?0:-1;
      b.onkeydown=e=>{
        if(!['ArrowLeft','ArrowRight'].includes(e.key))return;
        e.preventDefault();
        showFile(opened[(opened.indexOf(id)+(e.key==='ArrowLeft'?-1:1)+opened.length)%opened.length]);
        tabs.querySelector('[aria-selected=true]')?.focus();
      };
      b.append(el('span',f.name));
      b.title=f.name;
      b.setAttribute('aria-pressed',String(f===selected));
      b.onclick=()=>showFile(id);
      const close=el('button','');
      close.innerHTML=icon('close');
      close.title='Close '+f.name;
      close.setAttribute('aria-label',close.title);
      close.onclick=()=>{
        opened=opened.filter(key=>key!==id);
        if(!opened.length)open('');
        else if(f===selected)showFile(opened.at(-1));
        else paintTabs();
      };
      group.append(b,close);
      return group;
    }));
    tabs.querySelector('[aria-pressed=true]')?.scrollIntoView({block:'nearest',inline:'nearest'});
  }
  const PREVIEW_CDNS=[
    'cdn.jsdelivr.net','unpkg.com','cdnjs.cloudflare.com','esm.sh','cdn.skypack.dev','ga.jspm.io',
    'cdn.tailwindcss.com','fonts.googleapis.com','fonts.gstatic.com','ajax.googleapis.com',
    'code.jquery.com','d3js.org','threejs.org'
  ].map(h=>'https://'+h).join(' ');
  function buildCsp({cdn=true,script=true}={}){
    if(!cdn){
      return "default-src 'none'; base-uri 'none'; form-action 'none'; img-src data: blob:; media-src data: blob:; font-src data:; style-src 'unsafe-inline'; script-src "+(script?"'unsafe-inline'":"'none'");
    }
    return [
      "default-src 'none'",
      "base-uri 'none'",
      "form-action 'none'",
      'img-src data: blob: '+PREVIEW_CDNS,
      'media-src data: blob: '+PREVIEW_CDNS,
      'font-src data: '+PREVIEW_CDNS,
      "style-src 'unsafe-inline' "+PREVIEW_CDNS,
      'script-src '+(script?"'unsafe-inline' 'unsafe-eval' 'wasm-unsafe-eval' blob: data: "+PREVIEW_CDNS:"'none'"),
      'worker-src blob: '+PREVIEW_CDNS,
      'connect-src data: blob: '+PREVIEW_CDNS
    ].join('; ');
  }
  function isLocalRef(raw){
    const v=String(raw||'').trim();
    if(!v || v.startsWith('#') || v.startsWith('//'))return false;
    if(/^(?:https?|data|blob|mailto|tel|javascript|about):/i.test(v))return false;
    return true;
  }
  function refsLocalAssets(source){
    if(typeof source!=='string' || !source)return false;
    const attrRe=/<(?:script|link|img|source|video|audio|embed|object|track)\b[^>]*\b(?:src|href|data|poster)\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s>"']+))/gi;
    let m;
    while((m=attrRe.exec(source))){
      const val=m[1]??m[2]??m[3]??'';
      const tag=m[0].slice(1,m[0].search(/[\s>]/));
      if(tag.toLowerCase()==='link' && !/rel\s*=\s*["']?(?:stylesheet|modulepreload|preload|icon|shortcut\s+icon|apple-touch-icon)/i.test(m[0]))continue;
      if(isLocalRef(val))return true;
    }
    const importMapRe=/<script\b[^>]*type\s*=\s*["']?importmap["']?[^>]*>([\s\S]*?)<\/script>/gi;
    while((m=importMapRe.exec(source))){
      try{
        const map=JSON.parse(m[1]);
        for(const table of [map?.imports,...Object.values(map?.scopes||{})]){
          if(!table || typeof table!=='object')continue;
          for(const target of Object.values(table)){
            if(typeof target==='string' && isLocalRef(target))return true;
          }
        }
      }catch{}
    }
    if(/(?:^|[;\s{(>])(?:import|export)\s+(?:[\s\S]*?\s+from\s+)?["'](?:\.\.?\/|\/)[^"']+["']/m.test(source))return true;
    if(/\bimport\s*\(\s*["'](?:\.\.?\/|\/)[^"']+["']\s*\)/.test(source))return true;
    const callRe=/\b(?:fetch|\.loadAsync|\.load)\s*\(\s*["']([^"']+)["']/g;
    while((m=callRe.exec(source))){
      const val=m[1];
      if(isLocalRef(val) && (/^(?:\.\.?\/|\/)/.test(val) || /\.[a-z0-9]{1,8}(?:[?#]|$)/i.test(val)))return true;
    }
    const cssUrlRe=/url\(\s*["']?([^"')]+)["']?\s*\)/gi;
    while((m=cssUrlRe.exec(source))){
      if(isLocalRef(m[1]))return true;
    }
    return false;
  }
  function injectHead(html,headSnippet){
    const src=String(html||''), snippet=String(headSnippet||'');
    const hasDoctype=/^\s*<!doctype\b/i.test(src);
    const headMatch=src.match(/<head(?:\s[^>]*)?>/i);
    const bodyIdx=src.search(/<body(?:\s|>)/i);
    if(headMatch && (bodyIdx===-1 || headMatch.index<bodyIdx)){
      const idx=headMatch.index+headMatch[0].length;
      const out=src.slice(0,idx)+snippet+src.slice(idx);
      return hasDoctype?out:'<!doctype html>'+out;
    }
    const htmlMatch=src.match(/<html(?:\s[^>]*)?>/i);
    if(htmlMatch && (bodyIdx===-1 || htmlMatch.index<bodyIdx)){
      const idx=htmlMatch.index+htmlMatch[0].length;
      const out=src.slice(0,idx)+'<head>'+snippet+'</head>'+src.slice(idx);
      return hasDoctype?out:'<!doctype html>'+out;
    }
    const doctypeMatch=src.match(/^\s*<!doctype\b[^>]*>/i);
    if(doctypeMatch){
      const idx=doctypeMatch[0].length;
      return src.slice(0,idx)+'<head>'+snippet+'</head>'+src.slice(idx);
    }
    return '<!doctype html><head>'+snippet+'</head>'+src;
  }
  function findSiblingArtifact(ref,currentFile){
    const clean=String(ref||'').split(/[?#]/,1)[0].replace(/^\.\//,'').replace(/^\/+/,'').toLowerCase();
    if(!clean)return null;
    const base=clean.split('/').at(-1);
    const sameTurn=items.filter(f=>f!==currentFile && f.content && !f.projectId);
    return sameTurn.find(f=>f.name.replace(/^\.\//,'').toLowerCase()===clean)
      || sameTurn.find(f=>f.name.split(/[\\/]/).at(-1).toLowerCase()===base)
      || null;
  }
  function inlineChatSiblings(html,currentFile){
    let out=String(html||'');
    out=out.replace(/<link\b[^>]*\bhref\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s>"']+))[^>]*>/gi,(tag,a,b,c)=>{
      if(!/rel\s*=\s*["']?stylesheet/i.test(tag))return tag;
      const ref=a??b??c??'';
      if(!isLocalRef(ref))return tag;
      const match=findSiblingArtifact(ref,currentFile);
      if(!match || !/\.css$/i.test(match.name))return tag;
      return '<style>'+String(match.content).replace(/<\/style/gi,'<\\/style')+'</style>';
    });
    out=out.replace(/<script\b([^>]*?)\bsrc\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s>"']+))([^>]*)>\s*<\/script>/gi,(tag,pre,a,b,c,post)=>{
      const ref=a??b??c??'';
      if(!isLocalRef(ref))return tag;
      const match=findSiblingArtifact(ref,currentFile);
      if(!match || !/\.(?:js|mjs)$/i.test(match.name))return tag;
      const attrs=(pre+' '+post).trim();
      return '<script'+(attrs?' '+attrs:'')+'>'+String(match.content).replace(/<\/script/gi,'<\\/script')+'</script>';
    });
    return out;
  }
  function paintPreview() {
    paintTabs();
    const seq=++previewSeq;
    activePreviewFrame=null;
    activePreviewToken='';
    hideAlert();
    stage.replaceChildren();
    const file=selected;
    panel.classList.toggle('wz-blank',!file);
    if(!file) {
      stage.append(empty('preview','No previews yet','Ask Wizza to create a web page or document. You can also open a code block from a reply.'));
      return;
    }
    [...picker.children].forEach((b,i)=>b.setAttribute('aria-pressed',String(items[i]===file)));
    const html=/\.html?$/i.test(file.name), svg=/\.svg$/i.test(file.name), md=/\.md$/i.test(file.name);
    const canRender=html||svg||md, render=canRender && mode==='preview';
    $('wz-render').disabled=!canRender;
    $('wz-render').setAttribute('aria-pressed',String(render));
    $('wz-source').setAttribute('aria-pressed',String(!render));
    $('wz-phone').disabled=!render;
    $('wz-cdn').disabled=!html || !render;
    $('wz-reload').disabled=!render && !file.projectId;
    if(!render) {stage.append(highlighted(file));return;}
    if(html){
      const prepared=file.projectId?file.content:inlineChatSiblings(file.content,file);
      const hasLocal=refsLocalAssets(prepared);
      if(file.projectId && hasLocal && ui.local() && window.wizzaHost?.project){
        window.wizzaHost.project('preview_serve',file.projectId,{path:file.name,content:file.content,allowCdn}).then(res=>{
          if(seq!==previewSeq)return;
          if(!res || res.error || !res.url){
            const fallback=previewFrame(file);
            activePreviewFrame=fallback;
            activePreviewToken=fallback._wzToken||'';
            stage.replaceChildren(fallback);
            showAlert('Local asset server unavailable: '+(res?.error||'failed to start'));
            return;
          }
          const frame=document.createElement('iframe');
          frame.title=file.name;
          frame.setAttribute('sandbox','allow-scripts allow-same-origin allow-forms allow-pointer-lock allow-modals allow-downloads');
          frame.setAttribute('allow','fullscreen; pointer-lock; autoplay; gamepad; accelerometer; gyroscope');
          frame.allowFullscreen=true;
          frame.tabIndex=0;
          frame.referrerPolicy='no-referrer';
          frame.src=res.url;
          activePreviewFrame=frame;
          activePreviewToken=res.token||'';
          stage.replaceChildren(frame);
        }).catch(()=>{
          if(seq!==previewSeq)return;
          const fallback=previewFrame(file);
          activePreviewFrame=fallback;
          activePreviewToken=fallback._wzToken||'';
          stage.replaceChildren(fallback);
          showAlert('Local asset server unavailable.');
        });
        return;
      }
      const frame=previewFrame(file);
      activePreviewFrame=frame;
      activePreviewToken=frame._wzToken||'';
      stage.append(frame);
      if(!file.projectId && hasLocal){
        showAlert('This HTML references local files. Connect its project folder (or generate the sibling files in chat) to load them.');
      }
      return;
    }
    stage.append(previewFrame(file));
  }
  // Serialized into the opaque preview only. No host storage or IPC bridge.
  function offlinePage(token){
    window.addEventListener('pointerdown',()=>{try{window.focus();}catch{}},{capture:true,passive:true});
    const emit=(kind,message)=>{
      try{parent.postMessage({__wzPreviewEvent:kind,token,message:String(message||'').slice(0,320)},'*');}catch{}
    };
    window.addEventListener('error',e=>emit('error',e.message||e.error||'Runtime error'));
    window.addEventListener('unhandledrejection',e=>emit('error',e.reason?.message||e.reason||'Unhandled promise rejection'));
    window.addEventListener('securitypolicyviolation',e=>emit('csp','Blocked '+(e.effectiveDirective||e.violatedDirective||'resource')+(e.blockedURI?': '+e.blockedURI:'')));
    function memoryStorage(){
      const values=new Map();
      const api={
        get length(){return values.size;},
        key(index){return [...values.keys()][index]??null;},
        getItem(key){return values.get(String(key))??null;},
        setItem(key,value){values.set(String(key),String(value));},
        removeItem(key){values.delete(String(key));},
        clear(){values.clear();}
      };
      return new Proxy(api,{
        get:(obj,key)=>key in obj?obj[key]:values.get(key),
        set(obj,key,value){obj.setItem(key,value);return true;},
        deleteProperty(obj,key){obj.removeItem(key);return true;},
        has:(obj,key)=>key in obj||values.has(key),
        ownKeys:()=>[...values.keys()],
        getOwnPropertyDescriptor(obj,key){
          if(values.has(key))return {configurable:true,enumerable:true,writable:true,value:values.get(key)};
        }
      });
    }
    for(const key of ['localStorage','sessionStorage']){
      try{void window[key];}catch{
        Object.defineProperty(window,key,{value:memoryStorage(),configurable:true});
      }
    }
    try{void document.cookie;}catch{
      const cookies=new Map();
      Object.defineProperty(document,'cookie',{
        get:()=>[...cookies].map(([k,v])=>k+'='+v).join('; '),
        set(value){
          const pair=String(value).split(';',1)[0],i=pair.indexOf('=');
          if(i>0)cookies.set(pair.slice(0,i).trim(),pair.slice(i+1));
        }
      });
    }
    for(const key of ['pushState','replaceState']){
      const original=history[key].bind(history);
      history[key]=(state,title,url)=>{
        try{return original(state,title,url);}
        catch(e){if(e.name!=='SecurityError')throw e;return original(state,title);}
      };
    }
    // Let the page's handlers run, but keep navigation and form data inside Preview.
    window.addEventListener('submit',e=>{if(e.target.method!=='dialog')e.preventDefault();});
    window.addEventListener('click',e=>{
      if(e.defaultPrevented)return;
      const link=e.target.closest?.('a[href],area[href]');
      if(!link)return;
      const href=link.getAttribute('href').trim();
      e.preventDefault();
      if(!href.startsWith('#'))return;
      if(href==='#'){scrollTo(0,0);return;}
      try{document.getElementById(decodeURIComponent(href.slice(1)))?.scrollIntoView();}catch{}
    });
  }
  function previewFrame(file) {
    const html=/\.html?$/i.test(file.name),svg=/\.svg$/i.test(file.name),md=/\.md$/i.test(file.name);
    const frame=document.createElement('iframe');
    frame.title=file.name;
    frame.setAttribute('sandbox',html?'allow-scripts allow-forms allow-pointer-lock allow-modals allow-downloads':'');
    frame.setAttribute('allow','fullscreen; pointer-lock; autoplay; gamepad; accelerometer; gyroscope');
    frame.allowFullscreen=true;
    frame.tabIndex=0;
    frame.referrerPolicy='no-referrer';
    const policy=buildCsp({cdn:html && allowCdn,script:html});
    let body=file.content;
    if(html){
      if(!file.projectId)body=inlineChatSiblings(body,file);
      const token=crypto.randomUUID?crypto.randomUUID():String(Math.random()).slice(2);
      frame._wzToken=token;
      const head='<meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="'+policy+'"><meta name="viewport" content="width=device-width,initial-scale=1"><script>('+offlinePage.toString()+')('+JSON.stringify(token)+');</script>';
      frame.srcdoc=injectHead(body,head);
      return frame;
    }
    if(md) body='<style>body{font:16px/1.65 system-ui;margin:6%;overflow-wrap:anywhere}pre{white-space:pre-wrap;background:#eee;padding:12px}img{max-width:100%}table,td,th{border-collapse:collapse;border:1px solid #ddd;padding:6px}</style>'+window.WizzaRender.html(body);
    if(svg) body='<style>body{display:grid;min-height:100vh;place-items:center;margin:0}svg{max-width:100%;height:auto}</style>'+body;
    frame.srcdoc='<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="'+policy+'"><meta name="viewport" content="width=device-width,initial-scale=1">'+body;
    return frame;
  }
  function showFile(id) {
    const file=items.find(f=>f.id===id);
    if(!file) return;
    selected=file;
    mode='preview';
    open('preview');
  }
  $('wz-render').onclick=()=>{mode='preview';paintPreview();};
  $('wz-source').onclick=()=>{mode='source';paintPreview();};
  $('wz-cdn').onclick=()=>{
    allowCdn=!allowCdn;
    try{localStorage.setItem('wizza.preview.cdn',allowCdn?'on':'off');}catch{}
    syncCdnButton();
    hideAlert();
    if(tab==='preview' && mode==='preview')paintPreview();
  };
  $('wz-alert-cdn').onclick=()=>{
    allowCdn=true;
    try{localStorage.setItem('wizza.preview.cdn','on');}catch{}
    syncCdnButton();
    hideAlert();
    if(tab==='preview' && mode==='preview')paintPreview();
  };
  $('wz-alert-dismiss').onclick=hideAlert;
  $('wz-phone').onclick=()=> $('wz-phone').setAttribute('aria-pressed',String(stage.classList.toggle('mobile')));
  $('wz-reload').onclick=()=>{
    if(selected.projectId && selected.projectId===ui.session().project?.id && ui.local())return previewProject(selected.name);
    paintPreview();
  };
  $('wz-copy').onclick=async()=>{
    try {await navigator.clipboard.writeText(selected.content);ui.toast('Source copied');}
    catch {ui.toast('Clipboard unavailable');}
  };
  $('wz-save').onclick=()=>{
    const a=document.createElement('a');
    a.download=selected.name.split(/[\\/]/).at(-1);
    a.href=URL.createObjectURL(new Blob([selected.content],{type:'text/plain;charset=utf-8'}));
    a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),30000);
  };
  function expand(on) {
    panel.classList.toggle('expanded',on);
    $('wz-preview-header').classList.toggle('expanded',on);
    const b=$('wz-expand');
    b.innerHTML=icon(on?'collapse':'expand');
    b.title=on?'Restore workspace':'Expand workspace';
    b.setAttribute('aria-label',b.title);
  }
  function open(page) {
    if(page) ui.closeRail();
    tab=page;
    panel.hidden=!page;
    $('wz-preview-header').hidden=!page;
    const trigger=$('wz-preview');
    trigger.setAttribute('aria-expanded',String(!!page));
    trigger.title=page?'Hide preview tabs':'Show preview tabs';
    trigger.setAttribute('aria-label',trigger.title);
    stage.replaceChildren();
    hideAlert();
    activePreviewFrame=null;
    activePreviewToken='';
    if(page==='preview') paintPreview();
    if(!page) {previewSeq++;stopPreviewServer();expand(false);}
  }
  ui.closeWorkspace=()=>{if(tab)open('');};
  $('wz-close').onclick=()=>{const b=$('wz-'+tab);open('');b?.focus();};
  $('wz-expand').onclick=()=>expand(!panel.classList.contains('expanded'));
  $('wz-preview').onclick=()=>open(tab?'':'preview');
  document.addEventListener('keydown',e=>{
    if(e.key==='Escape' && tab && !e.defaultPrevented && !document.querySelector('dialog[open],:popover-open')) {
      e.preventDefault();
      if(panel.classList.contains('expanded')) expand(false);
      else $('wz-close').click();
    }
  });
  function syncChat() {
    const session=ui.session();
    if(current!==session || (!session.messages.length && !chat.classList.contains('empty'))) {
      current=session;
      items=[];
      opened=[];
      manual.clear();
      selected=null;
      planOwner=null;
      ui.closeWorkspace();
    }
    const cards=[...list.children];
    session.messages.forEach((m,i)=>{if(m.role==='assistant' && cards[i])paintCard(m,cards[i]);});
    paintPlan();
    rebuildFiles();
    ui.refreshUsage(ui.telemetry());
  }
  new MutationObserver(syncChat).observe(list,{childList:true});
  // Switching between two blank conversations does not mutate the message list.
  new MutationObserver(()=>{
    if(!ui.session().messages.length) {
      if(current!==ui.session())syncChat();
      else syncAgent();
    }
  }).observe($('sessionList'),{childList:true});
  new MutationObserver(()=>{$('wz-preview').hidden=!items.length || !chat.classList.contains('active');if(!chat.classList.contains('active'))ui.closeWorkspace();}).observe(chat,{attributes:true,attributeFilter:['class']});
  new MutationObserver(syncAgent).observe($('privacy'),{childList:true});
  syncChat();
});
