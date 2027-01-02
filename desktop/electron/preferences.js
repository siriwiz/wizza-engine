// The settings page participates in the same view history as Chat and Models.
document.addEventListener('DOMContentLoaded',()=>{
  'use strict';
  const $=id=>document.getElementById(id),ui=window.wizzaUI,root=document.documentElement;
  const page=$('view-preferences'), key='wizza.preferences.v1';
  const paths={
    general:'M4 6h7m4 0h5M4 12h3m4 0h9M4 18h9m4 0h3 M11 4h4v4h-4zM7 10h4v4H7zM13 16h4v4h-4z',
    models:'m12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5',
    instructions:'M5 3h14v18H5zM9 8h6M9 12h6M9 16h3',
    tools:'M9 3v5m6-5v5M6 8h12v4a6 6 0 0 1-12 0zM12 18v3',
    search:'M18 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0M16 15l5 6',
    arrow:'M6 18 18 6M7 6h11v11',back:'m10 5-7 7 7 7M3 12h18',
    check:'m5 12 4 4L19 6'
  };
  const icon=id=>'<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+paths[id]+'"/></svg>';
  const sections=[
    ['general','General','theme appearance dark white glass text size enter shortcut chat activity'],
    ['models','Models','library gguf folder model install connection endpoint'],
    ['instructions','Instructions','system prompt custom behavior'],
    ['tools','Tools & integrations','agent files web search internet duckduckgo bing mcp servers powershell git permissions preview approve approval smart auto ask full access']
  ];
  const row=(heading,description,control)=>'<div class="pref-row"><div><b>'+heading+'</b><p>'+description+'</p></div>'+control+'</div>';
  const action=(id,label)=>'<button class="pref-action" id="'+id+'">'+label+'</button>';
  const choices=(id,name,buttons)=>'<div class="pref-choice" role="group" aria-label="'+name+'" id="'+id+'">'+buttons.map(([value,label])=>'<button data-value="'+value+'">'+label+'</button>').join('')+'</div>';
  page.innerHTML=
    '<aside class="pref-rail"><h1>Your settings</h1><label>'+icon('search')+'<input id="pref-search" type="search" aria-label="Search settings" placeholder="Search settings…"></label>'+
    '<nav aria-label="Settings sections">'+sections.map(([id,title])=>'<button data-section="'+id+'">'+icon(id)+title+'</button>').join('')+'<p hidden id="pref-none">No matching settings</p></nav>'+
    '<button id="pref-back">'+icon('back')+'Back</button></aside>'+
    '<div class="pref-scroll"><div class="pref-main">'+
    '<section id="pref-general"><h2>General</h2><h3>Appearance</h3>'+
    '<div id="pref-themes" role="group" aria-label="Theme">'+[['dark','Dark'],['light','White'],['glass','Glass']].map(([id,title])=>
      '<button data-look="'+id+'"><span class="pref-sample"><i></i><i></i><i></i></span><span>'+title+icon('check')+'</span></button>').join('')+'</div>'+
    '<h3>Chat</h3><div class="pref-group">'+
    row('Text size','Adjust the text in chat messages.',choices('pref-font','Text size',[['14','Small'],['15','Default'],['17','Large']]))+
    row('Send message','Shift + Enter always starts a new line.',choices('pref-send','Send message',[['enter','Enter'],['ctrl','Ctrl + Enter']]))+
    row('Expand Activity','Show tool calls and thoughts below replies.', '<input type="checkbox" role="switch" aria-label="Expand Activity" id="pref-activity">')+
    '</div></section>'+
    '<section hidden id="pref-models"><h2>Models</h2><h3>Local engine</h3><div class="pref-group">'+
    row('Selected model','<span id="pref-model-name"></span>',action('pref-library','Manage models '+icon('arrow')))+
    row('Model folder','<span id="pref-dir"></span><br><span id="pref-space"></span>','<div class="pref-buttons">'+action('pref-reset-folder','Use default')+action('pref-folder','Choose folder')+'</div>')+
    '</div><h3>Connection</h3><div class="pref-group">'+row('Chat provider','<span id="pref-provider"></span>',action('pref-local','Use local'))+
    '<div id="pref-endpoint"><p>Changing the URL clears the API key. Messages and chat history go to the selected provider. Agent tools require local Wizza.</p></div></div></section>'+
    '<section hidden id="pref-instructions"><h2>Instructions</h2><h3>System prompt</h3><p>These instructions apply to new messages in all chats. Changes are saved automatically.</p>'+
    '<textarea id="pref-prompt" spellcheck="false" aria-label="System prompt" placeholder="How should Wizza respond?"></textarea><div class="pref-buttons" id="pref-presets"></div></section>'+
    '<section hidden id="pref-tools"><div class="tools-title"><h2>Tools &amp; integrations</h2><label>Agent tools<input id="pref-agent" type="checkbox" role="switch" aria-label="Agent tools"></label></div>'+
    '<h3>Approve for me</h3><div id="approval-modes" role="group" aria-label="Approval mode"></div>'+
    '<p class="approval-note">Web searches ask before sharing a query unless you choose Full Access. Full Access applies to all local chats in this profile until you switch it off.</p>'+
    '<div class="integration-head"><div><h3>MCP servers</h3><p id="pref-count"></p></div><div class="pref-buttons"><button id="pref-refresh" class="pref-action" title="Refresh servers" aria-label="Refresh servers"></button>'+action('pref-import','Import JSON')+action('pref-mcp','Add server')+'</div></div>'+
    '<div id="pref-servers"></div><p id="pref-status" role="alert"></p>'+
    '<div class="integration-head"><div><h3>Built-in tools</h3><p>Connect a folder in Chat to use project tools.</p></div><input type="search" id="pref-filter" aria-label="Filter tools" placeholder="Filter tools…"></div>'+
    '<div id="pref-list"></div><p id="pref-noresults" hidden>No matching tools</p></section></div></div>';
  let prefs={},section='general',previous={view:'chat',id:ui.session().id},last=ui.current();
  try {prefs=JSON.parse(localStorage.getItem(key))||{};} catch{}
  function paint(){
    root.dataset.chatText=['14','17'].includes(prefs.font)?prefs.font:'15';
    root.dataset.sendBy=prefs.send==='ctrl'?'ctrl':'enter';
    root.dataset.activity=prefs.activity?'open':'closed';
    for(const [id,value] of [['pref-font',root.dataset.chatText],['pref-send',root.dataset.sendBy]]){
      for(const b of $(id).children)b.setAttribute('aria-pressed',String(b.dataset.value===value));
    }
    $('pref-activity').checked=!!prefs.activity;
    for(const b of $('pref-themes').children)b.setAttribute('aria-pressed',String(root.dataset.theme===b.dataset.look));
  }
  function save(field,value){
    prefs[field]=value;
    try{localStorage.setItem(key,JSON.stringify(prefs));}catch{ui.toast('Preferences could not be saved');}
    paint();
  }
  for(const b of $('pref-themes').children)b.onclick=()=>document.querySelector('#themeMenu [data-appearance="'+b.dataset.look+'"]').click();
  for(const prop of ['font','send'])for(const b of $('pref-'+prop).children)b.onclick=()=>save(prop,b.dataset.value);
  $('pref-activity').onchange=()=>{
    save('activity',$('pref-activity').checked);
    for(const d of document.querySelectorAll('#messageList .wz-events'))d.open=prefs.activity;
  };
  new MutationObserver(paint).observe(root,{attributes:true,attributeFilter:['data-theme']});
  paint();
  // Capture before the Studio composer handles Enter. Keep IME composition intact.
  $('chatInput').addEventListener('keydown',e=>{
    if(root.dataset.sendBy==='ctrl' && e.key==='Enter'&&!e.ctrlKey&&!e.metaKey)e.stopImmediatePropagation();
  },true);
  const folderBar=document.querySelector('#view-models .lib-folders');
  const source=sel=>folderBar?.querySelector(sel);
  function models(){
    $('pref-model-name').textContent=$('localName').textContent;
    $('pref-dir').textContent=source('.lib-location strong')?.textContent||'Scanning…';
    const space=source('.lib-location span')?.textContent||'';
    $('pref-space').textContent=space.includes('Unavailable')?'':space;
    $('pref-folder').disabled=!source('.lib-soft')||source('.lib-soft').disabled;
    $('pref-reset-folder').hidden=!source('.lib-link')||source('.lib-link').hidden;
    $('pref-reset-folder').disabled=!!source('.lib-link')?.disabled;
    $('pref-provider').textContent=ui.local()?'Wizza local engine':'External OpenAI-compatible endpoint';
    $('pref-local').disabled=ui.local();
  }
  const observeModels=new MutationObserver(()=>{if(page.classList.contains('active')&&section==='models')models();});
  for(const el of [folderBar,$('localName')])if(el)observeModels.observe(el,{childList:true,attributes:true,subtree:true});
  $('pref-folder').onclick=()=>source('.lib-soft')?.click();
  $('pref-reset-folder').onclick=()=>source('.lib-link')?.click();
  $('pref-library').onclick=()=>$('modelsTab').click();
  // Move the actual provider fields while this page is open. Keep a single password field.
  const fields=['cfgBaseUrl','cfgModel','cfgApiKey'].map(id=>{
    const field=$(id).closest('label'),anchor=document.createComment(id);
    field.before(anchor);
    return {field,anchor};
  });
  function placeFields(inPage){
    for(const {field,anchor} of fields){
      if(inPage)$('pref-endpoint').append(field);else anchor.after(field);
    }
  }
  $('pref-local').onclick=()=>{$('btnResetBaseUrl').click();models();};
  $('cfgBaseUrl').addEventListener('input',models);
  const prompt=$('cfgSystemPrompt');
  $('pref-prompt').oninput=()=>{
    prompt.value=$('pref-prompt').value;
    prompt.dispatchEvent(new Event('input',{bubbles:true}));
  };
  for(const preset of document.querySelectorAll('#sysPresets [data-preset]')){
    const b=document.createElement('button');
    b.textContent=preset.textContent;
    b.className='pref-action';
    b.onclick=()=>{preset.click();$('pref-prompt').value=prompt.value;};
    $('pref-presets').append(b);
  }
  function tools(){
    const agent=$('wz-agent');
    $('pref-agent').checked=agent.getAttribute('aria-pressed')==='true';
    $('pref-agent').disabled=agent.disabled;
    for(const id of ['pref-mcp','pref-import','pref-refresh'])$(id).disabled=window.WizzaTools.busy()||ui.streaming();
    window.WizzaTools.settings($('pref-list'),$('pref-count'),ui.local()&&!ui.streaming()&&$('pref-agent').checked);
  }
  $('pref-agent').onchange=()=>{$($('pref-agent').checked?'wz-agent':'wz-chat').click();tools();};

  window.addEventListener('wizza-tools-changed',()=>{if(page.classList.contains('active')&&section==='tools')tools();});
  function show(id){
    section=id;
    for(const b of page.querySelectorAll('[data-section]')){
      const current=b.dataset.section===section;
      if(current)b.setAttribute('aria-current','page');else b.removeAttribute('aria-current');
      $('pref-'+b.dataset.section).hidden=!current;
    }
    if(id==='models')models();
    if(id==='instructions')$('pref-prompt').value=prompt.value;
    if(id==='tools'){tools();void window.WizzaTools.request('list');}
    page.querySelector('.pref-scroll').scrollTop=0;
  }
  const search=$('pref-search'),nav=[...page.querySelectorAll('[data-section]')];
  for(const b of nav)b.onclick=()=>show(b.dataset.section);
  search.oninput=()=>{
    const q=search.value.trim().toLowerCase();
    nav.forEach((b,i)=>b.hidden=!sections[i].join(' ').toLowerCase().includes(q));
    const first=nav.find(b=>!b.hidden);
    $('pref-none').hidden=!!first;
    if(first&&!nav.find(b=>b.dataset.section===section&&!b.hidden))show(first.dataset.section);
  };
  function back(){
    if(ui.exists(previous)&&ui.go(previous))return;
    ui.go({view:'chat',id:ui.session().id});
  }
  $('pref-back').onclick=back;
  document.addEventListener('keydown',e=>{
    if(e.defaultPrevented||document.querySelector('dialog[open],:popover-open'))return;
    if(e.ctrlKey&&e.key===','){e.preventDefault();$('preferencesTab').click();}
    if(e.key==='Escape'&&page.classList.contains('active')&&$('quickPanel').inert){
      if(search.value){search.value='';search.oninput();}else back();
    }
  });
  function navigate(){
    const now=ui.current();
    if(now.view==='preferences' && last.view!=='preferences'){
      previous=last;
      ui.closeWorkspace();ui.closeRail();
      placeFields(true);
      search.value='';search.oninput();
      show(section);
    }else if(now.view!=='preferences' && last.view==='preferences'){
      placeFields(false);
    }
    last=now;
  }
  const observer=new MutationObserver(navigate);
  for(const v of document.querySelectorAll('.view-pane'))observer.observe(v,{attributes:true,attributeFilter:['class']});
  observer.observe($('sessionList'),{childList:true});
  navigate();
});