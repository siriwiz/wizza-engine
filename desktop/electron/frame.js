document.addEventListener('DOMContentLoaded',()=>{
  const $=id=>document.getElementById(id), ui=window.wizzaUI;
  const icon=shape=>'<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'+shape+'</svg>';
  const btn=(id,label,shape)=>'<button id="'+id+'" aria-label="'+label+'" title="'+label+'">'+icon(shape)+'</button>';
  document.body.insertAdjacentHTML('afterbegin',
    '<div id="windowBar" role="toolbar" aria-label="Window controls">'+
    btn('frameSidebar','Toggle sidebar','<rect x="2" y="2" width="20" height="20" rx="2.5"/><path d="M9 2v20"/>')+
    btn('frameBack','Back (Alt+Left)','<path d="m15 5-7 7 7 7"/>')+
    btn('frameForward','Forward (Alt+Right)','<path d="m9 5 7 7-7 7"/>')+
    '<span class="dragSpace"></span></div>');
  const syncTabs=ui.mountSessionTabs($('windowBar'));
  const stack=[],same=(a,b)=>a&&b&&a.view===b.view&&(a.view!=='chat'||a.id===b.id);
  let index=-1;
  function find(dir){
    for(let i=index+dir;stack[i];i+=dir)
      if(ui.exists(stack[i])&&!same(stack[i],stack[index]))return i;
    return -1;
  }
  function update(){
    const now=ui.current();
    if(!same(now,stack[index])){
      stack.splice(index+1);stack.push(now);
      if(stack.length>100)stack.shift();index=stack.length-1;
    }
    $('frameSidebar').setAttribute('aria-expanded',String(!$('sidebar').inert));
    $('frameBack').disabled=find(-1)===-1;
    $('frameForward').disabled=find(1)===-1;
    syncTabs();
  }
  function go(dir){
    const target=find(dir);
    if(target!==-1&&ui.go(stack[target]))index=target;
    update();
  }
  $('frameSidebar').onclick=()=>($('sidebar').inert?$('btnToggleSidebar'):$('collapse')).click();
  $('frameBack').onclick=()=>go(-1);
  $('frameForward').onclick=()=>go(1);
  document.addEventListener('keydown',e=>{
    if(e.altKey&&!e.ctrlKey&&['ArrowLeft','ArrowRight'].includes(e.key)&&!document.querySelector('dialog[open]')){
      e.preventDefault();go(e.key==='ArrowLeft'?-1:1);
    }
  });
  const nav=new MutationObserver(update);
  nav.observe($('workspace'),{attributes:true,attributeFilter:['class']});
  nav.observe($('sessionList'),{childList:true});
  for(const tab of document.querySelectorAll('.nav-tab'))nav.observe(tab,{attributes:true,attributeFilter:['class']});
  update();

  // Mount the existing Studio controls once, keeping their bindings and persisted values.
  const telemetry=$('btnToggleTelemetry'),header=telemetry.closest('header');
  header.insertAdjacentHTML('beforeend',btn('quickToggle','Quick settings',
    '<path d="M3 7h2m6 0h10M3 17h10m6 0h2"/><circle cx="8" cy="7" r="3"/><circle cx="16" cy="17" r="3"/>'));
  header.insertAdjacentHTML('afterend',
    '<div id="quickPanel" role="region" aria-labelledby="railTitle" inert><div class="quickGrid">'+
    '<div class="quickHeading"><span id="railTitle">Settings</span>'+btn('quickClose','Close panel','<path d="M6 6l12 12M18 6 6 18"/>')+'</div></div></div>');
  const panel=$('quickPanel'),toggle=$('quickToggle'),grid=panel.firstElementChild;
  function mount(id){
    const dialog=$(id),view=document.createElement('div');
    dialog.querySelector('.dialog-title').remove();
    view.id=id;
    view.append(...dialog.childNodes);
    dialog.remove();grid.append(view);
    view.hidden=true;
    return view;
  }
  const settings=mount('settings'),hud=mount('telemetryRail');
  $('connect').insertAdjacentHTML('afterbegin',`
    <section id="lanAccess">
      <div class="setting-head"><h3>LAN access</h3><strong id="lanStatus">Off</strong></div>
      <p>Share this engine with OpenCode on a trusted private network. HTTP traffic is not encrypted.</p>
      <span id="networkLabel">Network address</span>
      <button type="button" id="lanAddress" aria-labelledby="networkLabel lanAddress" aria-haspopup="listbox" aria-expanded="false" popovertarget="lanNetworks"></button>
      <div id="lanNetworks" role="listbox" aria-labelledby="networkLabel" popover></div>
      <label>LAN API key<input id="lanKey" type="password" maxlength="256" autocomplete="new-password" placeholder="Generate or enter 24+ characters"></label>
      <div class="lanRow"><button id="lanGenerate">Generate</button><button id="lanCopyKey">Copy API key</button></div>
      <button id="lanToggle" disabled>Enable LAN access</button>
      <div id="lanLive" hidden><label>OpenCode base URL<input readonly id="lanURL"></label>
        <button id="lanCopyURL">Copy LAN URL</button></div>
      <p role="status" id="lanNote"></p>
      <p>Key saved on this PC when enabled. Sharing stops when Desktop closes.</p>
    </section>`);
  const address=$('lanAddress'),secret=$('lanKey'),share=$('lanToggle'),notice=$('lanNote');
  const menu=$('lanNetworks');
  const wired=icon('<rect x="3" y="4" width="18" height="13" rx="3"/><path d="M8 21h8m-4-4v4M7 9v3m5-3v3m5-3v3"/>');
  const wifi=icon('<path d="M2 8a16 16 0 0 1 20 0M5 12a11 11 0 0 1 14 0M9 16a5 5 0 0 1 6 0M12 20h.01"/>');
  function networkRow(item,trigger){
    const row=document.createElement('span');
    row.className='netRow';
    row.innerHTML='<i>'+(/wi-?fi|wlan|wireless/i.test(item.name)?wifi:wired)+'</i><span><strong></strong><small></small></span>'+
      icon(trigger?'<path d="m6 9 6 6 6-6"/>':'<path d="m5 12 4 4L19 6"/>');
    row.querySelector('strong').textContent=item.name;
    row.querySelector('small').textContent=item.ip;
    row.title=item.name+' '+item.ip;
    return row;
  }
  function renderNetworks(items,preferred){
    const current=items.find(x=>x.ip===preferred)||items[0];
    address.value=current?.ip||'';
    address.replaceChildren(current?networkRow(current,true):'No network available');
    menu.replaceChildren(...items.map(item=>{
      const option=document.createElement('button');
      option.type='button';
      option.setAttribute('role','option');
      option.setAttribute('aria-selected',String(item.ip===address.value));
      option.tabIndex=-1;
      option.append(networkRow(item,false));
      option.onclick=()=>{
        menu.hidePopover();
        renderNetworks(items,item.ip);
        address.focus();
        controls();
      };
      return option;
    }));
  }
  menu.addEventListener('toggle',()=>{
    const open=menu.matches(':popover-open');
    address.setAttribute('aria-expanded',String(open));
    if(open)menu.querySelector('[aria-selected=true]')?.focus({preventScroll:true});
  });
  address.addEventListener('keydown',e=>{
    if(['ArrowUp','ArrowDown'].includes(e.key)){e.preventDefault();menu.showPopover();}
  });
  menu.onkeydown=e=>{
    const options=[...menu.children],i=options.indexOf(document.activeElement);
    const next={ArrowDown:i+1,ArrowUp:i-1,Home:0,End:options.length-1}[e.key];
    if(next!==undefined){e.preventDefault();options[(next+options.length)%options.length].focus();}
    if(e.key==='Escape'||e.key==='Tab'){
      if(e.key==='Escape')e.preventDefault();
      menu.hidePopover();address.focus();
    }
  };
  let active=false,saved=false;
  function controls(){
    address.disabled=active||!address.value;secret.disabled=$('lanGenerate').disabled=active;
    $('lanCopyKey').disabled=!saved&&!secret.value;
    share.disabled=!active&&(!address.value||(!secret.value&&!saved));
    share.textContent=active?'Disable LAN access':'Enable LAN access';
  }
  async function access(action){
    share.disabled=true;
    try{
      const data=await window.wizzaHost.lan(action,address.value,action==='start'?secret.value:'');
      active=!!data.url;saved=data.saved;
      const last=active?new URL(data.url).hostname:address.value;
      renderNetworks(data.addresses,last);
      if(active)secret.value='';
      secret.placeholder=saved?'Saved key · leave blank to reuse':'Generate or enter 24+ characters';
      $('lanStatus').textContent=active?'On · '+new URL(data.url).port:'Off';
      $('lanLive').hidden=!active;
      $('lanURL').value=data.url;
      notice.textContent=data.error||(!active&&!address.value?'No private IPv4 address found.':action==='copyKey'?'API key copied.':active?'Start the local engine if it is offline.':'');
    }catch{notice.textContent='Could not update sharing. Reopen Settings.';}
    controls();
  }
  secret.oninput=()=>{notice.textContent='';controls();};
  $('lanGenerate').onclick=()=>{
    secret.value='wz_'+Array.from(crypto.getRandomValues(new Uint8Array(32)),b=>b.toString(16).padStart(2,'0')).join('');
    controls();notice.textContent='New key ready. Enable LAN to apply.';
  };
  async function copyLAN(value,label){
    try{await navigator.clipboard.writeText(value);notice.textContent=label+' copied.';}
    catch{notice.textContent='Clipboard unavailable.';}
  }
  $('lanCopyKey').onclick=()=>secret.value?copyLAN(secret.value,'API key'):access('copyKey');
  $('lanCopyURL').onclick=()=>copyLAN($('lanURL').value,'LAN URL');
  share.onclick=()=>access(active?'stop':'start');
  $('settings').querySelector('[data-tab=connect]').addEventListener('click',()=>access('state'));
  access('state');
  const gen=$('gen');
  settings.querySelector('.settings-foot').remove();
  gen.insertAdjacentHTML('afterbegin',
    '<div class="quickContext"><div class="quickTitle"><strong id="contextTitle">Context length</strong><span id="activeContext"></span></div>'+
    '<div id="contextChoices" role="group" aria-labelledby="contextTitle" aria-describedby="contextHint"></div>'+
    '<div id="contextHint" role="status"></div></div>');
  const choices=$('contextChoices');
  const extra=document.createElement('details');
  extra.id='extraSampling';
  extra.innerHTML='<summary>Advanced sampling</summary>';
  gen.querySelector('.sampling-row').before(extra);
  for(const [key,label,min,max] of ui.samplingLimits){
    const row=document.createElement('label'),field=document.createElement('input');
    row.textContent=label;
    Object.assign(field,{type:'number',min,max,step:'any',inputMode:'decimal',placeholder:'Auto',name:key});
    field.value=ui.samplingValue(key)??'';
    field.oninput=()=>{
      const ok=field.validity.valid;
      field.setAttribute('aria-invalid',String(!ok));
      ui.setSampling(key,ok?field.valueAsNumber:null);
    };
    field.onchange=()=>{
      field.value=ui.samplingValue(key)??'';
      field.setAttribute('aria-invalid','false');
    };
    row.append(field);extra.append(row);
  }
  let displayedSource;
  ui.refreshSamplingFields=source=>{
    if(displayedSource===source)return;
    displayedSource=source;
    for(const input of extra.querySelectorAll('input')){
      input.value=source.desktopSampling?.[input.name]??'';
      input.setAttribute('aria-invalid','false');
    }
  };
  const reset=$('btnResetSampling');
  reset.title='Restore sampling defaults for this model';
  reset.addEventListener('click',e=>{
    e.stopImmediatePropagation();
    extra.querySelectorAll('input').forEach(input=>{input.value='';});
    ui.resetQuickSampling();
  },true);
  hud.querySelector('p').remove();
  hud.insertAdjacentHTML('afterbegin','<div class="quickTitle"><strong id="rateTitle">Decode</strong><span id="railPhase"></span></div>');
  $('hudTpsBadge').insertAdjacentHTML('afterend',
    '<dl id="railStats"></dl><div id="railWarning" hidden></div><h3>Hardware</h3>');
  $('hudHitText').parentElement.before(Object.assign(document.createElement('h3'),{textContent:'Engine'}));
  for(const name of ['hudCpuText','hudRamText']){
    const row=$(name).parentElement,bar=row.nextElementSibling;
    hud.querySelector('h3:last-of-type').before(row,bar);
  }
  const stats=[['Prefill','prefillRate'],['First token','firstToken'],['First answer','answerDelay'],
    ['Input','newCount'],['Output','outCount'],['Free VRAM','memoryFree']].map(([label,id])=>{
      const value=document.createElement('dd');
      $('railStats').append(Object.assign(document.createElement('dt'),{textContent:label}),value);
      return ()=>{value.textContent=$(id).textContent;};
    });
  ui.refreshRail=data=>{
    if(hud.hidden)return;
    const live=data?.model_state,recent=live?.requests?.[0];
    const last=live?.state==='idle'&&recent&&recent.gen===live.gen?recent:null;
    const speed=last?.decode_tok_s??live?.tok_s;
    $('railPhase').textContent=data?$('phasePill').textContent:'Offline';
    $('rateTitle').textContent=last?'Last decode':'Decode';
    $('hudTpsBadge').textContent=Number.isFinite(speed)?speed.toFixed(1)+' token/s':'— token/s';
    for(const sync of stats)sync();
    const warning=$('railWarning');
    warning.textContent=data?$('pressure').textContent:'Start the local engine to see live metrics.';
    warning.hidden=!!data&&!warning.textContent;
    hud.classList.toggle('noData',!data);
    if(!data){
      hud.querySelectorAll('output,dd').forEach(el=>{el.textContent='—';});
      hud.querySelectorAll('.track i').forEach(el=>{el.style.width='0%';});
    }
  };
  let localModel,engineStatus,externalEngine;
  const formatContext=n=>n===1048576?'1M':n%1024?n.toLocaleString('en-US'):n/1024+'K';
  function refreshContext(){
    const local=ui.local(),model=localModel;
    const active=local&&engineStatus==='online'&&ui.contextLength();
    $('activeContext').textContent=active?'Active '+formatContext(active):'';
    extra.hidden=!local;
    const usable=local&&model?.contexts?.length&&!externalEngine;
    const cap=model&&ui.contextCap(model);
    for(const b of choices.children){
      b.disabled=!usable;
      b.setAttribute('aria-pressed',String(Number(b.value)===(cap||0)));
    }
    $('contextHint').textContent=!local?'Context is managed by the connected provider.':
      externalEngine?'Context is managed by the other Wizza session.':
      !model?'Select a local model first.':
      !model.contexts?'Reopen Wizza Desktop to enable context settings.':
      !usable?'This model uses automatic sizing.':
      cap&&active===cap?(cap>262144?'Long contexts use extra RAM and VRAM.':'This window is active for the current session.'):
      cap>262144?'Next start · '+formatContext(cap)+' uses extra RAM and VRAM.':
      cap?'Next start · Up to '+formatContext(cap)+'. AutoTune may choose less.':
      'AutoTune chooses the size at startup.';
    if(usable && model.contexts.at(-1)<1048576)
      $('contextHint').textContent+=' Model limit '+formatContext(model.contexts.at(-1))+'.';
  }
  ui.updateQuickSettings=(model,status,external)=>{
    localModel=model;engineStatus=status;externalEngine=external;
    choices.replaceChildren();
    for(const size of [0,...(model?.contexts||[])]){
      const b=document.createElement('button');
      b.value=String(size);b.textContent=size?formatContext(size):'Auto';
      if(size)b.title=size.toLocaleString('en-US')+' tokens';
      b.onclick=()=>{
        const key='contextCap:'+model.key;
        if(size)localStorage.setItem(key,String(size));else localStorage.removeItem(key);
        refreshContext();
      };
      choices.append(b);
    }
    refreshContext();
  };
  function showRail(page){
    const monitor=page==='telemetry',isSettings=page==='settings';
    if($('effortMenu').matches(':popover-open'))$('effortMenu').hidePopover();
    if(page)ui.closeWorkspace?.();
    panel.inert=!page;
    settings.hidden=!isSettings;
    hud.hidden=!monitor;
    hud.open=monitor; // Studio's polling scheduler uses this flag.
    $('railTitle').textContent=monitor?'Telemetry':'Settings';
    for(const button of [telemetry,$('device'),toggle]){
      button.setAttribute('aria-controls','quickPanel');
      button.setAttribute('aria-expanded',String(button===toggle?isSettings:monitor));
    }
    if(isSettings)refreshContext();
    if(monitor){ui.refreshRail(ui.telemetry());void ui.poll();}
    else ui.queuePoll();
  }
  ui.closeRail=()=>showRail(null);
  function dismiss(){
    const owner=hud.hidden?toggle:telemetry;
    showRail(null);owner.focus({preventScroll:true});
  }
  ui.showSettings=connection=>{
    const tab=connection?'connect':'gen';
    gen.hidden=connection;$('connect').hidden=!connection;
    settings.querySelectorAll('[data-tab]').forEach(b=>{
      b.classList.toggle('active',b.dataset.tab===tab);
      b.setAttribute('aria-pressed',String(b.dataset.tab===tab));
    });
    showRail('settings');
    $('settingsBody').scrollTop=0;
  };
  $('quickClose').onclick=dismiss;
  toggle.onclick=()=>settings.hidden?ui.showSettings(false):dismiss();
  telemetry.onclick=$('device').onclick=()=>hud.hidden?showRail('telemetry'):dismiss();
  $('settingsBody').addEventListener('scroll',()=>{
    if($('effortMenu').matches(':popover-open'))$('effortMenu').hidePopover();
  });
  showRail(null);
  new MutationObserver(()=>{if(!settings.hidden)refreshContext();}).observe($('stateContext'),{childList:true});
  document.addEventListener('keydown',e=>{
    if(e.key==='Escape'&&!panel.inert&&!document.querySelector('dialog[open],:popover-open')&&!e.defaultPrevented){
      e.preventDefault();dismiss();
    }
  });

  const editor=document.createElement('dialog');
  editor.id='msgEditor';editor.setAttribute('aria-labelledby','msgEditTitle');
  editor.innerHTML='<form method="dialog"><h3 id="msgEditTitle"></h3><textarea rows="6" aria-label="Message text"></textarea>'+
    '<p></p><footer><button value="cancel" formnovalidate>Cancel</button><button value="apply"></button></footer></form>';
  document.body.append(editor);
  async function changeMessage(card,remove){
    if(ui.streaming())return ui.toast('Stop generation first.');
    const session=ui.session(),msg=session.messages.find(m=>m.id===card.dataset.msgId);
    if(!msg)return;
    if(remove){
      const preview=(msg.content||'').trim().slice(0,180);
      if(await window.wizzaConfirm('deleteMessage',preview)&&session===ui.session()&&!ui.streaming()&&session.messages.includes(msg))
        ui.revise(msg,null);
      return;
    }
    const field=editor.querySelector('textarea'),apply=editor.querySelector('[value=apply]');
    $('msgEditTitle').textContent='Edit message';
    editor.querySelector('p').textContent='Changes are saved locally. Other replies stay as they are.';
    field.value=msg.content||'';field.required=true;
    field.oninput=()=>{apply.disabled=!field.value.trim();};
    field.oninput();
    apply.textContent='Save changes';
    editor.returnValue='';
    editor.onclose=()=>{
      if(editor.returnValue==='apply'&&session===ui.session()&&!ui.streaming())
        ui.revise(msg,field.value.trim());
    };
    editor.showModal();
    field.focus();
  }
  const shapes={
    copy:'<rect x="8" y="8" width="13" height="13" rx="2.5"/><path d="M15 5V4a1 1 0 0 0-1-1H5a2 2 0 0 0-2 2v9a1 1 0 0 0 1 1h1"/>',
    edit:'<path d="m4 16 12-12a2.8 2.8 0 0 1 4 4L8 20l-5 1zM14 6l4 4"/>',
    delete:'<path d="M3 6h18M9 6V3h6v3M5 6l1 14a1 1 0 0 0 1 1h10a1 1 0 0 0 1-1l1-14M10 10v7m4-7v7"/>',
    retry:'<path d="M20 10a8 8 0 0 0-14-4L4 8m0-5v5h5M4 14a8 8 0 0 0 14 4l2-2m0 5v-5h-5"/>'
  };
  function tool(b,key,label){
    b.title=label;b.setAttribute('aria-label',label);b.innerHTML=icon(shapes[key]);
  }
  function styleCard(card){
    const actions=card.querySelector('.msg-actions');
    if(!actions||actions.dataset.ready)return;
    actions.dataset.ready='true';
    const copy=actions.querySelector('.act-copy-msg'),regen=actions.querySelector('.act-regen-msg');
    tool(copy,'copy','Copy message');
    for(const key of ['edit','delete']){
      const button=document.createElement('button');
      button.className='act-'+key+'-msg';
      tool(button,key,key==='edit'?'Edit message':'Delete message');
      button.onclick=()=>changeMessage(card,key==='delete');
      actions.insertBefore(button,regen);
    }
    if(regen){
      tool(regen,'retry','Regenerate reply');
      regen.onclick=e=>{
        if(ui.local()&&!document.body.classList.contains('engineLive')){
          e.stopPropagation();ui.toast('Start the engine to regenerate this reply.');
        }
      };
    }
    if(ui.session().messages[Number(copy.dataset.idx)]?.edited)
      card.querySelector('.msg-foot').insertAdjacentHTML('beforeend','<span class="editNote">Edited</span>');
  }
  const list=$('messageList');
  list.querySelectorAll('.msg-card').forEach(styleCard);
  new MutationObserver(records=>{
    for(const record of records)for(const card of record.addedNodes)
      if(card.classList?.contains('msg-card'))styleCard(card);
  }).observe(list,{childList:true});
  const themes=[
    ['dark','Dark','<path d="M20.9 13A9 9 0 0 1 11 3.1 9 9 0 1 0 20.9 13Z"/>'],
    ['light','White','<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>'],
    ['glass','Glass','<rect x="3" y="8" width="13" height="13" rx="3"/><path d="M8 8V6a3 3 0 0 1 3-3h7a3 3 0 0 1 3 3v7a3 3 0 0 1-3 3h-2M7 14l2-2m-1 6 5-5"/>']
  ];
  const themeButton=$('theme'),root=document.documentElement;
  const themeOptions='<div class="appearance" role="group" aria-label="Theme">'+
    themes.map(([key,label])=>'<button type="button" data-appearance="'+key+'"><span aria-hidden="true"></span>'+label+'</button>').join('')+'</div>';
  document.body.insertAdjacentHTML('beforeend','<div popover id="themeMenu"><div class="quickTitle"><strong>Appearance</strong></div>'+themeOptions+'</div>');
  const themeMenu=$('themeMenu'),reduced=matchMedia('(prefers-reduced-transparency: reduce)');
  themeButton.onclick=null;
  themeButton.popoverTargetElement=themeMenu;
  const syncMaterial=()=>window.wizzaHost.theme(reduced.matches&&root.dataset.theme==='glass'?'dark':root.dataset.theme);
  reduced.addEventListener('change',syncMaterial);
  function chooseTheme(value){
    const [key,label,shape]=themes.find(([id])=>id===value)||themes[0];
    root.dataset.theme=key;
    root.classList.toggle('dark',key!=='light');
    themeButton.innerHTML=icon(shape);
    themeButton.title='Theme: '+label;
    themeButton.setAttribute('aria-label',themeButton.title);
    themeMenu.querySelectorAll('[data-appearance]').forEach(button=>{
      button.setAttribute('aria-pressed',String(button.dataset.appearance===key));
    });
    syncMaterial();
    ui.refreshTheme();
  }
  themeMenu.querySelectorAll('[data-appearance]').forEach(button=>button.onclick=()=>{
    chooseTheme(button.dataset.appearance);
    try{localStorage.setItem('wizza_theme',root.dataset.theme);}catch{}
    if(themeMenu.matches(':popover-open'))themeMenu.hidePopover();
  });
  let savedTheme;
  try{savedTheme=localStorage.getItem('wizza_theme');}catch{}
  chooseTheme(savedTheme);
  window.wizzaHost.addEventListener('styles',()=>{
    for(const link of document.querySelectorAll('link[rel="stylesheet"]')){
      const u=new URL(link.href); u.searchParams.set('rev',Date.now());link.href=u.href;
    }
  });
});