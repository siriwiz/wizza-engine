(() => {
  const $=id=>document.getElementById(id), bridge=window.chrome.webview;
  let info, current, waiting=null, switching=null, sent=false;
  // One modal for local actions. Tool permissions use their own approval channel.
  const trash='M4 6h16M9 6V3h6v3M6 6l1 14a1 1 0 0 0 1 1h8a1 1 0 0 0 1-1l1-14M10 10v7m4-7v7';
  const decisions={
    deleteMessage:['Delete message?', 'Only this message will be removed. The rest of the conversation will stay intact.', 'Delete message', 'danger',trash],
    deleteChat:['Delete chat?', 'This permanently deletes all messages in this chat.', 'Delete chat', 'danger',trash],
    clearChat:['Clear messages?', 'All messages will be permanently removed. The chat will stay in your workspace.', 'Clear messages', 'danger',
      'M4 16l-1-1a2 2 0 0 1 0-3l9-9a2 2 0 0 1 3 0l6 6a2 2 0 0 1 0 3l-9 9H9l-5-5Zm2-7 9 9m-5 3h11'],
    resetUsage:['Clear statistics?', 'Usage history for all models in this profile will be permanently deleted. Your chats will stay intact.', 'Clear statistics', 'danger',
      'M4 5v15h16M9 15v-3m5 3V6m5 9V9'],
    stopEngine:['Stop engine?', 'Wizza will unload the model to free GPU memory. Active API requests will end.', 'Stop engine', 'warning',
      'M12 2v9M6.4 5.7a9 9 0 1 0 11.2 0'],
    switchModel:['Switch model?', 'Wizza will stop the current engine and load this model. Active API requests will end.', 'Switch model', 'accent',
      'M3 7h17m-4-4 4 4-4 4M21 17H4m4-4-4 4 4 4'],
    quit:['Close Wizza?', 'Closing Wizza will stop the local engine, unload the model and end active API requests.', 'Close Wizza', 'warning',
      'M10 4H5a1 1 0 0 0-1 1v14a1 1 0 0 0 1 1h5m4-13 5 5-5 5m5-5H9'],
    revertFile:['Revert file?', 'Restore this file to its state before Wizza edited it.', 'Revert file', 'warning',
      'M4 5v5h5M4.5 10a8 8 0 1 1 1 7'],
    rewindTurn:['Rewind turn?', 'Restore all files edited in this turn to their previous state.', 'Rewind turn', 'warning',
      'M4 5v5h5M4.5 10a8 8 0 1 1 1 7'],
    forceRevert:['Overwrite external edits?', 'One or more files were modified outside Wizza since this edit. Reverting will overwrite those changes.', 'Overwrite & revert', 'danger',
      'M12 9v4m0 4h.01M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z']
  };
  const icon=path=>'<svg aria-hidden="true" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="'+path+'"/></svg>';
  let pending=false;
  window.wizzaConfirm=async(kind,subject='')=>{
    if(pending || !Object.hasOwn(decisions,kind))return false;
    const [heading,body,label,tone,path]=decisions[kind];
    const modal=document.createElement('dialog');
    modal.id='desk-confirm';
    modal.dataset.kind=kind;
    modal.dataset.tone=tone;
    modal.setAttribute('role','alertdialog');
    modal.setAttribute('aria-labelledby','dc-title');
    modal.setAttribute('aria-describedby',subject?'dc-subject dc-copy':'dc-copy');
    modal.innerHTML='<div class="dc-top"><span>'+icon(path)+'</span><h2 id="dc-title"></h2>'+
      '<button id="dc-close" aria-label="Cancel">'+icon('M6 6l12 12M18 6 6 18')+'</button></div>'+
      '<p id="dc-copy"></p><div id="dc-subject"><span dir="auto"></span></div>'+
      '<div class="dc-actions"><button id="dc-cancel" autofocus></button><button id="dc-accept"></button></div>';
    const get=id=>modal.querySelector('#dc-'+id);
    get('title').textContent=heading;
    get('copy').textContent=body;
    get('cancel').textContent=kind==='quit'?'Keep open':'Cancel';
    get('accept').textContent=label;
    const context=get('subject');
    context.hidden=!subject;
    if(subject){
      context.insertAdjacentHTML('afterbegin',icon(kind.endsWith('Chat')||kind==='deleteMessage'?
        'M7 18l-4 3V6a3 3 0 0 1 3-3h12a3 3 0 0 1 3 3v9a3 3 0 0 1-3 3H7Z':
        'M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5m-9 5v10M7.5 4.5l9 5'));
      context.lastElementChild.textContent=subject;
      context.title=subject;
    }
    const cancel=()=>modal.close();
    get('close').onclick=get('cancel').onclick=cancel;
    get('accept').onclick=()=>modal.close('accept');
    // A drag that starts inside the card should not dismiss it.
    const outside=e=>{const r=modal.getBoundingClientRect();return e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom;};
    let backdrop=false;
    modal.onpointerdown=e=>{backdrop=e.target===modal&&outside(e);};
    modal.onclick=e=>{if(backdrop&&e.target===modal&&outside(e))cancel();};
    pending=true;
    document.body.append(modal);
    try{
      const done=new Promise(resolve=>modal.onclose=()=>resolve(modal.returnValue==='accept'));
      modal.showModal();
      return await done;
    }finally{modal.remove();pending=false;}
  };

  // Use GGUF metadata, including renamed and linked files. Never infer from quant names.
  // Base model cards: Qwen/Qwen4-35B-A3B, Qwen/Qwen3.8-Flash-Next,
  // meta-models/Muse-Glimmer-1.5-30B and mistralai/NemoChonk-Nano-95B-A7B-Preview.
  function samplingPreset(model,thinking){
    const neutral={min_p:0,repetition_penalty:1,presence_penalty:0,frequency_penalty:0};
    if(model?.arch==='qwen4exp' && [40,48].includes(model.blockCount)){
      const direct=thinking==='off', family=model.blockCount===48?'Flash Next':'Qwen4';
      return {label:family+(direct?' · Direct':' · Thinking'),temp:direct?0.7:1,topP:direct?0.80:0.95,topK:20,
        desktopSampling:{...neutral,presence_penalty:direct?1.5:0}};
    }
    if(model?.arch==='muse-glimmer'){
      return {label:'Muse Glimmer',temp:1,topP:0.95,topK:64,desktopSampling:neutral};
    }
    if(model?.arch==='nemochonk'){
      // No top-k cutoff in Mistral's recipe. Nemo's sampler treats zero as disabled.
      return {label:'NemoChonk Nano',temp:1,topP:1,topK:0,desktopSampling:{...neutral,min_p:0.005}};
    }
    return null;
  }
  // Session-only edits never leak into saved Studio settings or another local engine.
  let samplingModel=null, samplingState=null;
  function modelSampling(thinking){
    const preset=samplingPreset(samplingModel,thinking);
    if(!preset)return null;
    if(samplingState?.label!==preset.label)samplingState=preset;
    return samplingState;
  }
  function setSamplingModel(model){
    samplingModel=model;
    samplingState=null;
    window.wizzaUI.syncSampling();
  }
  const post=(action,extras={})=>bridge.postMessage({action,...extras});
  function request(action){
    if(!current || sent)return;
    sent=true;
    localStorage.setItem('desktopChoice',JSON.stringify({key:current.key}));
    const contextCap=action==='start'?window.wizzaUI.contextCap?.(current):undefined;
    post(action,{index:info.models.indexOf(current),key:current.key,contextCap});
    draw();
  }
  function start(){
    if(!current) return $('library').showPopover();
    if(!window.wizzaUI.local()) window.wizzaUI.localBase();
    request('start');
  }
  const preparing=new Set();
  window.desktopFiles=async files=>{
    if(!files.some(f=>/^image\//i.test(f.type)||/\.(png|jpe?g|webp|gif|bmp|pdf|docx|pptx|xlsx)$/i.test(f.name)))return true;
    if(info?.status==='online')return true;
    if(!current||!['offline','loading'].includes(info.status)){
      window.wizzaUI.toast('Start a local model before attaching this file.');return false;
    }
    const session=window.wizzaUI.session();
    const done=new Promise(resolve=>preparing.add(resolve));
    if(info.status==='offline'&&!sent)start();
    const ok=await done;
    if(!ok || session!==window.wizzaUI.session() || !window.wizzaUI.local()){
      window.wizzaUI.toast('Please attach the file again when ready.');return false;
    }
    return true;
  };
  window.desktopGate=(override,send)=>{
    if(!info || sent || info.status!=='offline'){
      if(info?.status==='online'&&!sent)return true;
      window.wizzaUI.toast('Wait for the engine to be ready.');
      return false;
    }
    if(!$('chatInput').value.trim() && !override && !$('fileTray').childElementCount)return false;
    if(!current){$('library').showPopover();return false;}
    const originalFiles=Array.from($('fileTray').children);
    const session=window.wizzaUI.session(), input=$('chatInput').value;
    waiting=()=>{if(window.wizzaUI.local() && window.wizzaUI.session()===session && input===$('chatInput').value && originalFiles.length===$('fileTray').childElementCount && originalFiles.every(n=>n.parentNode===$('fileTray')))
      send(override);else window.wizzaUI.toast('Engine ready. Check your message and send again.');};
    start();return false;
  };
  const title=m=>m.label.replace('Qwen4-35B-A3B','Qwen4 35B A3B').replace('·  Q3_K_XL','·  '+(m.file.includes('UD-Q3_K_XL')?'UD-Q3_K_XL':'Q3_K_XL'))+(m.key.endsWith('iq4-xs-atomic')?' · Atomic':m.file.includes('trunk40')?' · Strata':'');
  // Ignore stale confirmations when the controller changes state during a dialog.
  let revision=0;
  async function confirmStop(target){
    const before=revision;
    if(!await window.wizzaConfirm(target?'switchModel':'stopEngine',target?title(target):$('localName').textContent))return false;
    if(before!==revision||!info.owned||info.status!=='online'||sent||window.wizzaUI.streaming()||
      (target&&!info.models.some(m=>m.key===target.key&&m.file===target.file))){
      window.wizzaUI.toast('Engine state changed. Please try again.');
      return false;
    }
    return true;
  }
  async function change(m) {
    if(!info||sent||!['online','offline'].includes(info.status))return;
    if(info.status==='online'){
      if(!info.owned)return;
      if(window.wizzaUI.streaming())return window.wizzaUI.toast('Stop generation before changing models.');
      if(!await confirmStop(m))return;
      switching={key:m.key};sent=true;post('stop');
    }else{
      current=m;window.wizzaUI.localBase();request('select');
    }
    $('library').hidePopover();
  }
  function draw(){
    if(!info)return;
    const live=info.status==='online', external=live&&!info.owned;
    const busy=sent||!['online','offline'].includes(info.status);
    $('localName').textContent=current?title(current):info.live||'Choose a model';
    $('localName').title=current?.file||info.live||'Select a GGUF';
    $('deskPower').setAttribute('aria-busy',String(sent||info.status==='loading'||info.status==='stopping'));
    $('deskPower').disabled=busy||external||(!current&&!live);
    $('deskPower').dataset.state=external?'external':live?'on':'off';
    $('powerText').textContent=sent?'Please wait…':external?'Connected':live?'Stop engine':
      ({loading:'Starting…',stopping:'Stopping…',busy:'Port busy'})[info.status]||'Start engine';
    $('deskPower').title=external?'Managed by another Wizza session':live?'Unload the model and release GPU memory':'Start on 127.0.0.1:8090';
    $('localInfo').textContent=external?'This engine is managed outside Wizza Desktop.':info.status==='loading'?
       (waiting?'Loading the model. Your message will send when ready.':'Loading the model and tuning for your hardware…'):
       info.status==='stopping'?'Releasing model memory…':info.error||'';
    $('desktopNotice').hidden=!$('localInfo').textContent;
    $('cancelQueue').hidden=!waiting;
    $('rescan').disabled=busy||live;
    $('listLocal').replaceChildren();
    for(const m of info.models){
      const b=document.createElement('button');
      b.disabled=external||busy;
      b.className='entry'; b.setAttribute('aria-pressed',String(current===m));
      const name=document.createElement('b'), size=document.createElement('small'), sub=document.createElement('span');
      name.textContent=title(m);size.textContent=m.size.toFixed(1)+' GiB';
      sub.textContent=m.file; b.title=m.file;
      b.append(name,size,sub);
      b.onclick=()=>{if(current===m){$('library').hidePopover();if(!window.wizzaUI.local())window.wizzaUI.localBase();}else change(m);};
      $('listLocal').append(b);
    }
    if(!info.models.length)$('listLocal').textContent='Add a GGUF to the models folder, then refresh.';
    document.body.classList.toggle('engineLive',live);
    window.wizzaUI.updateQuickSettings?.(current,info.status,external);
    document.dispatchEvent(new CustomEvent('wizza:about',{detail:{
      hardware:info.hardware, model:current, title:current && title(current), status:info.status, live:info.live
    }}));
  }
  document.addEventListener('DOMContentLoaded',()=>{
    $('selectModel').insertAdjacentHTML('beforebegin',
      '<button id="localLibrary" popovertarget="library" title="Local models"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5m-9 5v10M7.5 4.5l9 5"/></svg><span id="localName">Finding models…</span><svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6"><path d="m3 6 5 5 5-5"/></svg></button>'+
      '<div id="library" popover><div class="dpRow"><strong>Local models</strong><button id="rescan">Refresh</button></div><div id="listLocal"></div></div>');
    $('options').insertAdjacentHTML('beforebegin','<button disabled id="deskPower"><svg viewBox="0 0 20 20" height="15" width="15" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M10 2v7M5.4 5.2a7 7 0 1 0 9.2 0"/></svg><span id="powerText">Checking…</span></button>');
    document.querySelector('.composer').insertAdjacentHTML('beforebegin','<div hidden id="desktopNotice" role="status"><span id="localInfo"></span><button id="cancelQueue" hidden>Cancel send</button></div>');
    $('cancelQueue').onclick=()=>{waiting=null;draw();};
    $('library').ontoggle=()=>{
      const rect=$('localLibrary').getBoundingClientRect();
      $('library').style.left=Math.max(10,Math.min(innerWidth-485,rect.left))+'px';
      $('library').style.top=rect.bottom+7+'px';
    };
    $('rescan').onclick=()=>post('scan');
    $('deskPower').onclick=async()=>{
      if(info.status==='offline')start();
      else if(info.owned){
        if(window.wizzaUI.streaming())return window.wizzaUI.toast('Stop generation first.');
        if(!await confirmStop())return;
        waiting=null; sent=true;post('stop');draw();
      }
    };
    window.wizzaUI.modelSampling=modelSampling;
    window.wizzaUI.resetModelSampling=()=>setSamplingModel(samplingModel);
    bridge.addEventListener('message',async({data})=>{
      const prev=info?.status;
      if(prev!==data.status||info?.owned!==data.owned||current?.key!==data.models[data.index]?.key||info?.live!==data.live)revision++;
      info=data; sent=false; current=info.models[info.index];
      if(!prev && info.status==='offline'){
        let saved;
        try {saved=JSON.parse(localStorage.getItem('desktopChoice'));}catch{}
        const model=info.models.find(m=>m.key===saved?.key);
        if(model && model!==current){
          current=model;request('select');return;
        }
      }
      // Install the active preset before releasing attachment and queued-send gates.
      // Repeated health updates must not overwrite manual edits.
      const active=info.status==='online'||info.status==='loading';
      if(active && (!samplingModel || current?.key!==samplingModel.key || current?.file!==samplingModel.file)){
        setSamplingModel(current||null);
      }else if(!active && samplingModel){
        setSamplingModel(null);
      }
      if(info.status!=='loading'){
        for(const done of preparing)done(info.status==='online');
        preparing.clear();
      }
      if(info.error || info.status==='busy'){waiting=null;switching=null;}
      if(switching && info.status==='offline'){
        current=info.models.find(m=>m.key===switching.key);switching=null;start();
      }
      draw();
      if(info.status==='online' && prev!=='online'){
        await window.wizzaUI.poll();
        if(info.status==='online'&&waiting){
          const send=waiting;waiting=null;draw();send();
        }
      }
    });
    post('init');
  });
})();