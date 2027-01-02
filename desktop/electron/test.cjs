'use strict';
const {app}=require('electron'),fs=require('fs'),path=require('path');
const out=path.resolve(__dirname,'../build'), test=path.join(out,'frame-test.txt');
const note=s=>fs.appendFileSync(test,s+'\n');
exports.fail=e=>{note(String(e.stack||e));app.exit(1);};
exports.run=async win=>{
  fs.writeFileSync(test,'Wizza Electron '+process.versions.electron+'\n');
  win.webContents.setBackgroundThrottling(false);
  const pause=n=>new Promise(r=>setTimeout(r,n));
  const js=s=>win.webContents.executeJavaScript(s);
  const click=async i=>{await js("document.getElementById('"+i+"').click()");await pause(200);};
  // Hidden Windows renderers can defer transitions until the next screen capture.
  const settle=async()=>js("document.getAnimations().filter(a=>a instanceof CSSTransition).forEach(a=>a.finish())");
  async function check(expr){
    await settle();
    if(!await js(expr))throw Error('Failed '+expr);
    note('OK '+expr.slice(0,72));
  }
  async function shot(name){
    await settle();await win.webContents.capturePage();await pause(220);
    fs.writeFileSync(path.join(out,'frame-'+name+'.png'),(await win.webContents.capturePage()).toPNG());
  }
  async function until(expr,ms=16000){
    for(let t=0;t<ms;t+=250){if(await js(expr))return;await pause(250);}
    note(await js('document.body.innerText.slice(-750)'));
    throw Error(expr);
  }
  await until("document.querySelector('#listLocal')?.children.length>0");
  note(await js('document.body.innerText.slice(0,200).replaceAll("\\n"," ")'));
  if(process.argv.includes('--sidebar-check')){
    await require('./sidebar-check.cjs').run(win,note);
    note('PASS');win.close();return;
  }
  if(process.argv.includes('--dashboard-check')){
    await require('./dashboard-check.cjs').run(win,note);
    note('PASS');win.close();return;
  }
  if(process.argv.includes('--motion-check')){
    await require('./motion-check.cjs').run(win,note);
    note('PASS');win.close();return;
  }
  if(process.argv.includes('--live-metrics-check')){
    await js("("+function setup(){
      const real=window.fetch;
      const hc={native_qwen4:true,draft_enabled:true,last_draft_offered:100,last_draft_accepted:99,last_draft_accept_pct:99};
      const live={state:'generating',prompt_total:40,requests:[],gen:2};
      const data={status:'online',max_context:32768,model_state:live,hypercore:hc};
      window.fetch=(url,...args)=>String(url).startsWith('/api/wizza/telemetry')?
        Promise.resolve(new Response(JSON.stringify(data))):real(url,...args);
      window.qaSample=async (generated,hits,lookups,accepted,offered)=>{
        live.generated=generated;
        Object.assign(hc,{context_used:40+generated,expert_cache_hits:hits,expert_cache_lookups:lookups,
          draft_accepted:accepted,draft_offered:offered});
        await window.wizzaUI.poll();
        return ['hudHitText','hudDraftText','hudKvText'].map(id=>document.getElementById(id).textContent);
      };
    }.toString()+")()");
    await click('btnToggleTelemetry');
    for(const [row,expected] of [
      [[0,0,0,0,0],['Waiting','Waiting','40 / 32,768']],
      [[70,48657,53155,33,74],['91.5%','44.6%','110 / 32,768']],
      [[965,729193,750521,558,1158],['97.2%','48.2%','1,005 / 32,768']],
      [[10,0,50,0,5],['0.0%','0.0%','50 / 32,768']]
    ]){
      const display=await js("window.qaSample("+row.join(',')+")");
      note('Live '+display.join(' · '));
      if(JSON.stringify(display)!==JSON.stringify(expected))throw Error('Stale telemetry '+display);
      if(row[0]===965)await shot('live-metrics');
    }
    note('PASS');
    win.close();
    return;
  }
  if(process.argv.includes('--sampling-check')){
    // Real renderer, synthetic lifecycle, intercept completions before the network.
    const sendState=(arch,blockCount,status='online',key=arch+blockCount)=>{
      const model={arch,blockCount,key,label:key,file:'renamed.gguf',contexts:[65536],ident:'wizza/'+key,size:20};
      win.webContents.send('state',{models:[model],index:0,status,live:model.ident,owned:true});
    };
    await js(String.raw`(()=>{
      window.wizzaUI.localBase();
      window.sentSampling=[];
      window.fetch=async(url,options)=>{
        if(String(url).endsWith('/chat/completions')){
          sentSampling.push(JSON.parse(options.body));
          return new Response('data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',{headers:{'Content-Type':'text/event-stream'}});
        }
        return Response.json({error:'offline'},{status:503});
      };
      window.field=(selector,value,event='input')=>{
        const input=document.querySelector(selector);input.value=value;input.dispatchEvent(new Event(event,{bubbles:true}));
      };
      field('#selThinking','high','change');
      field('#cfgSeed','42');field('#rngMaxTok','8192');field('#cfgSystemPrompt','QA preset');
      field('#rngTemp','0');field('#extraSampling input[name=min_p]','0.17');
    })()`);
    const verify=async(label,expected)=>{
      await until("document.querySelector('#samplingInfo').textContent.startsWith("+JSON.stringify(label)+")");
      const count=await js('sentSampling.length');
      await js("field('#chatInput','sampling check');document.querySelector('#btnSend').click()");
      await until('sentSampling.length>'+count+'&&!window.wizzaUI.streaming()',5000);
      const values=await js('sentSampling.at(-1)');
      for(const [k,v] of Object.entries({...expected,seed:42,max_tokens:8192,frequency_penalty:0,repetition_penalty:1})){
        if(values[k]!==v)throw Error(label+' '+k+' expected '+v+', got '+values[k]);
      }
      await check("document.querySelector('#cfgSystemPrompt').value==='QA preset' && +document.querySelector('#valTemp').textContent==="+expected.temperature+
        "&&+document.querySelector('#valTopP').textContent==="+expected.top_p+"&&+document.querySelector('#valTopK').textContent==="+expected.top_k+
        "&&document.querySelector('#extraSampling input[name=min_p]').value==='"+expected.min_p+"'");
      note('PASS payload '+label);
    };
    const high={temperature:1,top_p:0.95,top_k:20,min_p:0,presence_penalty:0,reasoning_effort:'high'};
    const direct={...high,temperature:0.7,top_p:0.8,presence_penalty:1.5,reasoning_effort:'none'};
    sendState('qwen4exp',40,'loading');
    sendState('qwen4exp',40);
    await verify('Qwen4 · Thinking',high);
    await js("field('#rngTemp','0.45');field('#extraSampling input[name=min_p]','0.07')");
    sendState('qwen4exp',40);
    await verify('Qwen4 · Thinking · Custom',{...high,temperature:0.45,min_p:0.07});
    await js("field('#selThinking','off','change')");
    await verify('Qwen4 · Direct',direct);
    sendState('qwen4exp',48);
    await verify('Flash Next · Direct',direct);
    await js("field('#selThinking','high','change')");
    await verify('Flash Next · Thinking',high);
    sendState('muse-glimmer',52);
    await verify('Muse Glimmer',{...high,top_k:64});
    sendState('nemochonk',40);
    const nano={...high,top_p:1,top_k:0,min_p:0.005};
    await verify('NemoChonk Nano',nano);
    await js("field('#rngTemp','0');field('#extraSampling input[name=min_p]','0.25');document.querySelector('#btnResetSampling').click()");
    await verify('NemoChonk Nano',nano);
    await js("field('#rngTemp','0.15')");
    sendState('nemochonk',40,'offline');sendState('nemochonk',40);
    await verify('NemoChonk Nano · Model defaults',nano);
    sendState('qwen4exp',40);
    await verify('Qwen4 · Thinking',high);
    await js("field('#rngTemp','0.4')");
    sendState('qwen4exp',40,'online','quant2');
    await verify('Qwen4 · Thinking · Model defaults',high);
    sendState('unknown',40);
    await until("document.querySelector('#valTemp').textContent==='0.00'");
    note('PASS desktop sampling');app.exit(0);return;
  }
  if(process.argv.includes('--native-display-live')&&process.argv.includes('--chat-check')){
    await until("!!window.wizzaUI.telemetry()?.hypercore?.layer_types?.length");
    await js("window.wizzaUI.go({view:'xray'});window.wizzaUI.poll()");
    await until("!!document.querySelector('.engine-event[data-tag=DONE]')");
    await check("document.querySelectorAll('.layer-cell').length===window.wizzaUI.telemetry().hypercore.layer_types.length");
    await check("!document.querySelector('.modelCard.stale') && !document.querySelector('.layer-cell.mtp')");
    await js("document.getElementById('xrayLogConsole').scrollIntoView({block:'end'})");
    await pause(450);
    await js("document.getAnimations().filter(a=>a.animationName==='page-in').forEach(a=>a.finish())");
    for(const theme of ['dark','light']){
      if(await js("document.documentElement.dataset.theme")!==theme)await chooseTheme(theme);
      await js("document.getElementById('xrayLogConsole').scrollIntoView({block:'end'})");
      await shot('native-live-'+theme);
    }
    note('PASS live display');app.exit(0);return;
  }
  async function chooseTheme(name){
    await click('theme');
    await check("document.querySelector('#themeMenu:popover-open')!==null");
    await js(`document.querySelector('#themeMenu [data-appearance="${name}"]').click()`);
    await pause(250);
    await check(`document.documentElement.dataset.theme==='${name}' && localStorage.wizza_theme==='${name}' && !document.querySelector('#themeMenu:popover-open')`);
  }
  // A DOM .click() skips Chromium's pointer light-dismiss sequence.
  async function checkToggle(trigger, menu){
    await settle();
    const debug=win.webContents.debugger;
    debug.attach();
    try{
      for(const open of [true,false]){
        const pos=await js(`(()=>{const b=document.getElementById('${trigger}');
          b.scrollIntoView({block:'nearest'});const r=b.getBoundingClientRect();
          const x=r.left+r.width/2,y=r.top+r.height/2;
          return {x,y,hit:b.contains(document.elementFromPoint(x,y))}})()`);
        if(!pos.hit)throw Error('Cannot hit '+trigger);
        for(const type of ['mousePressed','mouseReleased'])
          await debug.sendCommand('Input.dispatchMouseEvent',{type,x:pos.x,y:pos.y,button:'left',clickCount:1});
        await pause(110);
        await check(`document.getElementById('${menu}').matches(':popover-open')===${open}`);
      }
    }finally{debug.detach();}
  }
  async function reloadUI(){
    const loaded=new Promise(resolve=>win.webContents.once('did-finish-load',resolve));
    win.reload();await loaded;
    await until("document.querySelector('#listLocal')?.children.length>0 && !!document.querySelector('.lib-row')");
  }
  if(await js("!!(localStorage['wizza.models.v1']||localStorage['wizza.models.active'])")){
    await js("localStorage.removeItem('wizza.models.v1');localStorage.removeItem('wizza.models.active')");
    await reloadUI();
  }
  // Expose the online-only button without launching an inference engine.
  await js("document.getElementById('modelStateButton').style.display='flex'");
  await checkToggle('modelStateButton','chatModelState');
  await js("document.getElementById('modelStateButton').style.removeProperty('display')");
  await checkToggle('reasonButton','reasonMenu');
  await checkToggle('theme','themeMenu');
  await checkToggle('options','actions');
  await checkToggle('localLibrary','library');
  await chooseTheme('dark');
  if(process.argv.includes('--native-display-check')){
    await js(`(()=>{
      const hc={native_muse:true,resident_layers:52,spilled_layers:0,kv_cells_active:65536,kv_cells_max:65536,
                prompt_kernels_line:'Wizza Muse CUDA v2 · FP16 KV · 52/52 GPU resident',
                layer_types:Array.from({length:52},(_,i)=>i%4===3?'Full':'SWA'),sliding_window:2048,
                log_events:['BOOT','LOAD','CACHE','READY','REQ','DONE','DRAFT'].map((tag,i)=>({
                  time:'10:13:0'+i,tag,message:['Muse Glimmer · Native v2 · 65,536 context',
                  'Muse Glimmer · 52 layers · 52/52 GPU resident','VRAM 9.16 GiB · FP16 KV · sliding window 2,048',
                  'Wizza Muse CUDA · DFlash2 · loaded in 8.21 s','#1  prompt=70 tok  max_new=65,466  thinking=on',
                  '#1  gen=206 tok  decode=74.1 tok/s  prefill=390.0 tok/s  TTFT=180 ms  time=2.95 s  (stop)',
                  '#1  draft=133/392 (33.9%)'][i]}))};
      const data=window.displayFixture={status:'online',model:'muse',max_context:65536,hypercore:hc,model_state:{state:'idle',requests:[]}};
      const original=window.fetch;
      window.fetch=(url,...args)=>String(url).startsWith('/api/wizza/telemetry')?
        Promise.resolve(new Response(JSON.stringify(data))):original(url,...args);
      document.querySelector('[data-view=xray]').click();
    })()`);
    await until("document.querySelectorAll('.layer-cell').length===52");
    await check("document.querySelectorAll('.layer-cell[data-kind=Full]').length===13 && !document.querySelector('.layer-cell.mtp')");
    await check("document.querySelectorAll('.engine-event').length===7 && document.querySelector('.engine-event[data-tag=DONE] strong')");
    async function capture(name){
      await js("document.getElementById('xrayLogConsole').scrollIntoView({block:'end'})");await pause(400);
      await js("document.getAnimations().filter(a=>a.animationName==='page-in').forEach(a=>a.finish())");
      await shot(name);
      await check("['layerMatrixGrid','xrayLogConsole'].every(k=>document.getElementById(k).scrollWidth<=document.getElementById(k).clientWidth+1)");
    }
    await capture('muse-log');
    await click('logFollow');
    await check("document.getElementById('logFollow').getAttribute('aria-pressed')==='false'");
    await chooseTheme('light');await capture('muse-log-light');
    await js(`Object.assign(displayFixture.hypercore,{native_muse:false,layer_types:Array(40).fill('SSM'),moe_layers:[3,4,5],prompt_kernels_line:'Wizza Nano CUDA v2'});displayFixture.hypercore.layer_types[3]='Index';displayFixture.hypercore.log_events[0].message='<img src=x>';window.wizzaUI.poll()`);
    await until("document.querySelectorAll('.layer-cell').length===40");
    await check("document.querySelectorAll('.layer-cell.is-moe').length===3 && !document.querySelector('#xrayLogConsole img') && !document.querySelector('[data-kind=SWA]')");
    await js("displayFixture.hypercore.layer_types=Array(48).fill('GDN');delete displayFixture.hypercore.moe_layers;window.wizzaUI.poll()");
    await until("document.querySelectorAll('.layer-cell').length===48");
    await js("displayFixture.hypercore.layer_types=[];window.wizzaUI.poll()");
    await until("!document.querySelector('.layer-cell')");
    note('PASS native display');app.exit(0);return;
  }
  await shot('home');
  await check("document.querySelector('main header').getBoundingClientRect().height===50");
  await check("document.querySelector('#localLibrary') && document.querySelector('#windowBar')");
  await check("document.querySelector('#listLocal').children.length>0");
  await check("document.querySelector('main').getBoundingClientRect().top===44");
  await click('frameSidebar');await check("document.querySelector('#sidebar').inert");
  await click('frameSidebar');await check("!document.querySelector('#sidebar').inert");
  await click('options');
  await check("Math.abs(document.querySelector('#actions').getBoundingClientRect().top-document.querySelector('header').getBoundingClientRect().bottom)<1");
  await shot('actions');
  await click('options');
  await js("document.querySelector('[data-view=api]').click()");
  await check("document.querySelector('#view-api h1').textContent==='About'&&!document.querySelector('[id^=snip]')");
  await js("window.qaFetch=window.fetch;window.fetch=async()=>Response.json({models:[]});void 0");
  await checkToggle('changeModel','modelsMenu');
  await js("window.fetch=window.qaFetch;delete window.qaFetch");
  await click('modelsTab');
  await until("document.querySelectorAll('#view-models .lib-family').length===4&&document.querySelector('.lib-row')");
  await check("window.wizzaUI.current().view==='models'&&document.querySelector('#view-models').clientWidth>200");
  await check("document.querySelectorAll('.lib-family .lib-logo>svg:first-child').length===4 && !!document.querySelector('[data-family=flash] .flash-mark')");
  await shot('catalog');
  await checkToggle('quantTrigger','quantPicker');
  async function showQuants(name){
    await click('quantTrigger');
    await check("document.querySelector('#quantPicker:popover-open [aria-checked=true]')===document.activeElement");
    await check("!document.querySelector('select.lib-depth') && getComputedStyle(document.querySelector('#quantPicker')).borderWidth==='0px'");
    await check("(()=>{const r=document.querySelector('#quantPicker').getBoundingClientRect(),v=document.querySelector('#view-models').getBoundingClientRect();return r.left>=v.left&&r.right<=v.right&&r.top>=v.top&&r.bottom<=v.bottom})()");
    await shot(name);
  }
  await showQuants('quants-dark');
  await js("document.activeElement.dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowDown',bubbles:true}));document.activeElement.click()");
  await check("document.querySelector('#quantTrigger').textContent==='2-bit'&&!document.querySelector('#quantPicker:popover-open')");
  await check("document.querySelectorAll('.lib-row').length===Number(document.querySelector('#quantPicker [aria-checked=true] small').textContent)");
  await chooseTheme('light');await shot('models-white');await showQuants('quants-white');
  await js("document.querySelector('#quantPicker button').click()");
  await check("document.querySelector('#quantTrigger').textContent==='All quants'");
  await chooseTheme('glass');await showQuants('quants-glass');
  await js("document.activeElement.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',bubbles:true,cancelable:true}))");
  await check("document.activeElement.id==='quantTrigger'&&!document.querySelector('#quantPicker:popover-open')");
  await chooseTheme('dark');
  for(const id of ['qwen4','flash','muse','nano']){
    await js("document.querySelector('[data-family="+id+"]').click()");
    await check("!!document.querySelector('#quantPicker [data-bits=\\\"2\\\"]')&&document.querySelectorAll('.lib-row').length>4");
  }
  await js("document.querySelector('.lib-sources button:last-child').click()");
  await click('quantTrigger');
  await js("document.querySelector('#quantPicker [data-bits=\\\"2\\\"]').click()");
  await check("Array.from(document.querySelectorAll('.lib-publisher')).every(a=>a.textContent==='ISTA-DASLab')&&document.querySelectorAll('.lib-row').length>0");
  await shot('filtered');
  const remembered="document.querySelector('[data-family=nano][aria-pressed=true]')&&document.querySelector('.lib-sources [aria-pressed=true]').textContent==='ISTA-DASLab'&&document.querySelector('#quantTrigger').textContent==='2-bit'";
  await js("document.querySelector('[data-family=nano]').click();document.querySelector('.lib-sources [aria-pressed=true]').click()");
  await check(remembered);
  // Assert the results DURING each switch. Checking only the original
  // tab after a round trip misses filters being reset on other tabs.
  async function checkTwoBit(family,source){
    const expected=require('./models.json').filter(r=>r.family===family&&r.bits===2&&
      (!source||r.repo.split('/')[0]===source)).map(r=>r.id).sort();
    await check(`document.querySelector('[data-family=${family}][aria-pressed=true]')!==null &&
      document.querySelector('.lib-sources [aria-pressed=true]').textContent==='${source==='unsloth'?'Unsloth':source||'All sources'}' &&
      document.querySelector('#quantTrigger').textContent==='2-bit' &&
      document.querySelector('#quantPicker [aria-checked=true]').dataset.bits==='2' &&
      Number(document.querySelector('#quantPicker [aria-checked=true] small').textContent)===${expected.length} &&
      JSON.stringify(Array.from(document.querySelectorAll('.lib-row [data-variant]'),b=>b.dataset.variant).sort())==='${JSON.stringify(expected)}' &&
      !!document.querySelector('.lib-empty')===${!expected.length}`);
  }
  for(const id of ['qwen4','flash','muse','nano']){
    await js("document.querySelector('[data-family="+id+"]').click()");
    await checkTwoBit(id,'ISTA-DASLab');
  }
  await js("document.querySelector('[data-family=flash]').click()");
  for(const [i,source] of ['','AtomicChat','unsloth','SC117','ISTA-DASLab'].entries()){
    await js("document.querySelectorAll('.lib-sources button')["+i+"].click()");
    await checkTwoBit('flash',source);
    if(source==='AtomicChat')await shot('empty-filter');
    if(source==='SC117'){
      await js("document.querySelector('[data-family=nano]').click()");
      await checkTwoBit('nano',source);
      await js("document.querySelector('[data-family=flash]').click()");
    }
  }
  await js("document.querySelector('[data-family=nano]').click()");
  await js("document.querySelector('.lib-switch button:last-child').click();document.querySelector('.lib-switch button').click()");
  await checkTwoBit('nano','ISTA-DASLab');
  await check(remembered);
  await js("document.querySelector('[data-family=muse]').click()");
  await shot('logos');
  await js("document.querySelector('[data-family=nano]').click()");
  await check(remembered);
  await js("document.querySelector('.lib-switch button:last-child').click()");
  await check("document.querySelectorAll('.lib-local').length===document.querySelector('#listLocal').children.length");
  await shot('installed');
  await js("document.querySelector('.lib-local .lib-selected')?.click()");
  await until("window.wizzaUI.current().view==='chat'");
  await click('frameBack');await check("window.wizzaUI.current().view==='models'");
  await check("document.querySelector('.lib-switch button:last-child').getAttribute('aria-pressed')==='true'");
  await js("document.querySelector('.lib-switch button').click();document.querySelector('[data-family=flash]').click()");
  win.setSize(820,645);await pause(320);await shot('models-small');
  await check("document.querySelector('#view-models').scrollWidth<=document.querySelector('#view-models').clientWidth");
  await click('quickToggle');await pause(350);await shot('models-rail');await showQuants('quants-rail');await click('quantTrigger');
  await check("document.querySelector('#view-models').scrollWidth<=document.querySelector('#view-models').clientWidth");
  await click('quickToggle');
  win.setSize(1360,900);await pause(320);
  await click('frameBack');await check("window.wizzaUI.current().view==='api'");
  const settlePage=()=>js("document.getAnimations().filter(a=>a.animationName==='page-in').forEach(a=>a.finish())");
  await settlePage();await shot('about');
  await check("['aboutGpu','aboutCpu','aboutRam','aboutVram','apiModelIdText','apiAnthropic'].every(id=>document.getElementById(id).textContent.length>1)");
  await click('frameBack');await check("window.wizzaUI.current().view==='chat'");
  await click('frameForward');await check("window.wizzaUI.current().view==='api'");
  await click('frameBack');
  await check("!document.querySelector('#frameContext')&&!document.getElementById('sessionSearch').getClientRects().length");
  await check("getComputedStyle(document.querySelector('#btnToggleTelemetry')).borderTopWidth==='1px'&&getComputedStyle(document.querySelector('#btnToggleTelemetry')).borderTopColor!=='rgba(0, 0, 0, 0)'");
  await check("document.querySelector('header').lastElementChild.id==='quickToggle'&&!document.querySelector('#quickToggle').textContent.trim()");
  if(!process.argv.includes('--chat-check')){
    const metrics=await js(`(async()=>{
      const original=window.fetch;
      const hc={native_nemo:true,context_used:544,kv_cells_active:65536,kv_cells_max:65536,
                expert_cache_hits:0,expert_cache_lookups:100,expert_hit_rate_pct:0,
                draft_enabled:false,draft_offered:0,draft_accepted:0};
      const data={status:'online',max_context:65536,hypercore:hc,model_state:{state:'idle',requests:[]}};
      window.fetch=(url,...args)=>String(url).startsWith('/api/wizza/telemetry')?
        Promise.resolve(new Response(JSON.stringify(data))):original(url,...args);
      const read=()=>['hudKvText','hudHitText','hudDraftText'].map(id=>document.getElementById(id).textContent);
      try{
        await window.wizzaUI.poll();
        await window.wizzaUI.poll();
        const direct=read();
        Object.assign(hc,{expert_cache_hits:79,expert_hit_rate_pct:79,draft_enabled:true,draft_offered:8,draft_accepted:5});
        await window.wizzaUI.poll();
        return [direct,read()];
      }finally{window.fetch=original;}
    })()`);
    note('Nemo rail '+JSON.stringify(metrics));
    if(JSON.stringify(metrics)!==JSON.stringify([['544 / 65,536','0.0%','Off · Direct'],['544 / 65,536','79.0%','62.5%']]))
      throw Error('Unexpected Nemo telemetry');
  }

  await click('btnToggleTelemetry');await shot('telemetry');
  await check("!document.getElementById('telemetryRail').hidden&&!document.querySelector('dialog[open]')&&document.getElementById('quickPanel').offsetWidth>=260");
  await check("document.querySelector('#chatInput').getBoundingClientRect().right<document.querySelector('#telemetryRail').getBoundingClientRect().left");
  await click('quickToggle');
  await check("document.querySelector('#telemetryRail').hidden&&!document.querySelector('#settings').hidden");
  await click('device');
  await check("!document.querySelector('#telemetryRail').hidden&&document.querySelector('#settings').hidden");
  await click('btnToggleTelemetry');await pause(100);
  if(!process.argv.includes('--chat-check')){
    // Use a temporary chat only in the dedicated FrameTest profile.
    await js("document.getElementById('btnNewChat').click();const s=window.wizzaUI.session();s.messages=[{role:'user',content:'What is 17 times 23?',id:'qa-u'},{role:'assistant',content:'Plain text and HTML examples\\n\\n\x60\x60\x60plaintext\\nWelcome to Wizza\\n\x60\x60\x60\\n\\n\x60\x60\x60html\\n<main>Welcome to Wizza</main>\\n\x60\x60\x60',id:'qa-a',metrics:{tokens:3,tps:'34.2',totalMs:295,ttftMs:251,status:'complete'}}];window.wizzaUI.revise(s.messages[0],'What is 17 times 23? Reply with only the number.');");
    await until("document.querySelectorAll('.assistant .msg-actions button').length===4");
    await check("getComputedStyle(document.querySelector('.user .msg-body')).borderWidth==='0px'");
    const answer = [
      'For $ax^2 + bx + c = 0$ with \\(a \\ne 0\\), the two roots are',
      '\\[x = \\frac{-b \\pm \\sqrt{b^2-4ac}}{2a}\\]',
      'Substitute $a=1$, $b=-5$ and $c=6$.',
      '$$x=\\frac{5\\pm\\sqrt{25-24}}{2}=\\frac{5\\pm1}{2}$$',
      'So **the solutions** are $x=2$ and $x=3$.'
    ].join('\n\n');
    const original=await js("window.wizzaUI.session().messages[1].content");
    await js("window.wizzaUI.session().messages[1].content="+JSON.stringify(answer)+";window.wizzaUI.session().messages[1].think='Use $b^2-4ac$.';window.wizzaUI.revise(window.wizzaUI.session().messages[0],'Solve $x^2-5x+6=0$.')");
    await check("document.querySelectorAll('.assistant .msg-body .katex-display').length===2&&!!document.querySelector('.user .katex')&&!!document.querySelector('.think-body .katex')");
    await js("document.fonts.ready.then(()=>true)");
    await check("Array.from(document.fonts).some(f=>f.family.includes('KaTeX_Main')&&f.status==='loaded')");
    await shot('equations');
    await js("window.wizzaUI.session().messages[1].content="+JSON.stringify(original)+";delete window.wizzaUI.session().messages[1].think;window.wizzaUI.revise(window.wizzaUI.session().messages[0],'What is 17 times 23? Reply with only the number.');");
    const replyStats="Array.from(document.querySelectorAll('.assistant .msg-metrics span'),s=>s.textContent).join(' | ')";
    await check(replyStats+"==='295 ms | 34.2 tok/s'");
    await js("Object.assign(window.wizzaUI.session().messages[1].metrics,{totalMs:50100,tps:'202.5',tokens:3162});window.wizzaUI.revise(window.wizzaUI.session().messages[0],'Show a sample reply.');");
    await check(replyStats+"==='50.1s | 202.5 tok/s'");
    await check("Array.from(document.querySelectorAll('.code-block-bar')).every(el=>getComputedStyle(el).backgroundColor===getComputedStyle(el.closest('.code-block-wrap')).backgroundColor)");
    note('Footer fixture: '+await js(replyStats));
    await chooseTheme('light');
    await shot('light-chat');
    await chooseTheme('dark');
    await check("document.querySelectorAll('.assistant .code-block-wrap').length===2");
    await check("Array.from(document.querySelectorAll('.assistant .code-block-wrap,.assistant .code-block-bar,.assistant pre')).every(el=>getComputedStyle(el).borderWidth==='0px')");
    await check("getComputedStyle(document.querySelector('.assistant .msg-metrics span+span'),'::before').content==='none'");
    const widths=await js("['#messageList','.composer'].map(sel=>document.querySelector(sel).getBoundingClientRect().width)");
    note('Message and composer widths '+widths);
    if(widths[0]>=widths[1])throw Error('Message list too wide');
    const boxStyle="(()=>{const s=getComputedStyle(document.querySelector('.composer'));return [s.backgroundColor,s.borderWidth,s.boxShadow].join('|')})()";
    const normal=await js(boxStyle);
    if(!normal.endsWith('|0px|none'))throw Error('Composer stroke '+normal);
    // A hidden test window has no OS pointer. Force Chromium's hover state.
    const debug=win.webContents.debugger;
    async function hoverStyle(selector,shotName){
      debug.attach();
      try{
        await debug.sendCommand('DOM.enable');
        await debug.sendCommand('CSS.enable');
        const {root}=await debug.sendCommand('DOM.getDocument');
        const {nodeId}=await debug.sendCommand('DOM.querySelector',{nodeId:root.nodeId,selector});
        const before=await controlStyle(selector);
        await debug.sendCommand('CSS.forcePseudoState',{nodeId,forcedPseudoClasses:['hover']});
        await pause(190);
        const hovered=await controlStyle(selector);
        if(hovered!==before)throw Error('Unexpected hover '+selector+' '+before+' -> '+hovered);
        note('OK no hover change '+selector);
        if(shotName)await shot(shotName);
        await debug.sendCommand('CSS.forcePseudoState',{nodeId,forcedPseudoClasses:[]});
      }finally{debug.detach();}
    }
    async function controlStyle(selector){
      await settle();
      return js(`(()=>{const s=getComputedStyle(document.querySelector('${selector}'));return [s.borderColor,s.backgroundColor,s.boxShadow,s.color,s.filter,s.outlineStyle,s.outlineColor].join('|')})()`);
    }
    async function checkFocus(selector){
      const style=await controlStyle(selector);
      if(!style.startsWith('rgba(0, 0, 0, 0)|')||style.split('|')[2]!=='none')throw Error('Unexpected focus stroke '+selector+' '+style);
      note('OK neutral focus '+selector);
    }
    debug.attach();
    try{
      await debug.sendCommand('DOM.enable');
      await debug.sendCommand('CSS.enable');
      const {root}=await debug.sendCommand('DOM.getDocument');
      const {nodeId}=await debug.sendCommand('DOM.querySelector',{nodeId:root.nodeId,selector:'.composer'});
      await debug.sendCommand('CSS.forcePseudoState',{nodeId,forcedPseudoClasses:['hover']});
      await pause(250);
      if(await js(boxStyle)!==normal)throw Error('Composer hover style changed');
      note('Composer hover PASS');
    }finally{debug.detach();}
    await js("document.querySelector('#chatInput').focus()");
    if(await js(boxStyle)!==normal)throw Error('Composer focus style changed');
    note('Composer '+normal);
    // Refresh the hidden window after closing the telemetry dialog.
    await win.webContents.capturePage();
    await shot('footer');
    const rect=await js("(()=>{const r=document.querySelector('.assistant .msg-foot').getBoundingClientRect();return {x:Math.round(r.left)-10,y:Math.round(r.top)-10,width:405,height:Math.ceil(r.height)+20}})()");
    fs.writeFileSync(path.join(out,'footer-preview.png'),(await win.webContents.capturePage(rect)).toPNG());
    await check("document.querySelector('#quickPanel').offsetWidth===0");
    await click('quickToggle');await pause(80);
    await check("document.querySelector('#quickPanel').offsetWidth>=260&&Math.abs(document.querySelector('#view-chat').getBoundingClientRect().right-document.querySelector('#quickPanel').getBoundingClientRect().left)<1&&document.querySelector('#quickPanel').getBoundingClientRect().top===document.querySelector('header').getBoundingClientRect().bottom");
    await check("!document.getElementById('animateLogo')&&!document.querySelector('#settings .settings-foot')");
    await check("document.querySelectorAll('#contextChoices button:enabled').length>1");
    if(await js("document.querySelector('#localName').textContent.includes('Qwen4 35B')")){
      await check("['512K','1M'].every(t=>Array.from(document.querySelectorAll('#contextChoices button:enabled')).some(b=>b.textContent===t))");
      await js("document.querySelector('#contextChoices button:last-child').click()");
      await check("document.querySelector('#contextChoices [aria-pressed=true]').value==='1048576'&&document.querySelector('#contextHint').textContent.includes('RAM')");
    }
    await js("document.querySelector('#contextChoices button[value=\"32768\"]').click()");
    await check("document.querySelector('#contextChoices [aria-pressed=true]').textContent==='32K'&&document.querySelector('#contextHint').textContent.includes('Next start')");
    await js("const temp=document.querySelector('#rngTemp');temp.value='0';temp.dispatchEvent(new Event('input'))");
    await check("document.querySelector('#rngTopP').disabled&&document.querySelector('#rngTopK').disabled");
    await js("const t=document.querySelector('#rngTemp');t.value='1';t.dispatchEvent(new Event('input'))");
    await js("const p=document.querySelector('#rngTopP');p.value='0.95';p.dispatchEvent(new Event('input'))");
    await check("!document.querySelector('#settings .appearance') && document.querySelectorAll('#themeMenu [data-appearance]').length===3");
    for(const id of ['rngMaxTok','cfgSeed']){
      const selector='.stepper:has(#'+id+')';
      await hoverStyle(selector,id==='rngMaxTok'?'hover-max':null);
      await js("document.getElementById('"+id+"').focus()");
      await checkFocus(selector);
      await js("document.activeElement.blur()");
    }
    await hoverStyle('#cfgEffort','hover-reasoning');
    await checkToggle('cfgEffort','effortMenu');
    await click('cfgEffort');
    await checkFocus('#cfgEffort');
    await js("document.querySelectorAll('#effortMenu button')[2].click()");
    await check("document.querySelector('#selThinking').value==='high'&&document.getElementById('reasonName').textContent==='High'");
    await js("document.querySelector('#extraSampling').open=true");
    await js("for(const [sel,val] of [['#cfgSeed',42],['#rngMaxTok',8192],['[name=min_p]',0.07],['[name=repetition_penalty]',1.03]]){const el=document.querySelector(sel);el.value=val;el.dispatchEvent(new Event('input'))}document.querySelector('#sysPresets [data-preset=coder]').click()");
    await pause(300);
    await check("document.querySelector('#cfgSystemPrompt').value.length>0&&window.wizzaUI.samplingValue('min_p')===0.07&&document.querySelector('#cfgSeed').value==='42'");
    await js("document.querySelector('#extraSampling').open=false");
    await win.webContents.capturePage();await shot('quick');
    await check("document.querySelector('#settingsBody').scrollWidth<=document.querySelector('#settingsBody').clientWidth");
    await hoverStyle('#settings [data-tab=connect]');
    await js("document.querySelector('[data-tab=connect]').click()");
    await check("document.querySelector('#settings [data-tab=connect]').classList.contains('active')");
    await pause(180);
    await check("document.querySelector('#lanStatus').innerText==='Off'&&document.querySelector('#lanLive').hidden");
    await js("window.originalDark=document.documentElement.classList.contains('dark');document.documentElement.classList.add('dark')");
    await hoverStyle('#lanKey');
    // Chromium suppresses :focus on a background window, even with an activeElement.
    debug.attach();
    try{
      await debug.sendCommand('Emulation.setFocusEmulationEnabled',{enabled:true});
      await js("document.getElementById('lanKey').focus()");
      await check("document.querySelector('#lanKey').matches(':focus')");
      await checkFocus('#lanKey');
      await js("document.activeElement.blur()");
    }finally{debug.detach();}
    await hoverStyle('#lanAddress','hover-network');
    await checkToggle('lanAddress','lanNetworks');
    await click('lanAddress');
    await checkFocus('#lanAddress');
    await check("document.querySelector('#lanNetworks').matches(':popover-open')&&document.querySelector('#lanNetworks').offsetWidth>180");
    const panelShot=async name=>{
      await shot(name);
      const region=await js("(()=>{const r=document.querySelector('#quickPanel').getBoundingClientRect();return {x:Math.floor(r.left),y:Math.floor(r.top),width:Math.floor(r.width),height:490}})()");
      fs.writeFileSync(path.join(out,name+'-detail.png'),(await win.webContents.capturePage(region)).toPNG());
    };
    await panelShot('network-dark');
    await js("document.documentElement.classList.remove('dark')");
    await panelShot('network-light');
    await js("document.documentElement.classList.toggle('dark',window.originalDark);document.querySelector('#lanNetworks button').click()");
    await check("!document.querySelector('#lanNetworks').matches(':popover-open')");
    await click('lanGenerate');
    await check("document.querySelector('#lanKey').value.length===67&&!document.querySelector('#lanCopyKey').disabled&&document.querySelector('#settingsBody').scrollWidth<=document.querySelector('#settingsBody').clientWidth");
    await click('lanToggle');
    await check("document.querySelector('#lanStatus').innerText.startsWith('On')&&!document.querySelector('#lanLive').hidden&&document.querySelector('#lanURL').value.startsWith('http://127.0.0.1:')&&document.querySelector('#lanKey').value===''");
    await shot('lan-active');
    await click('lanToggle');
    await check("document.querySelector('#lanLive').hidden&&!document.querySelector('#lanToggle').disabled");
    await click('lanToggle');
    await check("!document.querySelector('#lanLive').hidden");
    await click('lanToggle');
    await shot('lan');
    await check("!document.querySelector('#connect').hidden&&document.querySelector('#gen').hidden&&!document.querySelector('dialog[open]')");
    await js("document.querySelector('[data-tab=gen]').click()");
    await click('btnResetSampling');
    await check("document.querySelector('#valTemp').textContent==='Auto'&&window.wizzaUI.samplingValue('min_p')==null&&document.querySelector('#cfgSeed').value==='42'&&document.querySelector('#rngMaxTok').value==='8192'");
    await js("for(const sel of ['#cfgSeed','#rngMaxTok']){const el=document.querySelector(sel);el.value='';el.dispatchEvent(new Event('input'))} document.querySelector('#sysPresets [data-preset=default]').click();const r=document.getElementById('selThinking');r.value='off';r.dispatchEvent(new Event('change'))");
    await js("document.querySelector('#contextChoices button').click()");
    await click('quickClose');await pause(100);
    await check("document.querySelector('#quickPanel').offsetWidth===0");
    await js("document.querySelector('.assistant .act-edit-msg').click();document.querySelector('#msgEditor textarea').value='Edited in QA';document.querySelector('#msgEditor [value=apply]').click()");
    await until("document.querySelector('.assistant .msg-body').innerText.includes('Edited in QA')");
    await js("document.querySelector('.assistant .act-delete-msg').click()");
    await click('dc-cancel');
    await until("!document.querySelector('#desk-confirm')");
    await check("window.wizzaUI.session().messages.length===2");
    await js("document.querySelector('.assistant .act-delete-msg').click()");
    await click('dc-accept');
    await until("window.wizzaUI.session().messages.length===1");
    await js("window.wizzaUI.revise(window.wizzaUI.session().messages[0],null)");
    note('Edit, cancel, delete PASS');
  }
  await click('localLibrary');await shot('models');
  await check("!document.querySelector('#modeLine,#localMode,#modeTrigger,#modePicker') && !!document.getElementById('listLocal')");
  note('AutoTune-only model picker PASS');
  await js("document.getElementById('library').hidePopover()");
  if(process.argv.includes('--chat-check')){
    await check("document.getElementById('powerText').innerText==='Start engine'&&document.getElementById('localName').innerText.includes('UD-Q3_K_XL')");
    const extended=process.argv.includes('--extended-context');
    const target=extended?1048576:32768;
    await click('btnNewChat');
    await click('quickToggle');
    await js("document.querySelector('#contextChoices button[value=\""+target+"\"]').click()");
    await js("const t=document.getElementById('chatInput');t.value='What is 17 times 23? Reply with only the number.';t.dispatchEvent(new Event('input'));document.querySelector('#btnSend').click()");
    await until("document.querySelector('#deskPower').dataset.state==='on'",330000);
    await until("document.querySelector('#messageList').innerText.includes('391')&&!window.wizzaUI.streaming()",55000);
    note('PASS local chat 17 x 23 = 391');
    await until("window.wizzaUI.contextLength()==="+target+"",8000);
    await check("document.getElementById('activeContext').textContent==='Active "+(extended?'1M':'32K')+"'");
    await win.webContents.capturePage();
    await shot(extended?'context-1m':'context-live');
    if(extended){
      await check("!document.querySelector('#contextHint').textContent.includes('Next start')");
      await chooseTheme('light');await shot('light-1m');await chooseTheme('dark');
    }
    await click('btnToggleTelemetry');await pause(700);
    await until("document.querySelector('#rateTitle').textContent==='Last decode'&&parseFloat(document.querySelector('#hudTpsBadge').textContent)>0",6000);
    await check("!document.querySelector('#telemetryRail').hidden&&document.querySelector('#railPhase').textContent==='Idle'&&document.querySelector('#railStats').textContent.includes('MiB')");
    await win.webContents.capturePage();await shot('telemetry-live');await click('quickToggle');
    await js("document.querySelector('#contextChoices button').click()");
    await check("window.wizzaUI.contextLength()==="+target+"&&document.querySelector('#contextChoices [aria-pressed=true]').textContent==='Auto'");
    await click('quickToggle');
    await pause(400);
    await check("document.querySelector('.assistant .msg-metrics').textContent.includes('tok/s') && document.querySelector('.assistant .msg-metrics span:first-child').textContent.endsWith('s')");
    await shot('chat');
    await click('deskPower');
    await check("document.querySelector('#desk-confirm[open]').dataset.kind==='stopEngine'");
    await click('dc-accept');
    await until("document.querySelector('#powerText').innerText==='Start engine'",45000);
    note('Engine stopped');
  }
  win.setSize(820,645);await click('quickToggle');await win.webContents.capturePage();await shot('small');
  await check("document.querySelector('.quickGrid').scrollWidth<=document.querySelector('#quickPanel').clientWidth");
  await check("document.querySelector('header').scrollWidth<=document.querySelector('header').clientWidth");
  await check("document.body.scrollWidth<=innerWidth&&document.querySelector('main').getBoundingClientRect().right<innerWidth");
  await chooseTheme('light');await shot('light');
  await check("!document.documentElement.classList.contains('dark')&&document.querySelector('#contextChoices').scrollWidth<=document.querySelector('#contextChoices').clientWidth");
  win.setSize(1360,900);await pause(400);await shot('light-wide');
  await click('quickToggle');await click('btnNewChat');await shot('light-home');
  await check("document.querySelector('#pixelSky').getBoundingClientRect().height>0");
  await js("document.querySelector('[data-view=api]').click()");
  await settlePage();await shot('light-about');
  win.setSize(820,645);await pause(400);await shot('small-about');
  await check("document.querySelector('#view-api').scrollWidth<=document.querySelector('#view-api').clientWidth");
  await check("getComputedStyle(document.documentElement).getPropertyValue('--key').trim()==='#171717'");
  win.setSize(1360,900);await pause(350);
  await click('btnNewChat');await chooseTheme('glass');
  // Measure alpha directly so color(srgb ... / alpha) and rgba() work alike.
  const opacity=await js(`(()=>{
    const ctx=document.createElement('canvas').getContext('2d');
    return ['body','main','#view-chat'].map(selector=>{
      ctx.clearRect(0,0,1,1);
      ctx.fillStyle=getComputedStyle(document.querySelector(selector)).backgroundColor;
      ctx.fillRect(0,0,1,1);
      return ctx.getImageData(0,0,1,1).data[3];
    });
  })()`);
  note('Glass alpha '+opacity.join(','));
  if(!await js("matchMedia('(prefers-reduced-transparency: reduce)').matches")&&
     (Math.abs(opacity[0]-199)>1||Math.abs(opacity[1]-207)>1||opacity[2]!==0))throw Error('Glass alpha '+opacity);
  await check("getComputedStyle(document.body).backgroundImage==='none'&&getComputedStyle(document.documentElement).getPropertyValue('--surface').trim()==='#0c0c0d'");
  await shot('glass');
  await click('theme');await shot('appearance');await click('theme');
  const loaded=new Promise(resolve=>win.webContents.once('did-finish-load',resolve));
  win.reload();await loaded;
  await until("document.documentElement.dataset.theme==='glass' && !!document.querySelector('#quickToggle')");
  await check("document.querySelector('#theme').title==='Theme: Glass'");
  await until("document.querySelector('#listLocal')?.children.length>0");
  await click('quickToggle');await shot('glass-settings');
  await chooseTheme('dark');
  await check("document.documentElement.dataset.theme==='dark' && localStorage.wizza_theme==='dark'");
  await click('quickToggle');
  await click('modelsTab');
  await js("document.querySelector('[data-family=nano]').click();document.querySelector('.lib-switch button:last-child').click()");
  await reloadUI();
  await check("window.wizzaUI.current().view==='models' && document.querySelector('.lib-switch button:last-child').getAttribute('aria-pressed')==='true'");
  await js("document.querySelector('.lib-switch button').click()");
  await check(remembered);
  await reloadUI();
  await check("window.wizzaUI.current().view==='models' && document.querySelector('.lib-switch button:first-child').getAttribute('aria-pressed')==='true'");
  await check(remembered);
  await js("document.querySelector('[data-view=chat]').click()");
  await reloadUI();
  await check("window.wizzaUI.current().view==='chat'");
  await click('modelsTab');await check(remembered);
  await js("document.querySelector('[data-view=chat]').click();localStorage.removeItem('wizza.models.v1')");
  win.maximize();await pause(300);note('maximize '+win.isMaximized());
  win.unmaximize();await pause(350);note('restore '+!win.isMaximized());
  win.minimize();await pause(320);note('minimize '+win.isMinimized());
  note('PASS');win.close();
};