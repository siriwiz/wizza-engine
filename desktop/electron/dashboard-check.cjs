'use strict';
// Isolated DashboardTest profile. The example year exists in this renderer only.
const fs=require('node:fs'),path=require('node:path');
exports.run=async(win,note)=>{
  const wc=win.webContents;
  const js=s=>wc.executeJavaScript(s);
  const pause=ms=>new Promise(r=>setTimeout(r,ms));
  async function check(expr) {
    if(!await js(expr))throw Error('Failed '+expr);
    note('OK '+expr.slice(0,96));
  }
  async function until(expr) {
    for(let t=0;t<60;t++){if(await js(expr))return;await pause(100);}
    throw Error('Timeout '+expr);
  }
  const click=selector=>js('document.querySelector('+JSON.stringify(selector)+').click()');
  async function capture(name) {
    await wc.capturePage(); await pause(200);
    await js('document.body.offsetHeight');
    await js('document.getAnimations().filter(a=>a.effect.getTiming().iterations!==Infinity).forEach(a=>a.finish())');
    await wc.capturePage();await pause(250);await wc.capturePage();await pause(100);
    fs.writeFileSync(path.resolve(__dirname,'../build/dashboard-'+name+'.png'),(await wc.capturePage()).toPNG());
  }
  await js('window.wizzaUI.importUsage().then(()=>window.wizzaUsage.reset())');
  await js("localStorage.removeItem('wizza_studio_v1')");
  const fresh=new Promise(r=>wc.once('did-finish-load',r));win.reload();await fresh;
  await click('#dashboardTab');
  await until('document.querySelectorAll(".db-cell").length===365');
  await check('document.querySelector("#db-export").disabled && document.querySelectorAll(".db-stat").length===4');
  await capture('empty');
  await click('#frameBack');
  await click('#btnNewChat');
  await js('('+function(){
    window.wizzaUI.localBase();
    window.fetch=async url=>{
      if(!String(url).endsWith('/chat/completions'))return Response.json({error:'offline'},{status:503});
      const messages=[{choices:[{delta:{content:'OK'},finish_reason:'stop'}]},
        {model:'wizza/qwen4-qa',choices:[],usage:{prompt_tokens:105,completion_tokens:15,prompt_tokens_details:{cached_tokens:40}}}];
      return new Response(messages.map(m=>'data: '+JSON.stringify(m)+'\n\n').join('')+'data: [DONE]\n\n',
        {headers:{'Content-Type':'text/event-stream'}});
    };
  }.toString()+')()');
  const model={arch:'qwen4exp',blockCount:40,key:'qa',label:'qa',file:'qa.gguf',contexts:[65536],ident:'wizza/qa',size:20};
  wc.send('state',{models:[model],index:0,status:'online',live:model.ident,owned:true});
  await until("document.body.classList.contains('engineLive')");
  await js("(()=>{const t=document.querySelector('#chatInput');t.value='Build a focus timer';t.dispatchEvent(new Event('input'));document.querySelector('#btnSend').click()})()");
  await until('window.wizzaUsage.snapshot().length===1');
  await check("(()=>{const [r]=window.wizzaUsage.snapshot();return r.input===105&&r.output===15&&r.cached===40&&r.model==='wizza/qwen4-qa'&&!JSON.stringify(r).includes('Build a focus timer')})()");
  await click('#dashboardTab');
  await check("document.querySelector('.db-stat strong').textContent==='120'");
  await capture('one');
  const loaded=new Promise(r=>wc.once('did-finish-load',r));win.reload();await loaded;
  await js('window.wizzaUI.importUsage()');
  await check('window.wizzaUsage.snapshot().length===1');
  await js("window.wizzaUsage.reset()");
  const cleared=new Promise(r=>wc.once('did-finish-load',r));win.reload();await cleared;
  await js('window.wizzaUI.importUsage()');
  await check('window.wizzaUsage.snapshot().length===0 && window.wizzaUI.session().messages.length===2');
  await js('('+function(){
    const a=window.wizzaUsage;
    const names=['Qwen4','Flash Next','Muse Glimmer','NemoChonk'];
    const rows=[];
    let seed=73991;
    function rnd(){seed=seed*16807%2147483647;return seed/2147483647;}
    for(let d=0;d<730;d++){
      const date=new Date();date.setHours(0,0,0,0);date.setDate(date.getDate()-d);
      if(d>5&&rnd()<(date.getDay()%6?.15:.45))continue;
      const n=4+Math.floor(12*rnd()+9*(1+Math.cos(d*.9)));
      for(let i=0;i<n;i++){
        const r=rnd(),k=r<.48?0:r<.74?1:r<.91?2:3;
        const input=Math.round(rnd()*2300+100),output=Math.round(930*rnd()+240);
        rows.push({id:d+'-'+i,ts:+date+Math.floor(24*(rnd()+rnd())/2)*3600000+i*21000,model:names[k],input,output,rounds:1,status:'complete',
          cached:Math.floor(rnd()*input),cacheInput:input,tps:Math.round((177-k*31)+31*rnd()),first:Math.floor(135+385*rnd()),ms:4210});
      }
    }
    a.snapshot=()=>rows;
  }.toString()+')()');
  await click('#dashboardTab');
  await until("document.querySelectorAll('.db-key').length===4");
  await check("document.querySelectorAll('.db-col').length===30");
  await check("document.querySelector('#db-metrics strong').title===window.wizzaUsage.snapshot().filter(r=>+r.id.split('-')[0]<30).reduce((s,r)=>s+r.input+r.output,0).toLocaleString('en-US')");
  await until("document.getElementById('powerText').textContent!=='Checking…'");
  await capture('dark');
  const key=async keyCode=>{
    for (const type of ['keyDown','keyUp'])wc.sendInputEvent({type,keyCode});
    await pause(100);
  };
  async function openPicker(theme) {
    await js("document.querySelector('#db-model').focus()");
    await wc.executeJavaScript("document.querySelector('#db-model').showPicker()",true);
    await until("document.querySelector('#db-model').matches(':open')");
    await check("document.querySelector('#db-model').options.length===5 && getComputedStyle(document.querySelector('#db-model'),'::picker(select)').appearance==='base-select'");
    await capture('picker-'+theme);
  }
  await check("parseFloat(getComputedStyle(document.querySelector('.db-wrap h1')).fontSize)<=24 && parseFloat(getComputedStyle(document.querySelector('.db-stat strong')).fontSize)<=24");
  await openPicker('dark');
  await key('Down');await key('Enter');
  await check("document.querySelector('#db-model').value==='Qwen4' && document.querySelectorAll('#db-table tr').length===1");
  await openPicker('selected');
  await key('Escape');
  await check("!document.querySelector('#db-model').matches(':open') && document.querySelector('#db-model').value==='Qwen4'");
  await click('.db-key');
  await check("document.querySelectorAll('#db-hours button').length===24");
  await js("document.querySelector('.db-heat').scrollIntoView()");

  await capture('details');
  await js("document.getElementById('view-dashboard').scrollTop=0");
  for(const n of [7,90,365,30]) {
    await click('[data-range="'+n+'"]');
    await check("document.querySelectorAll('.db-col').length==="+Math.ceil(n/(n===365?7:n===90?3:1)));
  }
  await click('.db-key');
  await check("document.querySelectorAll('#db-table tr').length===1");
  await click('.db-cell[aria-current]');
  await check("document.querySelector('.db-dialog').open && document.querySelectorAll('.db-run').length>0");
  await capture('day');
  await click('.db-dialog form button');
  await click('.db-key');
  await click('#db-series [data-series=input]');
  await check("Array.from(document.querySelectorAll('.db-input')).every(n=>n.style.height==='0%')");
  await click('#db-series [data-series=input]');
  const csv=path.join(__dirname,'../build/dashboard-qa.csv');
  const download=new Promise((resolve,reject)=>{
    wc.session.once('will-download',(_,item)=>{
      item.setSavePath(csv);
      item.once('done',(_,state)=>state==='completed'?resolve():reject(Error(state)));
    });
    setTimeout(()=>reject(Error('CSV export timed out')),5000).unref();
  });
  await click('#db-export');
  await download;
  const file=fs.readFileSync(csv,'utf8');
  if(file.split('\r\n').length-1!==await js("Number(document.querySelector('.db-stat:last-child strong').title.replaceAll(',',''))"))throw Error('Export size mismatch');
  note('OK CSV matches the selected period');
  await click('#db-clear');
  await check("document.querySelector('#desk-confirm[open]').dataset.kind==='resetUsage'");
  await click('#dc-cancel');
  await check("!document.querySelector('#desk-confirm[open]')");
  await click('[data-appearance=light]');
  await capture('light');
  await openPicker('light');await key('Escape');
  await click('[data-appearance=glass]');
  await capture('glass');
  await openPicker('glass');await key('Escape');
  await click('[data-appearance=dark]');
  win.setSize(860,680);
  await pause(450);
  await check("document.querySelector('#view-dashboard').scrollWidth<=document.querySelector('#view-dashboard').clientWidth");
  await capture('small');
  await openPicker('small');
  await check("document.querySelector('#db-model option').getBoundingClientRect().left>=document.querySelector('#view-dashboard').getBoundingClientRect().left");
  const point=await js("(()=>{const b=document.querySelector('#db-model').options[2].getBoundingClientRect();return {x:Math.round(b.x+b.width/2),y:Math.round(b.y+b.height/2)}})()");
  wc.debugger.attach();
  try {
    for(const type of ['mouseMoved','mousePressed','mouseReleased'])
      await wc.debugger.sendCommand('Input.dispatchMouseEvent',{type,...point,button:'left',clickCount:1});
  } finally {wc.debugger.detach();}
  await until("!document.querySelector('#db-model').matches(':open')");
  await check("document.querySelector('#db-model').value==='Flash Next' && document.querySelector('.db-key span').textContent==='Flash Next'");
  await check("getComputedStyle(document.querySelector('.db-key i')).backgroundColor===getComputedStyle(document.querySelector('#db-model selectedcontent .db-swatch')).backgroundColor");
  await js("(()=>{const a=window.wizzaUsage,rows=a.snapshot(),id='wizza/qwen4-atomicchat-ad-iq4_xs-42dcef0f470c';a.snapshot=()=>[{...rows[0],model:id},...rows];window.dispatchEvent(new Event('wizza-usage-changed'));document.querySelector('#db-model').value=id;document.querySelector('#db-model').dispatchEvent(new Event('change'))})()");
  await check("document.querySelector('#db-model').scrollWidth<=document.querySelector('#db-model').clientWidth");
  await wc.executeJavaScript("document.querySelector('#db-model').showPicker()",true);
  await until("document.querySelector('#db-model').matches(':open')");
  await capture('picker-long');
  await check("Array.from(document.querySelectorAll('#db-model option')).every(b=>b.scrollWidth<=b.clientWidth)");
  await key('Escape');
  await click('#quickToggle');await pause(400);await capture('rail');
  await check("document.querySelector('#view-dashboard').scrollWidth<=document.querySelector('#view-dashboard').clientWidth");
};
