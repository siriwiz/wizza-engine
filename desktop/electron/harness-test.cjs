'use strict';
const fs=require('node:fs'),path=require('node:path');
const out=path.resolve(__dirname,'../build');
const live=process.argv.includes('--chat-check');
const story=live&&process.argv.includes('--story-check');
const repair=story&&process.argv.includes('--replay-check');
const probeStream=story&&process.argv.includes('--stream-check');
const web=story&&process.argv.includes('--web-check');
const tag=process.argv.includes('--permissions-check')?'permission-qa':process.argv.includes('--interaction-check')?'interaction-qa':web?'web-live':probeStream?'stream-live':repair?'replay-live':story?'story-live':process.argv.includes('--project-check')?'project-live':live?'agent-live':'agent-qa';
const log=path.join(out,tag+'.txt');
const note=text=>fs.appendFileSync(log,text+'\n');
exports.run=async win=>{
  fs.mkdirSync(out,{recursive:true});
  fs.writeFileSync(log,'Wizza Harness · Electron '+process.versions.electron+'\n');
  const wc=win.webContents;
  wc.setBackgroundThrottling(false);
  const js=s=>wc.executeJavaScript(s);
  const pause=ms=>new Promise(r=>setTimeout(r,ms));
  async function until(expr,ms=12000) {
    const end=Date.now()+ms;
    while(Date.now()<end) {
      if(await js(expr))return;
      await pause(120);
    }
    throw Error('Timeout '+expr);
  }
  async function check(expr) {
    if(!await js(expr))throw Error('Failed '+expr);
    note('OK '+expr);
  }
  async function shot(name) {
    await js("document.getAnimations().filter(a=>a instanceof CSSTransition).forEach(a=>a.finish())");
    await wc.capturePage();
    await pause(450);
    fs.writeFileSync(path.join(out,tag+'-'+name+'.png'),(await wc.capturePage()).toPNG());
  }
  const click=id=>js("document.getElementById('"+id+"').click()");
  const send=async text=>{
    await js("(()=>{const t=document.querySelector('#chatInput');t.value="+JSON.stringify(text)+";t.dispatchEvent(new Event('input'));document.querySelector('#btnSend').click()})()");
    await until("window.wizzaUI.session().messages.at(-1)?.role==='assistant' && !window.wizzaUI.streaming()",live?210000:10000);
  };
  const headersAligned="(()=>{const h=document.querySelector('main>header'),a=h.getBoundingClientRect(),b=document.querySelector('#wz-preview-header').getBoundingClientRect();return a.top===b.top && a.bottom===b.bottom && Math.abs(a.right-b.left)<1 && h.scrollWidth<=h.clientWidth && document.querySelector('#wz-panel').getBoundingClientRect().top===b.bottom;})()";
  const ready="window.wizzaUI && document.querySelector('#wz-agent') && document.querySelector('#listLocal')?.children.length>0";
  try {
    await until(ready);
    await js("localStorage.removeItem('wizza_studio_v1');localStorage.removeItem('wizza.agent');localStorage.removeItem('wizza.disabledTools');localStorage.wizza_theme='dark'");
    if(live)await js("localStorage.setItem('wizza.disabledTools',JSON.stringify(['run_command','run_node_check']))");
    const reload=async()=>{
      const loaded=new Promise(resolve=>wc.once('did-finish-load',resolve));
      wc.reloadIgnoringCache();await loaded;
      await until(ready);
    };
    await reload();
    if(live && !(story && await js("document.querySelector('#deskPower').dataset.state==='external'"))) {
      await check("document.querySelector('#deskPower').dataset.state==='off' && /Qwen4/.test(document.querySelector('#localName').textContent)");
      note(await js("document.querySelector('#localName').textContent"));
      await click('quickToggle');
      await js("document.querySelector('#contextChoices button[value=\"32768\"]').click()");
      await click('quickToggle');
      await click('deskPower');
      await until("['on','off'].includes(document.querySelector('#deskPower').dataset.state) && !document.querySelector('#deskPower').disabled",330000);
      await check("document.querySelector('#deskPower').dataset.state==='on'");
      note('Engine started');
    }
    if(story){
      await storyCheck({js,click,until,send,shot,check,pause,win});
    }else if(live){
      if(process.argv.includes('--thinking-check')){
        await click('reasonButton');
        await js("document.querySelectorAll('#reasonMenu button')[2].click()");
        await check("document.querySelector('#selThinking').value==='high'");
      }
      if(process.argv.includes('--project-check')) {
        const folder=path.join(require('electron').app.getPath('userData'),'test-project');
        fs.mkdirSync(folder,{recursive:true});
        fs.writeFileSync(path.join(folder,'brief.txt'),'Title: Moonlight\nAccent: #b9ffc0\n','utf8');
        fs.writeFileSync(path.join(folder,'notes.txt'),'Use a dark background and one large centered heading.','utf8');
        const name='moon-'+Date.now()+'.html';
        await click('btnNewChat');
        await click('wz-folder');await click('wz-choose');
        await until('!!window.wizzaUI.session().project');
        await check("window.wizzaUI.session().project.folder==="+JSON.stringify(folder));
        const task=send('Use update_plan for 3 steps. Use read_files to read brief.txt and notes.txt together. Use create_file to make a tiny single-file HTML page named '+name+' using the exact title and color from the brief. Use publish_artifact with that file path. Mark done and reply briefly.');
        await until("document.querySelector('#wz-review').open || !window.wizzaUI.streaming()",90000);
        if(await js("document.querySelector('#wz-review').open")) {
          await check("document.querySelector('#wz-review p').textContent==="+JSON.stringify(path.join(folder,name)));
          await shot('review');
          await js("document.querySelector('#wz-review [value=apply]').click()");
        }
        await task;
        note(await js("JSON.stringify(window.wizzaUI.session().messages.at(-1).run.events.map(e=>[e.label,e.error,e.duration]))"));
        await check("window.wizzaUI.session().messages.at(-1).run.status==='complete' && !!window.wizzaUI.session().messages.at(-1).content.trim()");
        await check("window.wizzaUI.session().messages.at(-1).run.files.some(f=>f.project && f.content.includes('Moonlight'))");
        const file=fs.readFileSync(path.join(folder,name),'utf8');
        if(!file.includes('Moonlight')||!file.toLowerCase().includes('#b9ffc0'))throw Error('Project file validation failed.');
        note('Verified '+name+' from disk');
        await js("document.querySelector('.wz-events').open=true; document.querySelector('.wz-events').scrollIntoView({block:'nearest'})");
        await shot('activity');
        await js("document.querySelector('#wz-todo').open=true");
        await click('wz-preview');
        await js("document.querySelector('.wz-artifact').scrollIntoView({block:'start'})");
        await shot('project-preview');
        await check(headersAligned);
        await check("document.querySelector('#wz-stage iframe').offsetWidth>380");
        await click('wz-source');
        await shot('project-code');
        await check("!!document.querySelector('#wz-stage .hljs-name')");
      } else {
      await send('Use update_plan to track three steps: design, build and review. Create a small self-contained HTML page named timer.html with a working start/pause button for a 5-minute focus timer. Use publish_artifact for the page, update the plan when done and give a short final answer.');
      note(await js("JSON.stringify(window.wizzaUI.session().messages.at(-1),(k,v)=>['content','think'].includes(k)?v.slice(0,220):v)"));
      await shot('activity');
      await click('wz-preview');await shot('preview');
      await check("window.wizzaUI.session().messages.at(-1).run.status==='complete'");
      await check("document.querySelectorAll('#wz-todo li').length>=3");
      await check("!!document.querySelector('#wz-stage iframe') && window.wizzaUI.session().messages.at(-1).run.files.length>0");
      await check("window.wizzaUI.session().messages.at(-1).run.totals.rounds>1");
      await click('wz-close');
      await send('With edit_artifact, change the button label in timer.html to Begin. Read it first. Give a one-sentence reply.');
      note(await js("JSON.stringify(window.wizzaUI.session().messages.at(-1).run.events)"));
      await check("window.wizzaUI.session().messages.at(-1).run.files.some(f=>f.content.includes('Begin'))");
      }
    } else {
      await fixtures({js,check,shot,click,send,until,reload,pause,win,headersAligned});
    }
    note('PASS');
  } catch(e) {
    note(e.stack);
    note(await js('document.body.innerText.slice(-1200)'));
    await shot('failure');
    throw e;
  } finally {
    if(!live||story)await js("window.wizzaHost.approvalMode('ask')").catch(()=>{});
    if(live && await js("document.querySelector('#deskPower').dataset.state==='on'")) {
      await js("window.confirm=()=>true;document.querySelector('#btnStopGen').click()");
      await until('!window.wizzaUI.streaming()');
      await click('deskPower');
      await until("document.querySelector('#deskPower').dataset.state==='off'",55000);
      note('Engine stopped');
    }
  }
  win.close();
};

async function verifyReplay(win,pause){
    await pause(800);
    const frame=win.webContents.mainFrame.frames.find(f=>f.url==='about:srcdoc');
    if(!frame)throw Error('Missing sandbox frame.');
    const test=await frame.executeJavaScript("("+function clickReplay(){
      const errors=[];
      window.addEventListener('error',e=>errors.push(e.message));
      for(let i=0;i<2;i++){
        const before=document.querySelector('.frame svg');
        document.querySelector('#replay').click();
        const after=document.querySelector('.frame svg');
        if(!after||after===before||!after.getAnimations({subtree:true}).length)throw Error('SVG animation did not restart.');
      }
      return {clicks:2,animations:document.getAnimations().length,errors};
    }.toString()+")()");
    note(JSON.stringify(test));
    if(test.errors.length)throw Error('Replay emitted an error.');
    await pause(3000);
}
async function storyCheck({js,click,until,send,shot,check,pause,win}){
  const folder=path.join(require('electron').app.getPath('userData'),'test-project');
  fs.mkdirSync(folder,{recursive:true});
  await until("['on','external'].includes(document.querySelector('#deskPower').dataset.state)",20000);
  const model=await js("fetch('http://127.0.0.1:8090/v1/models').then(r=>r.json()).then(r=>r.data[0].id)");
  note('Connected to '+model);
  if(!/qwen4/i.test(model))throw Error('Expected a running Wizza Qwen4 engine.');
  if(web){
    await js("window.wizzaHost.approvalMode('ask')");
    await click('btnNewChat');
    await check("!window.wizzaUI.session().project && !window.WizzaTools.external().length");
    const running=send('ช่วยค้นเว็บด้วยคำค้น “Python programming official documentation” แล้วสรุปสั้น ๆ เป็นภาษาไทยพร้อมลิงก์เอกสาร Python จากผลค้นหา');
    await until("document.querySelector('#approval-card').open || !window.wizzaUI.streaming()",120000);
    await check("document.querySelector('#approval-card').open && document.querySelector('#approval-card .ap-top small').textContent==='Web search' && /^Python programming official documentation$/i.test(document.querySelector('#approval-card pre').textContent)");
    await shot('approval');
    await click('ap-allow');
    await running;
    const result=await js("(()=>{const m=window.wizzaUI.session().messages.at(-1),e=m.run.events.find(e=>e.tool==='search_web');return {status:m.run.status,detail:e?.detail,error:e?.error&&e.output,urls:e?.sources?.map(s=>s.url),answer:m.content}})()");
    note(JSON.stringify(result));
    await check("document.querySelectorAll('.wz-sources a[target=_blank]').length>0");
    await js("const sources=document.querySelector('.wz-sources');sources.closest('.wz-events').open=true;sources.closest('.wz-row').open=true;sources.closest('.wz-events').scrollIntoView({block:'start',behavior:'instant'})");
    await check("document.querySelector('.wz-sources a').getBoundingClientRect().height>0");
    await shot('sources');
    if(result.status!=='complete'||!result.urls?.some(u=>result.answer.includes(u)))throw Error('Expected a citation from search results');
    return;
  }
  await js("window.wizzaHost.approvalMode('auto')");
  await click('btnNewChat');
  await click('wz-folder');await click('wz-choose');
  await until('!!window.wizzaUI.session().project');
  await check("window.wizzaUI.session().project.folder==="+JSON.stringify(folder));
  await check("!window.WizzaTools.select(window.WizzaHarness.catalog(true)).some(t=>['run_command','run_node_check'].includes(t.function.name)) && window.WizzaTools.external().length===0");
  await click('reasonButton');
  await js("document.querySelectorAll('#reasonMenu button')[2].click()");
  await check("document.querySelector('#selThinking').value==='high'");
  if(probeStream){
    const name='stream-'+Date.now()+'.html';
    await js("("+function measure(){
      const readings=window.deltaProbe={code:[],answer:[]};
      const start=performance.now();
      const observer=new MutationObserver(()=>{
        if(!window.wizzaUI.streaming())return;
        const body=document.querySelector('#messageList .msg-body.streaming');
        if(!body)return;
        for(const [key,text] of [['code',document.querySelector('.wz-writing code')?.textContent],['answer',body.textContent]]){
          if(!text || readings[key].at(-1)?.[1]===text.length)continue;
          readings[key].push([Math.round(performance.now()-start),text.length]);
        }
      });
      observer.observe(document.querySelector('#messageList'),{childList:true,subtree:true,characterData:true});
    }.toString()+")()");
    const generating=send('Create a single self-contained HTML page named '+name+' with a beautifully styled three-column weather forecast for three fictional cities. Use create_file, check_diagnostics and publish_artifact. Include inline CSS and a working inline JavaScript button to toggle Celsius and Fahrenheit. Then give a 50-word description of the page in English.');
    await until("window.deltaProbe.code.length>2 || !window.wizzaUI.streaming()",180000);
    if(await js("window.deltaProbe.code.length>2")){await pause(1000);await shot('writing');}
    await generating;
    const result=await js("(()=>{const m=window.wizzaUI.session().messages.at(-1),p=window.deltaProbe,brief=a=>[a.length,a[0],a.at(-1)];return {status:m.run.status,code:brief(p.code),answer:brief(p.answer),tps:m.metrics.tps,totals:m.run.totals,tools:m.run.events.filter(e=>e.tool).map(e=>[e.tool,e.error||false]),chars:m.content.length}})()");
    note(JSON.stringify(result));
    await shot('final');
    if(result.status!=='complete'||result.code[0]<3||result.answer[0]<2 || result.chars<1)throw Error('Expected incremental source and prose before completion');
    if(!result.totals.decodeTokens || result.totals.decodeTokens!==result.totals.output ||
      (result.totals.decodeTokens*1000/result.totals.decodeMs).toFixed(1)!==result.tps)throw Error('Decode rate mismatch');
    if(!require('./html-check.cjs')(name,fs.readFileSync(path.join(folder,name),'utf8')).ok)throw Error('Invalid HTML');
    await check("!document.querySelector('.wz-writing') && !!document.querySelector('.wz-artifact') && !document.querySelector('#messageList').innerText.includes('<tool_call>')");
    note('Verified '+name+' on disk');
    return;
  }
  if(repair){
    const original=process.argv.find(a=>/^story-animation-\d+\.html$/.test(a));
    if(!original)throw Error('Pass the filename from a previous story run.');
    const name='replay-'+Date.now()+'.html';
    const target=path.join(folder,name);
    const originalPath=path.join(folder,original);
    if(fs.lstatSync(originalPath).isSymbolicLink())throw Error('Expected a generated HTML file.');
    fs.copyFileSync(originalPath,target,fs.constants.COPYFILE_EXCL);
    note('Editing '+name);
    await send('Read '+name+' with read_file. Fix the Replay button using apply_patch. The SVG is inside .frame and the button is outside, so insertBefore fails. Replace the insertBefore line with parent.appendChild(clone) and preserve the artwork. Check this file using check_diagnostics, publish_artifact and briefly report the result in Thai.');
    const edited=await js("(()=>{const m=window.wizzaUI.session().messages.at(-1);return {status:m.run.status,reply:m.content.slice(0,400),events:m.run.events.filter(e=>e.tool||e.kind==='recovery').map(e=>[e.label,e.detail,e.error?e.output.slice(0,100):null]),tools:m.run.events.filter(e=>e.tool&&!e.error).map(e=>e.tool)}})()");
    note(JSON.stringify(edited));
    if(edited.status!=='complete'||!['read_file','apply_patch','check_diagnostics','publish_artifact'].every(k=>edited.tools.includes(k)))throw Error('Expected a checked edit and preview.');
    const saved=fs.readFileSync(target,'utf8');
    if(!require('./html-check.cjs')(name,saved).ok)throw Error('Edited file failed checks.');
    await click('wz-preview');
    await until("!!document.querySelector('#wz-stage iframe')?.srcdoc.includes('<svg')");
    await verifyReplay(win,pause);
    await shot('replay');
    return;
  }
  const name='story-animation-'+Date.now()+'.html';
  note('Requested '+name);
  await send('Create a short original storytelling SVG animation of a rising sun and a bird flying home, in one self-contained HTML file named '+name+'. Include a small inline JavaScript replay button. Use update_plan, list_files, create_file, check_diagnostics on the saved HTML file, and publish_artifact. Keep the page compact, no external resources. Finish the plan and reply briefly with the result.');
  const details=await js("(()=>{const m=window.wizzaUI.session().messages.at(-1);return {status:m.run.status,plan:m.run.steps?.map(s=>s.status),reply:m.content.slice(0,500),totals:m.run.totals,tools:m.run.events.filter(e=>e.tool||e.kind==='recovery').map(e=>[e.tool||e.label,e.detail,e.error||false]),markup:/<tool_call|<function=/.test(m.content+(m.think||'')+m.run.events.filter(e=>e.kind==='thought').map(e=>e.detail).join(''))}})()");
  note(JSON.stringify(details));
  await js("document.querySelector('.wz-events').open=true;document.querySelector('.wz-events').scrollIntoView({block:'nearest'})");
  await shot('activity');
  if(details.status!=='complete'||!details.reply.trim()||details.markup)throw Error('Incomplete response or leaked markup.');
  if(!details.plan?.length || details.plan.some(s=>s!=='completed'))throw Error('Plan still open.');
  for(const name of ['list_files','create_file','publish_artifact']){
    if(!details.tools.some(([t,d,e])=>t===name&&!e))throw Error('Missing confirmed '+name);
  }
  if(!details.tools.some(([t,d,e])=>t==='check_diagnostics'&&!e&&d.includes(name)))throw Error('No confirmed HTML check.');
  const file=fs.readFileSync(path.join(folder,name),'utf8');
  const result=require('./html-check.cjs')(name,file);
  note(JSON.stringify(result));
  if(!result.ok||result.scripts<1||!/<svg\b/i.test(file))throw Error('Expected a checked HTML animation with inline JS and SVG.');
  await check("window.wizzaUI.session().messages.at(-1).run.files.some(f=>f.name==="+JSON.stringify(name)+" && f.project)");
  await click('wz-preview');
  await until("!!document.querySelector('#wz-stage iframe')?.srcdoc.includes('<svg')");
  await shot('preview');
  await click('wz-close');
  note('Verified '+name+' from disk');
  // Exercise the exact reasoning leak and missing final response, then use the real engine for the final reply.
  await click('btnNewChat');
  await click('wz-folder');await click('wz-choose');
  await until('!!window.wizzaUI.session().project');
  await js("("+function replay(){
    const real=window.fetch;
    window.probes=[];
    window.fetch=async(url,init)=>{
      if(!String(url).endsWith('/chat/completions'))return real(url,init);
      const req=JSON.parse(init.body);
      const step=window.probes.push(req);
      if(step>=4)return real(url,init);
      const raw='<tool_call>\n<function=list_files>\n<parameter=path>\n.\n</parameter>\n<parameter=recursive>\nfalse\n</parameter>\n</function>\n</tool_call>';
      const parts=step===1?[raw.slice(0,6),raw.slice(6)]:[''];
      return new Response(parts.map((s,i)=>'data: '+JSON.stringify({choices:[{delta:{reasoning_content:s},finish_reason:i===parts.length-1?'stop':null}]})+'\n\n').join(''));
    };
  }.toString()+")()");
  await send('Use list_files to check the root folder. State the item count in a short sentence. Do not list filenames.');
  await check("probes.length===4 && JSON.parse(probes[1].messages.at(-1).content).items.length>0 && !probes[3].tools && probes[3].reasoning_effort==='none'");
  await check("window.wizzaUI.session().messages.at(-1).run.events.filter(e=>e.tool==='list_files' && !e.error).length===1");
  await check("window.wizzaUI.session().messages.at(-1).run.status==='complete' && !document.querySelector('.wz-events').textContent.includes('<tool_call>')");
  note('Real final reply after replay: '+await js("window.wizzaUI.session().messages.at(-1).content.slice(0,240)"));
  await js("document.querySelector('.wz-events').open=true");
  await shot('recovery');
}

async function fixtures({js,check,shot,click,send,until,reload,pause,win,headersAligned}) {
  function install(projectFile) {
    const real=window.fetch;
    window.desktopGate=()=>true;
    window.wizzaUI.contextLength=()=>32768;
    window.requests=[];
    window.addEventListener('message',event=>{
      if(event.source===document.querySelector('#wz-stage iframe')?.contentWindow)window.sandboxCheck=event.data;
    });
    const motion=window.testMotion;
    const plan=done=>({steps:['Design the timer','Build the controls','Review the page'].map((title,i)=>({
      title,status:i<done?'completed':i===done?'in_progress':'pending'
    }))});
    const html='<style>body{background:#181b20;color:#eef3ff;text-align:center;font:16px system-ui;margin:20vh auto}h1{font-size:64px;letter-spacing:-3px}button{border-radius:30px;padding:14px 48px;background:#bafb50;font:600 16px system-ui;border:0}</style><p>FOCUS SESSION</p><h1>05:00</h1><form><button>Start</button></form><script>const b=document.querySelector("button"),d=document.body.dataset;b.onclick=()=>d.clicks=String(Number(d.clicks||0)+1);document.querySelector("form").onsubmit=e=>{e.preventDefault();d.submit="ok"};let blocked=false;try{parent.document.body}catch{blocked=true}parent.postMessage({blocked,host:!!window.wizzaHost},"*");try{localStorage.setItem("qa","1");sessionStorage.a=2;document.cookie="demo=yes";history.replaceState({mode:"timer"},"","#timer");d.storage=localStorage.qa==="1"&&sessionStorage.getItem("a")==="2"?"ok":"missing"}catch(e){d.storage=e.name;throw e}b.addEventListener("click",()=>{b.textContent="Pause";document.querySelector("h1").textContent="04:59"})</script>';
    const tool=(name,args)=>({name,arguments:JSON.stringify(args)});
    const rounds=projectFile?[
      [tool('list_files',{path:'.',recursive:false}),tool('search_files',{query:'timer'}),tool('read_file',{path:'notes.txt'})],
      [tool('update_plan',plan(1))],
      [tool('read_files',{files:[{path:'SKILL.md'},{path:'MEMORY.md'},{path:'notes.txt'}]})],
      [tool('create_file',{path:projectFile,content:html})],
      [tool('apply_patch',{path:projectFile,edits:[{before:'Start',after:'Begin'}]})],
      [tool('update_plan',plan(3)),tool('publish_artifact',{path:projectFile})],
      'The focus timer is ready.\n\n~~~js\nconst time=300;\n~~~'
    ]:[
      [tool('update_plan',plan(1))],
      [tool('publish_artifact',{name:'timer.html',content:html}),tool('update_plan',plan(2))],
      [tool('update_plan',plan(3))],
      'Your timer is ready. Open **timer.html** in Preview to try it.',
      [tool('read_artifact',{name:'timer.html'})],
      [tool('edit_artifact',{name:'timer.html',find:'Start',replace:'Begin'})],
      'Changed the button to **Begin**.',
      'Here is another page.\n\n~~~html\n<main>Hello</main>\n~~~'
    ];
    window.fetch=async(url,options)=>{
      if(!String(url).endsWith('/chat/completions'))return real(url,options);
      window.requests.push(JSON.parse(options.body));
      const step=rounds.shift();
      if(!step) return new Promise((resolve,reject)=>options.signal.addEventListener('abort',()=>reject(options.signal.reason)));
      const packets=[], delta=(delta,finish_reason=null)=>packets.push({choices:[{delta,finish_reason}]});
      if(motion && window.requests.length===1)delta({reasoning_content:'Designing a five-minute timer.'});
      if(projectFile && (window.requests.length===2 || typeof step==='string'))delta({reasoning_content:'Checking timer controls.'});
      if(Array.isArray(step)) {
        if(motion && step[0].name==='publish_artifact'){
          const sample=JSON.parse(step[0].arguments);
          const source='<tool_call>\n<function=publish_artifact>\n<parameter=name>\n'+sample.name+'\n</parameter>\n<parameter=content>\n'+sample.content.replaceAll('><','>\n<');
          for(let i=0;i<source.length;i+=56)delta({wizza_tool_delta:source.slice(i,i+56)});
          delta({wizza_tool_delta:'\n</parameter>\n</function>\n</tool_call>'});
        }
        if(step[0].name==='create_file'){
          const source='<'+'tool_call>\n<function=create_file>\n<parameter=path>\n'+projectFile+'\n</parameter>\n<parameter=content>\n'+html;
          for(let i=0;i<source.length;i+=42)delta({wizza_tool_delta:source.slice(i,i+42)});
          delta({wizza_tool_delta:'\n</parameter>\n</function>\n</tool_call>'});
        }
        step.forEach((fn,index)=>{
          delta({tool_calls:[{index,id:'t'+index,function:{name:fn.name,arguments:fn.arguments.slice(0,9)}}]});
          delta({tool_calls:[{index,function:{arguments:fn.arguments.slice(9)}}]});
        });
        delta({},'tool_calls');
      } else {
        delta({content:step.slice(0,5)});
        delta({content:step.slice(5)},'stop');
      }
      packets.push({usage:{completion_tokens:14,wizza_decode:{tokens:14,ms:Array.isArray(step)?100:200},prompt_tokens:1600,prompt_tokens_details:{cached_tokens:1056}}});
      const body=new ReadableStream({async start(c) {
        for (const p of packets) {
          c.enqueue(new TextEncoder().encode('data: '+JSON.stringify(p)+'\n\n'));
          const d=p.choices?.[0]?.delta;
          const hold=motion&&(d?.reasoning_content||window.requests.length===1&&d?.tool_calls?.[0]?.function?.name==='update_plan'||d?.content==='Your ');
          await new Promise(r=>setTimeout(r,hold?1100:d?.wizza_tool_delta?65:d?.content==='The f'?650:25));
        }
        c.enqueue(new TextEncoder().encode('data: [DONE]\n\n'));
        c.close();
      }});
      return new Response(body);
    };
  }
  // Optional QA recording of this isolated test window, without desktop or microphone access.
  async function recordInteraction(){
    const wc=win.webContents;
    await js('('+function start(){
      const canvas=document.createElement('canvas');
      canvas.width=innerWidth;canvas.height=innerHeight;
      const ctx=canvas.getContext('2d'),stream=canvas.captureStream(24);
      const recorder=new MediaRecorder(stream,{mimeType:'video/webm;codecs=vp8',videoBitsPerSecond:3500000});
      const chunks=[];
      recorder.ondataavailable=e=>chunks.push(e.data);
      window.qaFrame=async src=>{
        const image=new Image();image.src=src;await image.decode();
        ctx.drawImage(image,0,0,canvas.width,canvas.height);
      };
      window.qaEnd=()=>new Promise(resolve=>{
        recorder.onstop=()=>{
          stream.getTracks().forEach(track=>track.stop());
          const reader=new FileReader();
          reader.onload=()=>resolve(reader.result.split(',')[1]);
          reader.readAsDataURL(new Blob(chunks,{type:'video/webm'}));
        };
        recorder.stop();
      });
      recorder.start();
    }.toString()+')()');
    let active=true;
    const capture=(async()=>{
      while(active && !wc.isDestroyed()){
        const frame=await wc.capturePage();
        if(!frame.isEmpty())await js('window.qaFrame("'+frame.toDataURL()+'")');
        await pause(42);
      }
    })();
    return async()=>{
      active=false;await capture;
      const bytes=Buffer.from(await js('window.qaEnd()'),'base64');
      fs.writeFileSync(path.join(out,'activity-demo.webm'),bytes);
      note('Recording '+bytes.length+' bytes');
    };
  }
  async function verifyPointer(selector){
    const wc=win.webContents;
    await js("document.querySelector("+JSON.stringify(selector)+").scrollIntoView({block:'center',behavior:'instant'})");
    await js("document.getAnimations().filter(a=>a instanceof CSSTransition).forEach(a=>a.finish())");
    await wc.capturePage();
    await pause(300);
    const frame=wc.mainFrame.frames.find(f=>f.url==='about:srcdoc');
    if(!frame)throw Error('Missing interactive frame');
    const inspect=()=>frame.executeJavaScript("({clicks:document.body.dataset.clicks,label:document.querySelector('button').textContent,storage:document.body.dataset.storage,submit:document.body.dataset.submit,host:!!window.wizzaHost})");
    const pt=await frame.executeJavaScript("(()=>{const b=document.querySelector('button').getBoundingClientRect();return {x:b.x+b.width/2,y:b.y+b.height/2}})()");
    const rect=await js("document.querySelector("+JSON.stringify(selector)+").getBoundingClientRect().toJSON()");
    const mouse={x:rect.x+pt.x,y:rect.y+pt.y,button:'left',clickCount:1};
    if(!await js("document.elementFromPoint("+mouse.x+","+mouse.y+")===document.querySelector("+JSON.stringify(selector)+")"))throw Error('Preview covered by another layer');
    wc.debugger.attach('1.3');
    try{
      for(const type of ['mouseMoved','mousePressed','mouseReleased'])await wc.debugger.sendCommand('Input.dispatchMouseEvent',{type,...mouse});
    }finally{wc.debugger.detach();}
    await pause(250);
    const state=await inspect();
    note('pointer '+selector+' '+JSON.stringify(state));
    if(state.label!=='Pause'||state.clicks!=='1'||state.storage!=='ok'||state.submit!=='ok'||state.host)throw Error('Interactive preview failed');
  }
  async function toggleTool(name){
    await click('wz-tools');
    await click('wz-manage');
    const selector='#pref-list input[value='+name+']:enabled';
    await until("!!document.querySelector('"+selector+"')");
    await js("document.querySelector('"+selector+"').click()");
    await click('pref-back');
  }
  async function chooseMode(mode){
    await js("document.querySelector('#approval-modes [data-mode="+mode+"]:enabled').click()");
    await until("document.documentElement.dataset.approval==='"+mode+"'");
  }
  if(process.argv.includes('--permissions-check')){
    await until("document.querySelector('#wz-permissions button:enabled') && document.querySelector('#wz-agent[aria-pressed=true]')");
    const value=async key=>{
      await click('wz-tools');
      await until("document.querySelector('#wz-tool-menu:popover-open')");
      await js("document.querySelector('[data-permission="+key+"]').click()");
      await until("!document.querySelector('#wz-tool-menu:popover-open') && document.documentElement.dataset.approval==='"+key+"'");
      await check("document.querySelector('#approval-modes [aria-pressed=true]').dataset.mode==='"+key+"'");
      await check("window.wizzaHost.approvalMode().then(m=>m==='"+key+"')");
    };
    await check("!document.querySelector('.composer [data-settings]') && document.querySelector('#attachFiles+#wz-chat-mode') && !!document.querySelector('#quickToggle')");
    await check("document.querySelectorAll('#wz-permissions button').length===4");
    await value('ask');
    await js("(()=>{const e=document.getElementById('chatInput');e.value='Keep this draft';e.dispatchEvent(new Event('input'))})()");
    const pickChat=async id=>{
      await click('wz-chat-mode');
      await until("document.querySelector('#wz-mode-menu:popover-open')");
      await check("document.querySelectorAll('#wz-mode-menu button').length===2 && document.querySelectorAll('#wz-mode-menu [aria-pressed=true]').length===1");
      await click(id);
      await check("!document.querySelector('#wz-mode-menu:popover-open') && document.querySelector('#wz-chat-mode span').textContent==='"+(id==='wz-chat'?'Chat':'Agent')+"'");
    };
    await click('wz-chat-mode');await shot('chat-dropdown');await click('wz-chat-mode');
    await pickChat('wz-chat');await pickChat('wz-chat');
    await check("localStorage['wizza.agent']==='off' && document.querySelector('#wz-chat[aria-pressed=true]') && document.querySelector('#chatInput').value==='Keep this draft'");
    await shot('mode-chat');
    await value('smart-auto');
    await check("document.querySelector('#wz-tools span').textContent==='Smart Auto' && document.querySelector('#wz-chat').getAttribute('aria-pressed')==='true'");
    await pickChat('wz-agent');await pickChat('wz-agent');
    await check("localStorage['wizza.agent']==='on' && document.querySelector('#wz-tools span').textContent==='Smart Auto' && document.querySelector('#chatInput').value==='Keep this draft'");
    await js("(()=>{const e=document.getElementById('chatInput');e.value='';e.dispatchEvent(new Event('input'))})()");
    await shot('mode-agent');
    await click('wz-tools');await shot('permissions');
    await check("!document.querySelector('#wz-tool-menu small,#wz-tool-menu p') && document.querySelector('#wz-tool-menu').offsetHeight<160");
    await check("Array.from(document.querySelectorAll('#wz-permissions button'),b=>b.textContent).join(',')==='Ask,Smart Auto,Auto,Full Access'");
    await check("(()=>{const m=document.querySelector('#wz-tool-menu').getBoundingClientRect();return m.left>=0&&m.top>=0&&m.right<=innerWidth&&m.bottom<=innerHeight})()");
    await click('wz-manage');await until("document.querySelector('#pref-agent').checked");
    await chooseMode('auto');await click('pref-back');
    await check("document.querySelector('#wz-tools span').textContent==='Auto'");
    await value('full-access');
    await pickChat('wz-chat');
    await check("document.querySelector('#wz-tools span').textContent==='Full Access'");
    await reload();
    await until("document.querySelector('#wz-chat[aria-pressed=true]') && document.querySelector('#wz-tools span').textContent==='Full Access'");
    await check("window.wizzaHost.approvalMode().then(m=>m==='full-access')");
    win.setSize(800,570);await pause(380);
    await click('wz-tools');await shot('permissions-small');
    await check("(()=>{const m=document.querySelector('#wz-tool-menu').getBoundingClientRect();return m.left>=0&&m.top>=document.getElementById('windowBar').offsetHeight&&m.right<=innerWidth&&m.bottom<=innerHeight})()");
    await click('wz-tools');
    await value('auto');await value('ask');
    await click('wz-agent');
    await js("document.querySelector('[data-appearance=light]').click()");
    await click('wz-tools');await shot('permissions-light');
    await check("['.composer .controls','#wz-footer','#wz-tool-menu'].every(s=>{const e=document.querySelector(s);return e.scrollWidth<=e.clientWidth+1;})");
    await click('wz-tools');await js("document.querySelector('[data-appearance=dark]').click()");
    return;
  }
  if(process.argv.includes('--interaction-check')){
    await click('btnNewChat');
    await js('window.testMotion=true;('+install.toString()+')()');
    const stopRecording=process.argv.includes('--record-activity')?await recordInteraction():null;
    const sending=send('Build a focus timer.');
    const liveSelector=".wz-events.is-live > .wz-process";
    for(const [key,title] of [['bulb','Thinking'],['plan','Updating plan'],['code','Writing code'],['reply','Answering']]){
      await until("document.querySelector('"+liveSelector+" .wz-mark')?.dataset.icon==='"+key+"'",8500);
      await check("document.querySelector('"+liveSelector+" strong').textContent==='"+title+"'");
      await check("matchMedia('(prefers-reduced-motion:reduce)').matches || document.querySelector('"+liveSelector+" .wz-mark').getAnimations({subtree:true}).length>0");
      await check("(()=>{const row=document.querySelector('.wz-events.is-live > .wz-process'),gap=row.querySelector('time').getBoundingClientRect().left-row.querySelector('strong').getBoundingClientRect().right;return gap>=0 && gap<14 && getComputedStyle(row).borderBottomWidth==='0px'})()");
      if(key==='bulb'){
        await check("!document.querySelector('.think-details > summary') || document.querySelector('.think-details > summary').dataset.wzManaged==='1' || getComputedStyle(document.querySelector('.think-details > summary')).display==='none'");
        await check("![...document.querySelectorAll('.think-details > summary')].some(s=>s.textContent.startsWith('Thinking ·'))");
      }
      await shot(key);
    }
    await sending;
    await check("!document.querySelector('.wz-events.is-live') && document.querySelector('.wz-process strong').textContent==='Activity'");
    await js("document.querySelector('.wz-events').open=true");
    await check("document.querySelectorAll('.wz-events .wz-thought').length===1 && !document.querySelector('.msg-think-slot').querySelector('.think-details') && !!document.querySelector('.wz-thought .wz-thought-body')");
    await shot('completed');
    await click('wz-preview');
    await until('window.sandboxCheck?.blocked && !window.sandboxCheck.host');
    await verifyPointer('#wz-stage iframe');
    await shot('interactive');
    await pause(660);
    await stopRecording?.();
    await click('wz-close');
    await js("document.querySelector('.wz-artifact-bar button').click()");
    await verifyPointer('.wz-inline iframe');
    return;
  }
  await click('quickToggle');await click('preferencesTab');
  await until("window.wizzaUI.current().view==='preferences' && document.querySelector('#quickPanel').inert");
  await check("document.querySelector('#view-preferences').clientWidth>500 && document.querySelector('#pref-general').offsetHeight>0");
  await shot('settings');
  await js("document.querySelector('[data-look=light]').click();document.querySelector('#pref-font [data-value=\"17\"]').click();document.querySelector('#pref-send [data-value=ctrl]').click();document.querySelector('#pref-activity').click()");
  await check("document.documentElement.dataset.theme==='light' && document.documentElement.dataset.chatText==='17' && document.documentElement.dataset.activity==='open'");
  await shot('settings-white');
  await js("document.querySelector('[data-look=dark]').click();document.querySelector('[data-section=models]').click()");
  await check("document.querySelector('#pref-dir').textContent===document.querySelector('.lib-location strong').textContent && !!document.querySelector('#pref-dir').textContent");
  await check("document.querySelectorAll('#pref-endpoint input').length===3 && document.querySelectorAll('#cfgApiKey').length===1");
  await shot('settings-models');
  await js("document.querySelector('#cfgBaseUrl').value='https://example.invalid/v1';document.querySelector('#cfgBaseUrl').dispatchEvent(new Event('input'))");
  await check("!window.wizzaUI.local() && !document.querySelector('#pref-local').disabled");
  await click('pref-local');
  await check("window.wizzaUI.local() && document.querySelector('#pref-local').disabled");
  await js("document.querySelector('[data-section=instructions]').click();const input=document.querySelector('#pref-prompt');input.value='QA instructions';input.dispatchEvent(new Event('input'))");
  await check("document.querySelector('#cfgSystemPrompt').value==='QA instructions'");
  await js("document.querySelector('#pref-prompt').value='';document.querySelector('#pref-prompt').dispatchEvent(new Event('input'));document.querySelector('#pref-search').value='MCP';document.querySelector('#pref-search').dispatchEvent(new Event('input'))");
  await check("document.querySelector('[data-section=tools]').getAttribute('aria-current')==='page' && document.querySelector('#pref-list input[value=read_file]').checked");
  await js("document.querySelector('#pref-search').value='';document.querySelector('#pref-search').dispatchEvent(new Event('input'))");
  await pause(3500);
  await shot('settings-tools');
  await check("document.querySelectorAll('#pref-list input:checked').length===31");
  await js("document.querySelector('#pref-list input[value=search_web]').click()");
  await check("[false,true].every(p=>!window.WizzaTools.select(window.WizzaHarness.catalog(p)).some(t=>t.function.name==='search_web'))");
  await js("document.querySelector('#pref-list input[value=search_web]').click()");
  await check("[false,true].every(p=>window.WizzaTools.select(window.WizzaHarness.catalog(p)).some(t=>t.function.name==='search_web'))");
  await js("for(const n of ['run_command','run_node_check'])document.querySelector('#pref-list input[value='+n+']').click()");
  await js("document.querySelector('#pref-filter').value='git';document.querySelector('#pref-filter').dispatchEvent(new Event('input'))");
  await check("document.querySelectorAll('#pref-list .tool-group:not([hidden]) label:not([hidden])').length===3");
  await js("document.querySelector('#pref-filter').value='';document.querySelector('#pref-filter').dispatchEvent(new Event('input'));document.querySelector('.pref-scroll').scrollTop=390");
  await shot('builtins');
  await js("document.querySelector('.pref-scroll').scrollTop=0;document.querySelector('#approval-modes [data-mode=smart-auto]').click()");
  await until("document.querySelector('#approval-modes [data-mode=smart-auto]').getAttribute('aria-pressed')==='true'");
  await check("window.wizzaHost.approvalMode().then(m=>m==='smart-auto')");
  await js("document.querySelector('#approval-modes [data-mode=ask]').click()");
  await until("document.querySelector('#approval-modes [data-mode=ask]').getAttribute('aria-pressed')==='true'");
  await click('pref-agent');
  await check("document.querySelector('#pref-list input[value=read_file]').disabled && document.querySelector('#wz-agent').getAttribute('aria-pressed')==='false'");
  await click('pref-agent');
  await js("document.querySelector('#pref-list input[value=read_file]').click()");
  await click('pref-mcp');await check("document.querySelector('#wz-mcp').open");
  await js("document.querySelector('#mcp-choices [data-kind=http]').click()");
  await check("document.querySelector('#mcp-target-label').textContent==='Server URL'");
  await shot('mcp-add');
  const server=require('node:http').createServer(async(req,res)=>{
    if(req.method!=='POST'){res.writeHead(405);res.end();return;}
    let body='';
    for await(const chunk of req)body+=chunk;
    const {id,method,params}=JSON.parse(body);
    if(id==null){res.writeHead(202);res.end();return;}
    const result=method==='initialize'?{protocolVersion:params.protocolVersion,capabilities:{tools:{}},serverInfo:{name:'local-check',version:'1'}}:
      method==='tools/list'?{tools:[{name:'echo',description:'Echo the supplied text.',inputSchema:{type:'object',properties:{value:{type:'string'}}}}]}:
      method==='tools/call'?{content:[{type:'text',text:params.arguments.value}]}:{};
    res.writeHead(200,{'Content-Type':'application/json'});
    res.end(JSON.stringify({jsonrpc:'2.0',id,result}));
  });
  await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
  try{
    await js("document.querySelector('#mcp-name').value='local-check';document.querySelector('#mcp-target').value='http://127.0.0.1:"+server.address().port+"/mcp'");
    await click('wz-mcp-save');
    await until("!!document.querySelector('.server-item button:enabled')");
    await js("document.querySelector('.server-item button').click()");
    await until("document.querySelector('#approval-card').open");
    await check("document.querySelector('#approval-title').textContent.includes('local-check')");
    await click('ap-allow');
    await until("!!document.querySelector('.server-item.connected') && !!document.querySelector('#pref-list input[value^=mcp_]')");
    await check("window.WizzaTools.select([]).some(t=>t.function.name.startsWith('mcp_local-check_echo_'))");
    await pause(3100);await shot('mcp-connected');
    await js("window.qaEcho=window.wizzaHost.mcp('call',{id:window.WizzaTools.select([])[0].function.name,key:'qa-echo',args:{value:'Test from Wizza'}});void 0");
    await until("document.querySelector('#approval-card').open");
    await check("document.querySelector('#approval-card pre').innerText.includes('Test from Wizza')");
    await shot('mcp-review');
    await click('ap-allow');
    await check("window.qaEcho.then(r=>r.result.text==='Test from Wizza')");
    await chooseMode('full-access');
    await check("['run_command','run_node_check'].every(n=>!document.querySelector('#pref-list input[value='+n+']').checked)");
    await js("document.querySelector('.pref-scroll').scrollTop=0");
    await shot('full-access');
    await js("document.querySelector('.server-item button').click()");
    await until("!document.querySelector('.server-item.connected') && !!document.querySelector('.server-item button:enabled')");
    await js("document.querySelector('.server-item button').click()");
    await until("!!document.querySelector('.server-item.connected') && !!window.WizzaTools.select([]).length");
    await js("window.qaFull=window.wizzaHost.mcp('call',{id:window.WizzaTools.select([])[0].function.name,key:'qa-full',args:{value:'Full test'}});void 0");
    await check("Promise.race([window.qaFull.then(r=>r.automatic && r.result.text==='Full test'),new Promise(resolve=>setTimeout(()=>resolve(false),3000))])");
    await check("!document.querySelector('#approval-card').open");
    await chooseMode('ask');
    await js("document.querySelector('#pref-list input[value^=mcp_]').click()");
    await check("!window.WizzaTools.select([]).length");
    await js("document.querySelector('#pref-list input[value^=mcp_]').click();document.querySelector('.server-item button').click()");
    await until("!document.querySelector('.server-item.connected') && !window.WizzaTools.select([]).length");
  }finally{
    await js("window.WizzaTools.request('remove',{name:'local-check'})");
    server.close();
  }
  await click('pref-back');
  await check("window.wizzaUI.current().view==='chat' && document.querySelectorAll('#connect input').length>=3 && !document.querySelector('#pref-endpoint input')");
  await check("document.querySelector('#chatInput').dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true,cancelable:true}))");
  await check("!document.querySelector('#chatInput').dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',ctrlKey:true,bubbles:true,cancelable:true}))");
  await reload();
  await check("document.documentElement.dataset.sendBy==='ctrl' && document.documentElement.dataset.chatText==='17' && !window.WizzaTools.select(window.WizzaHarness.catalog(true)).some(t=>t.function.name==='read_file')");
  await click('preferencesTab');
  await js("document.querySelector('#pref-font [data-value=\"15\"]').click();document.querySelector('#pref-send [data-value=enter]').click();document.querySelector('#pref-activity').click();document.querySelector('[data-section=tools]').click();document.querySelector('#pref-list input[value=read_file]').click()");
  win.setSize(915,680);await pause(350);
  await check("document.querySelector('#view-preferences').scrollWidth<=document.querySelector('#view-preferences').clientWidth");
  await shot('settings-small');
  win.setSize(1360,900);await pause(350);
  await click('pref-back');await click('quickToggle');
  await check("window.wizzaUI.current().view==='chat' && !document.querySelector('#quickPanel').inert");
  await click('quickClose');
  await js('('+install.toString()+')()');
  await send('Build a five-minute focus timer with a start button.');
  await check("requests.length===4 && requests[0].tools.length===6 && requests[0].tools.some(t=>t.function.name==='search_web') && requests[0].tools.some(t=>t.function.name==='read_web_page') && requests[2].messages.at(-1).role==='tool'");
  await check("document.querySelectorAll('#wz-todo .completed').length===3 && !document.querySelector('#wz-todo').open");
  await check("document.querySelector('#wz-cache strong').textContent==='66%' && document.querySelector('#wz-context strong').textContent==='5%'");
  await check("!document.querySelector('#wz-speed span') && getComputedStyle(document.querySelector('#wz-speed strong')).fontSize==='10px' && !!window.wizzaUI.session().messages.at(-1).metrics.tps");
  await click('wz-preview');
  await until('window.sandboxCheck?.blocked && !window.sandboxCheck.host');
  await verifyPointer('#wz-stage iframe');
  await js("document.querySelector('#wz-todo').open=true");
  await shot('preview');
  await check(headersAligned);
  await check("getComputedStyle(document.querySelector('#wz-tabs > div'), '::after').content==='none'");
  await check("document.querySelectorAll('#wz-tabs [aria-selected=true]').length===1");
  await check("document.querySelector('#wz-stage iframe').offsetWidth>380 && document.querySelector('#wz-stage iframe').offsetHeight>350");
  await click('wz-source');
  await check("document.querySelector('#wz-stage pre').textContent.includes('Start')");
  await check("!!document.querySelector('#wz-preview-header #wz-tabs') && new Set([...document.querySelectorAll('#wz-stage .hljs span')].map(t=>getComputedStyle(t).color)).size>1");
  await shot('source');
  await click('wz-render');await click('wz-phone');
  await check("document.querySelector('#wz-stage iframe').offsetWidth<=390");
  await click('wz-expand');
  await check("document.querySelector('.wz-events').textContent.includes('Create preview')");
  await click('wz-expand');await shot('activity');
  await click('quickToggle');
  await check("document.querySelector('#wz-panel').hidden && !document.querySelector('#quickPanel').inert");
  await click('quickClose');
  await js("document.querySelector('#chatInput').value='Next';document.querySelector('#chatInput').dispatchEvent(new Event('input',{bubbles:true}))");
  await check("document.querySelector('#wz-todo').hidden && window.wizzaUI.session().messages.at(-1).run.steps.length===3");
  await send('Change Start to Begin.');
  await check("document.querySelector('#wz-todo').hidden");
  await check("requests[5].messages.at(-1).content.includes('Start') && window.wizzaUI.session().messages.at(-1).run.files[0].content.includes('Begin')");
  await click('wz-chat-mode');await click('wz-chat');
  await send('Show a code block.');
  await check("!requests[7].tools && requests[7].messages[0].role==='user'");
  await js("Array.from(document.querySelectorAll('.wz-artifact .wz-open')).at(-1).click()");
  await check("document.querySelector('#wz-stage iframe').srcdoc.includes('<main>Hello</main>')");
  await click('wz-close');
  await js("document.querySelector('#chatInput').value='Cancel';document.querySelector('#chatInput').dispatchEvent(new Event('input'));document.querySelector('#btnSend').click()");
  await until('requests.length===9');
  await click('btnStopGen');await until('!window.wizzaUI.streaming()');
  await check("window.wizzaUI.session().messages.at(-1).run.status==='stopped'");
  await reload();
  await click('wz-preview');
  await check("document.querySelector('#wz-files').childElementCount===3 && document.querySelector('#wz-agent').getAttribute('aria-pressed')==='false'");
  await check("document.querySelector('#wz-todo').hidden && !document.querySelector('#wz-todo li')");
  win.setSize(900,650);await pause(400);
  await check("Math.abs(document.querySelector('#wz-panel').offsetWidth-document.querySelector('main').clientWidth)<3");
  await click('wz-close');
  await check("document.querySelector('.controls').scrollWidth<=document.querySelector('.controls').clientWidth");
  await click('btnNewChat');
  await check("document.querySelector('#wz-todo').hidden && !document.querySelector('#wz-files').childElementCount");
  win.setSize(1360,900);
  await pause(350);
  const folder=path.join(require('electron').app.getPath('userData'),'test-project');
  fs.mkdirSync(folder,{recursive:true});
  for(const file of ['SKILL.md','MEMORY.md','notes.txt'])fs.writeFileSync(path.join(folder,file),'Focus timer');
  const name='timer-'+Date.now()+'.html';
  await click('wz-folder');await click('wz-choose');
  await until("!!window.wizzaUI.session().project");
  await check("document.querySelector('#wz-folder span').textContent.endsWith('test-project')");
  await js('('+install.toString()+')('+JSON.stringify(name)+')');
  const sending=send('Read the project notes, create a five-minute focus timer and open the preview.');
  await until("document.querySelector('.wz-writing code')?.textContent.includes('FOCUS')");
  await check("window.wizzaUI.streaming() && !document.querySelector('.wz-writing').innerText.includes('<tool_call>') && !!document.querySelector('.wz-writing code span')");
  await check("document.querySelector('#chatPhase').textContent==='Writing code'");
  await check("document.querySelector('.wz-process .wz-mark').dataset.icon==='code' && document.querySelector('.wz-process small').textContent.endsWith('.html')");
  await shot('writing');
  for(let i=0;i<2;i++){
    await until("document.querySelector('#wz-review').open");
    await js("document.querySelector('#wz-review [value=apply]').click()");
    await pause(20);
  }
  await until("document.querySelector('#messageList .msg-body.streaming')?.textContent==='The f'");
  await check("window.wizzaUI.streaming() && !document.querySelector('.wz-writing')");
  await sending;
  await check("requests[0].stream_options.wizza_progress && window.wizzaUI.session().messages.at(-1).metrics.tps==='122.5'");
  await check("[...document.querySelectorAll('.msg-metrics span')].some(s=>s.title.includes('Final round · 70.0 tok/s'))");
  await js("document.querySelector('.wz-events').open=true");
  await check("document.querySelector('.wz-trace').innerText.includes('Explored 3 reads & searches')");
  await check("document.querySelectorAll('.wz-extra').length===2 && !document.querySelector('.wz-row.failed')");
  await check("requests.at(-1).messages.at(-1).content.includes('Preview')");
  if(!fs.readFileSync(path.join(folder,name),'utf8').includes('Begin'))throw Error('File readback failed');
  await check("document.querySelector('.wz-artifacts + .wz-trace .wz-events .msg-think-slot') && document.querySelector('.wz-row').parentElement.textContent.includes('Thought')");
  await check("Math.abs(document.querySelector('#wz-usage').getBoundingClientRect().x+document.querySelector('#wz-usage').offsetWidth/2-document.querySelector('#wz-footer').getBoundingClientRect().x-document.querySelector('#wz-footer').offsetWidth/2)<1");
  await shot('project');
  await check("document.querySelector('.wz-edits')?.textContent.includes('Edited 1 file') && !!document.querySelector('.wz-edits .wz-rewind')");
  await js("window.qaInspect=window.wizzaHost.project('inspect_preview',window.wizzaUI.session().project.id,{path:"+JSON.stringify(name)+",actions:[{type:'click',selector:'button'},{type:'capture'}]});void 0");
  await until("document.querySelector('#approval-card').open");
  await click('ap-allow');
  await check("window.qaInspect.then(r=>r.ok && r.pageHealth.consoleErrorCount===0 && r.pageHealth.pageErrorCount===0 && r.actions[1].sha256.length===64)");
  await js("document.querySelector('.wz-artifact-source').open=true");
  await until("!!document.querySelector('.wz-artifact-source .hljs-name')");
  await js("document.querySelector('.wz-artifact-source').open=false;document.querySelector('.wz-artifact-bar button').click()");
  await check("!!document.querySelector('.wz-inline iframe[sandbox]')");
  await js("document.querySelector('.wz-artifact-bar button').click()");
  await click('wz-folder');await shot('folder');await click('wz-folder');
  await click('wz-tools');await shot('tools');
  await check("!document.querySelector('#wz-tool-menu input,#wz-tool-options') && document.querySelector('#wz-tool-menu').offsetHeight<160");
  await click('wz-manage');
  await until("document.querySelector('#pref-import:enabled') && window.wizzaUI.current().view==='preferences'");
  await click('pref-import');
  await check("document.querySelector('#wz-mcp').open && !document.querySelector('#wz-mcp-json').hidden");
  await js("document.querySelector('#wz-mcp-json').value=JSON.stringify({mcpServers:{wizza_qa:{command:'node',args:['test-only.js']}}})");
  await click('wz-mcp-save');
  await until("document.querySelector('#pref-servers b')?.textContent==='wizza_qa'");
  await js("document.querySelectorAll('.server-item button')[1].click()");
  await until("document.querySelector('#wz-mcp').open && document.querySelector('#mcp-target').value==='node'");
  await click('wz-mcp-close');
  await js("document.querySelectorAll('.server-item button')[2].click()");
  await until("document.querySelector('#approval-card').open");
  await click('ap-allow');
  await until("!document.querySelector('.server-item')");
  await check("(async()=>(await window.wizzaHost.mcp('list')).servers.length===0)()");
  await click('pref-back');
  await js("window.qaCommand=window.wizzaHost.project('run_command',window.wizzaUI.session().project.id,{command:'Write-Output \\'Wizza check\\'',key:'qa-decline'});void 0");
  await until("document.querySelector('#approval-card').open");
  await check("document.querySelector('#approval-card pre').innerText.includes('Write-Output') && document.activeElement.id==='ap-deny'");
  await shot('approve');
  await click('ap-deny');
  await check("window.qaCommand.then(r=>r.error.includes('declined'))");
  await js("window.qaCommand=window.wizzaHost.project('run_command',window.wizzaUI.session().project.id,{command:'Write-Output \\'Wizza check\\'',key:'qa-approve'});void 0");
  await until("document.querySelector('#approval-card').open");
  await click('ap-allow');
  await check("window.qaCommand.then(r=>r.code===0 && r.text.trim()==='Wizza check')");
  await click('wz-tools');await click('wz-manage');
  await until("window.wizzaUI.current().view==='preferences'");
  await chooseMode('full-access');
  await click('pref-back');
  await check("document.querySelector('#wz-tools span').textContent==='Full Access'");
  function commandCheck(){
    const msg={},payload={messages:[{role:'user',content:'Check PowerShell'}]};
    const agent=window.WizzaHarness.start({messages:[msg],project:window.wizzaUI.session().project},msg,true,true,()=>{},()=>32768,new AbortController().signal,()=>false);
    agent.prepare(payload);
    agent.collect([{index:0,function:{name:'run_command',arguments:JSON.stringify({command:'Write-Output 54321'})}}]);
    window.qaFullCommand=agent.advance(payload,null,'tool_calls',{answer:''}).then(()=>JSON.parse(payload.messages.at(-1).content));
  }
  const tryCommand="("+commandCheck.toString()+")()";
  await js(tryCommand);
  await check("window.qaFullCommand.then(r=>!r.ok && r.error.includes('disabled'))");
  await toggleTool('run_command');
  await js(tryCommand);
  await check("Promise.race([window.qaFullCommand.then(r=>r.automatic && r.code===0 && r.text.trim()==='54321'),new Promise(resolve=>setTimeout(()=>resolve(false),7000))])");
  await click('wz-tools');await pause(2500);await shot('full-menu');
  await js("document.querySelector('[data-permission=ask]').click()");
  await until("document.documentElement.dataset.approval==='ask'");
  await check("document.querySelector('#wz-tools span').textContent==='Ask' && document.querySelector('[data-permission=ask]').getAttribute('aria-pressed')==='true'");
  await click('wz-tools');
  await js(tryCommand);
  await until("document.querySelector('#approval-card').open");
  await click('ap-deny');
  await check("window.qaFullCommand.then(r=>!r.ok && r.error.includes('declined'))");
  await toggleTool('run_command');

  await js("document.querySelector('.wz-events > summary').click()");
  await check("!document.querySelector('.wz-events').open");
  await js("document.querySelector('.wz-events > summary').click();document.querySelector('#wz-todo').open=true");
  await click('wz-preview');await shot('project-preview');
  await check("document.querySelector('#wz-stage iframe').offsetWidth>380");
  await click('wz-folder');await click('wz-browse');
  await until("document.querySelector('#wz-browser').open");
  await js("Array.from(document.querySelectorAll('#wz-browser section button')).find(b=>b.innerText.includes('notes.txt')).click()");
  await until("document.querySelectorAll('#wz-tabs>div').length===2 && document.querySelector('#wz-stage pre')?.textContent==='Focus timer'");
  await shot('tabs');
  await js("document.querySelector('#wz-tabs button').click()");
  await check("document.querySelector('#wz-stage iframe').srcdoc.includes('Begin')");
  await shot('tabs-html');
  await js("document.querySelector('#wz-tabs>div button+button').click()");
  await check("document.querySelectorAll('#wz-tabs>div').length===1");
  await click('wz-close');
  // Verify multi-file local HTML loads via ephemeral 127.0.0.1 server with isolation intact and #wz-cdn persists.
  const multiHtml='multi-preview-'+Date.now()+'.html';
  fs.writeFileSync(path.join(folder,'helper.js'),'export function greet(x){return "Ready: "+x;}');
  fs.writeFileSync(path.join(folder,multiHtml),'<!doctype html><html><head><title>Multi</title><style>html,body,button{margin:0;width:100%;height:100%;font:20px system-ui}</style></head><body><button id="play">Play</button><script type="module">import {greet} from "./helper.js";const b=document.getElementById("play");let blocked=false;try{parent.document.body}catch{blocked=true}b.textContent=greet("OK");parent.postMessage({blocked,host:!!window.wizzaHost,ready:true,text:b.textContent},"*");b.onclick=()=>{b.textContent="Played";parent.postMessage({blocked,host:!!window.wizzaHost,ready:true,clicked:true},"*");};</script></body></html>');
  await js("window.sandboxCheck=null");
  await click('wz-folder');await click('wz-browse');
  await until("document.querySelector('#wz-browser').open");
  await js("Array.from(document.querySelectorAll('#wz-browser section button')).find(b=>b.innerText.includes("+JSON.stringify(multiHtml)+")).click()");
  await until("document.querySelector('#wz-stage iframe')?.src?.startsWith('http://127.0.0.1:')",5000);
  await check("!document.querySelector('#wz-stage iframe').src.includes(':8090/') && document.querySelector('#wz-stage iframe').getAttribute('sandbox').includes('allow-pointer-lock') && document.querySelector('#wz-stage iframe').getAttribute('sandbox').includes('allow-same-origin')");
  await until("window.sandboxCheck?.ready && window.sandboxCheck.blocked && !window.sandboxCheck.host && window.sandboxCheck.text==='Ready: OK'",5000);
  await js("document.querySelector('#wz-stage iframe').scrollIntoView({block:'center',behavior:'instant'});document.getAnimations().filter(a=>a instanceof CSSTransition).forEach(a=>a.finish());");
  await win.webContents.capturePage();
  await pause(300);
  const frameRect=await js("(()=>{const r=document.querySelector('#wz-stage iframe').getBoundingClientRect();return {x:Math.round(r.x+r.width/2),y:Math.round(r.y+r.height/2),w:Math.round(r.width),h:Math.round(r.height)};})()");
  const hit=await js("(()=>{const el=document.elementFromPoint("+frameRect.x+","+frameRect.y+"),f=document.querySelector('#wz-stage iframe');return {ok:el===f,tag:el?.tagName,id:el?.id,cls:el?.className,alert:document.querySelector('#wz-preview-alert')?.hidden};})()");
  if(!hit.ok)throw Error('Multi-file preview covered by another layer: '+JSON.stringify({hit,frameRect}));
  win.webContents.debugger.attach('1.3');
  try{
    for(const type of ['mouseMoved','mousePressed','mouseReleased'])await win.webContents.debugger.sendCommand('Input.dispatchMouseEvent',{type,x:frameRect.x,y:frameRect.y,button:'left',clickCount:1});
  }finally{win.webContents.debugger.detach();}
  await until("window.sandboxCheck?.clicked===true",5000);
  await check("document.querySelector('#wz-cdn').getAttribute('aria-pressed')==='true'");
  await click('wz-cdn');
  await check("document.querySelector('#wz-cdn').getAttribute('aria-pressed')==='false' && localStorage.getItem('wizza.preview.cdn')==='off'");
  await click('wz-cdn');
  await check("document.querySelector('#wz-cdn').getAttribute('aria-pressed')==='true' && localStorage.getItem('wizza.preview.cdn')==='on'");
  await click('wz-close');
  const replay=process.argv.find(a=>/^replay-\d+\.html$/.test(a));
  if(replay){
    await click('wz-folder');await click('wz-browse');
    await until("document.querySelector('#wz-browser').open");
    await js("Array.from(document.querySelectorAll('#wz-browser section button')).find(b=>b.innerText.includes("+JSON.stringify(replay)+")).click()");
    await until("!!document.querySelector('#wz-stage iframe')?.srcdoc.includes('<svg')");
    note('Testing saved '+replay);
    await verifyReplay(win,pause);
    await shot('replay');
    await click('wz-close');
  }
  await toggleTool('apply_patch');
  const retryName='retry-'+Date.now()+'.txt';
  await js("("+function retryWrite(path){
    const real=window.fetch;
    window.writeRequests=[];
    window.fetch=async(url,options)=>{
      if(!String(url).endsWith('/chat/completions'))return real(url,options);
      const step=window.writeRequests.push(JSON.parse(options.body));
      const content='Only once';
      const args=step===1?{path,content}:{content,path};
      const call={index:0,id:'r'+step,function:{name:'create_file',arguments:JSON.stringify(args)}};
      const delta=step===1||step===3?{tool_calls:[call]}:step===2?{}:{content:'Saved.'};
      return new Response('data: '+JSON.stringify({choices:[{delta,finish_reason:delta.tool_calls?'tool_calls':'stop'}]})+'\n\n');
    };
  }.toString()+")("+JSON.stringify(retryName)+")");
  const retry=send('Check a repeated request after an empty response.');
  await until("document.querySelector('#wz-review').open");
  await check("document.querySelector('#wz-review p').textContent==="+JSON.stringify(path.join(folder,retryName)));
  await js("document.querySelector('#wz-review [value=apply]').click()");
  await retry;
  await check("writeRequests.length===4 && !writeRequests.some(r=>r.tools.some(t=>['apply_patch','run_command'].includes(t.function.name)))");
  await check("!/\\bapply_patch\\b/.test(writeRequests[0].messages[0].content) && writeRequests[0].tools.some(t=>t.function.name==='create_file')");
  await check("window.wizzaUI.session().messages.at(-1).run.events.some(e=>e.detail.includes('Previous result') && !e.error)");
  if(fs.readFileSync(path.join(folder,retryName),'utf8')!=='Only once')throw Error('Repeated write did not preserve the file.');
  await js("const edits=[...document.querySelectorAll('.wz-edits')].at(-1);if(edits){edits.open=true;edits.querySelector('.wz-revert')?.click();}");
  await until("document.querySelector('#desk-confirm')?.open");
  await click('dc-accept');
  await until("![...document.querySelectorAll('.wz-edits')].at(-1).querySelector('.wz-revert')");
  if(fs.existsSync(path.join(folder,retryName)))throw Error('Revert did not remove created file.');
  await click('wz-folder');await click('wz-disconnect');
  await check("!window.wizzaUI.session().project");
  await click('btnNewChat');
  await js("("+function emptyReplies(){
    const real=window.fetch;
    window.sent=[];
    window.fetch=async(url,options)=>{
      if(!String(url).endsWith('/chat/completions'))return real(url,options);
      const step=window.sent.push(JSON.parse(options.body));
      const tool={index:0,id:'a',function:{name:'update_plan',arguments:JSON.stringify({steps:[{title:'Checked',status:'completed'}]})}};
      const delta=step===1||step===7?{tool_calls:[tool]}:step===3?{content:'Recovered.'}:{reasoning_content:'Checking.'};
      return new Response('data: '+JSON.stringify({choices:[{delta,finish_reason:delta.tool_calls?'tool_calls':'stop'}]}));
    };
  }.toString()+")()");
  await send('Verify recovery after empty model responses.');
  await check("sent.length===3 && sent[2].reasoning_effort==='none' && sent[2].messages.at(-2).role==='tool' && !!sent[2].tools");
  await check("window.wizzaUI.session().messages.at(-1).content==='Recovered.' && document.querySelectorAll('.wz-events .wz-row').length===3");
  await check("window.wizzaUI.session().messages.at(-1).run.events.filter(e=>e.tool).length===1");
  await send('Verify that an empty reply without tools cannot loop.');
  await check("sent.length===6 && !sent[5].tools && window.wizzaUI.session().messages.at(-1).run.status==='error'");
  await send('Verify that a missing final answer reports confirmed results only.');
  await check("sent.length===10 && !sent[9].tools && sent[9].messages.at(-1).content.includes('update_plan') && window.wizzaUI.session().messages.at(-1).content.includes('✓ Update plan') && window.wizzaUI.session().messages.at(-1).run.status==='incomplete'");
  // Streaming UX checks: free scrollbar detachment & free page/chat navigation during active stream.
  await click('btnNewChat');
  await js("("+function slowStream(){
    window.fetch=async(url)=>{
      if(!String(url).endsWith('/chat/completions'))return new Response('{}');
      const enc=new TextEncoder();
      const stream=new ReadableStream({
        async start(ctrl){
          for(let i=0;i<90;i++){
            const line='Paragraph '+i+' line with extra text to guarantee chatScroll overflows cleanly.\n\n';
            ctrl.enqueue(enc.encode('data: '+JSON.stringify({choices:[{delta:{content:line}}]})+'\n\n'));
            await new Promise(r=>setTimeout(r,25));
          }
          ctrl.enqueue(enc.encode('data: '+JSON.stringify({choices:[{delta:{},finish_reason:'stop'}],usage:{prompt_tokens:10,completion_tokens:90}})+'\n\ndata: [DONE]\n\n'));
          ctrl.close();
        }
      });
      return new Response(stream,{headers:{'Content-Type':'text/event-stream'}});
    };
  }.toString()+")()");
  await js("(()=>{const t=document.querySelector('#chatInput');t.value='Stream long message to verify scroll and navigation.';t.dispatchEvent(new Event('input'));document.querySelector('#btnSend').click()})()");
  await until("document.querySelector('#chatScroll').scrollHeight > document.querySelector('#chatScroll').clientHeight + 220",5000);
  await js("const sc=document.querySelector('#chatScroll');sc.dispatchEvent(new WheelEvent('wheel',{deltaY:-300,bubbles:true}));sc.scrollTop=Math.max(0,sc.scrollTop-240);window.__detachedTop=sc.scrollTop;");
  await pause(450);
  await check("window.wizzaUI.streaming() && document.querySelector('#chatScroll').scrollTop <= window.__detachedTop + 20 && !document.querySelector('#jumpLatest').hidden");
  await click('jumpLatest');
  await check("document.querySelector('#chatScroll').scrollHeight - document.querySelector('#chatScroll').clientHeight - document.querySelector('#chatScroll').scrollTop < 40");
  await js("window.__chatAId=window.wizzaUI.current().id;");
  await click('dashboardTab');
  await check("window.wizzaUI.current().view==='dashboard' && document.querySelector('#view-dashboard').classList.contains('active')");
  await click('btnNewChat');
  await check("window.wizzaUI.current().id!==window.__chatAId && window.wizzaUI.streaming()");
  await until("!window.wizzaUI.streaming()",10000);
  await js("window.wizzaUI.go({view:'chat',id:window.__chatAId})");
  await until("document.querySelector('#messageList').innerText.includes('Paragraph 89')",5000);
  await check("window.wizzaUI.session().messages.at(-1).metrics.status==='complete'");
}
