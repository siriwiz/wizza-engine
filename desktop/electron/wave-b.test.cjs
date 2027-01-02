'use strict';
const {test}=require('node:test');
const assert=require('node:assert/strict');
const vm=require('node:vm'), fs=require('node:fs'), fsp=require('node:fs/promises'), path=require('node:path'), os=require('node:os');
const {
  ALLOWED_CDNS,
  buildPreviewCsp,
  htmlReferencesLocalAssets,
  injectPreviewHead,
  isAllowedRequestUrl,
  createProjectStaticServer
}=require('./preview-inspect.cjs');
const {register:registerProject,operate:operateProject}=require('./project.cjs');

function loadHarness(){
  const source=fs.readFileSync(path.join(__dirname,'harness.js'),'utf8');
  const window={WizzaTools:{select:t=>t,label:id=>id}};
  vm.runInNewContext(source,{window,performance});
  return window.WizzaHarness;
}

test('Doom-loop guard pivots at 3 identical failures and halts at 5',()=>{
  const {createDoomLoopGuard}=loadHarness();
  const guard=createDoomLoopGuard({pivotAt:3,haltAt:5,readPivotAt:10,readHaltAt:12});
  const fail={ok:false,error:'Line 42 failed for id 123e4567-e89b-12d3-a456-426614174000'};
  guard.record('check_diagnostics',{paths:['a.html']},fail);
  assert.equal(guard.evaluate().action,'ok');
  guard.record('check_diagnostics',{paths:['a.html']},fail);
  assert.equal(guard.evaluate().action,'ok');
  guard.record('check_diagnostics',{paths:['a.html']},fail);
  assert.equal(guard.evaluate().action,'pivot');
  // Second evaluate for the same streak does not spam pivot.
  assert.equal(guard.evaluate().action,'ok');
  guard.record('check_diagnostics',{paths:['a.html']},fail);
  assert.equal(guard.evaluate().action,'ok');
  guard.record('check_diagnostics',{paths:['a.html']},fail);
  assert.equal(guard.evaluate().action,'halt');
});

test('Doom-loop guard detects edit thrash and clears on clean diagnostics or preview',()=>{
  const {createDoomLoopGuard}=loadHarness();
  const guard=createDoomLoopGuard({pivotAt:3,haltAt:5});
  for(let i=0;i<3;i++)guard.record('apply_patch',{path:'app.js'},{ok:true});
  assert.equal(guard.evaluate().action,'pivot');
  guard.record('check_diagnostics',{paths:['app.js']},{ok:true,checks:[{file:'app.js',ok:true}]});
  assert.equal(guard.evaluate().action,'ok');
  for(let i=0;i<3;i++)guard.record('apply_patch',{path:'index.html'},{ok:true});
  assert.equal(guard.evaluate().action,'pivot');
  guard.record('inspect_preview',{path:'index.html'},{ok:true,pageHealth:{consoleErrorCount:0,pageErrorCount:0},failedActions:0});
  assert.equal(guard.evaluate().action,'ok');
});

test('Doom-loop guard detects repeated read loops and resets after successful edit',()=>{
  const {createDoomLoopGuard}=loadHarness();
  const guard=createDoomLoopGuard({readPivotAt:4,readHaltAt:6});
  for(let i=0;i<3;i++)guard.record('list_files',{path:'.'},{ok:true});
  assert.equal(guard.evaluate().action,'ok');
  guard.record('list_files',{path:'.'},{ok:true});
  assert.equal(guard.evaluate().action,'pivot');
  guard.record('create_file',{path:'a.txt'},{ok:true});
  assert.equal(guard.evaluate().action,'ok');
});

test('Context compaction shrinks old large tool outputs while preserving system, plan and recent rounds',()=>{
  const {compactMessages}=loadHarness();
  const outputs=new Map();
  const big='x'.repeat(3000);
  const messages=[
    {role:'system',content:'System prompt'},
    {role:'user',content:'Original prompt'},
    {role:'assistant',content:'',tool_calls:[{id:'c1',function:{name:'read_file',arguments:'{}'}}]},
    {role:'tool',tool_call_id:'c1',name:'read_file',content:JSON.stringify({ok:true,text:big})},
    {role:'assistant',content:'',tool_calls:[{id:'c2',function:{name:'update_plan',arguments:'{}'}}]},
    {role:'tool',tool_call_id:'c2',name:'update_plan',content:JSON.stringify({ok:true,plan:big})},
    {role:'assistant',content:'',tool_calls:[{id:'c3',function:{name:'read_file',arguments:'{}'}}]},
    {role:'tool',tool_call_id:'c3',name:'read_file',content:JSON.stringify({ok:true,text:'recent-1 '+big})},
    {role:'assistant',content:'',tool_calls:[{id:'c4',function:{name:'read_file',arguments:'{}'}}]},
    {role:'tool',tool_call_id:'c4',name:'read_file',content:JSON.stringify({ok:true,text:'recent-2 '+big})}
  ];
  const res=compactMessages(messages,{limitTokens:2000,recentRounds:2,preservePrefix:2,outputs,canReadBack:true});
  assert.equal(res.compactedCount,1);
  assert.ok(res.savedChars>2000);
  assert.equal(messages[0].content,'System prompt');
  assert.equal(messages[1].content,'Original prompt');
  const compacted=JSON.parse(messages[3].content);
  assert.equal(compacted.compacted,true);
  assert.ok(compacted.key && outputs.get(compacted.key).includes(big));
  assert.ok(messages[5].content.includes(big)); // update_plan preserved
  assert.ok(messages[7].content.includes('recent-1')); // recent round preserved
  assert.ok(messages[9].content.includes('recent-2')); // recent round preserved
});

test('preview-inspect request filtering blocks external hosts and port 8090',()=>{
  assert.equal(isAllowedRequestUrl('about:blank',false),true);
  assert.equal(isAllowedRequestUrl('data:text/html,hi',false),true);
  assert.equal(isAllowedRequestUrl('http://127.0.0.1:5173/app.js',false),true);
  assert.equal(isAllowedRequestUrl('http://localhost:3000/',false),true);
  assert.equal(isAllowedRequestUrl('http://127.0.0.1:8090/',false),false);
  assert.equal(isAllowedRequestUrl('http://localhost:8090/v1/models',true),false);
  assert.equal(isAllowedRequestUrl('https://evil.example/a.js',false),false);
  assert.equal(isAllowedRequestUrl('https://evil.example/a.js',true),false);
  assert.equal(isAllowedRequestUrl('https://cdn.jsdelivr.net/npm/foo.js',false),false);
  assert.equal(isAllowedRequestUrl('https://cdn.jsdelivr.net/npm/foo.js',true),true);
  assert.equal(isAllowedRequestUrl('https://fonts.googleapis.com/css2?family=Inter',true),true);
});

test('preview-inspect static server serves safe project files and blocks traversal or hidden files',async t=>{
  const root=await fsp.realpath(await fsp.mkdtemp(path.join(os.tmpdir(),'wizza-preview-')));
  t.after(()=>fsp.rm(root,{recursive:true,force:true}));
  await fsp.writeFile(path.join(root,'index.html'),'<!doctype html><title>OK</title>');
  await fsp.writeFile(path.join(root,'app.js'),'console.log(1);');
  await fsp.writeFile(path.join(root,'.env'),'SECRET=1');
  const srv=await createProjectStaticServer(root);
  t.after(()=>srv.close());
  const ok=await fetch(srv.url+'/index.html');
  assert.equal(ok.status,200);
  assert.match(await ok.text(),/OK/);
  const jsRes=await fetch(srv.url+'/app.js');
  assert.equal(jsRes.status,200);
  assert.equal((await fetch(srv.url+'/.env')).status,404);
  assert.equal((await fetch(srv.url+'/..%2fpackage.json')).status,403);
});

test('buildPreviewCsp toggles trusted CDNs and self origin cleanly',()=>{
  assert.ok(ALLOWED_CDNS.has('cdn.jsdelivr.net'));
  assert.ok(ALLOWED_CDNS.has('unpkg.com'));
  assert.ok(ALLOWED_CDNS.has('threejs.org'));
  const cdnOn=buildPreviewCsp({allowCdn:true,selfOrigin:false});
  assert.match(cdnOn,/https:\/\/cdn\.jsdelivr\.net/);
  assert.match(cdnOn,/https:\/\/unpkg\.com/);
  assert.match(cdnOn,/'unsafe-eval'/);
  assert.match(cdnOn,/'wasm-unsafe-eval'/);
  assert.match(cdnOn,/worker-src blob:/);
  assert.match(cdnOn,/connect-src data: blob:/);
  assert.doesNotMatch(cdnOn,/'self'/);

  const cdnOff=buildPreviewCsp({allowCdn:false,selfOrigin:false});
  assert.doesNotMatch(cdnOff,/https:\/\//);
  assert.doesNotMatch(cdnOff,/'unsafe-eval'/);
  assert.match(cdnOff,/script-src 'unsafe-inline'/);

  const selfOn=buildPreviewCsp({allowCdn:true,selfOrigin:true});
  assert.match(selfOn,/script-src 'self'/);
  assert.match(selfOn,/connect-src 'self'/);
  assert.match(selfOn,/https:\/\/esm\.sh/);

  const selfOff=buildPreviewCsp({allowCdn:false,selfOrigin:true});
  assert.match(selfOff,/script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval' blob:/);
  assert.doesNotMatch(selfOff,/https:\/\//);
});

test('htmlReferencesLocalAssets detects local refs without false positives on CDN or inline HTML',()=>{
  assert.equal(htmlReferencesLocalAssets('<script type="module" src="./main.js"></script>'),true);
  assert.equal(htmlReferencesLocalAssets('<link rel="stylesheet" href="styles.css">'),true);
  assert.equal(htmlReferencesLocalAssets('<script type="importmap">{"imports":{"three":"./vendor/three.module.js"}}</script>'),true);
  assert.equal(htmlReferencesLocalAssets('<script type="module">import {x} from "./helper.js";</script>'),true);
  assert.equal(htmlReferencesLocalAssets('<script>fetch("./level.json")</script>'),true);
  assert.equal(htmlReferencesLocalAssets('<script>loader.load("./model.glb")</script>'),true);
  assert.equal(htmlReferencesLocalAssets('<style>body{background:url("./bg.png")}</style>'),true);

  assert.equal(htmlReferencesLocalAssets('<script src="https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.min.js"></script>'),false);
  assert.equal(htmlReferencesLocalAssets('<script type="importmap">{"imports":{"three":"https://unpkg.com/three@0.170.0/build/three.module.js"}}</script>'),false);
  assert.equal(htmlReferencesLocalAssets('<style>body{margin:0}</style><img src="data:image/png;base64,abc"><script>history.replaceState({},"","#timer");</script>'),false);
});

test('injectPreviewHead preserves doctype and importmap cleanly',()=>{
  const full='<!doctype html><html><head><script type="importmap">{"imports":{"three":"https://unpkg.com/three/build/three.module.js"}}</script></head><body>OK</body></html>';
  const out=injectPreviewHead(full,'<meta charset="utf-8"><script>window.x=1;</script>');
  assert.equal((out.match(/<!doctype html>/gi)||[]).length,1);
  assert.ok(out.indexOf('<meta charset="utf-8">') < out.indexOf('importmap'));
  assert.ok(out.indexOf('importmap') > 0);

  const noHead='<html><body>Hi</body></html>';
  const outNoHead=injectPreviewHead(noHead,'<meta charset="utf-8">');
  assert.match(outNoHead,/^<!doctype html><html><head><meta charset="utf-8"><\/head><body>Hi<\/body><\/html>$/);

  const frag='<style>body{}</style><p>Hi</p>';
  const outFrag=injectPreviewHead(frag,'<meta charset="utf-8">');
  assert.match(outFrag,/^<!doctype html><head><meta charset="utf-8"><\/head><style>/);
});

test('project.cjs preview_serve serves multi-file assets, drafts, CSP headers and stops cleanly',async t=>{
  const userData=await fsp.realpath(await fsp.mkdtemp(path.join(os.tmpdir(),'wizza-ud-')));
  const root=await fsp.realpath(await fsp.mkdtemp(path.join(os.tmpdir(),'wizza-proj-')));
  t.after(async()=>{
    await fsp.rm(userData,{recursive:true,force:true});
    await fsp.rm(root,{recursive:true,force:true});
  });
  await fsp.writeFile(path.join(root,'multi.html'),'<!doctype html><html><head><title>Multi</title></head><body><script type="module" src="./helper.js"></script></body></html>');
  await fsp.writeFile(path.join(root,'helper.js'),'export const ok=true;');
  await fsp.writeFile(path.join(root,'scene.glb'),Buffer.from([0x67,0x6c,0x54,0x46]));
  await fsp.writeFile(path.join(root,'decode.wasm'),Buffer.from([0x00,0x61,0x73,0x6d]));
  await fsp.writeFile(path.join(root,'.env'),'TOP_SECRET=1');

  let handler=null, onClosed=null;
  const origins=[];
  registerProject({
    win:{once:(ev,fn)=>{if(ev==='closed')onClosed=fn;}},
    app:{getPath:()=>userData},
    dialog:{showOpenDialog:async()=>({canceled:false,filePaths:[root]})},
    ipcMain:{handle:(ch,fn)=>{if(ch==='project')handler=fn;}},
    trusted:()=>true,
    qaFolder:root,
    onPreviewOrigin:origin=>origins.push(origin)
  });
  t.after(async()=>{await handler({},'preview_stop','');if(onClosed)onClosed();});

  const chosen=await handler({},'choose');
  const id=chosen.project.id;
  const served=await handler({},'preview_serve',id,{path:'multi.html',allowCdn:true});
  assert.match(served.origin,/^http:\/\/127\.0\.0\.1:\d+$/);
  assert.ok(origins.includes(served.origin));
  const htmlRes=await fetch(served.url);
  assert.equal(htmlRes.status,200);
  const cspOn=htmlRes.headers.get('content-security-policy')||'';
  assert.match(cspOn,/https:\/\/cdn\.jsdelivr\.net/);
  assert.match(cspOn,/'self'/);
  assert.match(await htmlRes.text(),/__wzPreviewEvent/);

  const jsRes=await fetch(served.origin+'/helper.js');
  assert.equal(jsRes.status,200);
  assert.match(jsRes.headers.get('content-type')||'',/javascript/);
  const glbRes=await fetch(served.origin+'/scene.glb');
  assert.equal(glbRes.status,200);
  assert.equal(glbRes.headers.get('content-type'),'model/gltf-binary');
  const wasmRes=await fetch(served.origin+'/decode.wasm');
  assert.equal(wasmRes.status,200);
  assert.equal(wasmRes.headers.get('content-type'),'application/wasm');
  assert.equal((await fetch(served.origin+'/.env')).status,404);
  assert.equal((await fetch(served.origin+'/..%2fpackage.json')).status,403);

  const servedOff=await handler({},'preview_serve',id,{path:'multi.html',allowCdn:false});
  const htmlOff=await fetch(servedOff.url);
  assert.doesNotMatch(htmlOff.headers.get('content-security-policy')||'',/cdn\.jsdelivr\.net/);

  const draft=await handler({},'preview_serve',id,{content:'<!doctype html><title>Draft</title>',name:'draft.html',allowCdn:true});
  assert.match(draft.url,/\/__wizza_draft__\//);
  const draftRes=await fetch(draft.url);
  assert.equal(draftRes.status,200);
  assert.match(await draftRes.text(),/Draft/);

  const stopped=await handler({},'preview_stop','');
  assert.equal(stopped.stopped,true);
  assert.equal(origins.at(-1),'');
  await assert.rejects(()=>fetch(served.url));
});

async function driveHarness(script,{text='x',limit=262144,initialEffort=undefined,qwen4Native=undefined}={}){
  const source=fs.readFileSync(path.join(__dirname,'harness.js'),'utf8');
  const window={
    WizzaTools:{select:t=>t,label:n=>n},
    wizzaHost:{project:async(name,id,args)=>name==='read_file'||name==='read_files'?{files:[{path:args.path||'a',text,totalLines:1}]}:{ok:true}}
  };
  const context={window,performance,crypto:require('node:crypto'),console,AbortController,setTimeout};
  vm.createContext(context);
  vm.runInContext(source,context);
  const msg={id:'a1',role:'assistant',content:''};
  const session={project:{id:'p'},messages:[{id:'u1',role:'user',content:'go'},msg]};
  const run=window.WizzaHarness.start(session,msg,true,true,()=>{},()=>limit,new AbortController().signal,async()=>false);
  const payload={messages:[{role:'user',content:'go'}]};
  if(initialEffort!==undefined)payload.reasoning_effort=initialEffort;
  if(qwen4Native!==undefined)payload.qwen4_native=qwen4Native;
  run.prepare(payload);
  let rounds=0, more=true;
  while(more && rounds<script.length){
    const step=script[rounds++];
    if(step.call)run.collect([{index:0,function:{name:step.call,arguments:JSON.stringify(step.args)}}]);
    more=await run.advance(payload,null,step.call?'tool_calls':'stop',{answer:step.say||'',think:''});
  }
  run.finish('complete');
  return {window,msg,payload,rounds,more};
}

test('PR #27: interleaved empty replies reset recovery budget and restore reasoning_effort',async()=>{
  let idx=0;
  const read=()=>({call:'read_file',args:{path:'f'+(idx++)}});
  const script=[1,2,3,4,5].flatMap(()=>[read(),{}]).concat({say:'Done.'});
  const ok=await driveHarness(script);
  assert.equal(ok.rounds,script.length);
  assert.equal(ok.msg.run.stopReason,undefined);

  const stopped=await driveHarness([read(),{},{},{say:'summary'}]);
  assert.match(stopped.msg.run.stopReason,/No usable reply/);

  const off=await driveHarness([read(),{}],{initialEffort:'high',qwen4Native:true});
  assert.equal(off.payload.reasoning_effort,'none');
  assert.equal('qwen4_native' in off.payload,false);

  const restored=await driveHarness([read(),{},read(),{say:'Done.'}],{initialEffort:'high',qwen4Native:true});
  assert.equal(restored.payload.reasoning_effort,'high');
  assert.equal(restored.payload.qwen4_native,true);
});

test('PR #27: missing argument errors name missing fields and idle nudge skips questions',async()=>{
  const missing=await driveHarness([{call:'create_file',args:{content:'x'}},{call:'move_file',args:{from:'a.txt'}},{call:'read_web_page',args:{}},{say:'Done.'}]);
  assert.ok(missing.msg.run.events.some(e=>e.error && /Missing argument: path/.test(e.output)));
  assert.ok(missing.msg.run.events.some(e=>e.error && /Missing argument: to/.test(e.output)));
  assert.ok(missing.msg.run.events.some(e=>e.error && /Missing argument: url/.test(e.output)));

  const plan={call:'update_plan',args:{steps:[{title:'t',status:'in_progress'}]}};
  const nudged=await driveHarness([plan,{call:'read_file',args:{path:'a'}},{say:'I will now write it.'},{say:'Blocked.'},{say:'Blocked.'}]);
  assert.ok(nudged.msg.run.events.some(e=>e.label==='Resuming announced work'));

  const asked=await driveHarness([plan,{call:'read_file',args:{path:'a'}},{say:'Which option would you like?'}]);
  assert.equal(asked.msg.run.events.some(e=>e.label==='Resuming announced work'),false);
});

test('PR #28 context-scaled: contextLimits scales across 32K, 64K and 262K cleanly',async()=>{
  const {contextLimits}=loadHarness();
  const c32=contextLimits(32768), c64=contextLimits(65536), c262=contextLimits(262144);
  assert.equal(c32.pageThreshold,14000);
  assert.equal(c32.pageChunk,10000);
  assert.equal(c32.readMaxChars,24000);
  assert.ok(c64.maxRounds>c32.maxRounds && c262.maxRounds>c64.maxRounds);
  assert.equal(c262.readMaxChars,96000);

  let idx=0;
  const read=()=>({call:'read_file',args:{path:'f'+(idx++)}});
  const script=Array.from({length:30},read).concat({say:'Done.'});
  const longRun=await driveHarness(script,{limit:262144});
  assert.equal(longRun.rounds,31);
  assert.equal(longRun.msg.run.stopReason,undefined);
});

test('PR #27/#28 project.cjs: partial read_files returns readable files + skipped, and distinct command errors',async t=>{
  const root=await fsp.realpath(await fsp.mkdtemp(path.join(os.tmpdir(),'wizza-read-')));
  t.after(()=>fsp.rm(root,{recursive:true,force:true}));
  await fsp.writeFile(path.join(root,'ok.txt'),'hello');
  const files=[{path:'ok.txt'},{path:'absent.txt'},...Array(12).fill({path:'ok.txt'})];
  const res=await operateProject(root,'read_files',{files});
  assert.equal(res.files.length,12);
  assert.ok(res.files.find(f=>f.path==='absent.txt')?.error);
  assert.equal(res.skipped.length,2);

  const userData=await fsp.realpath(await fsp.mkdtemp(path.join(os.tmpdir(),'wizza-cmd-')));
  t.after(()=>fsp.rm(userData,{recursive:true,force:true}));
  let handler=null;
  registerProject({
    win:{once:()=>{}},
    app:{getPath:()=>userData},
    dialog:{showOpenDialog:async()=>({canceled:false,filePaths:[root]}),mode:async()=>'ask',showMessageBox:async()=>({response:0})},
    ipcMain:{handle:(ch,fn)=>{if(ch==='project')handler=fn;}},
    trusted:()=>true,
    qaFolder:root
  });
  const id=(await handler({},'choose')).project.id;
  assert.match((await handler({},'run_command',id,{command:'',key:'k1'})).error,/Missing argument: command/);
  assert.match((await handler({},'run_command',id,{command:'a'.repeat(4001),key:'k2'})).error,/Command too long/);
  assert.match((await handler({},'start_project_job',id,{command:'   ',key:'k3'})).error,/Missing argument: command/);
});

test('PR #29 fixed: WizzaTrace clones wire messages so compaction never mutates stored traces',async()=>{
  let idx=0;
  const read=()=>({call:'read_file',args:{path:'f'+(idx++)}});
  const {window,payload}=await driveHarness(Array.from({length:16},read).concat({say:'Done.'}),{text:'SECRET_'+'x'.repeat(3500),limit:20000});
  const trace=window.WizzaTrace.get('a1');
  assert.ok(trace && trace.project==='p');
  assert.ok(trace.messages.some(m=>m.role==='tool' && m.content.includes('SECRET_')));
  assert.ok(trace.messages.every(m=>!(typeof m.content==='string' && m.content.includes('"compacted":true'))));
  assert.ok(payload.messages.some(m=>m.role==='tool' && m.content.includes('"compacted":true')));
  window.WizzaForgetTraces(['a1']);
  assert.equal(window.WizzaTrace.get('a1'),undefined);
});
