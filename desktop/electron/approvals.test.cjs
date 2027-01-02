'use strict';
const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs/promises'),os=require('node:os'),path=require('node:path');
const {EventEmitter}=require('node:events');
const {policy}=require('./approvals.cjs');
const {operate,register}=require('./project.cjs');

test('Approval scope and exact command boundaries',()=>{
  for(const mode of ['ask','smart-auto','auto']){
    assert.equal(policy(mode,'run_command',{command:'Get-Date'}),mode!=='ask');
    for(const command of ['Get-Date; Get-Host','Get-Date | Write-Output','Get-Location\nGet-Date','Start-Process notepad','Get-Host -x'])
      assert.equal(policy(mode,'run_command',{command}),false);
    assert.equal(policy(mode,'run_node_check'),false);
    for(const action of ['mcp_connect','mcp_call','mcp_example'])assert.equal(policy(mode,action),false);
    assert.equal(policy(mode,'make_directory'),mode!=='ask');
    assert.equal(policy(mode,'apply_patch'),mode==='auto');
    assert.equal(policy(mode,'apply_patch_set'),mode==='auto');
    assert.equal(policy(mode,'move_file'),mode==='auto');
    assert.equal(policy(mode,'delete_file'),false);
    assert.equal(policy(mode,'read_web_page'),false);
    assert.equal(policy(mode,'start_project_job'),false);
    assert.equal(policy(mode,'stop_project_job'),mode!=='ask');
    assert.equal(policy(mode,'inspect_preview',{path:'index.html'}),mode!=='ask');
    assert.equal(policy(mode,'inspect_preview',{path:'index.html',allowCdn:true}),false);
    assert.equal(policy(mode,'inspect_preview',{url:'http://127.0.0.1:5173'}),false);
    assert.equal(policy(mode,'create_file',{path:'sample.js'}),mode==='auto');
    assert.equal(policy(mode,'create_file',{path:'sample.txt'}),mode!=='ask');
  }
});
test('Only known actions can use Full Access',()=>{
  for(const action of ['make_directory','create_file','apply_patch','apply_patch_set','delete_file','move_file','run_command','run_node_check','start_project_job','stop_project_job','inspect_preview','read_web_page','mcp_connect','mcp_call'])
    assert.equal(policy('full-access',action),true);
  assert.equal(policy('full-access','unregistered'),false);
  assert.equal(policy('invalid','run_command'),false);
});
test('Full Access requires a trusted selection, persists and switches back to Ask',async t=>{
  const root=await fs.mkdtemp(path.join(os.tmpdir(),'wizza-mode-'));
  t.after(()=>fs.rm(root,{recursive:true,force:true}));
  function start(){
    let select;
    const win=new EventEmitter();
    win.webContents=new EventEmitter();
    const broker=require('./approvals.cjs').register({
      win,app:{getPath:()=>root},trusted:e=>e===win,
      ipcMain:{handle:(_,fn)=>select=fn,on(){}}
    });
    return {mode:broker.mode,set:value=>select(win,value),other:value=>select({},value)};
  }
  const first=start();
  await first.other('full-access');
  await assert.rejects(first.set('bogus'));
  assert.equal(await first.mode(),'ask');
  await first.set('full-access');
  const next=start();
  assert.equal(await next.mode(),'full-access');
  await next.set('ask');
  assert.equal(await start().mode(),'ask');
});
test('Workspace mode applies to reviewed operations and automatic writes',async t=>{
  const root=await fs.realpath(await fs.mkdtemp(path.join(os.tmpdir(),'wizza-approved-')));
  t.after(()=>fs.rm(root,{recursive:true,force:true}));
  let invoke,mode='ask',allow=false;
  register({win:new EventEmitter(),qaFolder:root,app:{getPath:()=>root},trusted:()=>true,
    dialog:{mode:async()=>mode,showMessageBox:async()=>({response:Number(allow)})},
    ipcMain:{handle:(_,handler)=>invoke=handler}});
  const {project:{id}}=await invoke({},'choose');
  const call=(action,args)=>invoke({},action,id,args);
  assert.match((await call('make_directory',{path:'src'})).error,/declined/);
  mode='smart-auto';
  assert.equal((await call('make_directory',{path:'src'})).automatic,true);
  assert.ok((await call('make_directory',{path:'../example'})).error);
  assert.ok((await call('create_file',{path:'src/new.js',content:'throw Error()'})).proposal);
  await assert.rejects(fs.stat(path.join(root,'src/new.js')));
  assert.equal((await call('create_file',{path:'src/a.txt',content:'one'})).automatic,true);
  mode='auto';
  assert.equal((await call('apply_patch',{path:'src/a.txt',edits:[{before:'one',after:'two'}]})).automatic,true);
  assert.equal(await fs.readFile(path.join(root,'src/a.txt'),'utf8'),'two');
  const script='src/check.cjs';
  await fs.writeFile(path.join(root,script),'console.log("Node check")');
  assert.match((await call('run_node_check',{path:script,key:'test'})).error,/declined/);
  mode='full-access';
  const node=await call('run_node_check',{path:script,key:'full-node'});
  assert.ok(node.automatic && node.text.trim()==='Node check');
  assert.equal((await call('create_file',{path:'src/full.js',content:'let a=1'})).automatic,true);
  assert.equal((await call('apply_patch',{path:'src/full.js',edits:[{before:'a=1',after:'a=2'}]})).automatic,true);
  assert.equal(await fs.readFile(path.join(root,'src/full.js'),'utf8'),'let a=2');
  assert.ok((await call('make_directory',{path:'../outside'})).error);
  mode='ask';
  assert.match((await call('run_node_check',{path:script,key:'ask-again'})).error,/declined/);
  allow=true;
  assert.equal((await call('run_node_check',{path:script,key:'test'})).text.trim(),'Node check');
  await fs.writeFile(path.join(root,'bad.js'),'const =');
  await fs.writeFile(path.join(root,'good.json'),'{}');
  const result=await operate(root,'check_diagnostics',{paths:[script,'bad.js','good.json']});
  assert.deepEqual(result.checks.map(c=>c.ok),[true,false,true]);
  const git=(...args)=>require('node:child_process').execFileSync('git',args,{cwd:root,windowsHide:true});
  git('init','-q');
  git('add','src/check.cjs');
  git('-c','user.name=Wizza QA','-c','user.email=qa@example.invalid','-c','commit.gpgSign=false','commit','-qm','Sample change');
  assert.match((await operate(root,'git_history',{path:script,count:1})).text,/Sample change/);
});
test('Long output can be read back only inside the active run',async()=>{
  const source=await fs.readFile(path.join(__dirname,'harness.js'),'utf8');
  const window={WizzaTools:{select:t=>t,label:id=>id},wizzaHost:{project:async()=>({text:'a'.repeat(15500)+'marker'})}};
  require('node:vm').runInNewContext(source,{window,performance});
  async function run(){
    const msg={},payload={messages:[{role:'user',content:'Read output'}]};
    const agent=window.WizzaHarness.start({messages:[msg],project:{id:'test'}},msg,true,true,()=>{},()=>32768,new AbortController().signal,()=>false);
    agent.prepare(payload);
    return async(name,args)=>{
      agent.collect([{index:0,function:{name,arguments:JSON.stringify(args)}}]);
      await agent.advance(payload,null,'tool_calls',{answer:''});
      return JSON.parse(payload.messages.at(-1).content);
    };
  }
  const send=await run();
  const first=await send('git_diff',{});
  assert.equal(first.nextOffset,10000);
  const page=await send('read_tool_output',{key:first.key,offset:10000});
  assert.ok(page.text.includes('marker'));
  assert.equal((await (await run())('read_tool_output',{key:first.key,offset:0})).ok,false);
});