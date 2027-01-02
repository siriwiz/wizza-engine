'use strict';
const test=require('node:test'), assert=require('node:assert');
const fs=require('node:fs'), path=require('node:path'), vm=require('node:vm');
const source=fs.readFileSync(path.join(__dirname,'harness.js'),'utf8');

// Drives the harness with scripted model replies and a fake workspace.
async function drive(script,{text='x',limit=262144}={}){
  const window={WizzaTools:{select:t=>t,label:n=>n},
    wizzaHost:{project:async()=>({files:[{path:'a',text,totalLines:1}]})}};
  const context={window,performance,crypto,console,AbortController,setTimeout};
  vm.createContext(context); vm.runInContext(source,context);
  const msg={id:'a1',role:'assistant',content:''};
  const session={project:{id:'p'},messages:[{id:'u1',role:'user',content:'go'},msg]};
  const run=window.WizzaHarness.start(session,msg,true,true,()=>{},()=>limit,new AbortController().signal,async()=>false);
  const payload={messages:[{role:'user',content:'go'}]};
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
let n=0;
const read=()=>({call:'read_file',args:{path:'f'+(n++)}});

test('empty replies spread between successful reads do not stop the run',async()=>{
  const script=[1,2,3,4,5].flatMap(()=>[read(),{}]).concat({say:'Done.'});
  const {msg,rounds}=await drive(script);
  assert.strictEqual(rounds,script.length);
  assert.strictEqual(msg.run.stopReason,undefined);
});

test('repeated empty replies without progress stop with a reason',async()=>{
  const {msg}=await drive([read(),{},{},{say:'summary'}]);
  assert.match(msg.run.stopReason,/No usable reply/);
});

test('a retry turns reasoning off until a tool succeeds again',async()=>{
  const off=await drive([read(),{}]);
  assert.strictEqual(off.payload.reasoning_effort,'none');
  const restored=await drive([read(),{},read(),{say:'Done.'}]);
  assert.strictEqual('reasoning_effort' in restored.payload,false);
});

test('a missing argument is named',async()=>{
  const {msg}=await drive([{call:'create_file',args:{content:'x'}},{say:'Done.'}]);
  assert.ok(msg.run.events.some(e=>e.error && /Missing argument: path/.test(e.output)));
});

test('an announcement with open to-dos is resumed',async()=>{
  const plan={call:'update_plan',args:{steps:[{title:'t',status:'in_progress'}]}};
  const {msg}=await drive([plan,read(),{say:'I will now write it.'},{say:'Blocked.'},{say:'Blocked.'}]);
  assert.ok(msg.run.events.some(e=>e.label==='Resuming announced work'));
});

test('a long task runs past twelve tool rounds',async()=>{
  const script=Array.from({length:60},read).concat({say:'Done.'});
  const {msg,rounds}=await drive(script);
  assert.strictEqual(rounds,61);
  assert.strictEqual(msg.run.stopReason,undefined);
});

test('tool results are kept for the next message and can be forgotten',async()=>{
  const {window}=await drive([read(),{say:'Done.'}],{text:'SECRET'});
  assert.ok(JSON.stringify(window.WizzaTrace.get('a1')).includes('SECRET'));
  window.WizzaForgetTraces(['a1']);
  assert.strictEqual(window.WizzaTrace.get('a1'),undefined);
});

test('old tool results are trimmed when the context fills up',async()=>{
  const {payload}=await drive(Array.from({length:20},read).concat({say:'Done.'}),{text:'x'.repeat(4000),limit:20000});
  const results=payload.messages.filter(m=>m.role==='tool');
  assert.ok(results.some(m=>m.content.includes('"trimmed":true')));
  assert.ok(results.slice(-6).every(m=>!m.content.includes('"trimmed":true')));
});
