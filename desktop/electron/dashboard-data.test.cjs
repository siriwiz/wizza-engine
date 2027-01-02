'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const {day,shift,read,summarize}=require('./dashboard-data.js');
const msg={role:'assistant',id:'a1',model:'old-model',ts:1727272800000,content:'private text',
  metrics:{tokens:18,tps:'80.5',ttftMs:152,status:'complete'}};

test('stored totals take precedence over the final message counters',()=>{
  const row=read('a',{...msg,run:{totals:{rounds:2,input:211,output:21,cached:3,cacheInput:119}}});
  assert.equal(row.input,211);
  assert.equal(row.output,21);
  assert.equal(row.rounds,2);
  assert.equal(row.tps,80.5);
  assert.equal(row.cached,3);
  assert.equal(JSON.stringify(row).includes(msg.content),false);
  assert.equal(read('a',msg).id,row.id);
  assert.equal(read('a',{role:'user'}),undefined);
});
test('legacy output-only records preserve missing input',()=>{
  const row=read('a',msg);
  assert.equal(row.input,null);
  const summary=summarize([row]);
  assert.equal(summary.inputKnown,false);
  assert.equal(summary.total,18);
  assert.equal(summary.partial,1);
  assert.equal(summary.cache,null);
});
test('each agent turn aggregates its rounds exactly once and uses the response model',()=>{
  const usage={model:'actual',rounds:[
    {prompt_tokens:150,completion_tokens:20,prompt_tokens_details:{cached_tokens:110}},
    {prompt_tokens:200,completion_tokens:11,prompt_tokens_details:{cached_tokens:0}},
    {prompt_tokens:60,completion_tokens:10}]};
  const row=read('b',msg,usage,'alias',true);
  assert.equal(row.model,'actual');
  assert.equal(row.rounds,3);
  assert.equal(row.output,41);
  assert.equal(row.input,410);
  assert.equal(summarize([row]).cache,110/350);
  assert.equal(row.partial,false);
  assert.notEqual(read('b',msg,usage,'alias',true).id,row.id);
  assert.equal(read('b',{...msg,usageEntry:row}).id,row.id);
});
test('interrupted streams retain known rounds and flag missing counts',()=>{
  const row=read('c',msg,{rounds:[{prompt_tokens:50,completion_tokens:5},null]},'test');
  assert.equal(row.rounds,2);
  assert.equal(row.input,50);
  assert.equal(row.partial,true);
  assert.equal(row.output,5);
});
test('zero is measured, missing speed and latency are not zeros',()=>{
  const row=read('c',{...msg,metrics:{status:'stopped'}},{rounds:[{prompt_tokens:0,completion_tokens:0}]},'test');
  const stats=summarize([row,read('b',{...msg,ts:row.ts})]);
  assert.equal(stats.inputKnown,true);
  assert.equal(stats.speed,80.5);
  assert.equal(stats.first,152);
  assert.equal(stats.total,18);
  assert.equal(stats.days,1);
});
test('calendar offsets use local dates at year, leap and daylight boundaries',()=>{
  assert.equal(day(new Date(2027,0,1,0,1)),20270101);
  assert.equal(shift(20270101,-1),20261231);
  assert.equal(shift(20240301,-1),20240229);
  assert.equal(shift(20260308,1),20260309);
  assert.equal(shift(20261101,-1),20261031);
  assert.equal(shift(shift(20260101,-364),364),20260101);
});
