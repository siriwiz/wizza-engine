'use strict';
const {test}=require('node:test');
const assert=require('node:assert/strict');
const path=require('node:path'), fs=require('node:fs/promises'), os=require('node:os');
const {operate,commit,register,createJobManager}=require('./project.cjs');

test('Project operations are scoped and changes require a reviewed version',async t=>{
  const tmp=await fs.mkdtemp(path.join(os.tmpdir(),'wizza-workspace-'));
  t.after(()=>fs.rm(tmp,{recursive:true,force:true}));
  const root=await fs.realpath(tmp);
  const read=name=>operate(root,'read_file',{path:name});
  const propose=(name,content)=>operate(root,'create_file',{path:name,content});
  const filename='sample/app.html';
  const data='<main>ทดสอบ</main>';
  const {proposal}=await propose(filename,data);
  await assert.rejects(read(filename));
  await commit(root,proposal);
  assert.equal((await read(filename)).files[0].text,data);
  await assert.rejects(commit(root,proposal));
  assert.equal((await operate(root,'publish_artifact',{path:filename})).file.content,data);
  assert.equal((await operate(root,'search_files',{query:'ทดสอบ'})).matches.length,1);
  const patch=await operate(root,'apply_patch',{path:filename,edits:[{before:'ทดสอบ',after:'Test'}]});
  await fs.writeFile(path.join(root,filename),'Changed');
  await assert.rejects(commit(root,patch.proposal),/changed/);
  assert.equal((await read(filename)).files[0].text,'Changed');
  await assert.rejects(operate(root,'apply_patch',{path:filename,edits:[{before:'absent',after:'X'}]}));
  for(const name of ['../outside.md','C:/test.md','test.md:stream.txt','.env','.git/config.txt','secret.json','file.exe','/etc/example.md']) {
    await assert.rejects(propose(name,'test'));
    await assert.rejects(read(name));
  }
  await fs.symlink(path.join(root,'sample'),path.join(root,'alias'),'junction');
  await assert.rejects(read('alias/app.html'));
  await assert.rejects(commit(root,(await propose('alias/fake.md','x')).proposal));
  await fs.link(path.join(root,filename),path.join(root,'hard.md'));
  await assert.rejects(read('hard.md'));
});

test('Glob, code outline, symbol search and Git use the connected project',async t=>{
  const root=await fs.realpath(await fs.mkdtemp(path.join(os.tmpdir(),'wizza-tools-')));
  t.after(()=>fs.rm(root,{recursive:true,force:true}));
  await fs.mkdir(path.join(root,'src'));
  await fs.writeFile(path.join(root,'src','example.js'),'export async function greet() {}\n');
  await fs.writeFile(path.join(root,'.env'),'PRIVATE');
  assert.deepEqual((await operate(root,'glob_files',{pattern:'**/*.js'})).items,['src/example.js']);
  assert.equal((await operate(root,'code_outline',{path:'src/example.js'})).matches[0].name,'greet');
  assert.equal((await operate(root,'find_symbol',{name:'greet'})).matches[0].line,1);
  await assert.rejects(operate(root,'run_command',{command:'Get-Date'}),/Unsupported/);
  const git=(...args)=>require('node:child_process').execFileSync('git',args,{cwd:root,windowsHide:true});
  git('init','-q');
  const status=(await operate(root,'git_status',{})).text;
  assert.match(status,/example\.js/);
  assert.doesNotMatch(status,/\.env/);
  git('add','src/example.js');
  await fs.appendFile(path.join(root,'src','example.js'),'const changed = true;\n');
  assert.match((await operate(root,'git_diff',{})).text,/changed/);
});
test('PowerShell requires explicit approval for each command',async t=>{
  const root=await fs.realpath(await fs.mkdtemp(path.join(os.tmpdir(),'wizza-ps-')));
  t.after(()=>fs.rm(root,{recursive:true,force:true}));
  let project,approved=false;
  require('./project.cjs').register({qaFolder:root,trusted:()=>true,win:new (require('node:events').EventEmitter)(),
    app:{getPath:()=>root},dialog:{showMessageBox:async()=>({response:Number(approved)})},
    ipcMain:{handle:(_,fn)=>{project=fn;}}});
  const {project:{id}}=await project({},'choose');
  const args={key:'test',command:"Write-Output 'ok-wizza'"};
  assert.match((await project({},'run_command',id,args)).error,/declined/);
  approved=true;
  assert.equal((await project({},'run_command',id,args)).text.trim(),'ok-wizza');
});

test('delete_file, move_file and apply_patch_set support atomic updates and checkpoints/rewind',async t=>{
  const root=await fs.realpath(await fs.mkdtemp(path.join(os.tmpdir(),'wizza-wavea-')));
  t.after(()=>fs.rm(root,{recursive:true,force:true}));
  await fs.writeFile(path.join(root,'a.txt'),'line1\noldA\nline3');
  await fs.writeFile(path.join(root,'b.txt'),'line1\noldB\nline3');
  // Atomic rollback check on apply_patch_set
  const batchProp=(await operate(root,'apply_patch_set',{files:[
    {path:'a.txt',edits:[{before:'oldA',after:'newA'}]},
    {path:'b.txt',edits:[{before:'oldB',after:'newB'}]}
  ]})).proposal;
  assert.equal(batchProp.kind,'patch_set');
  await fs.writeFile(path.join(root,'b.txt'),'external-change');
  await assert.rejects(commit(root,batchProp),/changed during review/);
  assert.equal(await fs.readFile(path.join(root,'a.txt'),'utf8'),'line1\noldA\nline3');
  await fs.writeFile(path.join(root,'b.txt'),'line1\noldB\nline3');

  let invoke,mode='auto';
  register({win:new (require('node:events').EventEmitter)(),qaFolder:root,app:{getPath:()=>root},trusted:()=>true,
    dialog:{mode:async()=>mode,showMessageBox:async()=>({response:1})},
    ipcMain:{handle:(_,fn)=>invoke=fn}});
  const {project:{id}}=await invoke({},'choose');
  const call=(action,args)=>invoke({},action,id,args);

  const patchRes=await call('apply_patch_set',{files:[
    {path:'a.txt',edits:[{before:'oldA',after:'newA'}]},
    {path:'b.txt',edits:[{before:'oldB',after:'newB'}]}
  ]});
  assert.equal(patchRes.automatic,true);
  assert.equal(patchRes.checkpoints.length,2);
  assert.equal(await fs.readFile(path.join(root,'a.txt'),'utf8'),'line1\nnewA\nline3');

  // External edit triggers conflict detection unless force:true
  await fs.writeFile(path.join(root,'a.txt'),'externally-edited');
  const conflict=await call('rewind_turn',{checkpointIds:patchRes.checkpoints.map(c=>c.id)});
  assert.equal(conflict.conflict,true);
  assert.deepEqual(conflict.paths,['a.txt']);
  assert.equal(await fs.readFile(path.join(root,'b.txt'),'utf8'),'line1\nnewB\nline3');
  const forced=await call('rewind_turn',{checkpointIds:patchRes.checkpoints.map(c=>c.id),force:true});
  assert.equal(forced.rewound,true);
  assert.equal(await fs.readFile(path.join(root,'a.txt'),'utf8'),'line1\noldA\nline3');
  assert.equal(await fs.readFile(path.join(root,'b.txt'),'utf8'),'line1\noldB\nline3');

  // move_file & revert
  const moveRes=await call('move_file',{from:'a.txt',to:'moved.txt'});
  assert.equal(moveRes.automatic,true);
  assert.equal(await fs.readFile(path.join(root,'moved.txt'),'utf8'),'line1\noldA\nline3');
  await assert.rejects(fs.stat(path.join(root,'a.txt')));
  const revMove=await call('revert_checkpoint',{checkpointId:moveRes.checkpoints[0].id});
  assert.equal(revMove.reverted,true);
  assert.equal(await fs.readFile(path.join(root,'a.txt'),'utf8'),'line1\noldA\nline3');
  await assert.rejects(fs.stat(path.join(root,'moved.txt')));

  // delete_file always prompts outside full-access, and revert restores file
  const delProp=await call('delete_file',{path:'b.txt'});
  assert.equal(delProp.proposal.kind,'delete');
  const delDone=await call('approve',{token:delProp.proposal.token});
  assert.equal(delDone.deleted,'b.txt');
  await assert.rejects(fs.stat(path.join(root,'b.txt')));
  const revDel=await call('revert_checkpoint',{checkpointId:delDone.checkpoints[0].id});
  assert.equal(revDel.reverted,true);
  assert.equal(await fs.readFile(path.join(root,'b.txt'),'utf8'),'line1\noldB\nline3');
});

test('Background job manager tracks logs, URLs, concurrency cap and cleanup',async()=>{
  const {EventEmitter}=require('node:events');
  const killed=[];
  const makeProc=(pid)=>{
    const p=new EventEmitter();
    p.pid=pid;
    p.stdout=new EventEmitter();
    p.stderr=new EventEmitter();
    return p;
  };
  let nextPid=100;
  const procs=[];
  const mgr=createJobManager({
    spawn:()=>{const p=makeProc(++nextPid);procs.push(p);return p;},
    kill:pid=>{killed.push(pid);const p=procs.find(x=>x.pid===pid);p?.emit('exit',1);}
  });
  const j1=await mgr.start('p1','C:\\proj',{command:'npm run dev',label:'Dev'});
  assert.equal(j1.status,'running');
  procs[0].stdout.emit('data',Buffer.from('ready at http://127.0.0.1:5173/app\n'));
  procs[0].stdout.emit('data',Buffer.from('x'.repeat(40000)));
  const st=mgr.status('p1',j1.jobId,5000);
  assert.deepEqual(st.detectedUrls,['http://127.0.0.1:5173/app']);
  assert.equal(st.output.length,5000);
  assert.throws(()=>mgr.status('other',j1.jobId),/not found/);
  await mgr.start('p1','C:\\proj',{command:'s2'});
  await mgr.start('p1','C:\\proj',{command:'s3'});
  await mgr.start('p1','C:\\proj',{command:'s4'});
  await assert.rejects(mgr.start('p1','C:\\proj',{command:'s5'}),/Maximum 4/);
  assert.equal(mgr.list('p1').jobs.length,4);
  const stopped=await mgr.stop('p1',j1.jobId);
  assert.equal(stopped.status,'stopped');
  mgr.killAll();
  assert.equal(killed.length,4);
});

