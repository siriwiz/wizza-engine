'use strict';
const fs=require('node:fs/promises'), path=require('node:path'), crypto=require('node:crypto');
const blocked=/^(?:\.|node_modules$|__pycache__$|venv$|credentials(?:\.|$)|secrets?(?:\.|$)|id_(?:rsa|ed25519)|(?:con|prn|aux|nul|com\d|lpt\d)(?:\.|$))|[. ]$|[<>:"|?*\x00-\x1f]|\.(?:pem|pfx|key|kdbx)$/i;
const allowed=/\.(?:html?|svg|css|js|jsx|mjs|cjs|ts|tsx|md|txt|csv|tsv|json|xml|py|toml|yml|yaml|sql|rs|go|cpp|c|h|java|vue|svelte|glsl|wgsl)$/i;
const deny=()=>{throw Error('Use a relative text file inside the selected folder. Hidden files, secrets and links are excluded.');};
const within=(base,file)=>file===base || file.startsWith(base+path.sep);
async function resolveFile(root,value,{directory=false,create=false}={}) {
  if(typeof value!=='string' || value.length>512 || !value)deny();
  if(directory && value==='.')return root;
  const parts=value.split(/[\\/]/);
  if(parts.some(s=>!s || blocked.test(s)) || (!directory && !allowed.test(value)))deny();
  let file=root;
  for(const [i,part] of parts.entries()) {
    file=path.join(file,part);
    if(!within(root,file))deny();
    const folder=directory || i<parts.length-1;
    let stat;
    try {stat=await fs.lstat(file);}
    catch(e) {
      if(e.code!=='ENOENT' || !create)throw Error('File or folder unavailable.');
      if(!folder)return file;
      await fs.mkdir(file);
      stat=await fs.lstat(file);
    }
    if(stat.isSymbolicLink() || (folder?!stat.isDirectory():!stat.isFile()||stat.nlink!==1) ||
       !within(root,await fs.realpath(file)))deny();
  }
  return file;
}
async function read(root,name) {
  const file=await resolveFile(root,name);
  if((await fs.stat(file)).size>512*1024)throw Error('File exceeds 512 KiB.');
  const source=await fs.readFile(file);
  if(source.includes(0))throw Error('Binary files are excluded.');
  return new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}).decode(source);
}
async function walk(root,folder,recursive) {
  const files=[],queue=[folder];
  let visited=0;
  while(queue.length && files.length<400 && visited++<80) {
    const dir=queue.shift();
    const listing=await fs.readdir(await resolveFile(root,dir,{directory:true}),{withFileTypes:true});
    for(const item of listing) {
      if(blocked.test(item.name)||item.isSymbolicLink())continue;
      const rel=path.posix.join(dir.replaceAll('\\','/'),item.name);
      if(item.isDirectory()) {
        if(recursive)queue.push(rel);
        else files.push(rel+'/');
      } else if(item.isFile() && allowed.test(item.name))files.push(rel);
      if(files.length>=400)break;
    }
  }
  return files;
}
const {execFile,spawn:nodeSpawn}=require('node:child_process');
const {policy}=require('./approvals.cjs');
const nodeBinary=path.join(process.env.ProgramFiles||'C:\\Program Files','nodejs','node.exe');
const system32=path.join(process.env.SystemRoot||'C:\\Windows','System32');
const MAX_CHECKPOINTS=200, MAX_CHECKPOINTS_BYTES=8*1024*1024;
const MAX_JOB_LOG=32768, MAX_RUNNING_JOBS=4, MAX_TOTAL_JOBS=16;
const LOOPBACK_URL_RE=/http:\/\/(?:127\.0\.0\.1|localhost):\d+(?:\/[^\s"'<>)]*)?/gi;

function sha256(text){
  return text==null?null:crypto.createHash('sha256').update(text,'utf8').digest('hex');
}
function lineStats(before,after){
  const a=before?before.split(/\r?\n/):[];
  const b=after?after.split(/\r?\n/):[];
  let start=0;
  while(start<a.length && start<b.length && a[start]===b[start])start++;
  let endA=a.length, endB=b.length;
  while(endA>start && endB>start && a[endA-1]===b[endB-1]){endA--;endB--;}
  const counts=new Map();
  for(let i=start;i<endA;i++)counts.set(a[i],(counts.get(a[i])||0)+1);
  let matched=0;
  for(let i=start;i<endB;i++){
    const c=counts.get(b[i]);
    if(c>0){matched++;counts.set(b[i],c-1);}
  }
  return {added:Math.max(0,(endB-start)-matched),removed:Math.max(0,(endA-start)-matched)};
}
function validNewPath(name){
  return typeof name==='string' && name.length>0 && name.length<=512 &&
    !name.split(/[\\/]/).some(p=>!p||blocked.test(p)) && allowed.test(name);
}
function createJobManager({spawn=nodeSpawn,kill=null}={}){
  const jobs=new Map();
  const defaultKill=pid=>{
    if(!pid)return;
    execFile(path.join(system32,'taskkill.exe'),['/PID',String(pid),'/T','/F'],{windowsHide:true},()=>{});
  };
  const stopPid=kill||defaultKill;
  function appendLog(job,chunk){
    if(!chunk)return;
    const text=typeof chunk==='string'?chunk:chunk.toString('utf8');
    job.log+=text;
    if(job.log.length>MAX_JOB_LOG)job.log=job.log.slice(-MAX_JOB_LOG);
    for(const m of text.matchAll(LOOPBACK_URL_RE)){
      if(job.detectedUrls.size<8)job.detectedUrls.add(m[0]);
    }
  }
  function prune(){
    if(jobs.size<=MAX_TOTAL_JOBS)return;
    const finished=[...jobs.values()].filter(j=>j.status!=='running').sort((a,b)=>a.startedAt-b.startedAt);
    while(jobs.size>MAX_TOTAL_JOBS && finished.length){
      jobs.delete(finished.shift().id);
    }
  }
  function summarize(job,tailChars){
    const out={
      jobId:job.id,label:job.label,command:job.command,status:job.status,
      exitCode:job.exitCode,elapsedMs:Date.now()-job.startedAt,
      detectedUrls:[...job.detectedUrls]
    };
    if(tailChars!=null)out.output=job.log.slice(-tailChars);
    return out;
  }
  async function start(projectId,root,args={}){
    const command=args.command;
    if(typeof command!=='string'||!command.trim()||command.length>4000||command.includes('\0'))
      throw Error('Provide one short Windows PowerShell command.');
    const running=[...jobs.values()].filter(j=>j.status==='running').length;
    if(running>=MAX_RUNNING_JOBS)throw Error('Maximum '+MAX_RUNNING_JOBS+' concurrent background jobs reached. Stop one first.');
    prune();
    const id='job_'+crypto.randomUUID().slice(0,8);
    const label=String(args.label||command.trim().slice(0,60)).trim().slice(0,80);
    const ps=path.join(system32,'WindowsPowerShell','v1.0','powershell.exe');
    const proc=spawn(ps,['-NoLogo','-NoProfile','-NonInteractive','-Command',command],{cwd:root,windowsHide:true});
    const job={id,projectId,root,label,command,pid:proc.pid||null,proc,status:'running',exitCode:null,startedAt:Date.now(),log:'',detectedUrls:new Set(),exited:null};
    job.exited=new Promise(resolve=>{
      const done=(code)=>{
        if(job.status==='running')job.status=code===0?'exited':'failed';
        job.exitCode=code??null;
        resolve();
      };
      proc.on('exit',code=>done(code));
      proc.on('error',err=>{appendLog(job,'\n'+err.message);done(-1);});
    });
    proc.stdout?.on('data',d=>appendLog(job,d));
    proc.stderr?.on('data',d=>appendLog(job,d));
    jobs.set(id,job);
    await Promise.race([job.exited,new Promise(r=>setTimeout(r,350))]);
    return {...summarize(job,4000),pid:job.pid,initialOutput:job.log.slice(-4000)};
  }
  function list(projectId){
    return {jobs:[...jobs.values()].filter(j=>j.projectId===projectId).map(j=>summarize(j))};
  }
  function status(projectId,jobId,tailChars=4000){
    const job=jobs.get(jobId);
    if(!job||job.projectId!==projectId)throw Error('Background job not found for this project.');
    const tail=Math.max(200,Math.min(12000,Math.trunc(Number(tailChars)||4000)));
    return summarize(job,tail);
  }
  async function stop(projectId,jobId){
    const job=jobs.get(jobId);
    if(!job||job.projectId!==projectId)throw Error('Background job not found for this project.');
    if(job.status==='running'){
      job.status='stopped';
      stopPid(job.pid);
      await Promise.race([job.exited,new Promise(r=>setTimeout(r,1500))]);
    }
    return summarize(job,4000);
  }
  function killAll(){
    for(const job of jobs.values()){
      if(job.status==='running'){
        job.status='stopped';
        stopPid(job.pid);
      }
    }
  }
  return {start,list,status,stop,killAll,jobs};
}
function execute(root,file,args,signal,input) {
  return new Promise((resolve,reject)=>{
    const stop=()=>{
      if(proc.pid && proc.exitCode===null)execFile(path.join(system32,'taskkill.exe'),['/PID',String(proc.pid),'/T','/F'],{windowsHide:true},()=>{});
    };
    const proc=execFile(file,args,{cwd:root,windowsHide:true,maxBuffer:512*1024,timeout:65000},(err,out,errOut)=>{
      clearTimeout(timer);
      signal?.removeEventListener('abort',stop);
      if(signal?.aborted)return reject(signal.reason);
      if(err && typeof err.code!=='number')return reject(Error(err.code==='ENOENT'?'Executable unavailable.':'Command timed out or exceeded the output limit.'));
      const result=out+errOut;
      resolve({code:err?.code||0,text:result.slice(0,20000),truncated:result.length>20000});
    });
    proc.stdin?.on('error',()=>{});
    proc.stdin?.end(input);
    const timer=setTimeout(stop,60000);
    signal?.addEventListener('abort',stop,{once:true});
  });
}
function declarations(text,file) {
  const pattern=/^\s*(?:(?:export|default|async|public|private|static|abstract|declare|pub)\s+)*(?:def|class|function\*?|interface|type|enum|const|let|var|struct|fn|func)\s+([\p{L}_$][\p{L}\p{N}_$]*)/u;
  const matches=[];
  for(const [index,line] of text.split(/\r?\n/).entries()) {
    const m=pattern.exec(line);
    if(m)matches.push({name:m[1],path:file,line:index+1,text:line.trim().slice(0,180)});
  }
  return matches;
}
async function operate(root,tool,args) {
  if(!root || await fs.realpath(root)!==root || path.parse(root).root===root)deny();
  const name=args.path||'.';
  if(tool==='list_files')return {items:await walk(root,name,!!args.recursive)};
  if(tool==='glob_files') {
    if(typeof args.pattern!=='string'||args.pattern.length>200||!args.pattern)throw Error('Provide a glob pattern.');
    const pattern=args.pattern.replaceAll('\\','/');
    const files=await walk(root,'.',true);
    return {items:files.filter(f=>path.posix.matchesGlob(f,pattern)),limited:files.length===400};
  }
  if(tool==='code_outline')return {matches:declarations(await read(root,name),name).slice(0,100)};
  if(tool==='find_symbol') {
    if(!args.name||typeof args.name!=='string')throw Error('Provide a symbol name.');
    let bytes=0;
    const matches=[];
    for(const file of await walk(root,'.',true)) {
      let text;
      try{text=await read(root,file);}catch{continue;}
      bytes+=text.length;
      matches.push(...declarations(text,file).filter(m=>m.name===args.name));
      if(bytes>6e6||matches.length>=50)break;
    }
    return {matches:matches.slice(0,50),limited:bytes>6e6||matches.length>=50};
  }
  if(tool==='check_diagnostics'){
    if(!Array.isArray(args.paths)||!args.paths.length||args.paths.length>12)throw Error('Select 1–12 HTML, JS or JSON files.');
    const checks=[];
    for(const file of args.paths){
      const text=await read(root,file);
      if(/\.html?$/i.test(file)){
        checks.push(require('./html-check.cjs')(file,text));
      }else if(/\.json$/i.test(file)){
        try{JSON.parse(text);checks.push({file,ok:true});}catch(e){checks.push({file,ok:false,error:e.message});}
      }else if(/\.[cm]?js$/i.test(file)){
        const result=await execute(root,nodeBinary,['--check',/\.cjs$/i.test(file)?'--input-type=commonjs':'--input-type=module','-'],null,text);
        checks.push({file,ok:result.code===0,error:result.text.slice(0,900)});
      }else checks.push({file,ok:false,error:'Choose an HTML, JS or JSON file.'});
    }
    return {checks};
  }
  if(tool==='git_history'){
    if(name!=='.')await resolveFile(root,name);
    const count=Math.max(1,Math.min(30,Math.trunc(Number(args.count)||10)));
    const result=await execute(root,path.join(process.env.ProgramFiles,'Git','cmd','git.exe'),
      ['--no-optional-locks','--literal-pathspecs','-c','core.fsmonitor=false','log','--no-show-signature','--format=%h %cs %s','-n',String(count),'--',name]);
    if(result.code)throw Error(result.text.slice(0,400));
    return result;
  }
  if(tool==='git_status'||tool==='git_diff') {
    const git=path.join(process.env.ProgramFiles,'Git','cmd','git.exe');
    const files=await walk(root,'.',true);
    if(!files.length)return {text:'No accessible project files.'};
    const paths=files.filter(f=>f.length<=230).slice(0,110);
    if(!paths.length)throw Error('Git paths are too long.');
    const sub=tool==='git_diff'?['diff','--no-ext-diff','--no-textconv']:['status','--short'];
    const result=await execute(root,git,['--no-optional-locks','--literal-pathspecs','-c','core.fsmonitor=false',...sub,'--',...paths]);
    if(result.code)throw Error(result.text.slice(0,400));
    return {...result,filesChecked:paths.length,limited:paths.length<files.length};
  }
  if(tool==='search_files') {
    if(typeof args.query!=='string'||!args.query.trim())throw Error('Provide a search term.');
    const q=args.query.toLowerCase(), matches=[];
    let bytes=0,checked=0;
    const names=await walk(root,name,true);
    for(const file of names) {
      let text;
      try {text=await read(root,file);} catch {continue;}
      checked++;
      bytes+=text.length;
      for(const [i,line] of text.split(/\r?\n/).entries()) {
        const at=line.toLowerCase().indexOf(q);
        if(at>=0)matches.push({path:file,line:i+1,text:line.slice(Math.max(0,at-60),at+180)});
        if(matches.length>=40)break;
      }
      if(bytes>6e6 || matches.length>=40)break;
    }
    return {matches,checked,limited:checked<names.length||names.length===400||matches.length>=40};
  }
  if(tool==='read_file'||tool==='read_files') {
    const asked=tool==='read_files'?args.files:[args];
    if(!Array.isArray(asked)||!asked.length)throw Error('Choose 1–12 files: files must be a non-empty list of {path}.');
    const clamp=(v,lo,hi,fb)=>{const n=Math.trunc(Number(v));return Number.isFinite(n)?Math.max(lo,Math.min(hi,n)):fb;};
    const defLines=clamp(args._defaultLines,400,2000,400);
    const maxLines=clamp(args._maxLines,800,3000,800);
    const maxChars=clamp(args._maxChars,24000,96000,24000);
    const batch=asked.slice(0,12), skipped=asked.slice(12).map(f=>f?.path);
    const files=await Promise.all(batch.map(async f=>{
      let source;
      try{source=await read(root,f?.path);}
      catch(error){
        if(tool==='read_file')throw error;
        return {path:f?.path||'',error:error.message,text:'',totalLines:0,truncated:false};
      }
      const start=Math.max(0,Math.trunc(f.start||1)-1), lines=source.split(/\r?\n/);
      const part=lines.slice(start,start+Math.min(maxLines,Math.max(1,Math.trunc(f.count||defLines)))).join('\n');
      const text=part.slice(0,Math.floor(maxChars/batch.length));
      return {path:f.path,start:start+1,text,totalLines:lines.length,truncated:text.length<part.length||start+text.split('\n').length<lines.length};
    }));
    return skipped.length?{files,skipped,note:'Only 12 files per call. Read the skipped ones next.'}:{files};
  }
  if(tool==='publish_artifact') {
    const content=await read(root,name);
    if(content.length>180000)throw Error('Preview exceeds 180000 characters.');
    return {file:{name,content,project:true}};
  }
  if(tool==='create_file' || tool==='apply_patch') {
    if(!validNewPath(name))deny();
    let before=null,after=args.content;
    if(tool==='apply_patch') {
      before=await read(root,name);
      after=before;
      if(!Array.isArray(args.edits)||!args.edits.length||args.edits.length>24)throw Error('Provide 1–24 edits.');
      for(const edit of args.edits) {
        const old=edit.before;
        if(!old||typeof old!=='string'||typeof edit.after!=='string'||!after.includes(old)||after.indexOf(old)!==after.lastIndexOf(old))
          throw Error('Each edit must match one unique passage. Read the file again.');
        after=after.replace(old,()=>edit.after);
      }
    }
    if(typeof after!=='string'||!after.length||after.length>180000 || after.includes('\0'))throw Error('Expected a text file under 180000 characters.');
    return {proposal:{kind:before===null?'create':'edit',name,before,after}};
  }
  if(tool==='delete_file') {
    await resolveFile(root,name);
    const before=await read(root,name);
    return {proposal:{kind:'delete',name,before,after:null}};
  }
  if(tool==='move_file') {
    const from=args.from, to=args.to;
    if(!validNewPath(from)||!validNewPath(to))deny();
    if(from.replaceAll('\\','/')===to.replaceAll('\\','/'))throw Error('Source and destination paths must differ.');
    await resolveFile(root,from);
    const before=await read(root,from);
    const destFile=await resolveFile(root,to,{create:true});
    let exists=false;
    try{await fs.lstat(destFile);exists=true;}catch(e){if(e.code!=='ENOENT')throw e;}
    if(exists)throw Error('Destination file already exists.');
    return {proposal:{kind:'move',name:to,from,before,after:before}};
  }
  if(tool==='apply_patch_set') {
    if(!Array.isArray(args.files)||!args.files.length||args.files.length>12)throw Error('Provide 1–12 files.');
    const seen=new Set(), entries=[];
    let total=0;
    for(const item of args.files){
      const filePath=item?.path;
      if(!validNewPath(filePath))deny();
      const norm=filePath.replaceAll('\\','/').toLowerCase();
      if(seen.has(norm))throw Error('Duplicate file path in patch set: '+filePath);
      seen.add(norm);
      const before=await read(root,filePath);
      let after=before;
      if(!Array.isArray(item.edits)||!item.edits.length||item.edits.length>24)throw Error('Provide 1–24 edits per file.');
      for(const edit of item.edits){
        const old=edit?.before;
        if(!old||typeof old!=='string'||typeof edit.after!=='string'||!after.includes(old)||after.indexOf(old)!==after.lastIndexOf(old))
          throw Error('Each edit in '+filePath+' must match one unique passage. Read the file again.');
        after=after.replace(old,()=>edit.after);
      }
      if(!after.length||after.length>180000||after.includes('\0'))throw Error('Patched file exceeds 180000 characters: '+filePath);
      total+=after.length;
      if(total>600000)throw Error('Patch set exceeds 600000 characters total.');
      entries.push({name:filePath,before,after});
    }
    return {proposal:{kind:'patch_set',name:entries.length+' files',files:entries}};
  }
  throw Error('Unsupported workspace action.');
}
async function atomicWrite(root,name,content,expectBefore){
  const fresh=expectBefore===null;
  const file=await resolveFile(root,name,{create:fresh});
  if(!fresh && await read(root,name)!==expectBefore)throw Error('The file changed during review. Read it again.');
  if(fresh){
    await fs.writeFile(file,content,{flag:'wx'});
  }else{
    const tmp=path.join(path.dirname(file),'.wizza-'+crypto.randomUUID()+'.tmp');
    await fs.writeFile(tmp,content,{flag:'wx'});
    try{
      if(await read(root,name)!==expectBefore)throw Error('The file changed during review.');
      await fs.rename(tmp,file);
    }catch(e){await fs.unlink(tmp).catch(()=>{});throw e;}
  }
  if(await read(root,name)!==content)throw Error('Saved file did not match the reviewed content.');
  return file;
}
async function commit(root,proposal) {
  if(await fs.realpath(root)!==root)deny();
  if(proposal.kind==='delete'){
    const file=await resolveFile(root,proposal.name);
    if(await read(root,proposal.name)!==proposal.before)throw Error('The file changed during review. Read it again.');
    await fs.unlink(file);
    return {deleted:proposal.name,changes:[{kind:'delete',path:proposal.name,before:proposal.before,after:null,...lineStats(proposal.before,'')}]};
  }
  if(proposal.kind==='move'){
    const fromFile=await resolveFile(root,proposal.from);
    if(await read(root,proposal.from)!==proposal.before)throw Error('The source file changed during review. Read it again.');
    const destFile=await resolveFile(root,proposal.name,{create:true});
    let exists=false;
    try{await fs.lstat(destFile);exists=true;}catch(e){if(e.code!=='ENOENT')throw e;}
    if(exists)throw Error('Destination file already exists.');
    await atomicWrite(root,proposal.name,proposal.before,null);
    await fs.unlink(fromFile);
    return {moved:{from:proposal.from,to:proposal.name},changes:[{kind:'move',path:proposal.name,fromPath:proposal.from,before:proposal.before,after:proposal.before,added:0,removed:0}]};
  }
  if(proposal.kind==='patch_set'){
    for(const entry of proposal.files){
      if(await read(root,entry.name)!==entry.before)throw Error('File changed during review: '+entry.name);
    }
    const applied=[];
    try{
      for(const entry of proposal.files){
        await atomicWrite(root,entry.name,entry.after,entry.before);
        applied.push(entry);
      }
    }catch(err){
      for(const prev of applied.reverse()){
        await atomicWrite(root,prev.name,prev.before,prev.after).catch(()=>{});
      }
      throw err;
    }
    return {
      saved:proposal.files.map(f=>f.name),
      count:proposal.files.length,
      changes:proposal.files.map(f=>({kind:'edit',path:f.name,before:f.before,after:f.after,...lineStats(f.before,f.after)}))
    };
  }
  const {name,before,after}=proposal;
  const fresh=before===null;
  await atomicWrite(root,name,after,before);
  return {
    saved:name,
    characters:after.length,
    changes:[{kind:fresh?'create':'edit',path:name,before,after,...lineStats(before,after)}]
  };
}
async function checkRevertConflict(root,cp){
  if(cp.kind==='create'||cp.kind==='edit'){
    let cur;
    try{cur=await read(root,cp.path);}catch{return true;}
    return sha256(cur)!==cp.afterHash;
  }
  if(cp.kind==='delete'){
    try{
      const file=await resolveFile(root,cp.path,{create:true});
      await fs.lstat(file);
      return true;
    }catch(e){return e.code!=='ENOENT';}
  }
  if(cp.kind==='move'){
    let cur;
    try{cur=await read(root,cp.path);}catch{return true;}
    if(sha256(cur)!==cp.afterHash)return true;
    try{
      const orig=await resolveFile(root,cp.fromPath,{create:true});
      await fs.lstat(orig);
      return true;
    }catch(e){return e.code!=='ENOENT';}
  }
  return true;
}
async function revertEntry(root,cp,force=false){
  if(await fs.realpath(root)!==root)deny();
  if(!force && await checkRevertConflict(root,cp))return {conflict:true,path:cp.path};
  if(cp.kind==='create'){
    try{const file=await resolveFile(root,cp.path);await fs.unlink(file);}catch(e){if(e.code!=='ENOENT')throw e;}
    return {reverted:true,path:cp.path,kind:cp.kind};
  }
  if(cp.kind==='edit'){
    let cur=null;
    try{cur=await read(root,cp.path);}catch{}
    await atomicWrite(root,cp.path,cp.before,cur);
    return {reverted:true,path:cp.path,kind:cp.kind};
  }
  if(cp.kind==='delete'){
    let cur=null;
    try{cur=await read(root,cp.path);}catch{}
    await atomicWrite(root,cp.path,cp.before,cur);
    return {reverted:true,path:cp.path,kind:cp.kind};
  }
  if(cp.kind==='move'){
    let curFrom=null;
    try{curFrom=await read(root,cp.fromPath);}catch{}
    await atomicWrite(root,cp.fromPath,cp.before,curFrom);
    try{const file=await resolveFile(root,cp.path);await fs.unlink(file);}catch(e){if(e.code!=='ENOENT')throw e;}
    return {reverted:true,path:cp.path,fromPath:cp.fromPath,kind:cp.kind};
  }
  throw Error('Unsupported checkpoint kind.');
}
function previewServerShim(token) {
  window.addEventListener('pointerdown', () => { try { window.focus(); } catch {} }, { capture: true, passive: true });
  const emit = (kind, message) => {
    try { parent.postMessage({ __wzPreviewEvent: kind, token, message: String(message || '').slice(0, 320) }, '*'); } catch {}
  };
  window.addEventListener('error', e => emit('error', e.message || e.error || 'Runtime error'));
  window.addEventListener('unhandledrejection', e => emit('error', e.reason?.message || e.reason || 'Unhandled promise rejection'));
  window.addEventListener('securitypolicyviolation', e => emit('csp', 'Blocked ' + (e.effectiveDirective || e.violatedDirective || 'resource') + (e.blockedURI ? ': ' + e.blockedURI : '')));
  window.addEventListener('submit', e => { if (e.target.method !== 'dialog') e.preventDefault(); });
  window.addEventListener('click', e => {
    if (e.defaultPrevented) return;
    const link = e.target.closest?.('a[href],area[href]');
    if (!link) return;
    const href = (link.getAttribute('href') || '').trim();
    if (!href) return;
    if (href.startsWith('#')) {
      e.preventDefault();
      if (href === '#') { scrollTo(0, 0); return; }
      try { document.getElementById(decodeURIComponent(href.slice(1)))?.scrollIntoView(); } catch {}
      return;
    }
    if (/^(?:https?|mailto|tel):/i.test(href) || link.target === '_blank') e.preventDefault();
  });
}
function register({win,app,dialog,ipcMain,trusted,qaFolder,inspector,onPreviewOrigin}) {
  const prefs=path.join(app.getPath('userData'),'workspaces.json');
  const cpFile=path.join(app.getPath('userData'),'checkpoints.json');
  let recent=[],pending,checkpoints=[],previewSrv=null;
  const commands=new Map();
  const jobManager=createJobManager();
  async function stopPreview(){
    const srv=previewSrv;
    previewSrv=null;
    onPreviewOrigin?.('');
    if(srv)await srv.close().catch(()=>{});
  }
  win.once('closed',()=>{
    for(const c of commands.values())c.abort();
    jobManager.killAll();
    void stopPreview();
  });
  const ready=Promise.all([
    fs.readFile(prefs,'utf8').then(t=>{recent=JSON.parse(t);}).catch(()=>{}),
    fs.readFile(cpFile,'utf8').then(t=>{const d=JSON.parse(t);if(Array.isArray(d))checkpoints=d;}).catch(()=>{})
  ]);
  async function saveCheckpoints(){
    while(checkpoints.length>MAX_CHECKPOINTS)checkpoints.shift();
    let raw=JSON.stringify(checkpoints);
    while(raw.length>MAX_CHECKPOINTS_BYTES && checkpoints.length){
      checkpoints.shift();
      raw=JSON.stringify(checkpoints);
    }
    await fs.writeFile(cpFile,raw).catch(()=>{});
  }
  async function recordChanges(projectId,changes){
    if(!Array.isArray(changes)||!changes.length)return [];
    const now=Date.now();
    const added=changes.map(c=>({
      id:'cp_'+crypto.randomUUID(),projectId,path:c.path,fromPath:c.fromPath||null,
      kind:c.kind,before:c.before,afterHash:sha256(c.after),added:c.added||0,removed:c.removed||0,
      ts:now,reverted:false
    }));
    checkpoints.push(...added);
    await saveCheckpoints();
    return added.map(({id,path:p,fromPath,kind,added:a,removed:r,ts})=>({id,path:p,fromPath,kind,added:a,removed:r,ts}));
  }
  ipcMain.handle('project',async(e,action,id,args={})=>{
    if(!trusted(e))return;
    await ready;
    try {
      if(action==='recent')return {recent};
      if(action==='choose') {
        const pick=qaFolder?{filePaths:[qaFolder]}:await dialog.showOpenDialog(win,{title:'Connect workspace',properties:['openDirectory','createDirectory']});
        if(pick.canceled)return {};
        const folder=await fs.realpath(pick.filePaths[0]);
        if(path.parse(folder).root===folder || folder.startsWith('\\\\'))throw Error('Choose a local project folder.');
        const project=recent.find(p=>p.folder===folder)||{id:crypto.randomUUID(),folder};
        recent=[project,...recent.filter(p=>p.id!==project.id)].slice(0,20);
        await fs.writeFile(prefs,JSON.stringify(recent));
        return {project};
      }
      if(action==='preview_stop'){await stopPreview();return {stopped:true};}
      const root=recent.find(p=>p.id===id)?.folder;
      if(!root)throw Error('Reconnect this workspace.');
      if(action==='preview_serve'){
        const {buildPreviewCsp,injectPreviewHead,createProjectStaticServer}=require('./preview-inspect.cjs');
        const allowCdn=args.allowCdn!==false;
        const hasPath=typeof args.path==='string' && args.path.trim().length>0;
        const hasContent=typeof args.content==='string';
        if(!hasPath && !hasContent)throw Error('Provide a project HTML path or draft content.');
        if(!previewSrv || previewSrv.projectId!==id){
          await stopPreview();
          const drafts=new Map();
          const token=crypto.randomUUID();
          const state={projectId:id,allowCdn,drafts,token,url:'',origin:'',close:null};
          const srv=await createProjectStaticServer(root,resolveFile,{
            drafts,
            getCsp:()=>buildPreviewCsp({allowCdn:state.allowCdn,selfOrigin:true}),
            transformHtml:raw=>{
              const meta=(/<meta\b[^>]*charset=/i.test(raw)?'':'<meta charset="utf-8">')
                +(/<meta\b[^>]*name\s*=\s*["']?viewport/i.test(raw)?'':'<meta name="viewport" content="width=device-width,initial-scale=1">');
              return injectPreviewHead(raw,meta+'<script>('+previewServerShim.toString()+')('+JSON.stringify(token)+');</script>');
            }
          });
          state.url=srv.url;
          state.origin=new URL(srv.url).origin;
          state.close=srv.close;
          previewSrv=state;
          onPreviewOrigin?.(state.origin);
        }else{
          previewSrv.allowCdn=allowCdn;
        }
        if(hasPath){
          const rel=args.path.trim().replaceAll('\\','/');
          if(!/\.html?$/i.test(rel))throw Error('Preview server only serves .html or .htm entry files.');
          const file=await resolveFile(root,rel);
          if(!hasContent || await fs.readFile(file,'utf8').catch(()=>null)===args.content){
            const urlPath=rel.split('/').map(encodeURIComponent).join('/');
            return {url:previewSrv.url+'/'+urlPath,origin:previewSrv.origin,token:previewSrv.token};
          }
        }
        if(!hasContent)throw Error('Provide HTML content for draft preview.');
        const baseName=String(args.name||args.path||'draft.html').replace(/[^A-Za-z0-9._-]/g,'-').slice(0,48);
        const key=(baseName.replace(/\.html?$/i,'')||'draft')+'-'+sha256(args.content).slice(0,8)+'.html';
        if(!previewSrv.drafts.has(key) && previewSrv.drafts.size>=8){
          previewSrv.drafts.delete(previewSrv.drafts.keys().next().value);
        }
        previewSrv.drafts.set(key,args.content);
        return {url:previewSrv.url+'/__wizza_draft__/'+encodeURIComponent(key),origin:previewSrv.origin,token:previewSrv.token};
      }
      if(action==='approve') {
        const proposal=pending;
        pending=null;
        if(!proposal || proposal.root!==root || proposal.token!==args.token)throw Error('Review expired.');
        const committed=await commit(root,proposal);
        const cpMeta=await recordChanges(id,committed.changes);
        const {changes:_c,...clean}=committed;
        return {...clean,checkpoints:cpMeta};
      }
      if(action==='revert_checkpoint'){
        const cp=checkpoints.find(c=>c.id===args.checkpointId && c.projectId===id);
        if(!cp)throw Error('Checkpoint not found for this workspace.');
        if(cp.reverted)return {reverted:true,checkpointId:cp.id,path:cp.path,kind:cp.kind};
        const res=await revertEntry(root,cp,args.force===true);
        if(res.conflict)return {conflict:true,path:res.path,error:'File was modified externally since this edit.'};
        cp.reverted=true;
        await saveCheckpoints();
        return {...res,checkpointId:cp.id};
      }
      if(action==='rewind_turn'){
        const ids=Array.isArray(args.checkpointIds)?args.checkpointIds:[];
        const targets=ids.map(cid=>checkpoints.find(c=>c.id===cid && c.projectId===id && !c.reverted)).filter(Boolean).sort((a,b)=>b.ts-a.ts);
        if(!targets.length)return {rewound:true,count:0,checkpointIds:[]};
        if(args.force!==true){
          const conflicts=[];
          for(const cp of targets){
            if(await checkRevertConflict(root,cp))conflicts.push(cp.path);
          }
          if(conflicts.length)return {conflict:true,paths:[...new Set(conflicts)],error:'One or more files were modified externally.'};
        }
        const doneIds=[];
        for(const cp of targets){
          await revertEntry(root,cp,true);
          cp.reverted=true;
          doneIds.push(cp.id);
        }
        await saveCheckpoints();
        return {rewound:true,count:doneIds.length,checkpointIds:doneIds};
      }
      if(action==='list_project_jobs')return jobManager.list(id);
      if(action==='job_status')return jobManager.status(id,args.jobId,args.tailChars);
      if(action==='start_project_job'){
        const {key,command}=args;
        if(typeof command!=='string'||!command.trim())throw Error('Missing argument: command.');
        if(command.length>4000)throw Error('Command too long: '+command.length+' characters, limit 4000. Split it.');
        if(command.includes('\0')||!key)throw Error('Invalid command.');
        const automatic=policy(await dialog.mode?.(),action,args);
        if(!automatic){
          const controller=new AbortController();
          commands.set(key,controller);
          try{
            const answer=await dialog.showMessageBox(win,{title:'PowerShell',buttons:['Decline','Start job'],
              message:'Start this background job?',context:root,detail:command,signal:controller.signal,
              warning:'Runs as your Windows account until stopped or Wizza closes. Can access the network and files outside this folder.'});
            controller.signal.throwIfAborted();
            if(answer.response!==1)throw Error('User declined the background job. Do not repeat.');
          }finally{commands.delete(key);}
        }
        return {...await jobManager.start(id,root,args),automatic};
      }
      if(action==='stop_project_job'){
        const automatic=policy(await dialog.mode?.(),action,args);
        if(!automatic){
          const key=args.key||crypto.randomUUID();
          const controller=new AbortController();
          commands.set(key,controller);
          try{
            const answer=await dialog.showMessageBox(win,{title:'Background job',buttons:['Keep running','Stop job'],
              message:'Stop this background job?',context:root,detail:String(args.jobId||''),signal:controller.signal});
            controller.signal.throwIfAborted();
            if(answer.response!==1)throw Error('User kept the job running.');
          }finally{commands.delete(key);}
        }
        return {...await jobManager.stop(id,args.jobId),automatic};
      }
      if(action==='inspect_preview'){
        const key=args.key||crypto.randomUUID();
        const controller=new AbortController();
        commands.set(key,controller);
        try{
          const automatic=policy(await dialog.mode?.(),action,args);
          if(!automatic){
            const targetDesc=args.url||args.path||'';
            const answer=await dialog.showMessageBox(win,{title:'Preview check',buttons:['Decline','Inspect once'],
              message:'Inspect this page in headless Chromium?',context:root,detail:targetDesc+(args.allowCdn?' (CDN allowlist enabled)':''),signal:controller.signal});
            controller.signal.throwIfAborted();
            if(answer.response!==1)throw Error('User declined preview inspection. Do not repeat.');
          }
          const runInspect=inspector||require('./preview-inspect.cjs').inspectPreview;
          const electron=inspector?{}:require('electron');
          const res=await runInspect(root,args,{signal:controller.signal,resolveFile,BrowserWindow:electron.BrowserWindow,session:electron.session});
          return {...res,automatic};
        }finally{commands.delete(key);}
      }
      if(action==='cancel_command'){commands.get(args.key)?.abort();return {};}
      if(action==='make_directory'){
        if(await fs.realpath(root)!==root||path.parse(root).root===root)deny();
        const parts=typeof args.path==='string'?args.path.split(/[\\/]/):[];
        if(!parts.length||args.path.length>512||parts.some(s=>!s||blocked.test(s)))deny();
        const leaf=parts.pop();
        const parent=await resolveFile(root,parts.join('/')||'.',{directory:true});
        const target=path.join(parent,leaf);
        const automatic=policy(await dialog.mode?.(),action,args);
        if(!automatic){
          const controller=new AbortController(),key=args.key||crypto.randomUUID();
          if(commands.has(key))throw Error('Operation already pending.');
          commands.set(key,controller);
          try{
            const answer=await dialog.showMessageBox(win,{title:'Project folder',message:'Create this folder?',context:root,detail:args.path,buttons:['Decline','Create folder'],signal:controller.signal});
            controller.signal.throwIfAborted();
            if(answer.response!==1)throw Error('User declined folder creation. Do not repeat.');
          }finally{commands.delete(key);}

        }
        if(await fs.realpath(root)!==root||await fs.realpath(parent)!==parent||!within(root,target))deny();
        await fs.mkdir(target);
        return {created:args.path,automatic};
      }
      if(action==='run_command'||action==='run_node_check') {
        const node=action==='run_node_check';
        const {key}=args;
        if(node&&!/\.[cm]?js$/i.test(args.path))deny();
        const script=node?await resolveFile(root,args.path):null;
        const original=node?await read(root,args.path):null;
        const command=node?'node '+JSON.stringify(args.path):args.command;
        if(typeof command!=='string'||!command.trim())throw Error('Missing argument: command.');
        if(command.length>4000)throw Error('Command too long: '+command.length+' characters, limit 4000. Split it.');
        if(command.includes('\0')||!key)throw Error('Invalid command.');
        if(commands.size)throw Error('Another command is still running.');
        const controller=new AbortController();
        commands.set(key,controller);
        try {
          const automatic=policy(await dialog.mode?.(),action,args);
          if(!automatic){
            const answer=await dialog.showMessageBox(win,{title:node?'Node.js':'PowerShell',buttons:['Decline','Run once'],
              message:node?'Run this project check?':'Run this command?',context:root,detail:command,signal:controller.signal,
              warning:'Runs as your Windows account and can access the network and files outside this folder.'});
            if(answer.response!==1)throw Error('User declined the command. Do not repeat.');
          }
          if(await fs.realpath(root)!==root)deny();
          controller.signal.throwIfAborted();
          if(node){
            if(await read(root,args.path)!==original)throw Error('File changed during review.');
            controller.signal.throwIfAborted();
            return {...await execute(root,nodeBinary,['--',script],controller.signal),automatic};
          }
          return {...await execute(root,path.join(system32,'WindowsPowerShell','v1.0','powershell.exe'),['-NoLogo','-NoProfile','-NonInteractive','-Command',command],controller.signal),automatic};
        }finally{commands.delete(key);}
      }
      const result=await operate(root,action,args);
      if(result.proposal) {
        if(policy(await dialog.mode?.(),action,args)){
          const committed=await commit(root,result.proposal);
          const cpMeta=await recordChanges(id,committed.changes);
          const {changes:_c,...clean}=committed;
          return {...clean,checkpoints:cpMeta,automatic:true};
        }
        result.proposal.token=crypto.randomUUID();
        pending={root,...result.proposal};
      }
      return result;
    } catch(error) {
      return {error:error.code==='EEXIST'?'File already exists. Use apply_patch.':error.code?'Workspace operation failed ('+error.code+').':error.message};
    }
  });
}
module.exports={register,operate,commit,revertEntry,checkRevertConflict,createJobManager,sha256,lineStats};
