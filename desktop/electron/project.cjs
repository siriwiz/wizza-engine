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
const {execFile}=require('node:child_process');
const {policy}=require('./approvals.cjs');
const nodeBinary=path.join(process.env.ProgramFiles||'C:\\Program Files','nodejs','node.exe');
const system32=path.join(process.env.SystemRoot||'C:\\Windows','System32');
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
    const batch=asked.slice(0,12), skipped=asked.slice(12).map(f=>f.path);
    const files=await Promise.all(batch.map(async f=>{
      let source;
      try{source=await read(root,f.path);}
      catch(error){
        if(tool==='read_file')throw error;
        return {path:f.path,error:error.message,text:'',totalLines:0,truncated:false};
      }
      const start=Math.max(0,Math.trunc(f.start||1)-1), lines=source.split(/\r?\n/);
      const part=lines.slice(start,start+Math.min(3000,Math.max(1,Math.trunc(f.count||2000)))).join('\n');
      const text=part.slice(0,Math.floor(96000/batch.length));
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
    if(typeof name!=='string'||name.split(/[\\/]/).some(p=>!p||blocked.test(p))||!allowed.test(name)||name.length>512)deny();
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
    return {proposal:{name,before,after}};
  }
  throw Error('Unsupported workspace action.');
}
async function commit(root,{name,before,after}) {
  if(await fs.realpath(root)!==root)deny();
  const fresh=before===null;
  const file=await resolveFile(root,name,{create:fresh});
  if(!fresh && await read(root,name)!==before)throw Error('The file changed during review. Read it again.');
  if(fresh)await fs.writeFile(file,after,{flag:'wx'});
  else {
    const tmp=path.join(path.dirname(file),'.wizza-'+crypto.randomUUID()+'.tmp');
    await fs.writeFile(tmp,after,{flag:'wx'});
    try {
      if(await read(root,name)!==before)throw Error('The file changed during review.');
      await fs.rename(tmp,file);
    } catch(e) {await fs.unlink(tmp).catch(()=>{});throw e;}
  }
  if(await read(root,name)!==after)throw Error('Saved file did not match the reviewed content.');
  return {saved:name,characters:after.length};
}
function register({win,app,dialog,ipcMain,trusted,qaFolder}) {
  const prefs=path.join(app.getPath('userData'),'workspaces.json');
  let recent=[],pending;
  const commands=new Map();
  win.once('closed',()=>{for(const c of commands.values())c.abort();});
  const ready=fs.readFile(prefs,'utf8').then(t=>{recent=JSON.parse(t);}).catch(()=>{});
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
      const root=recent.find(p=>p.id===id)?.folder;
      if(!root)throw Error('Reconnect this workspace.');
      if(action==='approve') {
        const proposal=pending;
        pending=null;
        if(!proposal || proposal.root!==root || proposal.token!==args.token)throw Error('Review expired.');
        return await commit(root,proposal);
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
        if(policy(await dialog.mode?.(),action,args))return {...await commit(root,result.proposal),automatic:true};
        result.proposal.token=crypto.randomUUID();
        pending={root,...result.proposal};
      }
      return result;
    } catch(error) {
      return {error:error.code==='EEXIST'?'File already exists. Use apply_patch.':error.code?'Workspace operation failed ('+error.code+').':error.message};
    }
  });
}
module.exports={register,operate,commit};
