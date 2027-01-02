'use strict';
const {randomUUID}=require('node:crypto');
const fs=require('node:fs/promises'),path=require('node:path');
const modes=['ask','smart-auto','auto','full-access'];
const fullActions=new Set([
  'make_directory','create_file','apply_patch','apply_patch_set','delete_file','move_file',
  'run_command','run_node_check','start_project_job','stop_project_job','inspect_preview',
  'mcp_connect','mcp_call','search_web','read_web_page'
]);
function policy(mode,action,args={}){
  if(!modes.includes(mode)||mode==='ask')return false;
  if(mode==='full-access')return fullActions.has(action);
  if(action==='make_directory')return true;
  if(action==='create_file')return mode==='auto'||/\.(?:txt|md|csv|tsv)$/i.test(args.path);
  if(action==='apply_patch'||action==='apply_patch_set'||action==='move_file')return mode==='auto';
  if(action==='delete_file'||action==='read_web_page'||action==='start_project_job')return false;
  if(action==='inspect_preview')return Boolean(args.path && !args.url && !args.allowCdn);
  if(action==='stop_project_job')return true;
  // No command prefixes or extra arguments. Everything else needs an explicit decision.
  if(action==='run_command')return /^(?:Get-Date|Get-Location|Get-Host)$/i.test(args.command);
  return false;
}
function register({ipcMain,win,trusted,app,dialog}){
  const file=path.join(app.getPath('userData'),'approval-mode.json');
  let mode='ask',pending;
  const ready=fs.readFile(file,'utf8').then(s=>{
    const saved=JSON.parse(s).mode;
    if(modes.includes(saved))mode=saved;
  }).catch(()=>{});
  ipcMain.handle('approval-mode',async(e,value)=>{
    if(!trusted(e))return;
    await ready;
    if(value!==undefined){
      if(!modes.includes(value)||pending)throw Error('Cannot change approval mode right now.');
      await fs.writeFile(file,JSON.stringify({mode:value}));
      mode=value;
    }
    return mode;
  });
  function finish(allow=false){
    const job=pending;
    if(!job)return;
    pending=null;
    job.signal?.removeEventListener('abort',job.cancel);
    if(!win.isDestroyed()&&!win.webContents.isDestroyed())win.webContents.send('approval-dismiss',job.id);
    job.resolve({response:allow?1:0});
  }
  ipcMain.on('approval-decision',(e,id,allow)=>{
    if(trusted(e)&&pending?.id===id)finish(allow===true);
  });
  win.on('closed',()=>finish());
  win.webContents.on('render-process-gone',()=>finish());
  win.webContents.on('did-start-navigation',(_e,_url,same,main)=>{if(main&&!same)finish();});
  return {
    showOpenDialog:(...args)=>dialog.showOpenDialog(...args),
    mode:async()=>{await ready;return mode;},
    async showMessageBox(_parent,{title,message,detail,buttons,context,warning,signal}){
      await ready;
      if(pending||signal?.aborted||win.isDestroyed())return {response:0};
      return new Promise(resolve=>{
        const id=randomUUID(),cancel=()=>finish();
        pending={id,resolve,signal,cancel};
        signal?.addEventListener('abort',cancel,{once:true});
        win.webContents.send('approval-request',{id,title,message,detail,buttons,context,warning,mode});
      });
    }
  };
}
module.exports={register,policy};