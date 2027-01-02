'use strict';
const {app,BrowserWindow,ipcMain,dialog,net,session,shell,nativeTheme}=require('electron');
const fs=require('node:fs'), path=require('node:path'), readline=require('node:readline');
const {spawn}=require('node:child_process');
const base='http://127.0.0.1:8090/', desk=path.resolve(__dirname,'..'), root=path.resolve(desk,'..');
const qa=process.argv.includes('--check-ui'),dev=qa||process.argv.includes('--dev');
const sidebarCheck=qa&&process.argv.includes('--sidebar-check');
const dialogCheck=qa&&process.argv.includes('--dialog-check');
const profile=dialogCheck?'DialogTest':sidebarCheck?'SidebarTest':qa&&process.argv.includes('--dashboard-check')?'DashboardTest':qa?(process.argv.includes('--harness-check')?'HarnessTest':process.argv.includes('--sampling-check')?'SamplingTest':'FrameTest'):dev?'ElectronPreview':'Electron';
app.setPath('userData',path.join(app.getPath('appData'),'Wizza',profile));
app.setAppUserModelId('Wizza.Desktop.'+profile);
const title=dev?'Wizza Dev Preview · Electron':'Wizza Desktop';
let win,host,info,exiting=false,requested=false,watcher;
const supportsBackdrop=process.platform==='win32' && Number(require('node:os').release().split('.')[2])>=22621;
const overlay=color=>({color,symbolColor:color==='#f6f6f6'?'#212121':'#dedede',height:44});
function applyWindowTheme(theme){
  const light=theme==='light';
  nativeTheme.themeSource=light?'light':'dark';
  let glass=supportsBackdrop && theme==='glass';
  if(supportsBackdrop){
    try{win.setBackgroundMaterial(glass?'acrylic':'none');}
    catch{glass=false;}
  }
  const color=glass?'#00000000':light?'#f6f6f6':'#101010';
  win.setBackgroundColor(color);
  win.setTitleBarOverlay(overlay(color));
}
function front(){
  if(win){if(win.isMinimized())win.restore();win.show();win.focus();}
}
if(!app.requestSingleInstanceLock()){app.quit();}
else {
  app.on('second-instance',front);
  app.whenReady().then(open).catch(fail);
}
function fail(e){
  if(qa && process.argv.includes('--harness-check'))console.error(e.stack||e);
  else if(qa)require('./test.cjs').fail(e);
  else dialog.showErrorBox(title,String(e.message||e));
  host?.stdin.end();app.exit(1);
}
const assets=new Map([['/',path.join(root,'web/index.html')]]);
for(const name of ['app.js','scene.js','attachments.js','chat-render.js','styles.css','inter-latin.woff2','wizza.svg','favicon.svg','flux.png','ascii_art.js'])
  assets.set('/wizza-assets/'+name,path.join(root,'web',name));
for(const name of ['desktop.js','desktop.css']) assets.set('/'+name,path.join(desk,name));
for(const name of ['frame.js','frame.css','models.js','models.css','harness.js','workspace.js','workspace.css','tools-ui.js','tools-ui.css','preferences.js','preferences.css','integrations.js','integrations.css','motion.css','motion.js','dashboard.css','dashboard-data.js','dashboard.js','sidebar.css','sidebar.js'])assets.set('/'+name,path.join(__dirname,name));
const mime={'.js':'application/javascript','.css':'text/css','.html':'text/html','.woff2':'font/woff2','.svg':'image/svg+xml','.png':'image/png'};
function substitute(src,word,withText){
  if(!src.includes(word))throw Error('Incompatible Wizza Studio adapter: '+word);
  return src.replace(word,()=>withText);
}
function readAsset(route,file){
  if(route==='/')return fs.readFileSync(file,'utf8')
    .replace('<button class="nav-tab" data-view="xray"', '<button class="nav-tab" data-view="dashboard" id="dashboardTab"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><rect x="3" y="3" width="7" height="10" rx="1.5"/><rect x="14" y="3" width="7" height="6" rx="1.5"/><rect x="3" y="17" width="7" height="4" rx="1.5"/><rect x="14" y="13" width="7" height="8" rx="1.5"/></svg>Dashboard</button>$&')
    .replace('<section class="view-pane active empty" id="view-chat">','<section class="view-pane" id="view-dashboard" aria-label="Dashboard"></section>$&')
    .replace('<button class="nav-tab" data-view="xray"', '<button class="nav-tab" data-view="models" id="modelsTab"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linejoin="round"><path d="m12 2 10 5-10 5L2 7zM2 12l10 5 10-5M2 17l10 5 10-5"/></svg>Models</button>$&')
    .replace('<section class="view-pane active empty" id="view-chat">','<section class="view-pane" id="view-models" aria-label="Models"></section>$&')
    .replace('<div class="bottom"><button data-settings','<div class="bottom"><button id="preferencesTab" class="nav-tab" data-view="preferences"')
    .replace('<section class="view-pane active empty" id="view-chat">','<section class="view-pane" id="view-preferences" aria-label="Settings"></section>$&')
    .replace('</head>',
    '<link rel="stylesheet" href="/desktop.css"><link rel="stylesheet" href="/frame.css"><script defer src="/desktop.js"></script><link rel="stylesheet" href="/models.css"><script defer src="/frame.js"></script><script defer src="/models.js"></script><link rel="stylesheet" href="/workspace.css"><script defer src="/harness.js"></script><link rel="stylesheet" href="/tools-ui.css"><script defer src="/tools-ui.js"></script><script defer src="/workspace.js"></script><link rel="stylesheet" href="/preferences.css"><script defer src="/preferences.js"></script><link rel="stylesheet" href="/integrations.css"><script defer src="/integrations.js"></script><link rel="stylesheet" href="/dashboard.css"><script defer src="/dashboard-data.js"></script><script defer src="/dashboard.js"></script><link rel="stylesheet" href="/sidebar.css"><script defer src="/sidebar.js"></script><link rel="stylesheet" href="/motion.css"><script defer src="/motion.js"></script></head>');
  if(route==='/desktop.js')return substitute(fs.readFileSync(file,'utf8'),'window.chrome.webview','window.wizzaHost');
  if(route==='/wizza-assets/attachments.js')return substitute(fs.readFileSync(file,'utf8'),'async function add(selection) {',
    'async function add(selection) { if(local() && !await window.desktopFiles(selection)) return;');
  if(route!=='/wizza-assets/app.js')return fs.readFileSync(file);
  let text=fs.readFileSync(file,'utf8').replace('Chats saved in this browser','Chats saved in Wizza Desktop');
  text=substitute(text,'const files = attachments.take();',
    'if (isLocalWizzaBase(state.settings.baseUrl) && !window.desktopGate(overrideText,sendPrompt)) return; const files = attachments.take();');
  // Desktop accounting runs once per final response, outside the token rendering loop.
  text=substitute(text,'let usage = null;', 'let usage = null; const desktopUsage = {rounds:[]};');
  text=substitute(text,'let finishReason = null;', 'let finishReason = null; desktopUsage.rounds.push(null);');
  text=substitute(text,'usage = pkt.usage;', `usage = pkt.usage;
    desktopUsage.rounds[desktopUsage.rounds.length-1] = usage;
    desktopUsage.model = pkt.model || desktopUsage.model;`);
  text=substitute(text,'run?.finish(outcome);',
    'run?.finish(outcome); window.wizzaUsage?.record(sess.id,asstMsg,desktopUsage,localNative ? state.telemetry?.model || model : model,localNative);');
  return substitute(text,'initLayerMatrix();',fs.readFileSync(path.join(__dirname,'adapter.js'),'utf8')+'\ninitLayerMatrix();');
}
async function serve(request){
  const u=new URL(request.url);
  if(u.origin===base.slice(0,-1)){
    const f=assets.get(u.pathname);
    if(f){
      try{return new Response(readAsset(u.pathname,f),{headers:{'Content-Type':mime[path.extname(f)],'Cache-Control':'no-store','X-Content-Type-Options':'nosniff'}});}
      catch(e){return new Response(e.message,{status:500});}
    }
    if(info?.status!=='online')return Response.json({error:'Engine offline'},{status:503});
  }
  return net.fetch(request,{bypassCustomProtocolHandlers:true});
}
function controller(){
  const env={...process.env,PYTHONUTF8:'1',WIZZA_COLOR:'0',WIZZA_RTX_PROFILE:process.env.WIZZA_RTX_PROFILE||'micro'};
  delete env.PYTHONHOME;delete env.PYTHONPATH;
  const k=Object.keys(env).find(v=>v.toLowerCase()==='path')||'Path';
  env[k]=path.join(root,'bin')+';'+env[k];
  host=spawn(path.join(root,'python/python.exe'),['-B','-u','-X','utf8',path.join(desk,'host.py')],{cwd:root,env,windowsHide:true});
  host.on('error',fail);
  host.stdin.on('error',e=>{if(!exiting)console.error(e.message);});
  host.stderr.on('data',buf=>fs.appendFile(path.join(root,'logs/desktop-electron.log'),buf,()=>{}));
  readline.createInterface({input:host.stdout}).on('line',line=>{
    let next;
    try{next=JSON.parse(line);}catch{return;}
    if(!Array.isArray(next.models))return;
    // For UI-only tests, expose model choices without taking ownership of a live engine.
    if(qa&&!process.argv.includes('--chat-check')&&next.status==='online'){
      next.status='offline';next.live='';next.owned=false;
    }
    info=next;requested=false;
    if(!exiting&&!win.isDestroyed())win.webContents.send('state',info);
  });
  host.on('exit',()=>{if(!exiting)fail(new Error('Controller stopped. Check logs/desktop-electron.log.'));});
}
function enableReload(){
  const files=[...assets.values(),path.join(__dirname,'adapter.js')];
  const stamp=f=>fs.statSync(f,{throwIfNoEntry:false})?.mtimeMs;
  const stamps=new Map(files.map(f=>[f,stamp(f)]));
  let pending=false,checking=false;
  watcher=setInterval(async()=>{
    if(checking||exiting||win.webContents.isLoading())return;
    checking=true;
    try{
      let css=false;
      for(const f of files){
        const t=stamp(f);
        if(!t||t===stamps.get(f))continue;
        stamps.set(f,t);
        if(f.endsWith('.css'))css=true;else pending=true;
      }
      if(css)win.webContents.send('styles');
      if(pending && await win.webContents.executeJavaScript("!window.wizzaUI?.streaming()&&!document.querySelector('#chatInput')?.value&&!document.querySelector('#fileTray')?.childElementCount&&!document.querySelector('dialog[open],:popover-open,#deskPower:disabled:not([data-state=external])')")){
        pending=false;win.webContents.reloadIgnoringCache();
      }
    }catch(e){if(!exiting)console.error(e.message);}finally{checking=false;}
  },500);
}
async function open(){
  session.defaultSession.protocol.handle('http',serve);
  session.defaultSession.setPermissionRequestHandler((_w,p,done)=>done(p==='clipboard-sanitized-write'||p==='pointerLock'||p==='fullscreen'));
  let activePreviewOrigin='';
  win=new BrowserWindow({width:1360,height:900,minWidth:800,minHeight:570,show:false,title,
    icon:path.join(desk,'Wizza.ico'),backgroundColor:'#101010',titleBarStyle:'hidden',titleBarOverlay:overlay('#101010'),
    webPreferences:{preload:path.join(__dirname,'preload.cjs'),sandbox:true,nodeIntegration:false,contextIsolation:true,devTools:dev}});
  win.setMenu(null);
  win.on('page-title-updated',e=>e.preventDefault());
  win.webContents.on('will-navigate',(e,url)=>{if(url!==base)e.preventDefault();});
  // The artifact frame may run scripts in srcdoc or the active ephemeral preview server origin.
  win.webContents.on('will-frame-navigate',event=>{
    if(event.isMainFrame)return;
    if(['about:srcdoc','about:blank'].includes(event.url))return;
    if(activePreviewOrigin && event.url.startsWith(activePreviewOrigin+'/'))return;
    event.preventDefault();
  });
  win.webContents.setWindowOpenHandler(({url})=>{
    if(!qa && /^https?:\/\//i.test(url))shell.openExternal(url);
    return {action:'deny'};
  });
  win.webContents.on('before-input-event',(e,key)=>{
    if(dev&&key.type==='keyDown'&&key.key==='F12'){e.preventDefault();win.webContents.toggleDevTools();}
    if(dev&&key.type==='keyDown'&&key.key==='F5'){e.preventDefault();win.webContents.reloadIgnoringCache();}
  });
  function trusted(e){return e.senderFrame===win.webContents.mainFrame && e.senderFrame.url===base;}
  const approvals=require('./approvals.cjs').register({ipcMain,win,trusted,app,dialog});
  require('./web-search.cjs').register({ipcMain,win,trusted,dialog:approvals});
  require('./project.cjs').register({win,app,dialog:approvals,ipcMain,trusted,
    onPreviewOrigin:origin=>{activePreviewOrigin=origin||'';},
    qaFolder:qa && (sidebarCheck||process.argv.includes('--harness-check')) ? path.join(app.getPath('userData'),'test-project') : null});
  const {adapters,gateway}=require('./lan.cjs');
  const {clipboard,safeStorage}=require('electron');
  const closeMcp=require('./mcp.cjs').register({app,win,ipcMain,trusted,safeStorage,dialog:approvals});
  const keyFile=path.join(app.getPath('userData'),'lan-key.bin');
  const interfaces=qa?()=>[{name:'Ethernet',ip:'127.0.0.1'},{name:'Wi-Fi',ip:'127.0.0.2'},{name:'Virtual Ethernet (Development)',ip:'127.0.0.3'}]:adapters;
  let server=null,sharing=false;
  function stopSharing(){
    server?.close();
    server?.closeAllConnections();
    server=null;
  }
  function lanState(error=''){
    const active=server?.address();
    return {addresses:interfaces(),url:active?'http://'+active.address+':'+active.port+'/v1':'',
      saved:fs.existsSync(keyFile),error};
  }
  ipcMain.handle('lan',async(e,action,ip,input)=>{
    if(!trusted(e)||exiting)return;
    if(sharing)return lanState('Please wait for the current change.');
    sharing=true;
    try{
      if(action==='stop')stopSharing();
      if(action==='copyKey'||action==='start'){
        const key=input||(await safeStorage.decryptStringAsync(fs.readFileSync(keyFile))).result;
        if(typeof key!=='string'||!/^[!-~]{24,256}$/.test(key))return lanState('Use 24–256 printable ASCII characters without spaces.');
        if(action==='copyKey')clipboard.writeText(key);
        else{
          if(server||!interfaces().some(x=>x.ip===ip))return lanState('Choose an available private IPv4 address.');
          const encrypted=input?await safeStorage.encryptStringAsync(key):null;
          if(exiting)return;
          const next=gateway(key,()=>info?.status==='online');
          server=next;
          await new Promise((resolve,reject)=>{
            next.once('error',reject);
            next.listen(qa?0:8091,ip,resolve);
          });
          if(encrypted)fs.writeFileSync(keyFile,encrypted);
        }
      }
      return lanState();
    }catch(err){
      if(action==='start')stopSharing();
      return lanState(err.code==='EADDRINUSE'?'Port 8091 is busy.': 'Unable to use this address or saved key. Generate a new key and retry.');
    }finally{sharing=false;}
  });
  ipcMain.on('theme',(e,key)=>{if(trusted(e))applyWindowTheme(key);});
  const library=require('./model-library.cjs').modelLibrary({
    win,root,app,dialog,net,ipcMain,trusted,current:()=>info,
    scan:()=>{if(!exiting)host.stdin.write(JSON.stringify({action:'scan',linked:library.linked()})+'\n');}
  });
  ipcMain.on('control',(e,msg)=>{
    if(dialogCheck||!trusted(e)||!['init','scan','select','start','stop'].includes(msg?.action))return;
    if(qa&&!['init','scan'].includes(msg.action)&&!process.argv.includes('--chat-check')){
      // Keep preview tests local to the QA renderer even if another instance is serving.
      if(msg.action==='select'&&info?.models[msg.index]?.key===msg.key){
        info={...info,index:msg.index};
        win.webContents.send('state',info);
      }
      return;
    }
    const line=JSON.stringify(['init','scan'].includes(msg.action)?{action:msg.action,linked:library.linked()}:msg);
    if(line.length>2048||exiting)return;
    if(msg.action==='start')requested=true;
    host.stdin.write(line+'\n');
  });
  // Keep the host and all in-flight work alive until the user explicitly agrees.
  let askingToQuit=false,closeApproved=false;
  async function confirmExit(){
    if(askingToQuit)return;
    askingToQuit=true;
    try{
      let approved;
      try{
        approved=await win.webContents.executeJavaScript("window.wizzaConfirm?.('quit')");
      }catch{ /* Renderer unavailable. Use a native prompt only for recovery. */ }
      if(win.isDestroyed()||exiting)return;
      if(typeof approved!=='boolean'){
        const result=await dialog.showMessageBox(win,{type:'question',title,message:'Close Wizza and stop this engine?',detail:'Active requests to this engine will end.',buttons:['Keep open','Close'],defaultId:0,cancelId:0});
        approved=result.response===1;
      }
      if(approved&&!win.isDestroyed()){
        closeApproved=true;
        win.close();
      }
    }finally{askingToQuit=false;}
  }
  win.on('close',e=>{
    if(!exiting&&!closeApproved && (dialogCheck||(!qa&&(info?.owned||requested)))){
      e.preventDefault();
      confirmExit().catch(err=>console.error(err.message));
      return;
    }
    closeMcp();library.close();stopSharing();exiting=true;clearInterval(watcher);host?.stdin.end();
  });
  if(qa)win.webContents.on('console-message',details=>{
    if(details.level==='error')console.error(details.message,details.sourceId,details.lineNumber);
  });
  if(dialogCheck){
    await require('./dialog-check.cjs').run(win,base);
    return;
  }
  controller();
  await win.loadURL(base);
  if(dev&&!qa)enableReload();
  if(qa)await require(process.argv.includes('--harness-check')?'./harness-test.cjs':'./test.cjs').run(win);
  else front();
}
