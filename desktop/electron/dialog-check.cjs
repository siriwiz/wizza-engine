'use strict';
const {app,ipcMain}=require('electron');
const fs=require('node:fs'),path=require('node:path');
const out=path.resolve(__dirname,'../build'),file=path.join(out,'dialog-check.txt');
exports.run=async(win,base)=>{
  if(path.basename(app.getPath('userData'))!=='DialogTest')throw Error('Isolated QA profile required');
  fs.mkdirSync(out,{recursive:true});
  fs.writeFileSync(file,'Electron '+process.versions.electron+' • isolated renderer, simulated engine\n');
  const note=line=>fs.appendFileSync(file,line+'\n');
  const wc=win.webContents;
  wc.setBackgroundThrottling(false);
  const js=s=>wc.executeJavaScript(s);
  const wait=n=>new Promise(r=>setTimeout(r,n));
  const click=s=>js('document.querySelector('+JSON.stringify(s)+').click()');
  async function until(expr){
    for(let i=0;i<100;i++){if(await js(expr))return;await wait(45);}
    throw Error('Timeout '+expr);
  }
  function assert(value,label){
    if(!value)throw Error(label);
    note('OK '+label);
  }
  async function check(expr){assert(await js(expr),expr);}
  async function shot(name){
    await wc.capturePage();await wait(360);
    await js('document.getAnimations().filter(a=>a instanceof CSSTransition).forEach(a=>a.finish())');
    await wc.capturePage();await wait(150);
    const rect=await js("(()=>{const r=document.querySelector('#desk-confirm').getBoundingClientRect();return {x:Math.floor(r.x)-40,y:Math.floor(r.y)-40,width:Math.ceil(r.width)+80,height:Math.ceil(r.height)+80}})()");
    fs.writeFileSync(path.join(out,'dialog-'+name+'.png'),(await wc.capturePage(rect)).toPNG());
    if(name==='delete')fs.writeFileSync(path.join(out,'dialog-full.png'),(await wc.capturePage()).toPNG());
  }
  const opened=kind=>check("document.querySelector('#desk-confirm[open]')?.dataset.kind==='"+kind+"' && document.activeElement.id==='dc-cancel'");
  const closed=()=>until("!document.querySelector('#desk-confirm')");
  const dismiss=async(id='cancel')=>{await click('#dc-'+id);await closed();};
  const models=['Qwen4 35B A3B · IQ4_XS','Flash Next · Q4_K_M'].map((label,i)=>({label,key:'qa'+i,size:17,file:'model'+i+'.gguf',folder:'QA'}));
  const send=(status='online',owned=true,index=0)=>wc.send('state',{models,status,index,owned,live:status==='online'?models[index].label:''});
  const commands=[];
  ipcMain.on('control',(e,msg)=>{
    if(e.sender!==wc)return;
    if(msg.action==='init')send();
    if(['stop','start'].includes(msg.action))commands.push(msg);
  });
  try{
    await win.loadURL(base);
    await js('('+function(){
      localStorage.setItem('wizza_theme','dark');
      const sessions=['Dashboard layout','Review CUDA kernels'].map((title,i)=>({title,id:'qa'+i,updatedAt:Date.now()-i*30000,
        messages:[{id:'m'+i,role:'user',content:title,ts:Date.now()}]}));
      localStorage.setItem('wizza_studio_v1',JSON.stringify({sessions,activeSessionId:'qa0'}));
    }.toString()+')()');
    const loaded=new Promise(r=>wc.once('did-finish-load',r));
    win.reload();await loaded;
    await until("document.querySelector('#deskPower')?.dataset.state==='on' && document.querySelector('.session-del')");
    await js("window.confirm=()=>{throw Error('Native confirmation called')};void 0");
    await click('.session-item.active .session-del');await opened('deleteChat');
    await check("document.querySelector('#dc-subject').textContent==='Dashboard layout'");
    await shot('delete');
    await click('#deskPower');
    await check("document.querySelectorAll('#desk-confirm').length===1 && document.querySelector('#desk-confirm').dataset.kind==='deleteChat'");
    wc.sendInputEvent({type:'keyDown',keyCode:'Enter'});
    wc.sendInputEvent({type:'char',keyCode:'\r'});
    wc.sendInputEvent({type:'keyUp',keyCode:'Enter'});
    await closed();
    await check("document.querySelectorAll('.session-item').length===2");
    await click('.session-item.active .session-del');
    for(const type of ['mouseDown','mouseUp'])wc.sendInputEvent({type,x:120,y:150,button:'left',clickCount:1});
    await closed();
    await check("window.wizzaUI.session().id==='qa0' && document.querySelectorAll('.session-item').length===2");
    await click('.act-delete-msg');await opened('deleteMessage');
    await dismiss('close');
    await check("window.wizzaUI.session().messages.length===1");
    await click('#btnClearChat');await opened('clearChat');
    await shot('clear');
    await dismiss('accept');
    await check("window.wizzaUI.session().id==='qa0' && !window.wizzaUI.session().messages.length");
    await click('.session-title');await click('.act-delete-msg');
    await dismiss('accept');await check("window.wizzaUI.session().messages.length===0");
    await click('#deskPower');await opened('stopEngine');await shot('stop');
    await check("document.querySelector('#dc-subject').textContent.includes('Qwen4')");
    wc.sendInputEvent({type:'keyDown',keyCode:'Escape'});
    wc.sendInputEvent({type:'keyUp',keyCode:'Escape'});
    await closed();
    assert(!commands.length,'Escape does not stop engine');
    await click('#deskPower');send('online',false);
    await until("document.querySelector('#deskPower').disabled");
    await dismiss('accept');
    assert(!commands.length,'Changed owner prevents stale stop');
    send();await until("!document.querySelector('#deskPower').disabled");
    await click('[data-appearance=light]');await click('#deskPower');await shot('light');
    await dismiss('accept');await wait(80);
    assert(commands.length===1&&commands[0].action==='stop','Exactly one stop sent after confirmation');
    send();await until("!document.querySelector('#deskPower').disabled");
    await click('[data-appearance=glass]');await click('#localLibrary');
    await click('#listLocal .entry:nth-child(2)');await opened('switchModel');
    await check("document.querySelector('#dc-subject').textContent.includes('Flash Next')");
    await shot('switch');await dismiss();
    assert(commands.length===1,'Cancel preserves current model');
    await click('#listLocal .entry:nth-child(2)');await dismiss('accept');await wait(80);
    assert(commands.length===2&&commands.at(-1).action==='stop','Switch waits for shutdown');
    send('offline',false);await wait(180);
    assert(commands.length===3&&commands[2].action==='start'&&commands[2].key==='qa1','Switch starts correct target');
    send('online',true,1);
    await click('[data-appearance=dark]');
    win.setSize(820,590);
    await js("void window.wizzaConfirm('deleteChat','<b>ทดสอบ</b> '+'LongName'.repeat(80))");
    await check("!document.querySelector('#dc-subject b') && document.querySelector('#desk-confirm').scrollWidth<=document.querySelector('#desk-confirm').clientWidth");
    await dismiss();
    win.close();win.close();
    await until("document.querySelector('#desk-confirm[open]')");
    await opened('quit');await shot('quit');await dismiss();await wait(90);
    assert(!win.isDestroyed(),'Keep open leaves app running');
    win.close();await until("document.querySelector('#desk-confirm[open]')");
    win.once('closed',()=>{note('OK Confirm closes app');note('PASS');});
    await click('#dc-accept');
  }catch(e){note(e.stack||String(e));app.exit(1);}
};
