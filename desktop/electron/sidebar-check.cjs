'use strict';
const {app}=require('electron');
const path=require('node:path'),fs=require('node:fs');
exports.run=async(win,note)=>{
  const wc=win.webContents;
  if(path.basename(app.getPath('userData'))!=='SidebarTest')throw Error('Requires isolated SidebarTest profile');
  const js=src=>wc.executeJavaScript(src);
  const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
  const click=selector=>js("document.querySelector("+JSON.stringify(selector)+").click()");
  async function check(code){
    if(!await js(code))throw Error('Failed '+code);
    note('OK '+code.slice(0,100));
  }
  async function until(code){
    for(let n=0;n<60;n++){if(await js(code))return;await wait(80);}
    throw Error('Timeout '+code);
  }
  async function shot(name){
    await wc.capturePage();await wait(350);
    await js('document.getAnimations().filter(a=>a.effect.getTiming().iterations!==Infinity).forEach(a=>a.finish())');
    await wc.capturePage();await wait(210);
    fs.writeFileSync(path.resolve(__dirname,'../build/sidebar-'+name+'.png'),(await wc.capturePage()).toPNG());
  }
  async function reload(){
    const loaded=new Promise(r=>wc.once('did-finish-load',r));
    win.reload();await loaded;
    await until("document.querySelector('#ws-find') && document.querySelector('#listLocal')?.children.length>0");
  }
  fs.mkdirSync(path.join(app.getPath('userData'),'test-project'),{recursive:true});
  await js('('+function(){
    const sessions=[];
    const examples=[
      ['Wizza Engine',['Dashboard layout','ปรับโทนสีหน้าแชต','Review CUDA kernels','Build a focus timer','Usage by model','Local inference','API examples']],
      ['Design Lab',['Landing page interactions','วางแผนงานออกแบบ']],
      ['', ['Summarize my notes','Weekend ideas']]
    ];
    for (const [folder,titles] of examples)for(const title of titles){
      const i=sessions.length,ts=Date.now()-[4,54,120,280,1440,1500,2000,2900,7100,9950,90500][i]*60000;
      sessions.push({id:'s'+i,title,updatedAt:ts,createdAt:ts,
        ...(folder?{project:{folder:'F:/Samples/'+folder,id:folder}}:{}),
        messages:[{role:'user',id:'u'+i,ts,content:title}]});
    }
    localStorage.setItem('wizza_studio_v1',JSON.stringify({sessions,activeSessionId:'s0'}));
    localStorage.setItem('wizza_theme','dark');
    localStorage.removeItem('wizza.workspaces.sort');
  }.toString()+')()');
  await reload();
  await check("!document.querySelector('#sidebar .cap') && document.querySelector('#ws-title').textContent==='Workspaces'");
  await check("['#sidebar nav','#sidebar .bottom'].every(s=>getComputedStyle(document.querySelector(s)).borderBlockEndWidth==='0px'&&getComputedStyle(document.querySelector(s)).borderBlockStartWidth==='0px')");
  await check("document.querySelectorAll('.ws-group').length===3 && document.querySelectorAll('.ws-group:first-child .session-item').length===5");
  await check("document.querySelector('.ws-label').textContent==='Wizza Engine' && document.querySelector('.ws-count').textContent==='(7)'");
  await check("document.querySelector('.ws-more').textContent==='Show 2 more sessions' && document.querySelector('.active time').textContent==='4m'");
  await shot('dark');
  await click('#frameSidebar');
  await until("!document.querySelector('#sessionStrip').hidden");
  await check("document.querySelectorAll('.st-tab').length===3 && document.querySelector('.st-active').dataset.id==='s0'");
  await shot('tabs');
  await check("document.querySelector('.dragSpace').offsetWidth>=64 && document.querySelector('#windowBar').scrollWidth<=document.querySelector('#windowBar').clientWidth");
  await js("(()=>{const input=document.querySelector('#chatInput');input.value='ร่างแรก';input.dispatchEvent(new Event('input'))})()");
  await click('.st-tab:nth-child(2) .st-open');
  await check("window.wizzaUI.session().id==='s1' && document.querySelector('.st-active').dataset.id==='s1'");
  await click('#frameBack');
  await check("window.wizzaUI.session().id==='s0' && document.querySelector('#chatInput').value==='ร่างแรก'");
  await click('#tabSearch');await shot('tab-search');
  await check("document.querySelector('#tabPicker').getBoundingClientRect().top>=35 && document.querySelector('#tabPicker').getBoundingClientRect().left>=0");
  await js("(()=>{const t=document.querySelector('#tabPicker input');t.value='ออกแบบ';t.dispatchEvent(new Event('input'))})()");
  await check("document.querySelectorAll('#tabResults button').length===1");
  await click('#tabResults button');
  await check("document.querySelector('.st-active').dataset.id==='s8' && window.wizzaUI.session().id==='s8'");
  await click('[data-appearance=light]');await shot('tabs-light');
  await click('#tabNewChat');
  await check("!window.wizzaUI.session().messages.length && document.activeElement.id==='chatInput' && document.querySelector('.st-active').dataset.id===window.wizzaUI.session().id");
  await click('#tabNewChat');await check("document.querySelectorAll('.st-tab').length===5");
  await js("(()=>{const t=document.querySelector('#chatInput');t.value='ข้อความร่าง';t.dispatchEvent(new Event('input'))})()");
  await click('[data-appearance=glass]');
  win.setSize(820,630);await wait(400);
  await click('#tabNewChat');await shot('tabs-small');
  await check("document.querySelector('.st-active').getBoundingClientRect().right<=document.querySelector('#sessionTabs').getBoundingClientRect().right+1");
  await check("document.querySelector('.dragSpace').offsetWidth>=64 && document.querySelector('#windowBar').scrollWidth<=document.querySelector('#windowBar').clientWidth");
  await check("Array.from(document.querySelectorAll('.st-tab')).every(t=>{const r=t.getBoundingClientRect(),p=t.parentNode.getBoundingClientRect();return r.right<=p.left+1||r.left>=p.left-1})");
  await click('.st-active .st-close');
  await check("document.querySelector('#chatInput').value==='ข้อความร่าง'");
  await click('.st-active .st-close');
  await check("window.wizzaUI.session().id==='s8' && !document.querySelector('dialog[open]')");
  await click('#tabSearch');
  await check("Array.from(document.querySelectorAll('#tabResults button')).some(b=>b.textContent.includes('ข้อความร่าง'))");
  await click('#tabSearch');
  await click('#frameSidebar');await check("document.querySelector('#sessionStrip').hidden");
  win.setSize(1360,900);await wait(350);await click('[data-appearance=dark]');
  await click('.session-item .session-title');
  await js("(()=>{window.wizzaUI.go({view:'chat',id:'s0'});const t=document.querySelector('#chatInput');t.value='';t.dispatchEvent(new Event('input'))})()");
  await reload();

  await click('.ws-more');
  await check("document.querySelectorAll('.ws-group:first-child .session-item').length===7");
  await click('.ws-more');
  await click('.ws-folder');
  await check("document.querySelector('.ws-chats').hidden");
  await click('#ws-find');
  await js("(()=>{const input=document.querySelector('#sessionSearch');input.value='ออกแบบ';input.dispatchEvent(new Event('input'))})()");
  await check("document.querySelectorAll('.ws-group').length===1 && document.querySelector('.ws-label').textContent==='Design Lab'");
  await shot('search');
  await click('#ws-find');
  await click('#ws-sort');await shot('sort');
  await click('[data-order=name]');
  await check("document.querySelector('.ws-label').textContent==='Design Lab'");
  await click('#ws-sort');await click('[data-order=recent]');
  await js("(()=>{const t=document.querySelector('#chatInput');t.value='ร่างข้อความ';t.dispatchEvent(new Event('input'))})()");
  await click('.ws-group:nth-child(2) .session-title');
  await check("window.wizzaUI.session().id==='s7' && document.querySelector('#wz-folder span').textContent.endsWith('Design Lab')");
  await click('#frameBack');
  await check("window.wizzaUI.session().id==='s0' && document.querySelector('#chatInput').value==='ร่างข้อความ'");
  await click('[data-appearance=light]');await shot('light');
  await click('[data-appearance=glass]');await shot('glass');
  await click('[data-appearance=dark]');
  await click('#ws-add');
  await until("window.wizzaUI.session().project?.folder.endsWith('test-project')");
  await check("window.wizzaUI.session().messages.length===0 && document.querySelectorAll('.ws-group').length===4");
  await check("document.querySelector('#wz-folder span').textContent.endsWith('test-project')");
  await click('#wz-disconnect');
  await check("!window.wizzaUI.session().project && document.querySelectorAll('.ws-group').length===3");
  await click('.ws-group:nth-child(2) .ws-new');
  await check("window.wizzaUI.session().project.folder.endsWith('Design Lab') && document.querySelector('#wz-folder span').textContent.endsWith('Design Lab')");
  await check("JSON.parse(localStorage.wizza_studio_v1).sessions.find(s=>s.id==='s0').project.folder.endsWith('Wizza Engine')");
  await reload();
  await check("window.wizzaUI.session().project.folder.endsWith('Design Lab')");
  const n=await js("document.querySelectorAll('.session-item').length");
  await click('.session-del');
  await check("document.querySelector('#desk-confirm[open]').dataset.kind==='deleteChat'");
  await click('#dc-cancel');await until("!document.querySelector('#desk-confirm')");
  await check("document.querySelectorAll('.session-item').length==="+n);
  await click('.session-del');await click('#dc-accept');
  await until("!document.querySelector('#desk-confirm')");
  await check("document.querySelectorAll('.session-item').length==="+(n-1));
  win.setSize(900,640);await wait(400);await shot('compact');
  await check("document.querySelector('#sessionList').scrollWidth<=document.querySelector('#sessionList').clientWidth");
};
