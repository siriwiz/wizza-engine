'use strict';
// Run electron . --check-ui --motion-check in the isolated FrameTest profile.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

exports.run = async (win, note) => {
  const wc = win.webContents;
  const js = fn => wc.executeJavaScript('(' + fn.toString() + ')()');
  const check = async (label, fn) => {
    assert.equal(await js(fn),true,label);
    note('OK ' + label);
  };
  const settle = async () => {
    await js(() => {
      for (const a of document.getAnimations()) if (isFinite(a.effect.getTiming().iterations)) a.finish();
    });
    await wc.capturePage();
  };
  const media = value => wc.debugger.sendCommand('Emulation.setEmulatedMedia', {
    features:[{name:'prefers-reduced-motion',value}]
  });
  wc.debugger.attach();
  try {
    await media('no-preference');
    await js(() => {
      document.querySelector('[data-view=chat]').click();
      if (document.querySelector('#sidebar').inert) document.querySelector('#frameSidebar').click();
    });
    await settle();
    await check('sidebar leaves and becomes inert', () => {
      document.querySelector('#frameSidebar').click();
      const side = document.querySelector('#sidebar');
      return side.inert && side.getAnimations().some(a => a.transitionProperty === 'margin-left');
    });
    await settle();
    await js(() => document.querySelector('#frameSidebar').click());
    await settle();
    const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
    async function move(selector,edge=false){
      const point=await wc.executeJavaScript("(()=>{const r=document.querySelector("+JSON.stringify(selector)+").getBoundingClientRect();return {x:Math.floor(r.left+r.width/2),y:Math.floor("+ (edge?'r.bottom-1':'r.top+r.height/2') +")}})()");
      await wc.debugger.sendCommand('Input.dispatchMouseEvent',{type:'mouseMoved',...point});
    }
    async function shot(name){
      await settle();await wait(100);
      fs.writeFileSync(path.join(__dirname,'../build/ux-'+name+'.png'),(await wc.capturePage()).toPNG());
    }
    await move('#options');
    await wait(540);
    await check('Existing Chat actions detail is rounded, borderless and suppresses the native tooltip',()=>{
      const tip=document.getElementById('wz-tip'),css=getComputedStyle(tip);
      return tip.matches(':popover-open')&&tip.textContent==='Chat actions'&&!document.getElementById('options').title&&
        css.borderTopWidth==='0px'&&parseFloat(css.borderRadius)>8&&css.pointerEvents==='none';
    });
    await shot('detail');
    await move('#dashboardTab');
    await wait(490);
    await check('Untitled nav has no invented tooltip and title is restored after leaving',()=>
      !document.querySelector('#wz-tip:popover-open')&&document.querySelector('#options').title==='Chat actions');
    const pointerClick=async(selector)=>{
      await move(selector);
      const pos=await wc.executeJavaScript("(()=>{const r=document.querySelector("+JSON.stringify(selector)+").getBoundingClientRect();return {x:Math.floor(r.left+r.width/2),y:Math.floor(r.top+r.height/2)}})()");
      for(const type of ['mousePressed','mouseReleased'])await wc.debugger.sendCommand('Input.dispatchMouseEvent',{type,...pos,button:'left',clickCount:1});
    };
    await pointerClick('#options');
    await check('Chat actions opens without shadow or zoom',()=>{
      const menu=document.getElementById('actions');
      return menu.matches(':popover-open')&&getComputedStyle(menu).boxShadow==='none'&&!menu.getAnimations().length;
    });
    await shot('actions');
    await js(()=>{document.querySelector('#actions').hidePopover();document.querySelector('#quickToggle').click();});
    await settle();
    await pointerClick('#cfgEffort');
    await check('Effort picker opens without shadow or zoom',()=>{
      const menu=document.querySelector('#effortMenu');
      return menu.matches(':popover-open')&&getComputedStyle(menu).boxShadow==='none'&&!menu.getAnimations().length;
    });
    await check('Pointer selection in Effort has no extra ring',()=>getComputedStyle(document.querySelector('#effortMenu [aria-selected=true]')).outlineStyle==='none');
    await shot('effort');
    await js(()=>{document.querySelector('#effortMenu').hidePopover();document.querySelector('#quickClose').click();});
    await settle();
    // Sample the actual rendered divider, not just the CSS duration.
    await js(()=>{
      const ui=window.wizzaUI;
      document.getElementById('btnNewChat').click();
      const session=ui.session(),answer={id:'preview-qa',role:'assistant',content:''};
      session.messages.push({id:'preview-question',role:'user',content:'Open a preview.'},answer);
      ui.revise(answer,'<html><body style="background:#192236;color:white;font:24px system-ui;padding:24px">Preview</body></html>');
    });
    await wait(180);
    const previewPath=async label=>{
      await settle();
      const start=await js(()=>{
        const main=document.querySelector('#workspace main');
        const width=main.clientWidth;
        const trigger=document.getElementById('wz-preview');
        if(trigger.hidden)throw Error('Missing Preview button');
        trigger.click();
        if(!document.querySelector('#wz-stage iframe'))throw Error('Missing preview document');
        const panel=document.getElementById('wz-panel');
        const header=document.getElementById('wz-preview-header');
        const animations=[...main.getAnimations(),...panel.getAnimations({subtree:true}),...header.getAnimations({subtree:true})];
        window.previewQA=animations.filter(a=>Number.isFinite(a.effect.getTiming().duration));
        window.previewQA.forEach(a=>a.pause());
        return {width,cover:getComputedStyle(panel,'::after').content,
          effects:window.previewQA.map(a=>[a.transitionProperty||a.animationName,a.effect.getTiming().duration]),
          fades:animations.some(a=>a.effect.getKeyframes().some(k=>'opacity' in k))};
      });
      note('Preview '+label+' '+JSON.stringify(start));
      const frames=[];
      for(const ms of [0,65,130,195,260]){
        const info=await wc.executeJavaScript("("+function sample(t){
          window.previewQA.forEach(a=>{a.currentTime=t;});
          const main=document.querySelector('#workspace main');
          const right=main.getBoundingClientRect().right-main.clientLeft;
          const box=s=>document.querySelector(s).getBoundingClientRect();
          const panel=box('#wz-panel'),header=box('#wz-preview-header');
          return [right-panel.left, right-box('#view-chat').right, panel.width,box('#wz-stage iframe').width,
            header.left-panel.left,main.scrollLeft,getComputedStyle(document.querySelector('#wz-panel')).opacity];
        }.toString()+")("+ms+")");
        frames.push(info);
        if(process.argv.includes('--preview-frames')){
          await wc.capturePage();await wait(75);
          fs.writeFileSync(path.join(__dirname,'../build/preview-'+label+'-'+ms+'.png'),(await wc.capturePage()).toPNG());
        }
      }
      note('Preview '+label+' samples '+JSON.stringify(frames));
      await js(()=>{window.previewQA.forEach(a=>a.finish());delete window.previewQA;});
      await settle();
      const closing=await js(()=>{
        document.getElementById('wz-close').click();
        return document.querySelector('#workspace main').getAnimations().find(a=>a.transitionProperty==='grid-template-columns')?.effect.getTiming().duration||0;
      });
      note('Close '+label+' '+closing);
      await settle();
      const width=frames.at(-1)[0];
      assert.equal(start.cover,'none');
      assert.equal(start.fades,false);
      assert.equal(closing,260);
      assert.ok(start.effects.some(([name,duration])=>name===(label==='wide'?'grid-template-columns':'translate')&&duration===260));
      assert.ok(Math.abs(frames[0][0])<1&&Math.abs(width-(label==='wide'?start.width*.45:start.width))<1);
      assert.ok(frames[1][0]<width*.5&&frames[2][0]<width*.9);
      for(const [i,[shown,chat,panel,iframe,offset,scroll,opacity]] of frames.entries()){
        if(i)assert.ok(shown>frames[i-1][0]);
        assert.ok(Math.abs(chat-(label==='wide'?shown:0))<1&&Math.abs(offset)<1&&scroll===0);
        assert.ok(panel===frames[0][2]&&iframe===frames[0][3]&&iframe>0&&opacity==='1');
      }
      note('OK '+label+' preview slides with fixed iframe width, no fade or cover, original close timing');
    };
    await previewPath('wide');
    win.setSize(820,640);await wait(360);
    await previewPath('compact');
    await js(()=>{
      const ui=window.wizzaUI;
      for(const msg of [...ui.session().messages])if(['preview-question','preview-qa'].includes(msg.id))ui.revise(msg,null);
    });
    win.setSize(1360,900);await wait(360);await settle();
    await check('Models page animates while the active tab stays fixed', async () => {
      const tab = document.querySelector('#modelsTab');
      tab.click();
      await Promise.resolve();
      return !tab.getAnimations({subtree:true}).some(a => a.effect.pseudoElement === '::before') &&
        document.querySelector('.lib-page').getAnimations().some(a => a.animationName === 'wz-rise');
    });
    await settle();
    await check('rapid navigation releases old highlights', async () => {
      for (const id of ['api','chat','xray','models']) {
        document.querySelector('[data-view='+id+']').click();
        await Promise.resolve();
      }
      await Promise.resolve();
      return document.querySelectorAll('#sidebar nav .nav-tab.active').length===1 &&
        document.querySelector('#modelsTab').classList.contains('active') &&
        !document.querySelector('#sidebar nav').getAnimations({subtree:true}).some(a=>a.effect.pseudoElement==='::before');
    });
    await settle();
    await js(() => {
      document.querySelector('.lib-switch button').click();
      document.querySelector('[data-family=qwen4]').click();
      document.querySelector('.lib-sources button').click();
      document.querySelector('#quantPicker button').click();
    });
    await settle();
    await move('.lib-family',true);
    await wait(270);
    await check('Hover at bottom edge of Models card stays on the same target',()=>{
      const b=document.querySelector('.lib-family');
      return b.matches(':hover') && getComputedStyle(b).translate==='none';
    });
    await check('Source button keeps its identity and focus while rows animate', () => {
      const source=document.querySelector('.lib-sources button');
      source.focus();source.click();
      if(!source.isConnected||document.activeElement!==source)return false;
      const rows = [...document.querySelectorAll('.lib-row')].slice(0,3);
      return rows.length === 3 && rows.every((row,i) =>
        row.getAnimations().some(a => a.effect.getTiming().delay === i*24));
    });
    await settle();
    await check('quick Quant reopen retains focus and geometry', async () => {
      const trigger = document.getElementById('quantTrigger');
      trigger.click(); trigger.click(); trigger.click();
      const picker = document.getElementById('quantPicker');
      await new Promise(resolve => setTimeout(resolve,80));
      return picker.matches(':popover-open') && picker.offsetWidth > 0 && picker.contains(document.activeElement);
    });
    await js(() => document.querySelector('#quantPicker').hidePopover());
    await settle();
    await check('dismissed quant menu leaves the top layer', () =>
      !document.querySelector('#quantPicker').getClientRects().length);
    await new Promise(resolve => setTimeout(resolve,150));
    fs.writeFileSync(path.join(__dirname,'../build/frame-motion.png'),(await wc.capturePage()).toPNG());
    await check('Model switch keeps its selected fill after transitions finish',async()=>{
      const b=document.querySelector('.lib-switch button:last-child');
      b.click();await Promise.resolve();
      const before=b.getBoundingClientRect();
      for(const a of b.getAnimations())a.finish();
      const after=b.getBoundingClientRect();
      return b.getAttribute('aria-pressed')==='true' && before.left===after.left && before.width===after.width &&
        getComputedStyle(b).backgroundColor!=='rgba(0, 0, 0, 0)'&&getComputedStyle(b,'::before').content==='none';
    });
    await settle();
    await js(() => {
      document.querySelector('.lib-switch button').click();
      document.querySelector('#preferencesTab').click();
    });
    await settle();
    await check('settings content switches', () => {
      const button = document.querySelector('.pref-rail [data-section]:not([aria-current])');
      button.click();
      return document.getElementById('pref-'+button.dataset.section).getAnimations().some(a => a.animationName === 'wz-rise');
    });
    for(const w of [1360,1024,820]){
      win.setSize(w,w===1360?900:660);await wait(330);await settle();
      await check('Every settings section fits without horizontal overflow at '+w,async()=>{
        const nodes=[...document.querySelectorAll('.pref-rail,.pref-rail nav,.pref-scroll,.pref-main')];
        for(const button of document.querySelectorAll('.pref-rail [data-section]')){
          button.click();await Promise.resolve();
          if(nodes.some(n=>n.scrollWidth>n.clientWidth+1))return false;
          for(const a of document.getAnimations())if(isFinite(a.effect.getTiming().iterations))a.finish();
          if(nodes.some(n=>n.scrollWidth>n.clientWidth+1))return false;
        }
        return nodes.length===4;
      });
      if(w===820)await shot('settings-small');
    }
    win.setSize(1360,900);await wait(350);
    await js(() => document.querySelector('[data-view=chat]').click());
    await settle();
    await check('quick panel opens', () => {
      document.querySelector('#quickToggle').click();
      return document.querySelector('#settings').getAnimations().some(a => a.animationName === 'wz-reveal');
    });
    await settle();
    await check('telemetry swaps in', () => {
      document.querySelector('#btnToggleTelemetry').click();
      return document.querySelector('#telemetryRail').getAnimations().some(a => a.animationName === 'wz-reveal');
    });
    await js(() => document.querySelector('#quickClose').click());
    await settle();
    await check('dialog motion', () => {
      const dialog=document.querySelector('#msgEditor');
      dialog.showModal();
      const hasScale=dialog.getAnimations().some(a=>a.transitionProperty==='scale');
      dialog.close();
      return hasScale;
    });
    await check('chat entry plays once through streaming changes', async () => {
      const list=document.querySelector('#messageList');
      const row=document.createElement('article');
      row.className='msg-card assistant'; row.dataset.msgId='qa-motion';
      list.append(row);
      await Promise.resolve();
      const first=row.getAnimations()[0];
      row.textContent='Streaming'; row.textContent+=' example';
      await Promise.resolve();
      const result=!!first && row.getAnimations().length===1 && row.getAnimations()[0]===first;
      row.remove();
      return result;
    });
    await js(() => document.querySelector('#modelsTab').click());
    await media('reduce');
    await new Promise(resolve => setTimeout(resolve,100));
    await check('reduced motion cancels active motion and suppresses new effects', async () => {
      document.querySelector('[data-view=api]').click();
      document.querySelector('#options').click();
      await Promise.resolve();
      return matchMedia('(prefers-reduced-motion: reduce)').matches &&
        document.getAnimations().length===0;
    });
    await js(() => document.querySelector('[data-view=chat]').click());
  } finally {
    wc.debugger.detach();
  }
};
