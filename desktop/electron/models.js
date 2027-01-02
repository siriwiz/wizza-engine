'use strict';
document.addEventListener('DOMContentLoaded',()=>{
  const $=id=>document.getElementById(id),host=window.wizzaHost,view=$('view-models');
  const groups=[
    ['qwen4','Qwen4','35B · A3B','qwen'],
    ['flash','Flash Next','Qwen3.8','qwen'],
    ['muse','Muse Glimmer','1.5 · 30B','muse'],
    ['nano','NemoChonk','Nano · 95B A7B','mistral']
  ];
  const paths={
    folder:'M3 7V5a2 2 0 0 1 2-2h5l3 3h6a2 2 0 0 1 2 2v2M3 7v11a2 2 0 0 0 2 2h13a2 2 0 0 0 2-1.6L22 10H6l-2 9',
    install:'M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4',
    filter:'M3 6h18M6 12h12m-9 6h6',
    down:'m6 9 6 6 6-6',
    check:'m5 13 4 4L19 7',
    refresh:'M20 10a8 8 0 1 0-1 6M20 4v6h-6',
    next:'M4 12h15m-6-6 6 6-6 6',
    link:'M6 18 18 6M7 6h11v11',
    box:'M3 7l9-5 9 5v10l-9 5-9-5zM3 7l9 5 9-5M12 12v10M8 5l9 5'
  };
  function el(tag,cls,text){
    const n=document.createElement(tag);
    if(cls)n.className=cls;
    if(text!==undefined)n.textContent=text;
    return n;
  }
  function glyph(name){
    const n=el('i','lib-icon');
    n.innerHTML='<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+paths[name]+'"/></svg>';
    return n;
  }
  /* Qwen, Muse and Mistral SVGs from @lobehub/icons-static-svg 1.107.0
MIT License

Copyright (c) 2023 LobeHub

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
  */
  const marks={
    qwen:'<path d="M19.713 2.825h-5.907c0-.251-.066-.503-.196-.728L12.819.728A1.46 1.46 0 0 0 11.559 0h-1.58c-.52 0-1 .275-1.26.728l-2.42 4.19a1.45 1.45 0 0 0 0 1.453l.791 1.37c.26.448.74.727 1.26.727h11.36c.52 0 1-.275 1.26-.728l.79-1.37a1.45 1.45 0 0 0 0-1.451l-.79-1.37a1.46 1.46 0 0 0-1.26-.728zM.195 9.905l2.951 5.115a1.46 1.46 0 0 0-.531.531l-.791 1.37a1.45 1.45 0 0 0 0 1.452l.79 1.37c.26.448.74.727 1.26.727h4.84c.52 0 1-.275 1.26-.728l.79-1.37a1.45 1.45 0 0 0 0-1.451L5.086 7.083a1.46 1.46 0 0 0-1.26-.728h-1.58c-.52 0-1 .276-1.26.728l-.79 1.37a1.45 1.45 0 0 0 0 1.452m15.888 13.367 2.951-5.115c.217.125.469.196.728.196h1.582c.52 0 1-.275 1.26-.728l.79-1.37a1.45 1.45 0 0 0 0-1.451l-2.42-4.191a1.46 1.46 0 0 0-1.259-.728h-1.582c-.52 0-1 .276-1.259.728l-5.678 9.838a1.45 1.45 0 0 0 0 1.452l.79 1.37c.26.448.74.727 1.26.727h1.582c.52 0 1-.275 1.26-.728z"></path>',
    muse:'<path d="M5.91 3.869C6.777 3.869 7.396 4.546 7.396 5.607 7.396 6.669 7.225 7.626 6.941 9.659 6.738 11.084 6.389 13.258 6.243 14.162 6.523 13.628 7.178 12.378 7.294 12.144 8.666 9.375 10.096 6.901 10.508 6.246 11.054 5.372 11.535 5.021 12.278 5.021 12.664 5.022 13.124 5.217 13.352 5.477 13.66 5.829 13.725 6.398 13.714 7.019 13.698 7.97 13.574 9.486 13.405 11.177 13.33 11.929 13.185 13.466 13.087 14.496 13.965 12.925 15.591 10.035 16.246 9.025 16.817 8.146 17.392 7.579 18.164 7.579 18.83 7.579 19.651 8.05 19.603 9.302 19.531 11.149 19.264 15.174 19.143 16.979 19.96 15.79 21.033 14.029 21.436 13.367 21.842 12.698 22.26 12.157 22.894 12.139 23.544 12.12 23.979 12.562 23.999 13.244 24.019 13.927 23.612 14.694 23.072 15.565 22.486 16.511 21.831 17.523 21.033 18.468 20.236 19.413 19.502 20.131 18.384 20.131 17.382 20.131 16.677 19.465 16.628 18.246 16.602 17.607 16.723 16.234 16.814 15.16 16.92 13.917 17.048 12.717 17.137 11.923 16.256 13.535 14.402 16.912 13.568 18.23 12.752 19.52 12.355 19.974 11.493 19.975 10.631 19.975 10.253 19.354 10.241 18.42 10.227 17.407 10.988 11.324 11.246 9.297 10.828 10.191 9.801 12.385 9.157 13.69 8.534 14.953 7.489 17.135 6.73 18.393 6.184 19.298 5.57 19.975 4.66 19.975 3.75 19.975 3.236 19.363 3.236 18.379 3.236 17.395 3.521 15.756 3.827 13.723 3.98 12.739 4.155 11.667 4.352 10.53 4.496 9.708 4.746 8.26 4.9 7.371 4.2 8.461 2.941 10.423 2.558 11.014 2.131 11.671 1.749 12.15 1.115 12.15 0.416 12.15 0 11.605 0 10.971 0 10.337 0.322 9.848 0.846 8.988 1.518 7.883 2.726 6.377 3.388 5.586 4.168 4.654 4.947 3.869 5.91 3.869Z"></path>',
    mistral:'<path d="M3.428 3.4h3.429v3.428H3.428V3.4zm13.714 0h3.43v3.428h-3.43V3.4z" fill="gold"></path><path d="M3.428 6.828h6.857v3.429H3.429V6.828zm10.286 0h6.857v3.429h-6.857V6.828z" fill="#FFAF00"></path><path d="M3.428 10.258h17.144v3.428H3.428v-3.428z" fill="#FF8205"></path><path d="M3.428 13.686h3.429v3.428H3.428v-3.428zm6.858 0h3.429v3.428h-3.429v-3.428zm6.856 0h3.43v3.428h-3.43v-3.428z" fill="#FA500F"></path><path d="M0 17.114h10.286v3.429H0v-3.429zm13.714 0H24v3.429H13.714v-3.429z" fill="#E10500"></path>'
  };
  function logo(brand,flash){
    const n=el('i','lib-logo '+brand);
    n.setAttribute('aria-hidden','true');
    n.innerHTML='<svg viewBox="0 0 24 24" fill="currentColor" fill-rule="evenodd">'+marks[brand]+'</svg>';
    if(flash)n.insertAdjacentHTML('beforeend','<svg class="flash-mark" viewBox="0 0 16 16" fill="currentColor"><path d="M9.5 1 2 9h5l-1 6 8-9H9z"/></svg>');
    return n;
  }
  function button(text,fn,cls,icon){
    const b=el('button',cls,text);
    b.type='button';if(icon)b.prepend(glyph(icon));b.onclick=fn;return b;
  }
  const gb=n=>(n/1e9).toFixed(2)+' GB',provider=row=>row.repo.split('/')[0];
  const names={AtomicChat:'AtomicChat',unsloth:'Unsloth',SC117:'SC117','ISTA-DASLab':'ISTA-DASLab'};
  const publishers=Object.keys(names);
  let catalog=[],state,task,local=false,family='qwen4',source='',bits='',pending=false;
  // One set of filters for the whole Models page, including empty results.
  const storageKey='wizza.models.v1',activeKey='wizza.models.active';
  let reopen=false;
  try{
    reopen=localStorage.getItem(activeKey)==='1';
    const saved=JSON.parse(localStorage.getItem(storageKey));
    local=saved?.installed===true;
    if(groups.some(([id])=>id===saved?.family))family=saved.family;
    // Import the visible selection from older per-family preferences.
    const legacy=saved?.filters?.[family];
    const publisher=saved?.source??legacy?.source;
    if(publishers.includes(publisher))source=publisher;
    const quant=saved?.bits??legacy?.quants?.[source];
    if(typeof quant==='string'&&/^(2|3|4|5|6|8|16)$/.test(quant))bits=quant;
  }catch{}
  function commit(){
    try{localStorage.setItem(storageKey,JSON.stringify({installed:local,family,source,bits}));}catch{}
    render();
  }
  const page=el('div','lib-page'),top=el('div','lib-top'),toggle=el('div','lib-switch');
  const browse=button('Browse',()=>tab(false)),installed=button('Installed',()=>tab(true));
  toggle.append(browse,installed);top.append(el('h1','','Models'),toggle);
  const folders=el('div','lib-folders'),loc=el('div','lib-location'),pathLabel=el('strong'),space=el('span');
  loc.append(pathLabel,space);
  const change=button('Choose folder',()=>call('choose'),'lib-soft','folder');
  change.title='Scan this folder for GGUF files and install new models here.';
  const reset=button('Use default',()=>call('reset'),'lib-link');
  const refresh=button('',()=>{host.postMessage({action:'scan'});call('state');},'lib-refresh','refresh');
  refresh.title='Refresh models';refresh.setAttribute('aria-label',refresh.title);
  folders.append(loc,reset,change,refresh);
  const panel=el('div','lib-progress'),note=el('div','lib-note'),families=el('div','lib-families');
  note.setAttribute('role','status');
  for(const [id,title,subtitle,brand] of groups){
    const b=button('',()=>{family=id;commit();},'lib-family');
    b.dataset.family=id;b.append(logo(brand,id==='flash'),el('strong','',title),el('small','',subtitle));families.append(b);
  }
  const filters=el('div','lib-filters'),sources=el('div','lib-sources');
  const depth=button('',null,'lib-depth','filter'),depthLabel=el('span');
  const picker=el('div','lib-quants');
  picker.id='quantPicker';picker.popover='auto';
  picker.setAttribute('role','menu');picker.setAttribute('aria-label','Quantization');
  depth.id='quantTrigger';depth.popoverTargetElement=picker;
  depth.setAttribute('aria-haspopup','menu');depth.setAttribute('aria-controls',picker.id);
  depth.setAttribute('aria-expanded','false');
  depth.append(depthLabel,glyph('down'));
  filters.append(sources,depth,picker);
  const depthName=n=>!n?'All quants':n===16?'BF16':n+'-bit';
  function renderQuants(rows){
    const counts=new Map();
    for(const r of rows)counts.set(r.bits,(counts.get(r.bits)||0)+1);
    if(bits&&!counts.has(+bits))counts.set(+bits,0);
    const options=[0,...[...counts.keys()].sort((a,b)=>a-b)];
    depthLabel.textContent=depthName(+bits);
    depth.disabled=!rows.length&&!bits;
    depth.classList.toggle('filtered',!!bits);
    const signature=JSON.stringify([bits,...counts]);
    if(signature===picker.dataset.options)return;
    picker.dataset.options=signature;
    if(picker.matches(':popover-open'))picker.hidePopover();
    picker.replaceChildren();
    for(const n of options){
      const item=button('',()=>{
        picker.hidePopover();bits=n?String(n):'';commit();depth.focus({preventScroll:true});
      });
      item.setAttribute('role','menuitemradio');item.tabIndex=-1;
      item.dataset.bits=n;
      item.setAttribute('aria-checked',String(n===+bits));
      const mark=el('i','quant-meter');mark.setAttribute('aria-hidden','true');
      if(n){
        for(let j=0;j<7;j++)mark.append(el('i',j<(n===16?7:Math.min(6,n-1))?'lit':''));
      }else mark.append(glyph('filter'));
      item.append(mark,el('span','',depthName(n)),el('small','',counts.get(n)??rows.length),glyph('check'));
      picker.append(item);
    }
  }
  function placeQuants(){
    if(!picker.matches(':popover-open'))return;
    const r=depth.getBoundingClientRect(),area=view.getBoundingClientRect();
    if(!r.width||r.bottom<area.top||r.top>area.bottom){picker.hidePopover();return;}
    const below=area.bottom-r.bottom-14,above=r.top-area.top-14;
    const up=below<picker.scrollHeight&&above>below;
    picker.style.maxHeight=Math.max(0,up?above:below)+'px';
    picker.style.left=Math.max(area.left+6,r.right-picker.offsetWidth)+'px';
    picker.style.top=(up?r.top-picker.offsetHeight-6:r.bottom+6)+'px';
  }
  picker.ontoggle=()=>{
    const open=picker.matches(':popover-open');
    depth.setAttribute('aria-expanded',String(open));
    if(open){
      placeQuants();
      const selected=picker.querySelector('[aria-checked=true]');
      selected?.focus({preventScroll:true});
      selected?.scrollIntoView({block:'nearest',container:'nearest'});
    }
  };
  depth.onkeydown=e=>{
    if(e.key==='ArrowDown'||e.key==='ArrowUp'){e.preventDefault();picker.showPopover();}
  };
  picker.onkeydown=e=>{
    const items=Array.from(picker.children),n=items.length,i=items.indexOf(document.activeElement);
    const next={ArrowDown:(i+1)%n,ArrowUp:(i+n-1)%n,Home:0,End:n-1}[e.key];
    if(next!==undefined){e.preventDefault();items[next].focus();}
    if(e.key==='Tab'||e.key==='Escape'){
      if(e.key==='Escape')e.preventDefault();
      picker.hidePopover();depth.focus({preventScroll:true});
    }
  };
  view.addEventListener('scroll',placeQuants,{passive:true});
  new ResizeObserver(placeQuants).observe(view);
  const list=el('div','lib-list'),legend=el('div','lib-legend');
  page.append(top,folders,panel,note,families,filters,legend,list);view.append(page);
  const active=()=>task&&!['Installed','Paused','Failed'].includes(task.phase);
  const found=r=>state?.models.findIndex(m=>m.file===r.file&&m.fileBytes===r.firstBytes&&
    (m.packageId?m.packageId===r.id:!r.quant.includes(' PLE')) )??-1;
  function tab(value){local=value;commit();}
  function use(i){
    const b=$('listLocal').children[i];if(!b||b.disabled)return;
    b.click();document.querySelector('[data-view=chat]').click();
  }
  function useButton(i){
    const selected=i===state.index;
    const b=button(selected?'Selected':'Use model',()=>use(i),selected?'lib-selected':'lib-soft',selected?'check':'next');
    b.disabled=!['offline','online'].includes(state.status)||(state.status==='online'&&!state.owned);
    return b;
  }
  function rowInfo(title,small,tooltip){
    const n=el('div','lib-name');n.append(el('strong','',title),el('small','',small));n.title=tooltip||small;return n;
  }
  function progress(){
    panel.hidden=!task;
    $('modelsTab').classList.toggle('transferring',!!active());
    change.disabled=reset.disabled=!!active()||pending;
    if(!task){panel.replaceChildren();return;}
    const model=catalog.find(r=>r.id===task.id);if(!model)return;
    const frac=task.done/task.bytes;
    const msg=task.error||task.phase+' · '+gb(task.done)+' / '+gb(task.bytes)+(task.part?' · Part '+task.part+'/'+model.parts:'');
    const status=rowInfo(groups.find(g=>g[0]===model.family)[1]+' · '+model.quant,msg);
    const bar=el('progress');bar.max=1;bar.value=frac;bar.setAttribute('aria-label','Download progress');status.append(bar);
    if(active()&&panel.querySelector('button[data-pause]')){
      panel.querySelector('.lib-name').replaceWith(status);
      return;
    }
    const action=active()?button('Pause',()=>call('pause'),'lib-soft'):button('Dismiss',()=>call('dismiss'),'lib-link');
    if(active())action.dataset.pause='';
    panel.replaceChildren(glyph('install'),status);
    if(task.phase==='Failed'||task.phase==='Paused')panel.append(button('Resume',()=>call('install',task.id),'lib-soft'));
    if(task.phase==='Installed')panel.append(button('View installed',()=>tab(true),'lib-soft'));
    panel.append(action);
  }
  function render(){
    installed.textContent='Installed  '+(state?.models.length||0);
    browse.setAttribute('aria-pressed',String(!local));installed.setAttribute('aria-pressed',String(local));
    note.textContent=state?.libraryNote||'';
    families.hidden=filters.hidden=local;
    list.replaceChildren();progress();
    const rows=state?.models||[];
    if(local){
      legend.textContent='Local GGUF files';
      for(const [i,m] of rows.entries()){
        const item=el('div','lib-row lib-local');
        item.append(glyph('box'),rowInfo(m.label,m.file,m.folder+'\\'+m.file),el('span','lib-size',m.size.toFixed(1)+' GiB'),useButton(i));list.append(item);
      }
      if(!rows.length)list.append(el('p','lib-empty','Choose a folder with GGUF files or install a model from Browse.'));
      return;
    }
    for(const b of families.children)b.setAttribute('aria-pressed',String(b.dataset.family===family));
    const all=catalog.filter(r=>r.family===family);
    // Reuse filter buttons so hover and keyboard focus survive a redraw.
    const available=['',...publishers.filter(key=>key===source||all.some(r=>provider(r)===key))];
    const prior=new Map(Array.from(sources.children,b=>[b.dataset.source,b]));
    for(const [key,b] of prior)if(!available.includes(key))b.remove();
    available.forEach((key,i)=>{
      let b=prior.get(key);
      if(!b){
        b=button(names[key]||'All sources',()=>{source=key;commit();});
        b.dataset.source=key;
        sources.insertBefore(b,sources.children[i]||null);
      }
      b.setAttribute('aria-pressed',String(key===source));
    });
    const filtered=all.filter(r=>!source||source===provider(r));
    renderQuants(filtered);
    const results=filtered.filter(r=>!bits||+bits===r.bits).sort((a,b)=>a.bytes-b.bytes);
    legend.textContent=results.length+' variants · Smallest first';
    if(catalog.length&&!results.length){
      const model=groups.find(([id])=>id===family)[1];
      const from=source?' from '+names[source]:'';
      const label=bits?depthName(+bits)+' ':'';
      list.append(el('p','lib-empty','No '+label+model+' variants'+from+'. Try another source or quant.'));
      return;
    }
    const fragment=document.createDocumentFragment();
    for(const r of results){
      const i=found(r), item=el('div','lib-row');
      const who=el('a','lib-publisher',names[provider(r)]);
      who.href='https://huggingface.co/'+r.repo;who.target='_blank';who.rel='noopener noreferrer';
      who.append(glyph('link'));who.title=r.repo;
      const size=el('div','lib-size',gb(r.bytes));
      size.append(el('small','',r.parts===1?'1 file':r.parts+' parts'));
      const b=i>=0?useButton(i):button(active()&&task.id===r.id?'Installing':task?.id===r.id&&task.phase==='Paused'?'Resume':'Install',
        ()=>call('install',r.id),'lib-install','install');
      if(i<0){
        b.disabled=pending||!!active();
        b.title='Install '+r.file+' · '+gb(r.bytes);
      }
      b.dataset.variant=r.id;
      item.append(rowInfo(r.quant,r.edition,r.file),who,size,b);fragment.append(item);
    }
    list.append(fragment);
  }
  async function call(action,id){
    if(pending)return;
    pending=true;
    if(action==='install')render();
    try{
      const data=await host.library(action,id);
      catalog=data.variants;task=data.task;reset.hidden=!data.custom;
      pathLabel.textContent=data.folder;pathLabel.title=data.folder;
      space.textContent=(data.custom?'Shared folder + Wizza library':'Model folder')+' · '+(data.free===null?'Unavailable':gb(data.free)+' free');
      space.title=data.custom?'Installs here. The default models folder remains available.':'New models install here.';
      if(action==='install')view.scrollTop=0;
    }catch(e){window.wizzaUI.toast(e.message.replace(/^.*?Error: /,''));}
    finally{pending=false;render();}
  }
  host.addEventListener('message',({data})=>{
    if(!state||state.index!==data.index||state.status!==data.status||state.owned!==data.owned||
       state.libraryNote!==data.libraryNote||JSON.stringify(state.models)!==JSON.stringify(data.models)){
      state=data;render();
    }
  });
  host.addEventListener('model-progress',data=>{
    const busy=active();task=data;
    if(busy!==active()||!active())render();else progress();
    if(task&&['Installed','Paused','Failed'].includes(task.phase))call('state');
  });
  if(reopen)window.wizzaUI.go({view:'models'});
  new MutationObserver(()=>{
    try{
      if(view.classList.contains('active'))localStorage.setItem(activeKey,'1');
      else localStorage.removeItem(activeKey);
    }catch{}
  }).observe(view,{attributes:true,attributeFilter:['class']});
  call('state');
});
