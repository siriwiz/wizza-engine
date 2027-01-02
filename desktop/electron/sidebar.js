// Mounted by adapter.js before Studio binds search, keyboard shortcuts and history.
window.wizzaSessionTree=({sessions,draftTitle,deleteSession,trash,start})=>{
  const ui=window.wizzaUI, $=id=>document.getElementById(id);
  const side=$('sidebar'), list=$('sessionList'), input=$('sessionSearch');
  const search=input.closest('label'), nav=side.querySelector('nav');
  const paths={
    chat:'M7 18l-4 3V6a3 3 0 0 1 3-3h12a3 3 0 0 1 3 3v9a3 3 0 0 1-3 3H7Z',
    write:'M4 20l4-1L21 6l-3-3L5 16zM14 7l3 3',close:'M6 6l12 12M18 6 6 18',
    search:'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0Zm-2 5 6 6',
    sort:'M3 7h9m4 0h5M3 17h4m4 0h10M16 7a2 2 0 1 1-4 0 2 2 0 0 1 4 0ZM11 17a2 2 0 1 1-4 0 2 2 0 0 1 4 0Z',
    add:'M21 12v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h5l2 3h2m5-5v7m-3.5-3.5h7',
    folder:'M3 10V6a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v1M3 10h18a1 1 0 0 1 1 1l-1.8 7a2 2 0 0 1-2 1.5H5a2 2 0 0 1-2-2Z',
    closed:'M3 17V6a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z',
    plus:'M5 12h14M12 5v14',check:'m5 12 4 4L19 6'
  };
  function el(tag,cls,text){
    const n=document.createElement(tag);
    if(cls)n.className=cls;
    if(text!=null)n.textContent=text;
    return n;
  }
  const icon=key=>'<svg width="15" height="15" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linejoin="round" stroke-linecap="round"><path d="'+paths[key]+'"/></svg>';
  function action(label,key,cls='ws-action'){
    const b=el('button',cls);
    b.type='button';b.title=label;b.setAttribute('aria-label',label);b.innerHTML=icon(key);
    return b;
  }
  nav.querySelector('.cap')?.remove();
  nav.setAttribute('aria-label','Navigation');
  const head=el('div','ws-head'), title=el('h2','','Workspaces');
  title.id='ws-title';list.setAttribute('aria-labelledby',title.id);
  const find=action('Search workspaces and chats','search');
  const sort=action('Sort workspaces and chats','sort');
  const add=action('Open folder in a new chat','add');
  find.id='ws-find';sort.id='ws-sort';add.id='ws-add';
  head.append(title,find,sort,add);
  side.querySelector(':scope > .cap').replaceWith(head);
  search.hidden=true;head.after(search);
  input.placeholder='Search workspaces and chats';
  input.setAttribute('aria-label',input.placeholder);
  find.setAttribute('aria-controls',input.id);
  find.setAttribute('aria-expanded','false');

  const menu=el('div');menu.id='ws-order';menu.popover='auto';
  menu.setAttribute('role','group');menu.setAttribute('aria-label','Sort by');
  document.body.append(menu);
  sort.popoverTargetElement=menu;
  const orders=new Map([['recent','Most recent'],['oldest','Oldest first'],['name','Name A–Z']]);
  const prefs='wizza.workspaces.sort';
  let order='recent';
  try{const saved=localStorage.getItem(prefs);if(orders.has(saved))order=saved;}catch{}
  menu.append(el('small','','Sort by'));
  for(const [key,label] of orders){
    const button=el('button','',label);
    button.dataset.order=key;button.insertAdjacentHTML('beforeend',icon('check'));
    button.onclick=()=>{
      order=key;
      try{localStorage.setItem(prefs,order);}catch{}
      menu.hidePopover();sort.focus();render();
    };
    menu.append(button);
  }
  menu.ontoggle=()=>{
    if(menu.matches(':popover-open'))menu.querySelector('[aria-pressed=true]')?.focus();
  };
  const collapsed=new Set(), expanded=new Set(), limit=5;
  let lastSession, lastFolder;
  function searchOpen(open){
    find.setAttribute('aria-expanded',String(open));
    search.hidden=!open;
    if(open)input.focus();
    else{
      input.value='';render();find.focus();
    }
  }
  find.onclick=()=>searchOpen(search.hidden);
  input.addEventListener('keydown',e=>{
    if(e.key==='Escape'){
      e.preventDefault();e.stopPropagation();searchOpen(false);
    }
  });
  add.onclick=()=>ui.chooseFolder(project=>newChat(project));
  function newChat(project){
    input.value='';search.hidden=true;find.setAttribute('aria-expanded','false');
    collapsed.delete(project?.folder||'');
    start(project);
    list.scrollTop=0;
  }
  function age(ts){
    const mins=Math.max(0,Math.floor((Date.now()-ts)/60000));
    if(mins<1)return 'now';
    if(mins<60)return mins+'m';
    if(mins<1440)return Math.floor(mins/60)+'h';
    if(mins<43200)return Math.floor(mins/1440)+'d';
    if(mins<525600)return Math.floor(mins/43200)+'mo';
    return Math.floor(mins/525600)+'y';
  }
  setInterval(()=>{
    if(!document.hidden&&!side.inert)for(const t of list.querySelectorAll('time'))t.textContent=age(+t.dataset.ts);
  },60000);
  function row(item,active){
    const line=el('div','session-item'+(active?' active':'')+(item.id===ui.streamingSessionId?.()?' is-streaming':''));
    const button=el('button','session-title',item.name);
    button.title=item.name;button.dir='auto';
    if(active)button.setAttribute('aria-current','true');
    button.onclick=()=>ui.go({view:'chat',id:item.id});
    const time=el('time','',age(item.ts));
    time.dataset.ts=item.ts;time.title=new Date(item.ts).toLocaleString();
    const remove=el('button','session-del');
    remove.innerHTML=trash;remove.title='Delete session';remove.setAttribute('aria-label','Delete '+item.name);
    remove.onclick=ev=>deleteSession(item.id,ev);
    line.append(button,time,remove);
    return line;
  }
  function compare(a,b){
    if(order==='name')return a.name.localeCompare(b.name,undefined,{numeric:true,sensitivity:'base'});
    return order==='oldest'?a.ts-b.ts:b.ts-a.ts;
  }
  function render(){
    for(const b of menu.querySelectorAll('button'))b.setAttribute('aria-pressed',String(order===b.dataset.order));
    const current=ui.session(), query=input.value.trim().toLowerCase(), groups=new Map();
    const activeFolder=current.project?.folder||'';
    if(current.id!==lastSession || activeFolder!==lastFolder)collapsed.delete(activeFolder);
    lastSession=current.id;lastFolder=activeFolder;
    for(const s of sessions()){
      const path=s.project?.folder||'', draft=!s.messages.length&&draftTitle(s);
      if(!s.messages.length&&!path&&(!draft||s.id===current.id))continue;
      const label=path.split(/[\\/]/).at(-1)||'General';
      const name=draft?'Draft · '+draft:s.title||'New chat';
      if(query&&!(name+' '+(path||label)).toLowerCase().includes(query)&&
        !s.messages.some(m=>m.role==='user'&&typeof m.content==='string'&&m.content.toLowerCase().includes(query)))continue;
      const ts=s.updatedAt||s.createdAt||s.messages.at(-1)?.ts||Date.now();
      if(!groups.has(path))groups.set(path,{path,name:label,ts,project:s.project,items:[]});
      const g=groups.get(path);
      if(ts>g.ts){g.ts=ts;g.project=s.project;}
      g.items.push({id:s.id,ts,name});
    }
    const fragment=document.createDocumentFragment();
    if(!groups.size)fragment.append(el('p','',query?'No matching chats':'No conversations yet'));
    for(const g of [...groups.values()].sort(compare)){
      const {path,items}=g;
      items.sort(compare);
      const block=el('section','ws-group'), bar=el('div','ws-bar');
      const toggle=el('button','ws-folder'), body=el('div','ws-chats');
      const fresh=action('New chat in '+g.name,'plus','ws-new');
      fresh.onclick=()=>newChat(g.project);
      toggle.title=path||'Chats without a connected folder';
      const mark=el('span','ws-mark');
      toggle.append(mark,el('span','ws-label',g.name),el('span','ws-count','('+items.length+')'));
      bar.append(toggle,fresh);block.append(bar,body);
      function disclose(open){
        body.hidden=!open;toggle.setAttribute('aria-expanded',String(open));
        mark.innerHTML=icon(open?'folder':'closed');
      }
      disclose(!!query||!collapsed.has(path));
      toggle.onclick=()=>{
        if(body.hidden)collapsed.delete(path);else collapsed.add(path);
        disclose(body.hidden);
        if(!body.hidden)body.classList.add('ws-reopened');
      };
      const more=el('button','ws-more');
      const entries=items.map(item=>row(item,item.id===current.id));
      function reveal(){
        const full=query||expanded.has(path);
        // Keep the current conversation reachable in a folded list.
        const shown=full?entries:entries.slice(0,limit);
        const active=entries.find(n=>n.classList.contains('active'));
        if(active&&!full&&!shown.includes(active))shown[limit-1]=active;
        const remaining=entries.length-limit;
        more.textContent=full?'Show less':'Show '+remaining+' more session'+(remaining===1?'':'s');
        more.setAttribute('aria-expanded',String(!!full));
        body.replaceChildren(...shown);
        if(!query&&remaining>0)body.append(more);
      }
      more.onclick=()=>{
        if(expanded.has(path))expanded.delete(path);else expanded.add(path);
        reveal();more.focus({preventScroll:true});
      };
      reveal();fragment.append(block);
    }
    const scroll=list.scrollTop;
    list.replaceChildren(fragment);
    list.scrollTop=scroll;
  }

  // Mounted once by the native title bar. Only ids are kept here, so edits,
  // deletion and drafts always come from Studio's current session store.
  ui.mountSessionTabs=bar=>{
    const strip=el('div'),track=el('div'),picker=el('div'),results=el('div');
    strip.id='sessionStrip';strip.hidden=true;
    track.id='sessionTabs';track.setAttribute('role','group');track.setAttribute('aria-label','Open chats');
    const lookup=action('Find a chat','search'),plus=action('New chat (Ctrl K)','plus');
    lookup.id='tabSearch';plus.id='tabNewChat';
    plus.append(el('span','','New chat'));
    plus.onclick=()=>$('btnNewChat').click();
    strip.append(lookup,track,plus);
    bar.querySelector('.dragSpace').before(strip);
    picker.id='tabPicker';picker.popover='auto';
    picker.setAttribute('role','dialog');picker.setAttribute('aria-label','Find a chat');
    const field=el('input');
    field.placeholder='Find a chat or workspace';field.autofocus=true;
    field.setAttribute('aria-label',field.placeholder);
    field.autocomplete='off';field.spellcheck=false;
    const searchBox=el('div','st-search');
    searchBox.innerHTML=icon('search');searchBox.append(field);
    results.id='tabResults';
    picker.append(searchBox,results);document.body.append(picker);
    lookup.popoverTargetElement=picker;
    let ids=[],lastId,lastView,initialized=false;
    const project=s=>s.project?.folder?.split(/[\\/]/).filter(Boolean).at(-1)||'';
    const label=s=>s.messages.length?s.title||'New chat':draftTitle(s)||'New chat';
    const recent=()=>sessions().filter(s=>s.id===ui.session().id||s.messages.length||s.project||draftTitle(s))
      .sort((a,b)=>(b.updatedAt||b.createdAt||0)-(a.updatedAt||a.createdAt||0));
    function badge(s){
      const mark=el('span','st-mark'),folder=project(s);
      mark.setAttribute('aria-hidden','true');
      if(folder)mark.textContent=Array.from(folder)[0].toUpperCase();
      else mark.innerHTML=icon(s.messages.length?'chat':'write');
      return mark;
    }
    function select(id){
      if(!ui.go({view:'chat',id}))return false;
      picker.hidePopover();
      return true;
    }
    function showResults(){
      const q=field.value.trim().toLowerCase(),items=document.createDocumentFragment();
      for(const s of recent()){
        const name=label(s),folder=project(s)||'General';
        if(q&&!(name+' '+folder).toLowerCase().includes(q))continue;
        const row=el('button'),text=el('span','st-name',name);
        row.type='button';row.title=folder+' / '+name;text.dir='auto';
        row.append(badge(s),text,el('small','',folder));
        if(s.id===ui.session().id)row.setAttribute('aria-current','true');
        row.onclick=()=>select(s.id);
        items.append(row);
      }
      if(!items.childNodes.length)items.append(el('p','','No matching chats'));
      results.replaceChildren(items);results.scrollTop=0;
    }
    picker.onbeforetoggle=e=>{
      if(e.newState==='open'){field.value='';showResults();}
    };
    field.oninput=showResults;
    picker.onkeydown=e=>{
      if(e.isComposing)return;
      if(e.key==='Enter'&&e.target===field){e.preventDefault();results.querySelector('button')?.click();}
      if(e.key==='ArrowDown'||e.key==='ArrowUp'){
        e.preventDefault();
        const next=e.target===field?(e.key==='ArrowDown'?results.firstElementChild:results.lastElementChild)
          :e.key==='ArrowDown'?e.target.nextElementSibling:e.target.previousElementSibling;
        (next?.matches('button')?next:field).focus();
      }
    };
    function closeTab(id){
      const index=ids.indexOf(id);
      if(index<0||ids.length<2)return;
      if(id===ui.session().id&&!select(ids[index+1]??ids[index-1]))return;
      ids.splice(index,1);sync();
      track.querySelector('[aria-current]')?.focus({preventScroll:true});
    }
    function tab(id){
      const item=el('div','st-tab'),open=el('button','st-open'),close=action('Close tab','close','st-close');
      item.dataset.id=id;
      open.type='button';open.onclick=()=>select(id);
      close.onclick=()=>closeTab(id);
      item.onauxclick=e=>{if(e.button===1)closeTab(id);};
      item.append(open,close);
      return item;
    }
    function reveal(){
      const active=track.querySelector('.st-active');
      if(!active||strip.hidden)return;
      const x=active.offsetLeft;
      if(x<track.scrollLeft)track.scrollLeft=x;
      else if(x+active.offsetWidth>track.scrollLeft+track.clientWidth)
        track.scrollLeft=x+active.offsetWidth-track.clientWidth;
    }
    function fitTabs(){
      // Use whole slots so automatic scrolling doesn't leave half a title at either edge.
      if(!track.clientWidth)return;
      const gap=parseFloat(getComputedStyle(track).columnGap);
      const min=parseFloat(getComputedStyle(track).getPropertyValue('--st-min'));
      const n=Math.max(1,Math.floor((track.clientWidth+gap)/(min+gap)));
      track.style.setProperty('--st-slot',((track.clientWidth+gap)/n-gap)+'px');
      reveal();
    }
    new ResizeObserver(fitTabs).observe(track);
    track.addEventListener('wheel',e=>{
      if(e.ctrlKey||Math.abs(e.deltaX)>=Math.abs(e.deltaY)||track.scrollWidth<=track.clientWidth)return;
      e.preventDefault();track.scrollLeft+=e.deltaY*(e.deltaMode===1?16:1);
    },{passive:false});
    track.onkeydown=e=>{
      if(e.altKey||e.metaKey||e.ctrlKey||!e.target.matches('.st-open'))return;
      const i=ids.indexOf(e.target.parentNode.dataset.id);
      const to={ArrowLeft:i-1,ArrowRight:i+1,Home:0,End:ids.length-1}[e.key];
      if(to!==undefined&&ids[to]){e.preventDefault();track.children[to].firstElementChild.focus();}
    };
    function sync(){
      const current=ui.session(),collapsed=side.inert,view=ui.current().view;
      const wasHidden=strip.hidden;
      strip.hidden=!collapsed;
      if(!collapsed){picker.hidePopover();return;}
      const byId=new Map(sessions().map(s=>[s.id,s]));
      // Discard abandoned empty chats, retaining every draft and connected folder.
      ids=ids.filter(id=>{
        const s=byId.get(id);
        return s&&(id===current.id||s.messages.length||s.project||draftTitle(s));
      });
      if(!initialized){
        ids=[current.id,...recent().filter(s=>s.id!==current.id).slice(0,2).map(s=>s.id)];
        initialized=true;
      }
      if(!ids.includes(current.id))ids.push(current.id);
      const old=new Map(Array.from(track.children,n=>[n.dataset.id,n]));
      for(const [id,node] of old)if(!ids.includes(id))node.remove();
      for(const id of ids){
        const s=byId.get(id),name=label(s),folder=project(s);
        const item=old.get(id)||tab(id),[open,close]=item.children;
        const selected=id===current.id&&view==='chat';
        item.classList.toggle('st-active',selected);
        item.classList.toggle('is-streaming',id===ui.streamingSessionId?.());
        if(selected)open.setAttribute('aria-current','page');else open.removeAttribute('aria-current');
        const title=(folder?folder+' / ':'')+name;
        if(open.title!==title){
          const text=el('span','st-name',name);text.dir='auto';
          open.replaceChildren(badge(s),text);
          open.title=title;
          close.setAttribute('aria-label','Close tab: '+name);
        }
        close.hidden=ids.length===1;
        if(!old.has(id))track.append(item);
      }
      if(wasHidden||current.id!==lastId||view!==lastView)fitTabs();
      lastId=current.id;lastView=view;
    }
    return sync;
  };
  return render;
};
