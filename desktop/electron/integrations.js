(() => {
  'use strict';
  const $=id=>document.getElementById(id),host=window.wizzaHost;
  const draw={
    globe:'M3 12a9 9 0 1 1 18 0 9 9 0 1 1-18 0M3 12h18M12 3q-8 9 0 18 8-9 0-18',
    shield:'M12 2 3.5 6v5q0 7 8.5 11 8.5-4 8.5-11V6zM8 12l3 3 5-6',
    folder:'M3 6h8l2 2h8v12H3zM3 8V4h7l2 2',
    terminal:'M3 4h18v16H3zM7 9l3 3-3 3m6 0h4',
    plug:'M9 3v5m6-5v5M6 8h12v4a6 6 0 0 1-12 0zM12 18v3',
    unlock:'M7 11V7a5 5 0 0 1 10 0M5 11h14v10H5zM12 15v2',
    bolt:'m14 2-11 12h8l-1 8 11-13h-8z',
    chat:'M4 4h16v13H9l-5 4zM8 9h8M8 13h5',
    search:'M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0M16 16l5 5',
    git:'M5 5a2 2 0 1 1 4 0 2 2 0 1 1-4 0M7 7v10m-2 2a2 2 0 1 1 4 0 2 2 0 1 1-4 0M7 15q10 0 10-8m-2-2a2 2 0 1 1 4 0 2 2 0 1 1-4 0',
    edit:'M5 16 17 4l3 3L8 19l-5 2zM14 7l3 3',
    check:'m5 12 4 4L19 6',close:'M6 6l12 12M18 6 6 18',
    add:'M5 12h14M12 5v14',down:'m6 9 6 6 6-6',
    reload:'M20 10a8 8 0 1 0-1 6M20 4v6h-6',import:'M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5'
  };
  const icon=id=>'<svg width="16" height="16" viewBox="0 0 24 24" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.7" fill="none" aria-hidden="true"><path d="'+draw[id]+'"/></svg>';
  const modes=[['ask','Ask','Review each file change and command.','shield'],['smart-auto','Smart Auto','Allow new text documents, folders and simple checks.','bolt'],['auto','Auto','Allow workspace file edits, folders and simple checks.','edit'],['full-access','Full Access','Skip reviews for enabled tools, commands and MCP.','unlock']];
  document.addEventListener('DOMContentLoaded',()=>{
    document.body.insertAdjacentHTML('beforeend',
      '<dialog id="approval-card" aria-labelledby="approval-title"><div class="ap-top"><i></i><div><small></small><h2 id="approval-title"></h2></div><button id="ap-close" aria-label="Decline and close">'+icon('close')+'</button></div>'+
      '<div class="ap-context"></div><pre dir="ltr"></pre><div class="ap-warning">'+icon('shield')+'<span></span></div><footer><small></small><button id="ap-deny" autofocus>Decline</button><button id="ap-allow">Run once</button></footer></dialog>');
    const card=$('approval-card');
    let resolveCurrent,activeId;
    function finish(value){
      const resolve=resolveCurrent;
      resolveCurrent=null;activeId=null;
      if(card.open)card.close();
      card.querySelector('pre').textContent='';
      resolve?.(value);
    }
    function ask(data){
      if(resolveCurrent)return Promise.resolve(false);
      return new Promise(resolve=>{
        activeId=data.id;resolveCurrent=resolve;
        card.querySelector('i').innerHTML=icon(data.title==='Web search'?'globe':data.title==='PowerShell'||data.title==='Node.js'?'terminal':data.title.startsWith('MCP')?'plug':'shield');
        card.querySelector('.ap-top small').textContent=data.title;
        $('approval-title').textContent=data.message;
        card.querySelector('.ap-context').textContent=data.context||'';
        card.querySelector('pre').textContent=data.detail;
        card.querySelector('.ap-warning').hidden=!data.warning;
        card.querySelector('.ap-warning span').textContent=data.warning||'';
        card.querySelector('footer small').textContent=modes.find(m=>m[0]===data.mode)?.[1]||'';
        $('ap-deny').textContent=data.buttons[0];
        $('ap-allow').textContent=data.buttons[1];
        card.showModal();
        $('ap-deny').focus({preventScroll:true});
      });
    }
    card.oncancel=e=>{e.preventDefault();finish(false);};
    $('ap-deny').onclick=$('ap-close').onclick=()=>finish(false);
    $('ap-allow').onclick=()=>finish(true);
    host.addEventListener('approval-request',async data=>host.decide(data.id,await ask(data)));
    host.addEventListener('approval-dismiss',id=>{if(activeId===id)finish(false);});
    const buttons=$('approval-modes');
    buttons.innerHTML=modes.map(([key,title,detail,shape])=>'<button data-mode="'+key+'"><span>'+icon(shape)+title+'<i></i></span><small>'+detail+'</small></button>').join('');
    const menu=$('wz-tool-menu'), choices=$('wz-permissions'), tools=$('wz-tools');
    choices.innerHTML=modes.map(([key,title,,shape])=>
      '<button type="button" data-permission="'+key+'">'+icon(shape)+'<span>'+title+'</span>'+icon('check')+'</button>').join('');
    const note=$('pref-tools').querySelector('.approval-note');
    note.setAttribute('role','status');
    const normalNote=note.textContent;
    function select(value){
      const full=value==='full-access';
      document.documentElement.dataset.approval=value;
      const [,name,,shape]=modes.find(([key])=>key===value);
      tools.innerHTML=icon(shape)+'<span>'+name+'</span>'+icon('down');
      tools.title='Permissions · '+name;
      tools.setAttribute('aria-label','Permissions: '+name);
      for(const b of choices.children)b.setAttribute('aria-pressed',String(b.dataset.permission===value));
      note.textContent=full?
        'Full Access stays on across local chats and restarts. Web searches send queries without review. Enabled commands and MCP tools can access the network and files outside your project using your Windows account.':
        value==='ask'?normalNote:'Simple checks are Get-Date, Get-Host and Get-Location. Other commands, Node scripts, web searches and MCP calls still ask.';

      for(const b of buttons.children)b.setAttribute('aria-pressed',String(b.dataset.mode===value));
    }
    // One host-backed setting for both pickers. Keep the last confirmed
    // selection visible until the controller accepts the change.
    const allChoices=[...buttons.children,...choices.children];
    async function mode(value){
      for(const b of allChoices)b.disabled=true;
      try{
        select(await host.approvalMode(value));
        if(value&&menu.matches(':popover-open')){menu.hidePopover();tools.focus();}
      }catch{window.wizzaUI.toast('Unable to update approval settings');}
      finally{for(const b of allChoices)b.disabled=false;}
    }
    for(const b of allChoices)b.onclick=()=>mode(b.dataset.mode||b.dataset.permission);
    mode();
    $('pref-refresh').innerHTML=icon('reload');
    $('pref-import').innerHTML=icon('import')+'Import JSON';
    $('pref-mcp').innerHTML=icon('add')+'Add server';
    $('pref-import').onclick=()=>openEditor('json');
    $('pref-refresh').onclick=()=>window.WizzaTools.request('list');
    $('pref-mcp').title='Add a local or remote MCP server';
    $('pref-mcp').onclick=()=>openEditor('stdio');
    const dialog=$('wz-mcp');
    $('wz-mcp-json').insertAdjacentHTML('beforebegin',
      '<div id="mcp-choices"><button data-kind="stdio">Local · stdio</button><button data-kind="http">Remote · HTTP</button><button data-kind="json">Import JSON</button></div>'+
      '<section id="mcp-fields"><label>Name<input id="mcp-name" placeholder="my-server" autocomplete="off"></label>'+
      '<label><span id="mcp-target-label">Command</span><input id="mcp-target" spellcheck="false" autocomplete="off"></label>'+
      '<label id="mcp-args-label">Arguments · one per line<textarea id="mcp-args" rows="3" spellcheck="false" placeholder="C:\\tools\\server.js"></textarea></label>'+
      '<label><span id="mcp-secret-label"></span><textarea id="mcp-secret" rows="2" spellcheck="false" autocomplete="off"></textarea></label></section>'+
      '<p id="mcp-guide"></p>');
    $('wz-mcp-save').textContent='Save server';
    let kind='stdio',editing=null;
    const kinds=[...document.querySelectorAll('#mcp-choices button')];
    function transport(value){
      kind=value;
      for(const b of kinds)b.setAttribute('aria-pressed',String(b.dataset.kind===kind));
      $('wz-mcp-json').hidden=kind!=='json';
      $('mcp-fields').hidden=kind==='json';
      $('mcp-args-label').hidden=kind!=='stdio';
      $('mcp-target-label').textContent=kind==='http'?'Server URL':'Command';
      $('mcp-target').placeholder=kind==='http'?'https://example.com/mcp':'node';
      $('mcp-secret-label').textContent=(kind==='http'?'Headers':'Environment variables')+' · optional JSON';
      $('mcp-secret').placeholder=editing?.hasSecrets?'Leave blank to keep saved values. Enter {} to clear.':kind==='http'?'{"Authorization":"Bearer …"}':'{"NAME":"value"}';
      $('mcp-guide').textContent=kind==='json'?'Paste an mcpServers configuration. Matching server names will be replaced.':'Saved encrypted on this computer. Connect after saving to discover tools.'+(kind==='http'?' Use Streamable HTTP over HTTPS or local HTTP.':' Only launch programs you trust.');
      $('wz-mcp-save').textContent=kind==='json'?'Import servers':'Save server';
    }
    for(const b of kinds)b.onclick=()=>{if(b.dataset.kind!==kind){$('mcp-secret').value=$('mcp-target').value='';transport(b.dataset.kind);}};
    function reset(){
      for(const id of ['mcp-name','mcp-target','mcp-args','mcp-secret','wz-mcp-json'])$(id).value='';
      editing=null;
    }
    function openEditor(type,server){
      reset();
      editing=server;
      $('wz-mcp-title').textContent=server?'Edit MCP server':'Add MCP server';
      $('wz-mcp-error').textContent='';
      $('mcp-name').disabled=!!server;
      $('mcp-choices').hidden=!!server;
      $('wz-mcp-json').setAttribute('aria-label','MCP JSON configuration');
      if(server){
        $('mcp-name').value=server.name;
        $('mcp-target').value=server.fields.url||server.fields.command;
        $('mcp-args').value=(server.fields.args||[]).join('\n');
      }
      transport(type);
      if(!dialog.open)dialog.showModal();
      (type==='json'?$('wz-mcp-json'):server?$('mcp-target'):$('mcp-name')).focus();
    }
    dialog.onclose=reset;
    $('wz-mcp-save').onclick=async()=>{
      try{
        let data;
        if(kind==='json'){
          data=JSON.parse($('wz-mcp-json').value);
          if(!data?.mcpServers)throw Error('Include an mcpServers object.');
          data={mcpServers:data.mcpServers};
        }else{
          const name=$('mcp-name').value.trim(),target=$('mcp-target').value.trim();
          if(!name||!target)throw Error('Provide a name and a command or URL.');
          if(!editing&&window.WizzaTools.servers().some(s=>s.name===name))throw Error('Name already exists. Edit the saved server.');
          const secret=$('mcp-secret').value.trim();
          const cfg=kind==='http'?{url:target}:{command:target,args:$('mcp-args').value.split('\n').filter(s=>s.length)};
          if(secret)cfg[kind==='http'?'headers':'env']=JSON.parse(secret);
          data={mcpServers:{[name]:cfg},preserve:editing?.hasSecrets&&!secret?name:undefined};
        }
        if(await window.WizzaTools.request('save',data)){
          if(dialog.open)dialog.close();
          window.wizzaUI.toast('MCP settings saved');
        }
      }catch(e){$('wz-mcp-error').textContent=e instanceof SyntaxError?'Check your JSON syntax.':e.message;}
    };
    $('wz-manage').onclick=()=>{
      $('wz-tool-menu').hidePopover();
      $('preferencesTab').click();
      document.querySelector('#view-preferences [data-section=tools]').click();
    };
    const toolCount=n=>n+(n===1?' tool':' tools');
    function drawServers(){
      const api=window.WizzaTools;
      const list=$('pref-servers'),servers=api.servers();
      const connected=servers.filter(s=>s.connected);
      $('pref-count').textContent=servers.length?connected.length+' of '+servers.length+' connected · '+toolCount(api.external().length):'Connect local programs or remote servers to Wizza.';
      $('pref-status').textContent=dialog.open?'':api.error();
      list.replaceChildren();
      const locked=api.busy()||window.wizzaUI.streaming();
      for(const id of ['pref-refresh','pref-import','pref-mcp'])$(id).disabled=locked;
      if(!servers.length){
        list.innerHTML='<div class="server-empty">'+icon('plug')+'<div><b>No servers connected</b><p>Choose Add server for stdio or HTTP, or import an existing MCP configuration.</p></div></div>';
      }
      for(const s of servers){
        const row=document.createElement('div');
        row.className='server-item';
        row.innerHTML='<i>'+icon(s.kind==='HTTP'?'plug':'terminal')+'</i><div><b></b><p></p></div><span></span>';
        row.querySelector('b').textContent=s.name;
        row.querySelector('p').textContent=s.kind+' · '+s.target;
        row.querySelector('span').textContent=s.connected?toolCount(s.tools.length):'Offline';
        row.classList.toggle('connected',s.connected);
        const btn=(label,fn)=>{
          const b=document.createElement('button');
          b.className='pref-action';b.textContent=label;b.onclick=fn;b.disabled=locked;
          row.append(b);
        };
        btn(s.connected?'Disconnect':'Connect',()=>api.request(s.connected?'disconnect':'connect',{name:s.name}));
        btn('Edit',async()=>{
          const saved=await host.mcp('edit',{name:s.name});
          if(saved.error)return window.wizzaUI.toast(saved.error);
          openEditor(s.kind==='HTTP'?'http':'stdio',{name:s.name,...saved});
        });
        btn('Remove',async()=>{
          if(await ask({title:'MCP server',message:'Remove this server?',detail:s.name,buttons:['Cancel','Remove']}))await api.request('remove',{name:s.name});
        });
        list.append(row);
      }
    }
    window.addEventListener('wizza-tools-changed',drawServers);
    drawServers();
    $('pref-filter').oninput=filter;
    function filter(){
      const q=$('pref-filter').value.trim().toLowerCase();
      let n=0;
      for(const group of $('pref-list').children){
        let hits=0;
        for(const row of group.querySelectorAll('label')){
          row.hidden=!(row.textContent+' '+row.querySelector('input').value+' '+group.dataset.name).toLowerCase().includes(q);
          if(!row.hidden)hits++;
        }
        group.hidden=hits===0;
        n+=hits;
      }
      $('pref-noresults').hidden=n!==0;
    }
    new MutationObserver(filter).observe($('pref-list'),{childList:true});
  });
  window.integrationIcon=icon;
})();