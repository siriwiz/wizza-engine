(() => {
  'use strict';
  const $=id=>document.getElementById(id);
  const builtins={
    search_web:'Web search',read_web_page:'Read web page',
    update_plan:'Update plan',publish_artifact:'Publish preview',read_artifact:'Read preview',edit_artifact:'Edit preview',
    list_files:'List files',glob_files:'Match files',search_files:'Search text',read_file:'Read file',read_files:'Batch read',
    code_outline:'Code outline',find_symbol:'Find symbol',create_file:'Create file',apply_patch:'Apply patch',
    apply_patch_set:'Apply patch set',move_file:'Move file',delete_file:'Delete file',
    git_history:'Git history',make_directory:'Create folder',check_diagnostics:'Check syntax',inspect_preview:'Inspect preview',
    run_node_check:'Run Node check',read_tool_output:'Read long output',
    git_status:'Git status',git_diff:'Git diff',run_command:'Run PowerShell',
    start_project_job:'Start background job',list_project_jobs:'List background jobs',job_status:'Job status',stop_project_job:'Stop background job'
  };
  let disabled=new Set(),servers=[],ui,el,previous,error='',busy=false;
  try {
    const saved=JSON.parse(localStorage.getItem('wizza.disabledTools')||'[]');
    if(Array.isArray(saved))disabled=new Set(saved);
  }catch{}
  const external=()=>servers.flatMap(s=>s.tools.map(t=>({...t,label:s.name+' · '+t.name})));
  const label=id=>external().find(t=>t.spec.function.name===id)?.label||builtins[id]||id;
  function select(tools) {
    return [...tools,...external().map(t=>t.spec)].filter(t=>!disabled.has(t.function.name));
  }
  function option(id,title,enabled){
    const row=el('label',''),check=el('input','');
    check.type='checkbox';
    check.value=id;
    check.checked=!disabled.has(id);
    check.disabled=!enabled;
    check.onchange=()=>{
      if(check.checked)disabled.delete(id);else disabled.add(id);
      try{localStorage.setItem('wizza.disabledTools',JSON.stringify([...disabled]));}catch{}
      queueMicrotask(updateCounts);
    };
    row.append(el('span',title),check);
    return row;
  }
  function refresh(session,local,agent) {
    const linked=!!session?.project?.id;
    const state=[linked,local,agent,ui.streaming(),busy].join('/');
    if(previous===state)return;
    previous=state;
    $('wz-manage').disabled=busy;
    window.dispatchEvent(new Event('wizza-tools-changed'));
  }
  function update(){
    previous=null;
    refresh(ui.session(),ui.local(),$('wz-agent').getAttribute('aria-pressed')==='true');
    $('wz-mcp-error').textContent=error;
    $('wz-mcp-save').disabled=busy;
  }
  async function request(action,data={}) {
    if(busy)return false;
    busy=true;error='';
    if(action!=='list')update();
    try {
      const response=await window.wizzaHost.mcp(action,data);
      if(response.servers)servers=response.servers;
      error=response.error||'';
      return !error;
    } catch(e){error=e.message;}
    finally{busy=false;update();}
  }
  function mount(deps){
    ({ui,el}=deps);
    const {icon,button}=deps;
    const control=document.querySelector('.composer .controls [data-settings]');
    control.outerHTML='<button type="button" id="wz-chat-mode" popovertarget="wz-mode-menu" aria-haspopup="dialog">'+
      icon('chat')+'<span>Chat</span>'+icon('down')+'</button>';
    document.body.insertAdjacentHTML('beforeend',
      '<div popover id="wz-mode-menu" role="dialog" aria-label="Chat mode">'+
      '<button type="button" id="wz-chat">'+icon('chat')+'<span>Chat</span>'+icon('done')+'</button>'+
      '<button type="button" id="wz-agent">'+icon('agent')+'<span>Agent</span>'+icon('done')+'</button></div>');
    $('wz-footer').insertAdjacentHTML('beforeend','<button id="wz-tools" popovertarget="wz-tool-menu" aria-haspopup="dialog" aria-label="Permissions">'+
      '<span>Permissions</span>'+icon('down')+'</button>');
    document.body.insertAdjacentHTML('beforeend',
      '<div popover id="wz-tool-menu" role="dialog" aria-label="Permissions">'+
      '<div id="wz-permissions" role="group" aria-label="Approval level"></div>'+
      button('wz-manage','Tools & integrations','code','Tools & integrations')+'</div>'+
      '<dialog id="wz-mcp" aria-labelledby="wz-mcp-title"><div><strong id="wz-mcp-title">MCP servers</strong>'+button('wz-mcp-close','Close','close')+'</div>'+

      '<textarea spellcheck="false" id="wz-mcp-json"></textarea><div><span id="wz-mcp-error" role="alert"></span><button id="wz-mcp-save">Save configuration</button></div></dialog>');
    $('wz-mcp-json').placeholder=JSON.stringify({mcpServers:{example:{command:'node',args:['C:\\tools\\server.js']}}},null,2);
    $('wz-mcp-close').onclick=()=>$('wz-mcp').close();
    request('list');
  }
  function updateCounts(){
    for(const group of document.querySelectorAll('#pref-list .tool-group')){
      group.querySelector('small').textContent=group.querySelectorAll('input:checked').length+' / '+group.querySelectorAll('input').length;
    }
  }
  function settings(list,count,enabled){
    const groups=[
      ['Public web','globe',['search_web','read_web_page']],
      ['Plan & preview','chat',['update_plan','publish_artifact','read_artifact','edit_artifact','read_tool_output']],
      ['Explore files','search',['list_files','glob_files','search_files','read_file','read_files']],
      ['Workspace changes','edit',['make_directory','create_file','apply_patch','apply_patch_set','move_file','delete_file']],
      ['Code intelligence','folder',['code_outline','find_symbol','check_diagnostics','inspect_preview']],
      ['Git','git',['git_status','git_diff','git_history']],
      ['Terminal','terminal',['run_command','run_node_check','start_project_job','list_project_jobs','job_status','stop_project_job']]
    ];
    const extra=external();
    if(extra.length)groups.push(['MCP tools','plug',extra.map(t=>t.spec.function.name)]);
    const info={
      search_web:'Send a query to DuckDuckGo or Bing and get links and snippets. No folder required.',
      read_web_page:'Fetch and read clean text from one public HTTP(S) page.',
      update_plan:'Track steps and progress',publish_artifact:'Open a file in Preview',read_artifact:'Read a chat preview',edit_artifact:'Update a chat preview',
      list_files:'Browse project folders',glob_files:'Match files by path pattern',search_files:'Find text in project files',read_file:'Read a text file',read_files:'Read a set of files',read_tool_output:'Page through longer results',
      make_directory:'Add a project folder',create_file:'Write a new file',apply_patch:'Replace matching text',
      apply_patch_set:'Review and update multiple files atomically',move_file:'Rename or move a project file',delete_file:'Delete a project file after approval',
      code_outline:'List declarations and lines',find_symbol:'Locate definitions by name',check_diagnostics:'Check HTML, inline JS, JS and JSON',
      inspect_preview:'Verify rendered HTML, DOM, console and layout in headless Chromium',
      git_status:'List local changes',git_diff:'Review unstaged changes',git_history:'Show recent commits',
      run_command:'Run PowerShell commands',run_node_check:'Run a JavaScript check file',
      start_project_job:'Start a background dev server or watcher',list_project_jobs:'List running project jobs',
      job_status:'Read status and logs of a background job',stop_project_job:'Stop a running project job'
    };
    const rows=groups.map(([title,shape,ids])=>{
      const group=el('div','','tool-group');
      group.dataset.name=title;
      const heading=el('div','','tool-head');
      heading.innerHTML=window.integrationIcon(shape);
      heading.append(el('b',title),el('small',''));
      group.append(heading);
      for(const id of ids){
        const row=option(id,label(id),enabled),text=row.querySelector('span');
        const subtitle=info[id]||extra.find(t=>t.spec.function.name===id)?.spec.function.description;
        text.append(el('p',subtitle||''));
        row.title=id;
        group.append(row);
      }
      return group;
    });
    list.replaceChildren(...rows);
    updateCounts();
  }
  window.WizzaTools={mount,refresh,select,label,settings,request,external,servers:()=>servers,busy:()=>busy,error:()=>error};
})();
