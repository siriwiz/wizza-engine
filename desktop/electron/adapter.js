// Inserted in Studio's boot closure for the Electron renderer only.
const advancedFields=[
  ['min_p','Min P',0,1],['repetition_penalty','Repeat penalty',0.01,2],
  ['presence_penalty','Presence penalty',-2,2],['frequency_penalty','Frequency penalty',-2,2]
];
const studioOptions=chatOptions;
chatOptions=(settings,local)=>{
  const options=studioOptions(settings,local);
  if(local && samplingSource(settings,local)===settings)for(const [key,,min,max] of advancedFields){
    const value=settings.desktopSampling?.[key];
    if(Number.isFinite(value)&&value>=min&&value<=max)options[key]=value;
  }
  return options;
};
const studioMonitor=paintMonitor;
paintMonitor=data=>{studioMonitor(data);window.wizzaUI.refreshRail?.(data);window.wizzaUI.refreshUsage?.(data);};
openSettings=(connection=false)=>window.wizzaUI.showSettings(!!connection);
window.wizzaUI={
  usedContext, persist:saveState,
  importUsage:()=>window.wizzaUsage.importHistory(state.sessions),
  refreshTheme:()=>{if(state.activeView==='xray')paintMonitor(state.telemetry);},
  queuePoll,telemetry:()=>state.telemetry,
  samplingLimits:advancedFields,
  samplingValue:key=>samplingSource(state.settings,isLocalWizzaBase(state.settings.baseUrl)).desktopSampling?.[key],
  setSampling(key,value){
    const source=samplingSource(state.settings,this.local());
    const next=source.desktopSampling??={};
    if(Number.isFinite(value))next[key]=value;else delete next[key];
    if(source===state.settings)saveState();
    else{
      source.edited=true;
      if(source.temp!==0)$('samplingInfo').textContent=source.label+' · Custom';
    }
  },
  streamingSessionId:()=>state.streamingSessionId,
  scrollChat:(force=false)=>scrollToBottom(force),
  isChatFollowing:()=>chatAutoFollow,
  local:()=>isLocalWizzaBase(state.settings.baseUrl), poll:pollTelemetry,
  streaming:()=>state.isStreaming, toast:showToast, session:()=>getActiveSession(),
  contextLength:()=>state.telemetry?.max_context,
  contextCap(model){
    const value=Number(localStorage.getItem('contextCap:'+model.key));
    return model.contexts?.includes(value)?value:undefined;
  },
  resetQuickSampling(){
    if(samplingSource(state.settings,this.local())!==state.settings)return this.resetModelSampling();
    delete state.settings.desktopSampling;
    for(const [, ,field] of samplingFields)state.settings[field]=null;
    // Reuse the Studio handler that persists settings and synchronizes all controls.
    $("selThinking").dispatchEvent(new Event("change"));
  },
  localBase(){
    if(!this.local())state.settings.apiKey='';
    state.settings.baseUrl=DEFAULT_LOCAL_BASE;
    state.settings.model='';
    saveState();refreshEndpointUiAndSnippets();
  },
  current:()=>({view:state.activeView,id:getActiveSession().id}),
  exists:item=>item.view!=='chat'||state.sessions.some(s=>s.id===item.id),
  go(item){
    if(!this.exists(item))return;
    if(item.view==='chat'&&state.activeSessionId!==item.id){
      rememberDraft();
      state.activeSessionId=item.id;
      saveState();renderSessionList();renderChatMessages();
    }
    switchView(item.view);return true;
  },
  revise(msg,text){
    const sess=getActiveSession(),index=sess.messages.indexOf(msg);
    if(index<0||state.isStreaming)return;
    const scroll=$('chatScroll'),top=scroll.scrollTop;
    if(text===null){
      if(msg.attachments?.length)attachments.clear({messages:[msg]});
      window.WizzaForgetTraces?.([msg.id]);
      sess.messages.splice(index,1);
    }else{
      if(!text||msg.content===text)return;
      if(msg.role==='assistant')window.WizzaForgetTraces?.([msg.id]);
      msg.content=text;msg.edited=true;
    }
    if(!index)sess.title=sess.messages.find(m=>m.role==='user')?.content.slice(0,56)||'New chat';
    sess.updatedAt=Date.now();
    saveState();renderSessionList();renderChatMessages();
    scroll.scrollTop=top;
  }
};
// Keep Desktop's workspace tree independent of the flat Studio chat list.
renderSessionList=window.wizzaSessionTree({
  sessions:()=>state.sessions, draftTitle, deleteSession, trash:icon('trash'),
  start(project){
    const ui=window.wizzaUI;
    if(project&&!ui.local())return showToast('Connect to the local engine to use a workspace folder.');
    rememberDraft();
    const current=getActiveSession();
    const blank=!current.messages.length&&!draftTitle(current);
    const session=blank&&(!current.project||current.project.id===project?.id)?current:createNewSession(false);
    if(project)session.project=project;
    saveState();
    renderSessionList();renderChatMessages();switchView('chat');
    $('chatInput').focus();
  }
});
window.wizzaUI.refreshSessionList=renderSessionList;
// Use the same renderer for stored messages and the final stream update.
buildMetricsHtml=function compactMetrics(metrics){
  if(!metrics)return '';
  const tags=[];
  const detail=[Number.isFinite(metrics.totalMs)?totalLabel(metrics):'',
    Number.isFinite(metrics.ttftMs)?metrics.ttftMs+' ms to first token':''].filter(Boolean).join(' · ');
  const tag=(path,text,tip=detail)=>'<span title="'+escapeHtml(tip)+'"><svg aria-hidden="true" viewBox="0 0 24 24">'+path+'</svg>'+escapeHtml(text)+'</span>';
  if(Number.isFinite(metrics.totalMs)){
    const time=elapsed(metrics.totalMs);
    tags.push(tag('<circle cx="12" cy="12" r="9"/><path d="M12 6.5V12l3.5 2"/>',time));
  }
  if(metrics.tps)tags.push(tag('<path d="M4 18a9 9 0 1 1 16 0M12 14l5-6"/><circle cx="12" cy="14" r="1.35"/>',metrics.tps+' tok/s',metrics.answerTps?'All rounds · '+metrics.tps+' tok/s  /  Final round · '+metrics.answerTps+' tok/s':detail));

  if(['stopped','error','limit','incomplete'].includes(metrics.status))tags.push('<span class="incomplete">'+escapeHtml(({stopped:'Stopped',incomplete:'No final answer',error:'Failed',limit:'Token limit'})[metrics.status])+'</span>');
  else if(!tags.length&&detail)tags.push('<span>'+escapeHtml(detail)+'</span>');
  return tags.join('');
};
