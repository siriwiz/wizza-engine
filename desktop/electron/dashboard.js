// Usage dashboard for Wizza Desktop. All dates use this computer's local calendar.
document.addEventListener('DOMContentLoaded', () => {
  const data=window.wizzaUsage, {day,shift,summarize}=data;
  const page=document.getElementById('view-dashboard');
  const $=id=>document.getElementById('db-'+id);
  const paths={
    token:'M12 2 2.5 7.5v9L12 22l9.5-5.5v-9L12 2Zm0 10L3 7m9 5 9-5m-9 5v10',
    input:'M5 5l14 14M6 19h13V6',output:'M5 19 19 5M6 5h13v13',
    reply:'M4 4h16a1 1 0 0 1 1 1v11a1 1 0 0 1-1 1H9l-6 4V5a1 1 0 0 1 1-1Zm3 5h10M7 13h6',
    export:'M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4',
    arrow:'M9 5l7 7-7 7',close:'m6 6 12 12M6 18 18 6',
    down:'m6 9 6 6 6-6'
  };
  function el(tag,cls,text) {
    const n=document.createElement(tag);
    if(cls)n.className=cls;
    if(text!=null)n.textContent=text;
    return n;
  }
  function icon(key) {
    return '<svg aria-hidden="true" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="'+paths[key]+'"/></svg>';
  }
  const fmt=new Intl.NumberFormat('en-US');
  const compact=new Intl.NumberFormat('en-US',{notation:'compact',maximumFractionDigits:1});
  const num=n=>n==null?'—':fmt.format(n);
  const short=n=>n==null?'—':n<10000?num(n):compact.format(n);
  const pct=n=>n==null?'—':(100*n).toFixed(1)+'%';
  const date=(key)=>new Date(Math.floor(key/10000),Math.floor(key/100)%100-1,key%100,12);
  const format=opts=>new Intl.DateTimeFormat('en-US',{month:'short',...opts});
  const labels={short:format({day:'numeric'}),month:format({}),year:format({day:'numeric',year:'numeric'}),
    full:format({weekday:'short',day:'numeric',year:'numeric'})};
  const stamp=(key,style='short')=>labels[style].format(date(key));
  const full=key=>stamp(key,'full');
  const nice=id=>id.replace(/^wizza\//i,'').replace(/^qwen38-flashnext/i,'Flash Next')
    .replace(/^qwen4/i,'Qwen4').replace(/^muse-glimmer/i,'Muse Glimmer').replace(/^nemochonk/i,'NemoChonk')
    .replace(/-[0-9a-f]{12}$/i,'').replace(/-/g,' ');
  const colors=['lime','purple','cyan','orange','rose','steel'];
  const color=i=>'var(--db-'+colors[Math.min(i,5)]+')';
  const grouped=(rows,fn)=>Map.groupBy(rows,fn);
  let range=30, model='', today, selected=[], chart='total';
  let historyReady=false, dayTimer;
  page.innerHTML=`
    <div class="db-wrap">
      <div class="db-top">
        <div><h1>Dashboard</h1><div id="db-period"></div></div>
        <div class="db-controls">
          <select class="db-filter" id="db-model" aria-label="Filter by model">
            <button type="button"><selectedcontent></selectedcontent></button>
          </select>
          <div id="db-ranges" role="group" aria-label="Reporting period">
            ${[7,30,90,365].map(n=>'<button data-range="'+n+'">'+(n===365?'1Y':n+'D')+'</button>').join('')}
          </div>
          <button id="db-export" title="Export filtered usage as CSV" aria-label="Export filtered usage as CSV">${icon('export')}</button>
        </div>
      </div>
      <div id="db-warning" role="status" hidden></div>
      <div id="db-metrics"></div>
      <div class="db-pair">
        <section class="db-box db-trend">
          <div class="db-head"><h2>Token usage</h2>
            <div id="db-series" role="group" aria-label="Token series">
              <button data-series="input"><i></i>Input</button><button data-series="output"><i></i>Output</button>
            </div>
          </div>
          <div id="db-chart"></div>
        </section>
        <section class="db-box db-mix"><div class="db-head"><h2>Model mix</h2><small>By tokens</small></div>
          <div id="db-donut"></div>
        </section>
      </div>
      <section class="db-box db-heat">
        <div class="db-head"><h2>Activity</h2><small id="db-year"></small>
          <div class="db-scale">Less ${[0,1,2,3,4].map(n=>'<i class="db-level-'+n+'"></i>').join('')} More</div>
        </div>
        <div class="db-cal-scroll"><div id="db-calendar" role="group" aria-label="Tokens per day over the last 365 days. Use arrows to move between dates."></div></div>
        <div id="db-streak"></div>
      </section>
      <section class="db-box db-details">
        <div class="db-head"><h2>Model performance</h2><button id="db-runs">View runs ${icon('arrow')}</button></div>
        <div class="db-scroll"><table><thead><tr><th>Model</th><th>Replies</th><th>Input</th><th>Output</th><th>Total tokens</th><th title="Weighted by input tokens with cache data">Cached</th><th title="Average time to first token">TTFT</th><th>Avg. tok/s</th></tr></thead>
        <tbody id="db-table"></tbody></table></div>
      </section>
      <section class="db-box db-pattern">
        <div class="db-head"><h2>Usage by hour</h2><small>Local time · Tokens</small></div>
        <div id="db-hours"></div>
        <div id="db-insights"></div>
      </section>
      <div class="db-foot"><span id="db-note"></span><button id="db-clear">Clear statistics</button></div>
    </div>`;
  const tip=el('div','db-tip');tip.hidden=true;tip.setAttribute('role','tooltip');document.body.append(tip);
  const modal=el('dialog','db-dialog');
  modal.setAttribute('aria-labelledby','db-title');
  modal.innerHTML=`<div class="db-head"><h2 id="db-title"></h2><form method="dialog"><button aria-label="Close">${icon('close')}</button></form></div><div id="db-body"></div>`;
  document.body.append(modal);
  function tooltip(target, title, lines) {
    const label=[title,...lines].join(' · ');
    target.setAttribute('aria-label',label);
    const show=()=>{
      tip.replaceChildren(el('b','',title),...lines.map(line=>el('span','',line)));
      tip.hidden=false;
      const r=target.getBoundingClientRect(), w=tip.offsetWidth,h=tip.offsetHeight;
      tip.style.left=Math.max(8,Math.min(innerWidth-w-8,r.x+(r.width-w)/2))+'px';
      tip.style.top=(r.top>h+12?r.top-h-8:Math.min(innerHeight-h-8,r.bottom+8))+'px';
    };
    target.onmouseenter=target.onfocus=show;
    target.onmouseleave=target.onblur=hideTip;
  }
  function hideTip(){tip.hidden=true;}
  page.addEventListener('scroll',hideTip,true);
  window.addEventListener('resize',hideTip);
  page.addEventListener('keydown',e=>{if(e.key==='Escape')hideTip();});
  function spark(points,index) {
    const high=Math.max(1,...points), width=92;
    const curve=points.map((v,i)=>[i*width/(points.length-1),28-24*v/high]);
    let line='M0 '+curve[0][1];
    for (let i=1;i<curve.length;i++) {
      const [x,y]=curve[i], [px,py]=curve[i-1], mid=(x+px)/2;
      line+=' C'+mid+' '+py+' '+mid+' '+y+' '+x+' '+y;
    }
    return `<svg class="db-spark" viewBox="0 0 92 30" aria-hidden="true">
      <defs><linearGradient id="db-grad-${index}" x1="0" y1="0" x2="0" y2="1">
      <stop stop-color="currentColor" stop-opacity=".32"/><stop offset="1" stop-color="currentColor" stop-opacity="0"/></linearGradient></defs>
      <path fill="url(#db-grad-${index})" d="${line} V30 H0 Z"/>
      <path fill="none" stroke="currentColor" stroke-width="1.55" d="${line}"/></svg>`;
  }
  function buckets(start, days, size, byDay) {
    const points=[];
    for(let i=0;i<days;i+=size) {
      const from=shift(start,i), rows=[];
      const span=Math.min(days-i,size);
      for(let j=0;j<span;j++) rows.push(...(byDay.get(shift(from,j))||[]));
      points.push({from,to:shift(from,span-1),rows,...summarize(rows)});
    }
    return points;
  }
  function metrics(current,previous,points) {
    $('metrics').replaceChildren();
    const tiles=[['total','Total tokens','token'],['input','Input tokens','input'],['output','Output tokens','output'],['count','Replies','reply']];
    tiles.forEach(([k,title,key],i)=>{
      const card=el('div','db-stat');
      card.style.setProperty('--stat',color(i));
      const missing=current.count>0 && current[k+'Known']===false;
      const diff=current[k]-previous[k], rate=!missing && previous[k]?diff/previous[k]:null;
      const value=missing?null:current[k];
      const text=rate!=null?(diff>0?'↗ ':diff<0?'↘ ':'')+pct(Math.abs(rate)):'—';
      card.innerHTML=`<div class="db-caption">${icon(key)}${title}</div>
        <strong title="${num(value)}">${short(value)}</strong>
        <div class="db-diff"><b class="${diff>0?'up':diff<0?'down':''}">${text}</b>
        <span>${missing?'Not reported':rate==null?'No prior data':'vs prior '+range+'d'}</span></div>
        ${spark(points.map(p=>p[k]),i)}`;
      $('metrics').append(card);
    });
  }
  function daySummary(p) {
    return [num(p.count&&!p.totalKnown?null:p.total)+' tokens · '+num(p.count)+' replies',
      num(p.count&&!p.inputKnown?null:p.input)+' input  ·  '+num(p.count&&!p.outputKnown?null:p.output)+' output',
      ...(p.partial?['Partial counts']:[])];
  }
  function drawChart(points) {
    const host=$('chart');
    host.replaceChildren();
    const peak=Math.max(...points.map(p=>p[chart]),1);
    const unit=10**Math.floor(Math.log10(peak/4));
    const step=Math.max(1,Math.ceil(peak/4/unit)*unit), max=4*step;
    const labelEvery=Math.max(1,Math.ceil(points.length/6));
    for(let i=0;i<=4;i++) {
      const rule=el('div','db-gridline');
      rule.style.bottom=i*25+'%';
      rule.append(el('span','',i?compact.format(i*step):'0'));host.append(rule);
    }
    const bars=el('div','db-bars');
    points.forEach((p,i)=>{
      const col=el('button','db-col');
      const caption=p.from===p.to?full(p.from):stamp(p.from)+' – '+stamp(p.to);
      col.style.setProperty('--order',i);
      for (const k of ['input','output']) {
        const bar=el('i','db-'+k);
        const value=chart==='total'||chart===k?p[k]:0;
        bar.style.height=(value/max*100)+'%';
        if(value)bar.style.minHeight='2px';
        col.append(bar);
      }
      if(i%labelEvery===0 && i<points.length-1) {
        const tick=el('span','',stamp(p.from));if((i/labelEvery)%2)tick.className='db-odd';
        col.append(tick);
      }
      tooltip(col,caption,daySummary(p));
      col.onclick=()=>showRuns(caption,p.rows);
      bars.append(col);
    });
    host.append(bars);
    if(!selected.length)host.append(el('div','db-blank','No activity in this period'));
    for(const b of $('series').children)b.setAttribute('aria-pressed',String(chart==='total'||chart===b.dataset.series));
  }

  function rank(rows) {
    return [...grouped(rows,r=>r.model)].map(([id,items])=>({id,items,...summarize(items)}))
      .sort((a,b)=>b.total-a.total||b.count-a.count);
  }
  function setModel(value) { model=value; render(); }
  // Use the native picker for focus, keyboard navigation, type-ahead and light dismissal.
  // Order and swatches match the unfiltered donut for the selected period.
  function modelPicker(models,period,groups) {
    const selector=$('model'), palette=new Map(), options=document.createDocumentFragment();
    const labels=new Set(), duplicates=new Set();
    for(const id of models) {
      const title=nice(id);
      if(labels.has(title))duplicates.add(title);
      labels.add(title);
    }
    function option(id,stats,swatch) {
      const title=id?(duplicates.has(nice(id))?id:nice(id)):'All models';
      const item=new Option('',id);
      const dot=el('i','db-swatch');
      if(id) {
        dot.style.background=swatch;
        palette.set(id,swatch);
      } else dot.innerHTML=icon('token');
      const total=stats?.totalKnown?short(stats.total):'—';
      item.title=(id||title)+' · '+(stats?.totalKnown?num(stats.total)+' tokens':'No reported tokens');
      item.append(dot,el('span','db-option-name',title),el('span','db-option-total',total));
      options.append(item);
    }
    option('',summarize(period));
    groups.forEach((g,i)=>option(g.id,g,color(i)));
    for(const id of models)if(!palette.has(id))option(id,null,'var(--quiet)');
    // Keep the button in place so selecting a filter never steals focus.
    selector.replaceChildren(selector.firstElementChild,options);
    selector.value=model;
    selector.title=model||'All models';
    return palette;
  }
  function drawModels(groups,stats,palette) {
    const list=el('div','db-legend'), ring=el('div','db-ring');
    const groupsShown=groups.length<=6?groups:groups.slice(0,5).concat({
      id:null,...summarize(groups.slice(5).flatMap(g=>g.items))
    });
    let arcs='',pos=0;
    $('table').replaceChildren();
    groupsShown.forEach((g,i)=>{
      const swatch=palette.get(g.id)||color(i);
      const share=stats.total?g.total/stats.total:0;
      const length=share*100, gap=groupsShown.length>1?Math.min(.95,length*.12):0;
      if(length)arcs+=`<circle cx="60" cy="60" r="50" pathLength="100" fill="none" stroke="${swatch}"
        stroke-width="13" stroke-dasharray="${length-gap} 100" stroke-dashoffset="${-pos}" />`;
      pos+=length;
      const item=el('button','db-key');
      const dot=el('i');dot.style.background=swatch;
      item.append(dot,el('span','',g.id?nice(g.id):'Other models'),el('b','',stats.total?pct(share):'—'));
      item.title=(g.id||'Other models')+' · '+num(g.total)+' tokens';
      item.onclick=()=>g.id?setModel(model===g.id?'':g.id):$('table').scrollIntoView({block:'nearest'});
      list.append(item);
    });
    ring.innerHTML=`<svg viewBox="0 0 120 120" aria-hidden="true"><circle cx="60" cy="60" r="50" fill="none" stroke="var(--line)" stroke-width="13"/>${arcs}</svg><div><strong>${num(groups.length)}</strong><small>${groups.length===1?'Model':'Models'}</small></div>`;
    if(!groups.length)list.append(el('small','','Model usage will appear here.'));
    $('donut').replaceChildren(ring,list);
    groups.forEach((g,i)=>{
      const tr=el('tr'),name=el('td'),btn=el('button','db-name'),marker=el('i');
      marker.style.background=palette.get(g.id)||color(i);
      btn.append(marker,el('span','',nice(g.id)));btn.title=g.id;
      btn.onclick=()=>showRuns(g.id,g.items);
      name.append(btn);tr.append(name);
      for(const val of [num(g.count),num(g.inputKnown?g.input:null),num(g.outputKnown?g.output:null),num(g.totalKnown?g.total:null),pct(g.cache),g.first==null?'—':num(Math.round(g.first))+' ms',g.speed?.toFixed(1)??'—'])tr.append(el('td','',val));
      $('table').append(tr);
    });
    if(!groups.length) {
      const t=el('td','db-empty','No replies recorded for this selection.');
      t.colSpan=8;const tr=el('tr');tr.append(t);$('table').append(tr);
    }
  }
  function calendar(byDay) {
    const start=shift(today,-364), offset=(date(start).getDay()+6)%7;
    const grid=$('calendar'), fragment=document.createDocumentFragment();
    grid.replaceChildren();
    const cols=Math.ceil((offset+365)/7);
    grid.style.setProperty('--weeks',cols);
    const days=buckets(start,365,1,byDay);
    const peak=Math.max(...days.map(p=>p.total));
    const active=days.filter(p=>p.count);
    let best=0,current=0, previous=0, lastMonth=-4;
    for (const [i,label] of [[0,'Mon'],[2,'Wed'],[4,'Fri'],[6,'Sun']]) {
      const text=el('span','db-weekday',label); text.style.gridArea=(i+2)+' / 1';fragment.append(text);
    }
    days.forEach((p,i)=>{
      const col=Math.floor((offset+i)/7)+2, row=(offset+i)%7+2;
      if((p.from%100===1 || i===0) && col-lastMonth>=3 && col<cols+1) {
        const text=el('span','db-month',stamp(p.from,'month'));
        text.style.gridArea='1 / '+col+' / 2 / span 2';fragment.append(text);lastMonth=col;
      }
      previous=current;current=p.count?current+1:0; best=Math.max(best,current);
      const level=p.total?Math.max(1,Math.ceil(Math.sqrt(p.total/peak)*4)):0;
      const cell=el('button','db-cell db-level-'+level);
      cell.style.gridArea=row+' / '+col;
      cell.dataset.day=p.from;
      cell.tabIndex=i===364?0:-1;
      if(i===364)cell.setAttribute('aria-current','date');
      tooltip(cell,full(p.from),daySummary(p));
      cell.onclick=()=>showRuns(full(p.from),p.rows);
      fragment.append(cell);
    });
    grid.append(fragment);
    const cells=grid.querySelectorAll('.db-cell');
    grid.onkeydown=e=>{
      const move={ArrowLeft:-7,ArrowRight:7,ArrowUp:-1,ArrowDown:1}[e.key];
      if(!move)return;
      const next=cells[[...cells].indexOf(e.target)+move];
      e.preventDefault();
      if(next) { e.target.tabIndex=-1;next.tabIndex=0;next.focus(); }
    };
    const scroller=grid.parentElement;
    scroller.scrollLeft=scroller.scrollWidth;
    const busy=days.findLast(p=>p.total===peak);
    $('year').textContent='Last 365 days';
    $('streak').replaceChildren();
    for (const [k,v] of [['Active days',num(active.length)],['Current streak',(current||previous)+'d'],['Longest streak',best+'d'],['Peak day',peak?stamp(busy.from)+' · '+short(peak):'—']]) {
      const line=el('span','',k);line.append(el('b','',v));$('streak').append(line);
    }
  }
  function drawHours(rows,stats) {
    const hourly=grouped(rows,r=>new Date(r.ts).getHours());
    const hours=Array.from({length:24},(_,i)=>summarize(hourly.get(i)||[]));
    const max=Math.max(...hours.map(h=>h.total));
    const label=i=>String(i).padStart(2,'0')+':00';
    const peak=hours.findIndex(h=>h.total===max);
    const host=$('hours'); host.replaceChildren();
    hours.forEach((h,i)=>{
      const hour=el('button','db-hour'), bar=el('i');
      bar.style.height=(h.total?Math.max(4,h.total*100/max):0)+'%';
      if(h.total&&h.total===max)bar.classList.add('peak');
      hour.append(bar);
      if(i%3===0)hour.append(el('span','',label(i)));
      const title=label(i)+' – '+label(i).slice(0,3)+'59';
      tooltip(hour,title,[num(h.total)+' tokens · '+num(h.count)+' replies']);
      hour.onclick=()=>showRuns(title,hourly.get(i)||[]);
      host.append(hour);
    });
    const insights=$('insights');insights.replaceChildren();
    const duration=rows.reduce((sum,r)=>sum+(r.ms||0),0);
    const seconds=Math.round(duration/1000);
    const time=seconds>=3600?Math.floor(seconds/3600)+'h '+Math.floor(seconds%3600/60)+'m':
      seconds>=60?Math.floor(seconds/60)+'m '+seconds%60+'s':seconds+'s';
    const measured=rows.filter(r=>r.input!=null&&r.output!=null&&!r.partial);
    const average=measured.length?num(Math.round(summarize(measured).total/measured.length)):'—';
    for(const [name,value] of [['Peak hour',max?label(peak):'—'],['Tokens / reply',average],
      ['Model requests',num(stats.rounds)],['Cached input',stats.cacheInput?num(stats.cached):'—'],
      ['Total response time',duration?time:'—']]) {
      const item=el('div');item.append(el('small','',name),el('b','',value));insights.append(item);
    }
  }
  function dialog(title) {
    hideTip();$('title').textContent=title;$('body').replaceChildren();modal.showModal();$('body').scrollTop=0;
  }
  function showRuns(title,rows) {
    dialog(title);
    const stats=summarize(rows);
    const intro=el('p','',num(stats.total)+' tokens · '+num(stats.count)+' replies · '+num(stats.rounds)+' model requests');
    $('body').append(intro);
    const sorted=[...rows].sort((a,b)=>b.ts-a.ts);
    const more=el('button','db-more','Show more');
    let index=0;
    function batch() {
      more.remove();
      for (const r of sorted.slice(index,index+50)) {
        const line=el('div','db-run');
        const title=el('b','',nice(r.model));title.title=r.model;
        const summary=el('div');
        summary.append(title,el('small','',new Date(r.ts).toLocaleString('en-US',{month:'short',day:'numeric',hour:'numeric',minute:'2-digit'})+' · '+r.status+' · '+r.rounds+' request'+(r.rounds===1?'':'s')));
        const detail=el('div');
        detail.append(el('b','',num(r.input)+' in · '+num(r.output)+' out'),el('small','',(r.tps==null?'—':r.tps.toFixed(1))+' tok/s · '+num(r.first)+' ms TTFT'));
        line.append(summary,detail);$('body').append(line);
      }
      index+=50;
      if(index<sorted.length)$('body').append(more);
    }
    more.onclick=batch;batch();
  }
  function download() {
    const quote=v=>'"'+String(v??'').replace(/^[\s]*[=+@-]/,"'$&").replaceAll('"','""')+'"';
    const header='timestamp_utc,model,status,requests,input_tokens,output_tokens,cached_tokens,cache_measured_input,avg_tokens_per_second,ttft_ms,duration_ms,partial';
    const lines=selected.map(r=>[new Date(r.ts).toISOString(),r.model,r.status,r.rounds,r.input,r.output,r.cacheInput?r.cached:null,r.cacheInput,r.tps,r.first,r.ms,!!r.partial||r.input==null||r.output==null].map(quote).join(','));
    const a=el('a');a.download='Wizza-usage-'+today+'-'+range+'d.csv';
    a.href=URL.createObjectURL(new Blob([[header,...lines].join('\r\n')],{type:'text/csv;charset=utf-8'}));
    a.click();setTimeout(()=>URL.revokeObjectURL(a.href),30000);
  }
  function render() {
    if(!page.classList.contains('active')||!historyReady)return;
    hideTip();
    today=day(Date.now());
    const start=shift(today,1-range), prior=shift(start,-range);
    const all=data.snapshot();
    const models=[...new Set(all.map(r=>r.model))].sort();
    if(!models.includes(model))model='';
    const past=all.filter(r=>day(r.ts)<=today);
    const period=past.filter(r=>day(r.ts)>=start);
    const groups=rank(period), palette=modelPicker(models,period,groups);
    const filtered=model?past.filter(r=>r.model===model):past;
    selected=model?period.filter(r=>r.model===model):period;
    const previous=filtered.filter(r=>day(r.ts)>=prior && day(r.ts)<start);
    const byDay=grouped(filtered,r=>day(r.ts)), stats=summarize(selected);
    const interval=range===365?7:range===90?3:1;
    const points=buckets(start,range,interval,byDay);
    page.querySelector('.db-trend h2').textContent='Token usage'+(interval>1?' · '+interval+'d':'');
    $('period').textContent=stamp(start,Math.floor(start/10000)===Math.floor(today/10000)?'short':'year')+' – '+stamp(today,'year')+'  ·  Desktop chats';
    $('warning').hidden=!data.failed();
    $('warning').textContent=data.failed()?'Local statistics storage unavailable. These figures may be incomplete.':'';
    for(const btn of $('ranges').children)btn.setAttribute('aria-pressed',String(+btn.dataset.range===range));
    metrics(stats,summarize(previous),points);
    drawChart(points);drawModels(model?groups.filter(g=>g.id===model):groups,stats,palette);calendar(byDay);drawHours(selected,stats);
    $('export').disabled=$('runs').disabled=!selected.length;
    $('clear').disabled=!all.length;
    $('note').textContent=(stats.partial?num(stats.partial)+(stats.partial===1?' reply has':' replies have')+' partial token counts. ':'')+
      'Reported tokens only. Statistics stay on this device after chats are deleted.';
    $('series').onclick=e=>{
      const button=e.target.closest('button');
      if(!button)return;
      chart=chart==='total'?(button.dataset.series==='input'?'output':'input'):'total';
      drawChart(points);
    };
    clearTimeout(dayTimer);
    dayTimer=setTimeout(render,Math.max(1000,new Date().setHours(24,0,0,100)-Date.now()));
  }
  $('model').onchange=e=>setModel(e.target.value);
  $('ranges').onclick=e=>{if(e.target.dataset.range){range=+e.target.dataset.range;render();}};
  $('runs').onclick=()=>showRuns('Recent runs',selected);
  $('export').onclick=download;
  $('clear').onclick=async()=>{
    if(await window.wizzaConfirm('resetUsage'))data.reset();
  };
  window.addEventListener('wizza-usage-changed',render);
  new MutationObserver(()=>{
    if(page.classList.contains('active'))render();
    else { hideTip();clearTimeout(dayTimer); }
  }).observe(page,{attributes:true,attributeFilter:['class']});
  window.wizzaUI.importUsage().then(()=>{historyReady=true;render();});
});
