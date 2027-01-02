'use strict';
const {policy}=require('./approvals.cjs');
const {isIP}=require('node:net');
const dns=require('node:dns').promises;
const providers=[
  ['DuckDuckGo','https://html.duckduckgo.com/html/'],
  ['Bing','https://www.bing.com/search?format=rss']
];

function queryText(input){
  if(typeof input!=='string'||!input.trim()||input.length>400||/[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]/.test(input))
    throw Error('Enter a single-line search query up to 400 characters.');
  return input.trim();
}

function scope(input){
  const sites=[];
  const query=queryText(input).replace(/(^|\s)site:(\S+)/gi,(all,space,value)=>{
    try{
      const host=new URL(/^https?:\/\//i.test(value)?value:'https://'+value).hostname;
      sites.push(host);
      return space+'site:'+host;
    }catch{return all;}
  });
  return {query,sites};
}

function sourceUrl(raw,sites){
  try{
    let url=new URL(raw.startsWith('//')?'https:'+raw:raw);
    if(url.hostname==='duckduckgo.com'&&url.pathname==='/l/')url=new URL(url.searchParams.get('uddg'));
    if(!/^https?:$/.test(url.protocol)||url.username||url.password||url.port||url.href.length>1400)return;
    const host=url.hostname.replace(/\.$/,'');
    if(!host.includes('.')||isIP(host)||host.startsWith('[')||/\.(localhost|local|internal|lan)$/.test(host))return;
    if(sites.length&&!sites.some(s=>host===s||host.endsWith('.'+s)))return;
    url.hash='';
    return url.href;
  }catch{return;}
}

// Parse inert provider responses. No result page, image or script is fetched.
function* walk(root){
  const stack=[root];
  while(stack.length){
    const node=stack.pop();
    if(['script','style','template'].includes(node.tagName))continue;
    yield node;
    const children=node.childNodes||[];
    for(let i=children.length-1;i>=0;i--)stack.push(children[i]);
  }
}
const attr=(node,key)=>node?.attrs?.find(a=>a.name===key)?.value||'';
const hasClass=(node,key)=>attr(node,'class').split(/\s+/).includes(key);
function plain(node){
  if(!node)return '';
  let text='';
  for(const n of walk(node))if(n.nodeName==='#text')text+=n.value;
  return text.replace(/\s+/g,' ').trim();
}
function parseResults(body,engine,sites=[]){
  const rss=engine==='Bing';
  // In HTML, link is void and title uses RCDATA. Keep RSS fields as normal elements.
  if(rss)body=body.replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g,'$1').replace(/<(\/?)(link|title)\b/gi,'<$1rss-$2');
  const root=require('./html-check.cjs').parse(body);
  const results=[];
  for(const node of walk(root)){
    if(rss?node.tagName!=='item':!hasClass(node,'result')||hasClass(node,'result--ad'))continue;
    const nodes=[...walk(node)];
    const field=(tag,cls)=>nodes.find(n=>rss?n.tagName===tag:hasClass(n,cls));
    const link=field('rss-title','result__a');
    const title=plain(link).slice(0,250);
    const url=sourceUrl(rss?plain(field('rss-link')):attr(link,'href'),sites);
    if(!url||!title||results.some(row=>row.url===url))continue;
    results.push({title,url,description:plain(field('description','result__snippet')).slice(0,650)});
    if(results.length===8)break;
  }
  return results;
}

async function readBody(response){
  const chunks=[];
  let size=0;
  for await(const chunk of response.body){
    size+=chunk.length;
    if(size>1048576)throw Error('response too large');
    chunks.push(chunk);
  }
  return Buffer.concat(chunks).toString('utf8');
}

async function searchWeb(input,signal=new AbortController().signal,request=fetch){
  const {query,sites}=scope(input),failures=[];
  for(const [engine,endpoint] of providers){
    signal.throwIfAborted();
    const target=new URL(endpoint);
    target.searchParams.set('q',query);
    try{
      const res=await request(target,{signal:AbortSignal.any([signal,AbortSignal.timeout(8000)]),
        redirect:'error',credentials:'omit',headers:{'User-Agent':'WizzaDesktop/1.0',Accept:'text/html,application/rss+xml,application/xml'}});
      if(res.status!==200){await res.body?.cancel();throw Error('HTTP '+res.status);}
      const results=parseResults(await readBody(res),engine,sites);
      signal.throwIfAborted();
      if(results.length)return {engine,query,results};
      failures.push(engine+' returned no matching sources');
    }catch(e){
      signal.throwIfAborted();
      failures.push(engine+' '+(e.name==='TimeoutError'?'timed out':e.message));
    }
  }
  throw Error('Web search unavailable. '+failures.join('. ')+'.');
}

function isPrivateIp(raw){
  if(typeof raw!=='string'||!raw)return true;
  const ip=raw.toLowerCase().replace(/^\[|\]$/g,'');
  if(ip.startsWith('::ffff:')){
    const mapped=ip.slice(7);
    if(isIP(mapped)===4)return isPrivateIp(mapped);
  }
  const kind=isIP(ip);
  if(kind===4){
    const parts=ip.split('.').map(Number);
    if(parts.length!==4||parts.some(n=>!Number.isInteger(n)||n<0||n>255))return true;
    const [a,b]=parts;
    if(a===0||a===10||a===127)return true;
    if(a===100&&b>=64&&b<=127)return true;
    if(a===169&&b===254)return true;
    if(a===172&&b>=16&&b<=31)return true;
    if(a===192&&b===168)return true;
    if(a>=224)return true;
    return false;
  }
  if(kind===6){
    if(ip==='::'||ip==='::1')return true;
    if(ip.startsWith('fc')||ip.startsWith('fd'))return true;
    if(/^fe[89ab]/i.test(ip))return true;
    if(ip.startsWith('ff'))return true;
    return false;
  }
  return true;
}

async function assertPublicUrl(raw,lookup=dns.lookup){
  const safe=sourceUrl(raw,[]);
  if(!safe)throw Error('Provide a public http(s) URL without credentials, custom ports or local addresses.');
  const host=new URL(safe).hostname.replace(/\.$/,'');
  let entries;
  try{entries=await lookup(host,{all:true});}
  catch{throw Error('Unable to resolve hostname for web page reading.');}
  if(!Array.isArray(entries)||!entries.length||entries.some(a=>isPrivateIp(a.address)))
    throw Error('Private or local network addresses cannot be read.');
  return safe;
}

const skipPageTags=new Set(['script','style','template','noscript','svg','nav','footer','aside']);
const blockPageTags=new Set(['h1','h2','h3','h4','h5','h6','p','li','tr','div','section','article','pre','blockquote','br','hr','main','header','td','th']);

function extractPageText(body,contentType='',maxChars=12000){
  const type=String(contentType||'').toLowerCase().split(';',1)[0].trim();
  const limit=Math.max(1000,Math.min(24000,Math.trunc(Number(maxChars)||12000)));
  if(type==='application/json'||type.endsWith('+json')){
    let text=body;
    try{text=JSON.stringify(JSON.parse(body),null,2);}catch{}
    return {title:'',text:text.slice(0,limit),truncated:text.length>limit};
  }
  if(type==='text/plain'||type==='text/markdown'){
    const text=body.replace(/\r\n/g,'\n').trim();
    return {title:'',text:text.slice(0,limit),truncated:text.length>limit};
  }
  if(!type||type==='text/html'||type==='application/xhtml+xml'){
    const root=require('./html-check.cjs').parse(body);
    let title='';
    const parts=[];
    function visit(node,inTitle=false){
      if(!node)return;
      const tag=node.tagName;
      if(tag && skipPageTags.has(tag))return;
      if(tag==='title' && !title){
        title=plain(node).slice(0,250);
        return;
      }
      if(node.nodeName==='#text'){
        if(!inTitle)parts.push(node.value);
        return;
      }
      const isBlock=tag && blockPageTags.has(tag);
      if(isBlock)parts.push('\n');
      for(const child of node.childNodes||[])visit(child,inTitle||tag==='title');
      if(isBlock&&tag!=='br'&&tag!=='hr')parts.push('\n');
    }
    visit(root);
    const cleaned=parts.join('')
      .replace(/[ \t\f\v]+/g,' ')
      .replace(/ *\n */g,'\n')
      .replace(/\n{3,}/g,'\n\n')
      .trim();
    return {title,text:cleaned.slice(0,limit),truncated:cleaned.length>limit};
  }
  throw Error('Unsupported content type for web page reading.');
}

async function readWebPage(rawUrl,options={},signal=new AbortController().signal,request=fetch,lookup=dns.lookup){
  const maxChars=Math.max(1000,Math.min(24000,Math.trunc(Number(options?.maxChars)||12000)));
  let currentUrl=await assertPublicUrl(rawUrl,lookup);
  for(let hop=0;hop<=3;hop++){
    signal.throwIfAborted();
    const res=await request(currentUrl,{
      signal:AbortSignal.any([signal,AbortSignal.timeout(10000)]),
      redirect:'manual',
      credentials:'omit',
      headers:{'User-Agent':'WizzaDesktop/1.0',Accept:'text/html,application/xhtml+xml,text/plain,text/markdown,application/json'}
    });
    if([301,302,303,307,308].includes(res.status)){
      await res.body?.cancel();
      if(hop===3)throw Error('Too many redirects.');
      const loc=res.headers.get('location');
      if(!loc)throw Error('Redirect missing location header.');
      const nextUrl=new URL(loc,currentUrl).href;
      currentUrl=await assertPublicUrl(nextUrl,lookup);
      continue;
    }
    if(res.status!==200){await res.body?.cancel();throw Error('HTTP '+res.status);}
    const contentType=res.headers.get('content-type')||'text/html';
    const raw=await readBody(res);
    signal.throwIfAborted();
    const {title,text,truncated}=extractPageText(raw,contentType,maxChars);
    return {url:currentUrl,title,contentType:contentType.split(';',1)[0].trim(),text,truncated,length:text.length};
  }
  throw Error('Too many redirects.');
}

function register({ipcMain,win,trusted,dialog},search=searchWeb,readPage=readWebPage){
  let active;
  const stop=()=>active?.controller.abort();
  win.on('closed',stop);
  win.webContents.on('render-process-gone',stop);
  win.webContents.on('did-start-navigation',(_e,_url,same,main)=>{if(main&&!same)stop();});
  ipcMain.handle('web-search',async(e,action,data)=>{
    if(!trusted(e)||typeof data?.key!=='string'||!data.key)return {error:'Invalid request.'};
    if(action==='abort'){
      if(active?.key===data.key)stop();
      return;
    }
    if((action!=='search'&&action!=='read')||active)return {error:'Search unavailable or already running.'};
    const controller=new AbortController(),{signal}=controller;
    active={key:data.key,controller};
    try{
      if(action==='read'){
        const safeUrl=sourceUrl(data.url,[]);
        if(!safeUrl)return {error:'Provide a public http(s) URL without credentials, custom ports or local addresses.'};
        const automatic=policy(await dialog.mode(),'read_web_page');
        if(!automatic){
          const answer=await dialog.showMessageBox(win,{title:'Read web page',message:'Fetch and read this public page?',
            context:'Public HTTPS / HTTP',detail:safeUrl,buttons:['Decline','Read once'],
            warning:'Wizza will fetch this URL directly without cookies. Check for sensitive information before sharing.',signal});
          if(answer.response!==1)return {declined:true,error:'Web page read declined. Do not retry.'};
        }
        signal.throwIfAborted();
        return await readPage(safeUrl,{maxChars:data.maxChars},signal);
      }
      const {query}=scope(data.query);
      const automatic=policy(await dialog.mode(),'search_web');
      if(!automatic){
        const answer=await dialog.showMessageBox(win,{title:'Web search',message:'Search the public web?',
          context:'DuckDuckGo · Bing fallback',detail:query,buttons:['Decline','Search once'],
          warning:'The query above will be sent to a search provider. Check for private information before sharing.',signal});
        if(answer.response!==1)return {declined:true,error:'Web search declined. Do not retry.'};
      }
      signal.throwIfAborted();
      return await search(query,signal);
    }catch(error){return {error:signal.aborted?(action==='read'?'Read cancelled.':'Search cancelled.'):error.message};}
    finally{active=null;}
  });
}
module.exports={register,searchWeb,readWebPage,parseResults,extractPageText,isPrivateIp};
