// Electron UI only. Listen to selection and card changes, never the token stream.
document.addEventListener('DOMContentLoaded', () => {
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const playing = new Set();
  const ease = 'cubic-bezier(.19,1,.32,1)';
  function play(node, frames, options = {}, cleanup) {
    if (reduced.matches) return;
    const animation = node.animate(frames, { duration: 270, easing: ease, ...options });
    playing.add(animation);
    const done = () => {
      playing.delete(animation);
      cleanup?.();
    };
    animation.finished.then(done, done);
    return animation;
  }
  reduced.addEventListener('change', () => {
    if (reduced.matches) for (const animation of playing) animation.cancel();
  });

  // Keep the source title outside hover, including dynamic labels. Only the
  // pointed element is observed, never the document or the message stream.
  const tip=document.createElement('div');
  tip.id='wz-tip';
  tip.setAttribute('role','tooltip');
  tip.popover='manual';
  document.body.append(tip);
  let owner, label, timer, described, dismissed;
  const visibility=new ResizeObserver(()=>{
    if(!owner?.isConnected||!owner.getClientRects().length)release();
    else if(tip.matches(':popover-open'))place();
  });
  function place(){
    const r=owner.getBoundingClientRect(),gap=8;
    const left=Math.max(gap,Math.min(innerWidth-tip.offsetWidth-gap,r.left+(r.width-tip.offsetWidth)/2));
    const below=r.bottom+gap,above=r.top-tip.offsetHeight-gap;
    const top=below+tip.offsetHeight<=innerHeight-gap?below:Math.max(gap,above);
    tip.style.left=Math.round(left)+'px';
    tip.style.top=Math.round(top)+'px';
  }
  function dismiss(){
    if(!owner||dismissed)return;
    clearTimeout(timer);dismissed=true;
    if(tip.matches(':popover-open'))tip.hidePopover();
    if(described){
      const rest=(described.getAttribute('aria-describedby')||'').split(/\s+/).filter(id=>id&&id!==tip.id);
      if(rest.length)described.setAttribute('aria-describedby',rest.join(' '));
      else described.removeAttribute('aria-describedby');
      described=null;
    }
    tip.textContent='';
  }
  function release(){
    dismiss();
    visibility.disconnect();
    changes.disconnect();
    if(owner?.getAttribute('title')===''&&label)owner.title=label;
    owner=null;
  }
  const changes=new MutationObserver(()=>{
    if(!owner)return;
    const next=owner.getAttribute('title');
    if(!next){label='';release();return;}
    label=next;
    suppress();
    if(tip.matches(':popover-open')){tip.textContent=label;place();}
  });
  function suppress(){
    changes.disconnect();
    owner.setAttribute('title','');
    changes.observe(owner,{attributes:true,attributeFilter:['title']});
  }
  function reveal(){
    if(!owner?.isConnected||!owner.matches(':hover')||!owner.getClientRects().length)return release();
    if(dismissed||!label)return;
    tip.textContent=label;
    tip.showPopover();
    place();
    described=owner;
    const prior=owner.getAttribute('aria-describedby');
    owner.setAttribute('aria-describedby',prior?prior+' '+tip.id:tip.id);
  }
  document.addEventListener('pointerover',e=>{
    if(e.pointerType==='touch'||e.buttons)return;
    const target=e.target.closest('[title]');
    if(owner===target)return;
    release();
    if(!target||!target.title?.trim?.())return;
    owner=target;label=target.title;dismissed=false;
    suppress();
    visibility.observe(owner);
    timer=setTimeout(reveal,410);
  },true);
  document.addEventListener('pointerout',e=>{
    if(owner&&(!(e.relatedTarget instanceof Node)||!owner.contains(e.relatedTarget)))release();
  },true);
  document.addEventListener('pointerdown',()=>document.documentElement.toggleAttribute('data-wz-pointer',true),true);
  document.addEventListener('keydown',()=>document.documentElement.removeAttribute('data-wz-pointer'),true);
  for(const type of ['pointerdown','keydown','scroll','wheel','pointercancel'])
    document.addEventListener(type,dismiss,true);
  window.addEventListener('blur',release);
  window.addEventListener('resize',dismiss);
  document.addEventListener('visibilitychange',release);
  document.addEventListener('beforetoggle',e=>{
    if(e.target!==tip&&e.target.matches('dialog,[popover]'))dismiss();
  },true);

  const list = document.getElementById('messageList');
  let lastId = list.lastElementChild?.dataset.msgId;
  let session = window.wizzaUI.current().id;
  new MutationObserver(() => {
    const tail = list.lastElementChild, id = tail?.dataset.msgId;
    if (id === lastId) return;
    const previousId = lastId;
    lastId = id;
    const current = window.wizzaUI.current().id;
    const switched = current !== session;
    session = current;
    if (!id || reduced.matches || !list.closest('.view-pane.active')) return;
    if (switched && previousId) {
      // Switching threads replaces history in one go, regardless of thread length.
      play(list, [{opacity:.35, translate:'0 8px'}, {opacity:1, translate:'none'}], {duration:215});
      return;
    }
    const pair = tail.matches('.assistant') && tail.previousElementSibling?.matches('.user') &&
      tail.previousElementSibling.dataset.msgId !== previousId;
    const cards = pair ? [tail.previousElementSibling, tail] : [tail];
    cards.forEach((card, i) => play(card,
      [{opacity:0, translate:card.matches('.user') ? '6px 12px' : '0 10px'}, {opacity:1, translate:'none'}],
      {delay:i*55,fill:'backwards'}));
  }).observe(list, {childList:true});

  // The library also redraws on host updates. Stagger rows only on a user's filter change.
  document.addEventListener('click', event => {
    if (reduced.matches) return;
    const button = event.target.closest('button');
    if (!button || button.disabled) return;
    if (button.matches('.lib-refresh,#btnRefreshXray,#rescan')) {
      const icon = button.querySelector('svg');
      if (icon) play(icon, [{rotate:'0deg'}, {rotate:'360deg'}], {duration:490});
    }
    // A filter click can replace its button before the document handler runs.
    if (!event.composedPath().some(el => el.matches?.('.lib-switch,.lib-families,.lib-sources,#quantPicker'))) return;
    const rows = document.querySelectorAll('.lib-list > .lib-row:nth-child(-n+7)');
    rows.forEach((row,i) => play(row, [{opacity:0,translate:'0 9px'}, {opacity:1,translate:'none'}],
      {delay:i*24,duration:240,fill:'backwards'}));
  });
});
