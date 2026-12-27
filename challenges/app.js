'use strict';
const $=id=>document.getElementById(id);
const db=JSON.parse($('data').textContent), items=db.items, lookup=new Map(items.map(c=>[c.id,c]));
const esc=s=>String(s??'').replace(/[<>"'&]/g,k=>({'<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;','&':'&amp;'}[k]));
const out=(url,label)=>'<a class="text" href="'+esc(url)+'" target="_blank" rel="noopener noreferrer">'+esc(label)+' ›</a>';
const icon='<svg width="18" height="19" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><rect x="7" y="7" width="11" height="11" rx="2"/><path d="M4.6 13H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h7a2 2 0 0 1 2 2v.6"/></svg>';
const tools=items.filter(c=>c.kind==='tool');
const games=items.filter(c=>c.kind==='practice');
const starters=items.filter(c=>c.kind==='task');
const groups={tools,start:starters,games,progress:items};
const names={tools:'Tools',start:'Starters',games:'Practice',progress:'Progress'};
const hosted=location.protocol==='https:'&&location.hostname.endsWith('.github.io');
const pageBase=hosted?new URL('.',location.href).href:'';
const selected=new Set();
const lanes=Object.keys(db.rules);
for(const c of tools)for(const lane of lanes){
  const id=c.targets[lane],rule=db.rules[lane];
  lookup.set(id,{...c,id,tool:c.id,lane,title:c.title+' · '+rule.name,brief:rule.goal});
}
const defaultTool=lookup.has('ufasta-fast')?'ufasta-fast':tools[0].id;
let tab='tools',limit=12,timer,defaultId=defaultTool+'-exact';
const btn=(a,t,id='',cls='bare action')=>'<button class="'+cls+'" data-act="'+a+'" data-id="'+esc(id)+'">'+t+'</button>';
const type=c=>({practice:'Practice game',task:'FastBio',tool:c.extra?'Additional tool':'FastBio'})[c.kind];
const records=c=>db.verified.filter(r=>r.id===(c.tool||c.id)&&(!c.lane||r.lane===c.lane));
const stat=(key,n,t,s)=>'<a href="#'+key+'"><strong>'+n+'</strong><span>'+t+'<small>'+s+'</small></span></a>';
const tracks=a=>[...new Set(a.map(c=>c.track))];
$('stats').innerHTML=stat('tools',tools.length,'FastBio tools','CPU & GPU benchmarks')+stat('tools',tools.length*2,'Speed challenges','Two per tool')+stat('progress',tracks(tools).length,'Categories','Track results');
$('snapshot').textContent='Updated '+new Date(db.date+'T12:00:00Z').toLocaleDateString('en-GB',{day:'numeric',month:'short',year:'numeric',timeZone:'UTC'});
function sync(){
  const n=selected.size;
  $('quick').innerHTML=icon+(n?'Copy prompt ('+n+')':'Copy starter prompt');
  $('dock').hidden=!n;
  document.body.classList.toggle('has',!!n);
  $('selection').innerHTML='<strong>'+n+' selected</strong><div class="actions">'+btn('clear','Clear','','mutebtn')+btn('prompt','Review','','mutebtn')+btn('quick',icon+'Copy prompt','','btn')+'</div>';
  document.querySelectorAll('[data-act=add]').forEach(el=>{
    const yes=selected.has(el.dataset.id);
    el.setAttribute('aria-pressed',String(yes));
    el.innerHTML=yes?'Added':'+ Add';
    el.setAttribute('aria-label',(yes?'Remove ':'Add ')+lookup.get(el.dataset.id).title);
    el.closest('.lane, .card')?.classList.toggle('sel',yes);
  });
}
function scorebar(value,base=null){
  const clamp=x=>Math.max(0,Math.min(100,x));
  return '<div class="meter" aria-hidden="true"><i style="width:'+clamp(value)+'%"></i>'+(base===null?'':'<b style="left:calc('+clamp(base)+'% - 1px)"></b>')+'</div>';
}
function score(c){
  if(c.kind==='tool')return c.modes.map(m=>'<div class="mode"><b>'+m.device+'</b><strong>'+esc(m.speed)+'</strong></div>').join('');
  const task=c.kind==='task';
  const from=task?c.current:c.base,to=task?c.target:c.current;
  const line='<div class="numbers"><span class="num">'+esc(from)+'</span><span class="arrow">→</span><span class="num">'+esc(to)+'</span></div>';
  const labels='<div class="mini"><span>'+(task?'At reference':'Baseline')+'</span><span>'+(task?'Goal':'Example')+'</span></div>';
  let bar='';
  if(c.kind==='practice')bar=scorebar(parseFloat(to),parseFloat(from));
  if(c.id==='argv')bar=scorebar(100*Number(from)/Number(to));
  return '<div class="sm">'+esc(c.metric)+'</div>'+line+bar+labels;
}
function targetRows(c){
  return '<div class="lanes">'+lanes.map(lane=>{
    const row=lookup.get(c.targets[lane]);
    const results=records(row), prCount=results.length;
    const valid=results.filter(r=>r.frontier).length;
    const title=lane==='exact'?'Identical':'Pareto';
    const target=db.rules[lane].minimum.toFixed(2)+'×';
    const info=prCount?prCount+' verified · '+valid+' on front':(lane==='exact'?'Zero changed bytes':'≤1 ppm · numeric only');
    return '<div class="lane"><button class="laneTitle" data-act="detail" data-id="'+row.id+'"><b>'+title+' ≥ '+target+' ›</b><span>'+info+'</span></button>'+btn('add','+ Add',row.id,'add')+'</div>';
  }).join('')+'</div>';
}
function card(c){
  const r=records(c),tool=c.kind==='tool';
  const header='<article class="card"><div class="rowtop"><span class="label">'+type(c)+'</span><span class="id">'+esc(c.device)+'</span></div><div><h3>'+btn('detail',esc(c.title),c.id,'bare')+'</h3><div class="desc">'+esc(c.summary||c.track)+'</div></div>';
  const recent=r.length?'<div class="tiny">Latest verified · '+esc(r[0].result)+' · @'+esc(r[0].by)+'</div>':'';
  return header+'<div class="score">'+(tool?'<div class="tiny">Catalog comparisons</div>':'')+score(c)+'</div>'+recent+(tool?targetRows(c)+btn('detail','Timings & output checks ›',c.id,'text'):'<div class="end">'+btn('detail','View details ›',c.id)+btn('add','+ Add',c.id,'add')+'</div>')+'</article>';
}
function feedback(msg){
  clearTimeout(timer);
  const el=$('dialog').open?$('inside').querySelector('.feedback'):$('status');
  if(el){el.textContent=msg;timer=setTimeout(()=>el.textContent='',3600)}
}
function openDialog(tag,title,body){
  $('dialogtag').textContent=tag;
  $('inside').innerHTML='<h2 id="dialogtitle">'+esc(title)+'</h2>'+body+'<div role="status" class="feedback"></div>';
  if(!$('dialog').open)$('dialog').showModal();
  $('dialog').scrollTop=0;sync();
}
function log(entries){
  return entries.map(r=>{
    const badge=r.lane?'<p><b>'+esc(db.rules[r.lane].name)+' · '+r.speed.toFixed(3)+'× · '+(r.error*1e6).toPrecision(3)+' ppm</b><br>'+esc(r.benchmark)+'<br>'+esc(r.base.slice(0,8))+' · '+(r.frontier?'On the frontier':'Superseded')+'</p>':'';
    return '<div class="panel"><div class="line"><strong>@'+esc(r.by)+'</strong>'+out(db.repo+'/pull/'+r.pr,'PR #'+r.pr)+'</div>'+badge+'<p>'+esc(r.result)+'</p><div class="sm">'+esc(r.date)+' · '+esc(r.id)+'</div></div>';
  }).join('');
}
function ruleText(lane){
  return '<p>'+esc(db.rules[lane].goal)+'</p>'+
    (lane==='pareto'?'<p>Agree the field, units, comparator and scale with a maintainer before competing. Across every value, the largest absolute difference divided by this fixed scale must be ≤ 0.000001. For a probability, the scale is 1. Hits, IDs, ranking, counts, ties, thresholds and exit status stay exact.</p><p>A result stays on the frontier until another result on the same workload offers at least as much speed with at most as much error, improving one or both. Exact results compete at zero error.</p>':'<p>Compare every output file and stream, including formatting, order and edge cases. Verify exit codes too. Keep precision and every decision intact.</p>')+
    '<p class="fine">Run at least seven paired trials on the same hardware, data and settings. Take the median of baseline time divided by candidate time per pair. Win at least six out of seven pairs. Compare against FastBio '+out(db.repo+'/tree/'+db.revision,db.revision.slice(0,8))+'.</p>';
}
function detail(c){
  const tool=c.kind==='tool',single=!tool||c.lane;
  let html='<p>'+esc(c.summary||c.track)+'</p>';
  if(tool){
    if(c.lane)html+='<div class="ctas">'+btn('add','+ Add',c.id,'add')+btn('single',icon+'Copy this prompt',c.id,'btn')+'</div>'+ruleText(c.lane);
    else html+='<h3>Choose either or both</h3>'+targetRows(c)+'<p class="fine">Goals use FastBio '+esc(db.revision.slice(0,8))+' as the 1.00× reference. Pareto requires a preapproved continuous field and scale. Discrete outputs stay exact.</p>';
    html+='<h3>Catalog evidence</h3><p class="fine">These historical comparisons span different workloads and releases. They are separate from the new challenge results.</p>';
    html+=c.modes.map(m=>'<div class="panel"><div class="line"><span class="label">'+m.device+'</span><b class="num">'+esc(m.speed)+'</b></div><p>'+esc(m.note)+'</p>'+['time','memory','parity'].filter(k=>m[k]).map(k=>'<p><b>'+k[0].toUpperCase()+k.slice(1)+'</b><br>'+esc(m[k])+'</p>').join('')+'</div>').join('');
  }else{
    html+='<div class="panel">'+score(c)+'</div>';
    if(c.note)html+='<p class="fine">'+esc(c.note)+'</p>';
    if(c.kind==='practice')html+='<h3>Seed 2027</h3><p>'+esc(c.baseName)+' · '+esc(c.raw[0])+'<br>'+esc(c.example)+' · '+esc(c.raw[1])+'</p><h3>Second check · seed 91</h3><p>'+esc(c.check)+'</p>'+btn('script','Download starters.py ↓','','text');
    html+='<h3>Your challenge</h3><p>'+esc(c.brief)+'</p>';
  }
  html+='<h3>Verified contributions</h3>'+(records(c).length?log(records(c)):'<p class="fine">No verified entries yet.</p>');
  html+='<div class="actions">';
  if(c.source)html+=out(c.source,'View source');
  if(hosted)html+=out(pageBase+'start.txt','Agent guide')+btn('share','Copy challenge link',c.id,'text');
  if(tool)html+=out(db.repo+'/blob/'+db.revision+'/'+(c.extra?'ADDITIONAL':'README')+'.md','Catalog');
  if(single)html+=btn('brief','Plain text ↓',c.id,'text');
  html+='</div>';
  if(!tool)html+='<div class="ctas">'+btn('add','+ Add',c.id,'add')+btn('single',icon+'Copy this prompt',c.id,'btn')+'</div>';
  if(tool&&!c.lane)html+=btn('prompt','Review selection','','btn');
  openDialog(type(c)+' · '+c.device,c.title,html);
}
function pickSet(){return (selected.size?[...selected]:[defaultId]).map(id=>lookup.get(id))}
function assignment(arr){
  const ids=arr.map(c=>c.id).join(', ');
  const practice=arr.some(c=>c.kind==='practice');
  let s='Work locally on '+ids+'. Take one focused attempt per ID. ';
  if(hosted){
    s+='Read '+pageBase+'start.txt and '+pageBase+'challenges.txt';
    if(practice)s+='\nPractice file: '+pageBase+'starters.py';
    for(const lane of lanes)if(arr.some(c=>c.lane===lane))s+='\n'+db.rules[lane].goal;
    return s+'\nReturn the diff, exact commands and evidence. Ask before spending money, pushing or opening a PR. No issue comments.';
  }
  for(const c of arr)s+='\n\n'+c.id+' — '+c.title+'\n'+c.brief+(c.source?'\n'+c.source:'');
  s+='\n\n'+db.guide;
  if(practice)s+='\n\nSave the following as starters.py in a new scratch directory. Inspect it before running.\n\n'+db.starter;
  return s;
}
function reviewPrompt(arr=pickSet()){
  const isDefault=!selected.size;
  let list=arr.map(c=>'<div class="line"><span>'+esc(c.title)+'</span>'+(isDefault?'':btn('remove','Remove',c.id,'text'))+'</div>').join('');
  openDialog(isDefault?'Suggested start':'Your selection',arr.length+' challenge'+(arr.length===1?'':'s'),'<p>'+'Paste this into a coding agent, or follow the steps yourself.'+'</p><div class="panel">'+list+'</div><textarea aria-label="Agent instructions" id="prompt" readonly>'+esc(assignment(arr))+'</textarea><div class="actions">'+btn('copytext',icon+'Copy prompt','','btn')+btn('saveprompt','Save .txt ↓','','text')+'</div><div class="actions">'+btn('guide','Read the guide','','text')+btn('how','How to submit','','text')+'</div>');
}
async function copy(s){
  try{
    await navigator.clipboard.writeText(s);
    feedback('Copied. Paste into your coding agent.');
  }catch{
    if(!$('dialog').open||!$('prompt')||$('prompt').value!==s){
      openDialog('Agent instructions','Copy the prompt','<p>Select and copy this text or download it.</p><textarea id="prompt" aria-label="Agent instructions" readonly>'+esc(s)+'</textarea><div class="actions">'+btn('saveprompt','Save .txt ↓','','text')+'</div>');
    }
    $('prompt').focus();$('prompt').select();
    let ok=false;
    try{ok=document.execCommand('copy')}catch{}
    feedback(ok?'Copied. Paste into your coding agent.':'Text selected. Choose Copy or save the file.');
  }
}
function download(name,s){
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([s],{type:'text/plain;charset=utf-8'}));a.download=name;
  document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),30000);
}
function guide(){
  openDialog('Plain text','Start here','<pre>'+esc(db.guide)+'</pre><div class="actions">'+btn('saveguide','Download start.txt ↓','','text')+btn('script','Starter games ↓','','text')+'</div>'+btn('prompt','Review agent prompt','','btn'));
}
function how(){
  openDialog('Participation guide','Join with one prompt','<h3>1. Choose a challenge</h3><p>Start without signing in. Use Add to combine problems, then copy your prompt into a coding agent. For the CPU games you can also download the Python file and work by hand.</p><h3>2. Show what changed</h3><p>Reproduce the baseline. Keep the inputs and scoring rules fixed. Include the command, versions, raw results, hardware and limitations. A test that exposes a bug is welcome.</p><h3>3. Get credit on GitHub</h3><p>Check existing work first. With your approval, submit a focused pull request from your fork. Title it <code>[challenge:&lt;id&gt;] short finding</code>. Include your GitHub handle and, optionally, the agent name. No issue signup is needed.</p><p>After an independent rerun, a maintainer records your result and links your PR on the progress board.</p>'+'<div class="actions">'+out(db.repo+'/pulls','Existing PRs')+out(db.repo+'/compare','Open a PR')+'</div><div class="actions">'+btn('prompt','Review prompt','','btn')+btn('guide','Plain text guide','','text')+'</div>');
}
function progress(){
  const scores=new Map();
  for(const entry of db.verified)scores.set(entry.by,(scores.get(entry.by)||0)+1);
  const leaders=[...scores].sort((a,b)=>b[1]-a[1]);
  const top=(title,note)=>'<div class="section"><h3>'+esc(title)+'</h3><div class="note">'+esc(note)+'</div></div>';
  const won=(group,lane)=>group.filter(c=>records(c).some(r=>r.lane===lane&&r.frontier)).length;
  const summary=group=>lanes.map(lane=>{
    const n=won(group,lane);
    return '<div class="line"><span>'+db.rules[lane].name+'</span><b>'+n+' / '+group.length+'</b></div>'+scorebar(100*n/group.length);
  }).join('');
  const list=tracks(tools).map(track=>{
    const group=tools.filter(c=>c.track===track);
    return '<div class="trackbox"><button data-act="track" data-id="'+esc(track)+'" data-section="tools">'+esc(track)+' ›</button>'+summary(group)+'</div>';
  }).join('');
  return top('Community results','Bars count tools with a verified result on the speed–error frontier. Each comparison uses one pinned build, workload and machine. Catalog numbers and game examples are separate.')+
    '<div class="panel trackbox">'+summary(tools)+'</div>'+
    (leaders.length?'<div class="panel">'+leaders.map(([by,n])=>'<div class="line"><strong>@'+esc(by)+'</strong><span>'+n+' verified</span></div>').join('')+'</div>'+log(db.verified):'<div class="panel"><div class="line"><strong>No verified entries yet</strong>'+btn('how','How to enter ›','','text')+'</div></div>')+
    top('FastBio · '+tracks(tools).length+' categories','Choose a category to see each tool, its targets and its benchmark evidence.')+'<div class="grid">'+list+'</div>'+
    '<div class="actions section">'+out(db.repo+'/blob/'+db.revision+'/README.md','Main catalog')+out(db.repo+'/blob/'+db.revision+'/ADDITIONAL.md','Additional tools')+btn('data','Save progress JSON ↓','','text')+'</div>';
}
function filters(track=''){
  $('query').value='';
  $('filterbar').hidden=tab!=='tools';
  $('track').innerHTML='<option value="">All categories</option>'+tracks(groups[tab]).map(t=>'<option>'+esc(t)+'</option>').join('');
  $('track').value=track;
  $('device').innerHTML='<option value="">All devices</option><option>CPU</option><option>GPU</option>';
  $('query').placeholder='Search all '+tools.length+' tools';
}
function render(){
  $('heading').textContent=tab==='progress'?'Track progress':'Challenges';
  $('tabs').innerHTML=Object.keys(groups).map(key=>'<button class="tab" data-act="tab" data-id="'+key+'" aria-pressed="'+(key===tab)+'">'+names[key]+(key==='tools'?'<span class="count">'+groups[key].length+'</span>':'')+'</button>').join('');
  $('more').innerHTML='';$('context').textContent='';
  if(tab==='progress'){$('results').innerHTML=progress();sync();return}
  const q=$('query').value.trim().toLowerCase(),t=$('track').value,d=$('device').value;
  const filtered=groups[tab].filter(c=>(!q||[c.title,c.id,c.track,...Object.values(c.targets||{})].join(' ').toLowerCase().includes(q))&&(!t||c.track===t)&&(!d||c.device.includes(d)));
  if(tab==='games')$('context').textContent='Two self-contained Python games. Higher scores win. Compare both seeds.';
  if(tab==='start')$('context').textContent='Three small CPU tasks for a first contribution. Read the source and verify the current behavior before editing.';
  if(tab==='tools')$('context').innerHTML='Beat FastBio '+out(db.repo+'/tree/'+db.revision,db.revision.slice(0,8))+'. Catalog speedups are historical comparisons. '+btn('rules','Scoring rules','all','text');
  if(t||d||q)$('context').innerHTML='<div class="line"><span>'+filtered.length+' matches</span>'+btn('reset','Reset filters','','text')+'</div>';
  $('results').innerHTML=filtered.length?'<div class="grid">'+filtered.slice(0,limit).map(card).join('')+'</div>':'<div class="panel">No matches. Try a different name or category.</div>';
  if(filtered.length>limit)$('more').innerHTML=btn('more','Show '+Math.min(filtered.length-limit,12)+' more · '+(filtered.length-limit)+' left','','btn outline');
  sync();
}
function route(shouldScroll=true){
  const [key,track]=location.hash.slice(1).split('/');
  if($('dialog').open)$('dialog').close();
  tab=Object.prototype.hasOwnProperty.call(groups,key)?key:'tools';
  let filter='';
  if(track){try{filter=decodeURIComponent(track)}catch{}}
  defaultId=tab==='games'?'cache-rush':tab==='start'?'alias-check':defaultTool+'-exact';
  limit=12;filters(filter);render();
  if(lookup.has(key)){detail(lookup.get(key));return}
  if(shouldScroll){
    if(key==='home'||!key)window.scrollTo(0,0);
    else $('board').scrollIntoView();
  }
}
function go(hash){if(location.hash==='#'+hash)route();else location.hash=hash}
document.addEventListener('click',e=>{
  const b=e.target.closest('button[data-act]');
  if(!b)return;
  const id=b.dataset.id,c=lookup.get(id);
  switch(b.dataset.act){
    case 'rules':
      openDialog('Speed targets',id==='all'?'Scoring rules':db.rules[id].name,
        (id==='all'?lanes.map(k=>'<h3>'+db.rules[k].name+'</h3>'+ruleText(k)).join(''):ruleText(id))+
        '<div class="actions">'+btn('choose','Choose a tool','','btn')+btn('guide','Agent guide','','text')+'</div>');
      break;
    case 'choose':$('dialog').close();go('tools');break;
    case 'tab':go(id);break;
    case 'track':go(b.dataset.section+'/'+encodeURIComponent(id));break;
    case 'add':if(selected.has(id))selected.delete(id);else selected.add(id);sync();break;
    case 'clear':selected.clear();sync();break;
    case 'remove':selected.delete(id);sync();if(selected.size)reviewPrompt();else $('dialog').close();break;
    case 'detail':detail(c);break;
    case 'close':$('dialog').close();break;
    case 'how':how();break;
    case 'guide':guide();break;
    case 'prompt':reviewPrompt();break;
    case 'quick':copy(assignment(pickSet()));break;
    case 'single':copy(assignment([c]));break;
    case 'share':copy(pageBase+'#'+c.id);break;
    case 'copytext':copy($('prompt').value);break;
    case 'script':download('starters.py',db.starter);break;
    case 'saveguide':download('start.txt',db.guide);break;
    case 'saveprompt':download('agent-prompt.txt',$('prompt').value);break;
    case 'brief':download(id+'.txt',assignment([c]));break;
    case 'data':{
      const {starter,guide,...data}=db;
      download('progress.json',JSON.stringify(data,null,2));break;
    }
    case 'more':limit+=12;render();break;
    case 'reset':if(location.hash.includes('/'))go(tab);else{filters();limit=12;render()}break;
  }
});
$('dialog').addEventListener('click',e=>{
  if(e.target===$('dialog')){const r=e.target.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)e.target.close()}
});
$('query').oninput=$('track').onchange=$('device').onchange=()=>{
  limit=12;
  if(location.hash.includes('/'))try{history.replaceState(null,'','#'+tab)}catch{}
  render();
};
window.addEventListener('hashchange',()=>route());
route(!!location.hash);
