/* Exercise the built page offline, including both plain-text handoff paths.
   Lightweight DOM stubs are for logic checks, not rendering or browser QA. */
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const html = fs.readFileSync(process.argv[2] || 'dist/index.html','utf8');
const data = html.match(/<script id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const source = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const site = JSON.parse(data);
function fakeDOM(hosted) {
  const elements = new Map(), handlers = {};
  const doc = {
    querySelectorAll:()=>[],
    getElementById(id) {
      if(!elements.has(id))elements.set(id,{textContent:'',value:'',innerHTML:'',hidden:false,
        addEventListener(){},showModal(){this.open=true},close(){this.open=false},scrollIntoView(){},querySelector(){return null}});
      return elements.get(id);
    },
    body:{classList:{toggle(){}}},
    addEventListener:(type,f)=>{handlers[type]=f}
  };
  doc.getElementById('data').textContent=data;
  const env = {
    URL, document:doc,
    location:new URL(hosted?'https://jsaldk.github.io/fastbio/':'file:///index.html'),
    history:{replaceState(){}},window:{addEventListener:(type,f)=>{handlers[type]=f},scrollTo(){}},
    navigator:{clipboard:{writeText:async s=>{env.copied=s}}},clearTimeout(){},setTimeout(){}
  };
  const ctx=vm.createContext(env);
  vm.runInContext(source,ctx);
  const evaluate=s=>vm.runInContext(s,ctx);
  const get=id=>doc.getElementById(id);
  const click=(act,id)=>handlers.click({target:{closest:()=>({dataset:{act,id}})}});
  function visit(hash){
    env.location.hash=hash;
    handlers.hashchange();
  }
  assert.ok(get('results').innerHTML.includes('Identical ≥ 1.10×'));
  assert.ok(get('results').innerHTML.includes('Pareto ≥ 1.50×'));
  click('add','mmseqs-fast-exact');click('add','mmseqs-fast-pareto');click('quick');
  assert.match(env.copied,/mmseqs-fast-exact, mmseqs-fast-pareto/);
  assert.match(env.copied,/1.10×/);assert.match(env.copied,/1.50×/);
  click('clear');
  visit('start');assert.ok(get('results').innerHTML.includes('One alias, one owner'));
  visit('games');
  assert.ok(get('results').innerHTML.includes('Cache Rush'));
  click('add','alias-check');click('add','echo-match');click('quick');
  assert.match(env.copied,/alias-check, echo-match/);
  if(hosted){
    assert.ok(env.copied.includes('https://jsaldk.github.io/fastbio/challenges.txt'));
    assert.ok(env.copied.includes('https://jsaldk.github.io/fastbio/starters.py'));
    assert.ok(env.copied.length<550);
  }else assert.ok(env.copied.includes('def align(clean, noisy)'));
  click('prompt');assert.match(get('inside').innerHTML,/2 challenges/);
  click('remove','alias-check');assert.match(get('inside').innerHTML,/1 challenge/);
  click('close');
  visit('tools');get('query').value='mmseqs';get('query').oninput();
  assert.ok(get('results').innerHTML.includes('2.9–9.8×'));
  assert.equal((get('results').innerHTML.match(/<article/g)||[]).length,1);
  click('detail','mmseqs-fast');assert.match(get('inside').innerHTML,/31\/31 tests/);click('close');
  click('reset');click('more');assert.equal((get('results').innerHTML.match(/<article/g)||[]).length,24);
  visit('tools/Sequence%20search%20and%20clustering');
  assert.ok(get('results').innerHTML.includes('mmseqs-fast'));
  visit('progress');assert.ok(get('results').innerHTML.includes('Community results'));
  visit('games');assert.match(get('results').innerHTML,/70.2460%/);
  click('clear');assert.equal(get('dock').hidden,true);
  const tasks=site.items.flatMap(c=>c.kind==='tool'?Object.values(c.targets).map(id=>({id,kind:'tool'})):[c]);
  assert.equal(new Set(tasks.map(x=>x.id)).size,tasks.length);
  for(const item of tasks){
    click('detail',item.id);
    assert.ok(get('inside').innerHTML.includes('Copy this prompt'));
    assert.ok(!get('inside').innerHTML.includes('undefined'));
    click('single',item.id);
    assert.ok(env.copied.includes(item.id));
    if(item.kind==='tool')assert.match(env.copied,item.id.endsWith('-exact')?/1.10×/:/1.50×/);
    click('close');
  }
  assert.ok(evaluate("esc('<b>&')")==='&lt;b&gt;&amp;');
  console.log(tasks.length+' details and prompts OK, '+(hosted?'GitHub Pages':'offline'));
}
fakeDOM(false);fakeDOM(true);
