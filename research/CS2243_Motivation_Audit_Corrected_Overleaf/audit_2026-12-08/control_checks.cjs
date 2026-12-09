// Read-only archive checks: node research_audit/control_checks.cjs
const fs = require('node:fs'), path = require('node:path'), zlib = require('node:zlib');
const base = path.resolve(__dirname,'../CS2243Project/research/toy_experiments/critical_window_abc');
const read = p => fs.readFileSync(path.join(base,p),'utf8').trim();
const json = p => JSON.parse(read(p));
function csv(p) {
  const [header,...rows]=read(p).split(/\r?\n/);
  const keys=header.split(',');
  return rows.map(line=>Object.fromEntries(line.match(/("(?:[^"]|"")*"|[^,]*)(,|$)/g).map((v,i)=>[keys[i],v.replace(/,$/,'').replace(/^"|"$/g,'')])));
}
const avg = a => a.reduce((x,y)=>x+y,0)/a.length;
function ci(a) {
  const m=avg(a),h=2.776445*Math.sqrt(a.reduce((s,x)=>s+(x-m)**2,0)/20);
  return [m,m-h,m+h].map(x=>+x.toFixed(6));
}
function npz(p) { // Only the little-endian, contiguous NPY v1 arrays used here.
  const b=fs.readFileSync(path.join(base,p)), end=b.lastIndexOf(Buffer.from([80,75,5,6]));
  let i=b.readUInt32LE(end+16); const arrays={};
  while (b.readUInt32LE(i)===0x02014b50) {
    const len=b.readUInt32LE(i+20),nameLen=b.readUInt16LE(i+28),name=b.toString('utf8',i+46,i+46+nameLen);
    const local=b.readUInt32LE(i+42),start=local+30+b.readUInt16LE(local+26)+b.readUInt16LE(local+28);
    const data=b.subarray(start,start+len),npy=b.readUInt16LE(i+10)===8?zlib.inflateRawSync(data):data;
    const h=npy.readUInt16LE(8), hdr=npy.toString('ascii',10,10+h);
    if(!hdr.includes('False')||npy[6]!==1)throw Error(hdr);
    const buf=npy.subarray(10+h);
    const type=hdr.match(/'descr': '([^']+)'/)[1];
    const ctor={'<i2':Int16Array,'<i8':BigInt64Array,'<f4':Float32Array,'<f8':Float64Array,'|u1':Uint8Array}[type];
    arrays[name.slice(0,-4)]=new ctor(buf.buffer.slice(buf.byteOffset,buf.byteOffset+buf.byteLength));
    i+=46+nameLen+b.readUInt16LE(i+30)+b.readUInt16LE(i+32);
  }
  return arrays;
}
const seeds=[2243200,2243201,2243202,2243203,2243204];
const levels=csv('experiment_b/sensitivity.csv').filter(r=>r.K==20&&r.schedule==='cosine'&&r.model==='route75'&&r.init==='normal'&&r.clipped==='False'&&r.flow==='False'&&r.arm==='native'&&r.mag==.1).map(r=>+r.alpha);
const factors=levels.map((a,i)=>{const b=levels[i+1]??1;return Math.sqrt(a*b)+Math.sqrt((1-a)*(1-b));});
const product=a=>a.reduce((x,y)=>x*y,1);
const land=.25*product(factors);
console.log('initial maximum landing',land);
const bank=npz('experiment_b/paired_0.05.npz'), N=bank.goal.length;
const mask=Array.from(bank.goal,(g,i)=>Math.abs(g)===.1||Math.abs(g)===.3?i:-1).filter(i=>i>=0);
const hard=mask.filter(i=>Math.abs(bank.goal[i])===.3);
const rescue=hard.filter(i=>bank.z[2*i]*bank.side[i]<0&&Math.abs(land*bank.z[2*i+1]-bank.goal[i])<=.05);
function hits(arm,k,ids){const bits=bank[arm];return ids.reduce((s,i)=>s+((bits[(k*N+i)>>3]>>(7-(i%8)))&1),0);}
console.log('k6 paired counts mix/hard/rescue; denominators',mask.length,hard.length,rescue.length);
for(const arm of ['native','permute','zero','goal_prior','physical25','physical50','kick'])console.log(arm,...[mask,hard,rescue].map(ids=>hits(arm,6,ids)), 'initial mix',hits(arm,0,mask));
const curves=csv('experiment_b/curves.csv');
for(const arm of ['native','kick','physical25','physical50','rms']){
 const u=levels.map((_,k)=>avg(curves.filter(r=>r.arm===arm&&r.d==.25&&r.k==k&&[.1,.3].includes(+r.mag)).map(r=>+r.joint_exact)));
 console.log(arm,'population probabilities',u[0],u[2],u[6],u[11],'max finite',Math.max(...u.filter(Number.isFinite)), 'matched steps',u.filter(Number.isFinite).length);
}
function metrics(k,s,h=32768,ratio=1,folder='experiment_c') {
 const dir=folder+'/runs/cpu_k'+k+'_s'+s+'_native1_raw_n'+h+'_u'+ratio;
 const rows=csv(dir+'/curve.csv'), test=json(dir+'/final.json').untouched;
 const auc=n=>rows.slice(1,1+n/1024).reduce((s,r,i)=>s+1024*(+r.J+(+rows[i].J))/2,0)/n;
 const th=json('experiment_c/threshold.json').groups.primary.threshold;
 const cross=rows.find((r,i)=>+r.J>th&&+rows[i+1]?.J>th);
 return {J:test.J,hard:avg([2,3,6,7].map(i=>test.by_task[i])),early:auc(16384),full:auc(h),cross:cross?+cross.n:h};
}
for(const k of [0,2,6,11]){
 const m=seeds.map(s=>metrics(k,s)); console.log('k',k,'J,hard,early',...['J','hard','early'].map(key=>100*avg(m.map(r=>r[key]))));
}
for(const [h,ratio] of [[32768,1],[65536,2]]) for(const key of ['early','cross']){
 console.log('2-0',h,key,ci(seeds.map(s=>(metrics(2,s,h,ratio)[key]-metrics(0,s,h,ratio)[key])*(key==='early'?100:1))));
}
for(const key of ['J','early','full'])console.log('H1b prefix-raw',key,ci(seeds.map(s=>100*(metrics(6,s,32768,1,'followup/e')[key]-metrics(6,s)[key]))));
const collection=csv('followup/d/collection.csv'),d=csv('followup/d/per_seed.csv');
for(const cell of ['baseline','corner','enriched','both']){
 const counts=seeds.map(s=>cell==='baseline'?+collection.find(r=>r.seed==s&&r.cell===cell&&r.target==='hard'&&r.source==='all').positive:+csv('followup/d/runs/s'+s+'_'+cell+'/curve.csv').at(-1).collected_hard_positive);
 const scores=seeds.map(s=>cell==='baseline'?+d.find(r=>r.seed==s&&r.cell===cell&&r.target==='hard').new:json('followup/d/runs/s'+s+'_'+cell+'/final.json').final.new.hard);
 console.log(cell,avg(counts),avg(scores)*100);
}
const post=arm=>seeds.map(s=>100*json('followup/d/posthoc/'+s+'_'+arm+'.json').after_hard);
const ret=post('retained'), zero=post('zero');
console.log('posthoc %',avg(ret),avg(zero),'paired pp',ci(zero.map((v,i)=>v-ret[i])));
const search=npz('followup/critic_search.npz');
for(const s of seeds){const rows=search[s],ids=Array.from({length:rows.length/6},(_,i)=>i).filter(i=>Math.abs(search.obs[7*i+1])>.8);
 console.log('grid hard counts, actor/QA/QW/any/agreement',s,ids.length,...[0,1,2,3].map(j=>ids.reduce((sum,i)=>sum+rows[6*i+j],0)),ids.filter(i=>rows[6*i+4]===rows[6*i+5]).length);}
const f=csv('followup/f/by_seed_and_task.csv');
for(const [d,b,goals] of [[.25,.35,'original'],[.375,.4,'original'],[.25,.35,'changed'],[.375,.4,'changed']]){
 console.log('transfer',d,b,goals,...[0,6,11].map(k=>{const rows=f.filter(r=>r.k==k&&r.d==d&&r.b==b&&r.goals===goals&&r.tol==.05);return ['joint','oracle_joint'].map(key=>(100*avg(rows.map(r=>+r[key]))).toFixed(1)).join('/');}));}
function route(z,start,end) {
 for(let j=start;j<end;j++){
   const a=levels[j],b=levels[j+1]??1,v=1-.75*a;
   const clean=(Math.sqrt(a)*.25*z+(1-a)*Math.sqrt(.75)*Math.tanh(Math.sqrt(a*.75)*z/v))/v;
   z=Math.sqrt(b)*clean+Math.sqrt((1-b)/(1-a))*(z-Math.sqrt(a)*clean);
 }return z;
}
function center(z,k) {
 if(k===0)return 0;
 const u=route(z,0,k-1),a=levels[k-1],v=1-.75*a;
 return Math.sqrt(levels[k])*(Math.sqrt(a)*.25*u+(1-a)*Math.sqrt(.75)*Math.tanh(Math.sqrt(a*.75)*u/v))/v;
}
function cdf(x) { // Abramowitz-Stegun 26.2.17
 const y=Math.abs(x),t=1/(1+.2316419*y);
 const tail=Math.exp(-y*y/2)/Math.sqrt(2*Math.PI)*t*(.319381530+t*(-.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))));
 return x<0?tail:1-tail;
}
function root(fn){let l=-15,r=15;for(let i=0;i<60;i++){const m=(l+r)/2;if(fn(m)>0)r=m;else l=m;}return (l+r)/2;}
const wrongClear=hard.filter(i=>bank.side[i]*route(bank.z[2*i],0,20)<=.35/.6&&Math.abs(land*bank.z[2*i+1]-bank.goal[i])<=.05);
const badLand=hard.filter(i=>Math.abs(land*bank.z[2*i+1]-bank.goal[i])>.05);
console.log('wrong-clearance rescue',wrongClear.length,hits('native',6,wrongClear),hits('permute',6,wrongClear),'original imprecise hard successes',hits('native',6,badLand));
for(const k of [0,2,6,11]){
 const s=k?Math.sqrt(1-levels[k]):1,J=product(factors.slice(k)),beta=k?Math.sqrt(levels[k]*levels[k-1])*product(factors.slice(0,k-1)):0;
 const rp=1-cdf(root(z=>route(center(z,k)+s,k,20)-.35/.6));
 const vals=[.1,.3].map(g=>{const lo=(g-.05)/(.25*J)-s,hi=(g+.05)/(.25*J)+s;return rp*(beta?cdf(hi/beta)-cdf(lo/beta):Number(lo<=0&&hi>=0));});
 console.log('independent population formula',k,vals,avg(vals));
}
for(const cell of ['baseline','corner','enriched','both']) {
 const nonwarm=collection.filter(r=>r.target==='hard'&&r.cell===cell&&['actor','directed'].includes(r.source)).reduce((v,r)=>v+(+r.positive),0)/5;
 console.log('post-warm positives',cell,nonwarm);
}
const checks=csv('experiment_b/execution_checks.csv');console.log('archived witness cells/errors/max discrepancy',checks.length,checks.reduce((s,r)=>s+(+r.errors),0),Math.max(...checks.map(r=>+r.max_error)));
for(const [sub,name] of [['experiment_b','oracle'],['experiment_c','learning_curves'],['followup/d','posthoc_entropy'],['followup/e','learnability'],['followup/f','factorial']]){
 const file=name+'.png';console.log('figure bytes equal',name,fs.readFileSync(path.join(base,sub,file)).equals(fs.readFileSync(path.join(base,'../../CS2243_Motivation_13_Page_Overleaf/figures',file))));}
