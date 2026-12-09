// Read-only. From any directory: node path/to/timing_check.cjs
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const root = path.resolve(__dirname, '../CS2243Project/research');
const mixture = 'toy_experiments/mixture/';
const expA = 'toy_experiments/critical_window_abc/experiment_a/results/';
const manuscript = 'CS2243_Motivation_13_Page_Overleaf/';
function csv(file) {
  const [header, ...rows] = fs.readFileSync(path.join(root, file), 'utf8').trim().split(/\r?\n/);
  const keys = header.split(',');
  return rows.map(row => Object.fromEntries(row.split(',').map((v,i) => [keys[i],v])));
}
// Simpson integration of standard normal from zero; arguments below in [0,12].
function mass(z) {
  const n=240, h=z/n;
  let sum=1+Math.exp(-z*z/2);
  for(let i=1;i<n;i++) sum+=(i%2?4:2)*Math.exp(-((i*h)**2)/2);
  return sum*h/(3*Math.sqrt(2*Math.PI));
}
function inverse(f, target) {
  let lo=0,hi=12;
  if(f(lo)>=target) return lo;
  if(f(hi)<target) throw Error('root not bracketed');
  for(let j=0;j<55;j++){
    const mid=(lo+hi)/2;
    if(f(mid)<target) lo=mid; else hi=mid;
  }
  return (lo+hi)/2;
}
function clean(x,a,m2,tau2){
  const v=1-a+a*tau2;
  return (Math.sqrt(a)*tau2*x+(1-a)*Math.sqrt(m2)*Math.tanh(Math.sqrt(a*m2)*x/v))/v;
}
function transport(z,a,m2,tau2,start,end){
  let x=z;
  for(let i=start;i<end;i++){
    const b=a[i+1]??1, c=clean(x,a[i],m2,tau2);
    x=Math.sqrt(b)*c+Math.sqrt((1-b)/(1-a[i]))*(x-Math.sqrt(a[i])*c);
  }
  return x;
}
const curves=csv(mixture+'results/timing_curves.csv');
const schedule=(K)=>curves.filter(r=>r.model==='primary'&&+r.K===K&&r.units==='physical'&&+r.radius===.02).map(r=>+r.alpha);
function ranking(a,m2,tau2,radius,noise=false){
  const gains=a.map((ak,k)=>mass(inverse(z=>transport(z,a,m2,tau2,0,k),radius*(noise&&k?Math.sqrt(1-ak):1))));
  const ks=gains.map((_,k)=>k).sort((i,j)=>gains[j]-gains[i]);
  return [ks[0],100*gains[ks[0]],100*(gains[ks[0]]-gains[0]),100*(gains[ks[0]]-gains[ks[1]])];
}
for(const [K,radius,noise] of [[20,.02,false],[20,.1,false],[20,.02,true],[20,.1,true],[8,.1,false]]){
  console.log('original: K radius noise; best k, gain pp, over first pp, over runner-up pp',K,radius,noise,ranking(schedule(K),.45,.25,radius,noise));
}
// Use fixed-grid alpha levels archived for A (includes all training levels from 95 down to 0).
const ac=csv(expA+'curves.csv');
const native=(r)=>r.schedule==='cosine'&&r.init==='normal'&&r.clip==='False'&&r.flow==='False'&&r.actuator==='native'&&+r.budget===1&&r.event==='safe';
for(const model of ['route75','gaussian']){
  const rows=ac.filter(r=>native(r)&&r.model===model&&+r.K===20);
  const a=rows.map(r=>+r.alpha), rho=model==='route75'?.75:0;
  const q=a.map((ak,k)=>{
    const threshold=inverse(x=>transport(x,a,rho,1-rho,k,a.length),7/12);
    const s=k?Math.sqrt(1-ak):1;
    if(s<=threshold) return 0;
    if(!k) return 1;
    const center=z=>Math.sqrt(ak)*clean(transport(z,a,rho,1-rho,0,k-1),a[k-1],rho,1-rho);
    if(center(12)<s-threshold) return 1; // normal tail beyond 12 is <4e-33
    return 2*mass(inverse(center,s-threshold));
  });
  console.log('A: model, k=0/8/11/14, crossings, max quadrature error',model,[0,8,11,14].map(k=>q[k]),[.75,.25].map(th=>1+q.findLastIndex(x=>x>th)),Math.max(...q.map((v,k)=>Math.abs(v-rows[k].Q_integral))));
}
const allAlpha=ac.filter(r=>native(r)&&r.model==='route75'&&+r.K===96).map(r=>+r.alpha);
for(const [K,m2] of [[8,.3],[20,.3],[96,.3],[20,.8],[20,0]]){
  // Selected 8/20/96 grids have no half-integer ties in this linspace.
  const a=Array.from({length:K},(_,i)=>allAlpha[95-Math.round(95-95*i/(K-1))]);
  console.log('standardized K,m2',K,m2,ranking(a,m2,1-m2,.02));
}
const preds=csv(mixture+'results/timing_predictors.csv').filter(r=>r.unit_cap==='False'&&+r.radius<1);
for(const method of ['DDPM midpoint','Local Jacobian','Prefix KDE']){
  const rows=preds.filter(r=>r.method===method);
  console.log(method,rows.filter(r=>+r.k===+r.k_oracle).length,'/',rows.length);
}
const windows=csv(mixture+'results/windows.csv');
const forwardHits=preds.filter(r=>r.method==='DDPM midpoint').filter(r=>{
  const mid=+windows.find(w=>w.model===r.model&&w.K===r.K&&w.feature==='sign_R').mid;
  const ks=curves.filter(c=>c.model===r.model&&c.K===r.K&&c.units===r.units&&+c.radius===+r.radius);
  ks.sort((x,y)=>Math.abs(x.logsnr-mid)-Math.abs(y.logsnr-mid));
  return +ks[0].k===+r.k_oracle;
});
console.log('Using analytical sign_R midpoint instead',forwardHits.length,'/24');
for(const n of [256,4096]){
  const rows=csv(mixture+'results/density_robustness.csv').filter(r=>r.unit_cap==='False'&&+r.radius<1&&+r.n===n);
  console.log('KDE n, correct/total, mean pp regret',n,rows.filter(r=>+r.k===+r.k_oracle).length,rows.length,100*rows.reduce((s,r)=>s+Number(r.regret),0)/rows.length);
}
for(const f of ['standardized_quantile_standardized','standardized_quantile_means']){
  for(const r of csv('notes/data/'+f+'.csv').filter(r=>(r.K===undefined||r.K==='20')&&[0,.8].includes(+r.m2)&&[.1,.9].includes(+r.q))){
    console.log(f,r.m2,r.q,r.phys_opt_k??r.physical_mean_opt_k);
  }
}
for(const m2 of [0,.8]){
  const a=schedule(20);
  for(const q of [.1,.9]){
    const z=inverse(mass,q/2), n=200;
    const costs=a.map((ak,k)=>{
      const prefix=x=>transport(x,a,m2,1-m2,0,k);
      let sum=0;
      for(let j=0;j<=n;j++){
        const x=j*z/n;
        sum+=(j===0||j===n?1:j%2?4:2)*prefix(x)*Math.exp(-x*x/2);
      }
      return [prefix(z),sum*2*z/(3*n*q*Math.sqrt(2*Math.PI))];
    });
    console.log('Independent quantile: m2, q, common & mean optimal [k,cost]',m2,q,[0,1].map(j=>{
      const min=Math.min(...costs.map(c=>c[j]));
      return [costs.findIndex(c=>c[j]===min),min];
    }));
  }
}
function hash(file){return crypto.createHash('sha256').update(fs.readFileSync(path.join(root,file))).digest('hex');}
for(const [source,dest] of [[mixture+'figures/budgets.png','figures/budgets.png'],['notes/figures/step_convergence_fixed_start.png','figures/step_convergence_fixed_start.png'],[expA+'critical-window.png','figures/critical-window.png'],[expA+'curves.csv','data/experiment_a_results_curves.csv']]){
  console.log(dest,'identical archived bytes:',hash(source)===hash(manuscript+dest));
}
