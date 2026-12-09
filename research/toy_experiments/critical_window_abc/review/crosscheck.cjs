/* Cross-check archived A/B outputs with the independent scalar reference. */
const fs = require('node:fs'), path = require('node:path');
const {csv,schedule,inverseSuffix,box,normalCDF,solve,propagate,sqrt}=require('./reference.cjs');
const read=f => csv(path.join(__dirname,'..',f));
const curvesA=read('experiment_a/results/curves.csv'), curvesB=read('experiment_b/curves.csv');
const cache=new Map();
function memo(key,f){ if (!cache.has(key)) cache.set(key,f()); return cache.get(key); }
function refThreshold(alphas,id,k,rho,target) {
  return memo([id,k,rho,target].join('/'),()=>inverseSuffix(target,alphas,k,rho));
}
const normalCDF0=x=>Math.max(0,Math.min(1,normalCDF(x)));
let maxA=0,nA=0,maxB=0,nB=0;
const errorsByArm={};
for (const row of curvesA) {
  if (row.schedule!=='cosine' || row.clip!=='False' || row.flow!=='False' || row.init!=='normal') continue;
  const K=+row.K,k=+row.k,alphas=memo('grid'+K,()=>schedule(K)), rho={gaussian:0,endpoint75:0,route75:.75,route90:.9}[row.model];
  const t=row.event==='safe'?refThreshold(alphas,'route'+K,k,rho,.35/(.8*.75)):0;
  const h=(row.actuator==='physical'||k===0?1:sqrt(1-alphas[k]))*+row.budget;
  const u = x=>box(alphas,k,row.actuator,rho,x);
  const margin=h-t;
  let p=0;
  if (margin>0) p=(row.actuator==='native' && !k) ? 1 : 2*normalCDF0(solve(u,margin))-1;
  const err=Math.abs(p-Number(row.Q_integral));
  maxA=Math.max(maxA,err); nA++;
}
const alphas=schedule(20);
for (const row of curvesB) {
  if (!row.joint_exact) continue;
  const k=+row.k, g=+row.mag, d=+row.d, b=+row.b, tol=+row.tol;
  const t=refThreshold(alphas,'route20',k,.75,b/(.8*(1-d)));
  const h={physical25:.25,physical50:.50}[row.arm]??(k?sqrt(1-alphas[k]):1);
  const native=!['kick','physical25','physical50'].includes(row.arm);
  const J=propagate(1,alphas,k,20,0), arm=native?'native':'physical';
  const rc=z=>box(alphas,k,arm,.75,z);
  let pr=(k===0 && native)?Number(h>t):normalCDF0(-solve(rc,t-h));
  let beta=box(alphas,k,arm,0,1);
  if (row.arm==='zero') beta=0;
  let shift=0;
  if (row.arm==='goal_prior') {
    const mu=g/.25;
    // Translate the executed endpoint directly, not its input interval.
    shift=mu*(1-J*(k?beta*sqrt(alphas[0]):sqrt(alphas[0])));
  }
  const lower=((g-tol)/.25-shift)/J-h, upper=((g+tol)/.25-shift)/J+h;
  let pe=beta===0?Number(lower<=0 && 0<=upper):normalCDF0(upper/beta)-normalCDF0(lower/beta);
  let joint=pr*pe;
  if (row.arm==='pass') {
    const baseRoute=normalCDF0(-refThreshold(alphas,'route20',0,.75,b/(.8*(1-d))));
    const scale=.25*propagate(1,alphas,0,20,0),l=(g-tol)/scale,u=(g+tol)/scale;
    const baseEnd=normalCDF0(u)-normalCDF0(l);
    const bothEnd=beta===0 ? pe*baseEnd : Math.max(0,normalCDF0(Math.min(u,upper/beta))-normalCDF0(Math.max(l,lower/beta)));
    // Partition natural seeds into route-only, both-route and pass-only cases.
    const bothRoute=Math.min(pr,baseRoute);
    joint=(pr-bothRoute)*pe+(baseRoute-bothRoute)*baseEnd+bothRoute*(pe+baseEnd-bothEnd);
    pr=Math.max(pr,baseRoute); pe+=baseEnd-bothEnd;
  }
  const err=Math.max(Math.abs(pr-row.route),Math.abs(pe-row.endpoint),Math.abs(joint-row.joint_exact));
  maxB=Math.max(maxB,err); nB++;
  errorsByArm[row.arm]=Math.max(errorsByArm[row.arm]??0,err);
}
const summary={nA,maxA,midpointErrorBound:1/(2*4096),nB,maxB,errorsByArm};
fs.writeFileSync(path.join(__dirname,'crosscheck.json'),JSON.stringify(summary,null,2)+'\n');
console.log(summary);
if (maxA>summary.midpointErrorBound+1e-8 || maxB>2e-7) process.exitCode=1;
