/* Independent CPU reference; no imports from A/B, the pilot, NumPy or torch.
 * Run: node reference.cjs . Outputs reside alongside this file.
 */
const fs = require('node:fs');
const path = require('node:path');
const pilot = path.join(__dirname, '..', '..', 'trajectory_pilot');
const csv = file => {
  const [header, ...rows] = fs.readFileSync(file, 'utf8').trim().split(/\r?\n/).map(row => row.split(','));
  return rows.map(row => Object.fromEntries(header.map((key, index) => [key, row[index]])));
};
const square = x => x*x;
const sqrt = Math.sqrt;
const targets = [.1, .25, .29, .30, .31, .35];
const arms = {native: 1, physical25: .25, physical50: .5};
const rMin = .35 / (.8 * .75);
function normalCDF(x) {
  if (Math.abs(x) >= 9) return Number(x > 0);
  // Composite Simpson integral from zero; tails outside 9 contribute <2e-19.
  const n = 320, h = x / n;
  let sum = 1 + Math.exp(-.5*x*x);
  for (let j=1; j<n; j++) sum += (j%2 ? 4 : 2) * Math.exp(-.5*square(j*h));
  return .5 + sum*h/(3*sqrt(2*Math.PI));
}
function solve(f, target) {
  let low=-38, high=38;
  if (target <= f(low)) return -Infinity;
  if (target >= f(high)) return Infinity;
  for (let j=0; j<55; j++) {
    const mid=(low+high)/2;
    if (f(mid)<target) low=mid; else high=mid;
  }
  return (low+high)/2;
}
function schedule(n) {
  const curve=i => square(Math.cos((i/100+.008)/1.008*Math.PI/2));
  let prod=1;
  const full = [];
  for (let i=0; i<100; i++) {
    const beta=Math.fround(Math.min(.999,1-curve(i+1)/curve(i)));
    prod *= Math.fround(1-beta);
    full.push(Math.fround(prod));
  }
  return Array.from({length:n}, (_,i) => {
    const x=95*(n-1-i)/(n-1);
    const nearest = (x%1===.5) ? 2*Math.round(x/2) : Math.round(x);
    return full[nearest];
  }).concat(1);
}
// Condition each mixture component first, then average its posterior means.
function posterior(x,a,rho) {
  const m=sqrt(rho), u=sqrt(a), v=1-a*rho;
  const w=1/(1+Math.exp(-2*u*m*x/v));
  return (1-rho)*u*x/v + m*(1-a)*(2*w-1)/v;
}
function advance(x,a,b,rho) {
  const mu=posterior(x,a,rho);
  return sqrt(b)*mu+sqrt((1-b)/(1-a))*(x-sqrt(a)*mu);
}
function propagate(z,alphas,start,end,rho) {
  let x=z;
  for (let i=start; i<end; i++) x=advance(x,alphas[i],alphas[i+1],rho);
  return x;
}
function inverseSuffix(target,alphas,k,rho) {
  // Invert transitions one at a time, unlike the pilot's whole-map root.
  let bound = target;
  for (let i=alphas.length-2; i>=k; i--) bound=solve(x => advance(x,alphas[i],alphas[i+1],rho),bound);
  return bound;
}
function box(alphas,k,arm,rho,z) {
  if (arm!=='native') return propagate(z,alphas,0,k,rho);
  if (k===0) return 0;
  return sqrt(alphas[k])*posterior(propagate(z,alphas,0,k-1,rho),alphas[k-1],rho);
}
function thresholds(alphas,k,arm,rho) {
  const K=alphas.length-1, native=arm==='native', radius=native && k ? sqrt(1-alphas[k]) : arms[arm];
  const threshold=inverseSuffix(rMin,alphas,k,rho);
  const J=propagate(1,alphas,k,K,0);
  const cut=(native && k===0) ? (radius>threshold ? -Infinity : Infinity)
    : solve(x => box(alphas,k,arm,rho,x),threshold-radius);
  const route=normalCDF(-cut);
  const ends=targets.map(g => {
    const left=(g-.05)/(.25*J)-radius, right=(g+.05)/(.25*J)+radius;
    const slope=box(alphas,k,arm,0,1);
    if (!slope) return left<=0 && 0<=right ? [-Infinity,Infinity] : [Infinity,Infinity];
    return [left/slope,right/slope];
  });
  const joint=ends.map(([l,h]) => route*(normalCDF(h)-normalCDF(l)));
  return {threshold,cut,route,ends,J,radius,Q:Math.max(0,2*route-1),joint};
}
function random(seed) {
  return () => { seed=(Math.imul(1664525,seed)+1013904223)>>>0; return (seed+.5)/4294967296; };
}
function bank(n) {
  const rand=random(99321519);
  return Array.from({length:n}, () => {
    const r=sqrt(-2*Math.log(rand())), theta=2*Math.PI*rand();
    return [r*Math.cos(theta),r*Math.sin(theta),rand()<.5?-1:1,rand()<.5?-1:1];
  });
}
function segmentCheck(r,e,side,g) {
  const points=Array.from({length:9},(_,i) => {const s=i/8; return [2*s-1,.8*r*(1-Math.abs(2*s-1))+.25*e*Math.max(0,4*s-3)];});
  let collision=false;
  for (let j=1;j<points.length;j++) {
    const [x0,y0]=points[j-1], [x1,y1]=points[j];
    const t0=Math.max(0,(-.25-x0)/(x1-x0)), t1=Math.min(1,(.25-x0)/(x1-x0));
    if (t0>t1) continue;
    const p=y0+t0*(y1-y0),q=y0+t1*(y1-y0);
    if (Math.max(p,q)>=-.35 && Math.min(p,q)<=.35) collision=true;
  }
  return [!collision && side*points[4][1]>0, Math.abs(points[8][1]-g)<=.05];
}
function finiteChecks(alphas,k,arm,result,draws) {
  let mismatches=0, maxEndpointError=0;
  for (const [zr,ze,side,goalSign] of draws) {
    const originR=box(alphas,k,arm,.75,zr), originE=box(alphas,k,arm,0,ze);
    const outR=propagate(originR+side*result.radius,alphas,k,alphas.length-1,.75);
    for (const [i,mag] of targets.entries()) {
      const g=goalSign*mag, optimalE=Math.min(originE+result.radius,Math.max(originE-result.radius,g/(.25*result.J)));
      const outE=propagate(optimalE,alphas,k,alphas.length-1,0);
      const geom=segmentCheck(outR,outE,side,g);
      const [l,h]=result.ends[i];
      mismatches+=Number(geom[0] !== (side*zr>result.cut))+Number(geom[1] !== (goalSign*ze>=l && goalSign*ze<=h));
      maxEndpointError=Math.max(maxEndpointError,Math.abs(outE-result.J*optimalE));
    }
  }
  return {paths:draws.length*targets.length, mismatches,maxEndpointError};
}
const published=new Map(csv(path.join(pilot,'curves.csv')).map(r=>[[r.grid,r.k,r.arm,Number(r.target)].join('/'),r]));
const nominal={}, window={}, draws=bank(256);
let maxPublishedError=0, maxEndpointError=0, checked=0, mismatches=0;
const gains={};
for (const K of [8,20,40,96]) {
  const alphas=schedule(K);
  for (const arm of Object.keys(arms)) {
    const pay=[],qs=[];
    for (let k=0;k<K;k++) {
      const res=thresholds(alphas,k,arm,.75);
      pay.push((res.joint[0]+res.joint[3])/2); qs.push(res.Q);
      if (K===20 && arm==='native') nominal[k]={Q:res.Q,route:res.route,joint:pay.at(-1),maxLandingAtZero:.25*res.J*res.radius};
      for (const [i,g] of targets.entries()) {
        const old=published.get([K,k,arm,g].join('/'));
        maxPublishedError=Math.max(maxPublishedError, Math.abs(res.Q-old.Q),Math.abs(res.route-old.route),Math.abs(res.joint[i]-old.U));
      }
      if (K===20 || [0,Math.floor(K/2),K-1].includes(k)) {
        const check=finiteChecks(alphas,k,arm,res,draws);
        checked+=check.paths; mismatches+=check.mismatches; maxEndpointError=Math.max(maxEndpointError,check.maxEndpointError);
      }
    }
    gains[K+'/'+arm]=Math.max(...pay)-pay[0];
    if (arm==='native') {
      const cross=q=>qs.findIndex((x,i)=>qs.slice(i).every(y=>y<=q));
      window[K]=[cross(.75),cross(.25)];
    }
  }
}
const alpha20=schedule(20);
const gaussianQ=alpha20.slice(0,-1).map((a,k)=>thresholds(alpha20,k,'native',0).Q);
const gaussianWindow=[.75,.25].map(q=>gaussianQ.findIndex((v,k)=>gaussianQ.slice(k).every(x=>x<=q)));
const result={checked,mismatches,maxEndpointError,maxPublishedError,nominal,window,gaussianWindow,gains};
fs.writeFileSync(path.join(__dirname,'reference.json'), JSON.stringify(result,null,2)+'\n');
console.log(JSON.stringify({checked,mismatches,maxEndpointError,maxPublishedError,window,gaussianWindow,gains}));
if (mismatches || maxPublishedError>2e-6) process.exitCode=1;
module.exports = {csv,schedule,inverseSuffix,box,normalCDF,solve,propagate,sqrt};
