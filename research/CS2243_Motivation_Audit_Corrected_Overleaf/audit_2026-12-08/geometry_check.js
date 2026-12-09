// CPU-only: read archive, do not import or run model checkpoints.
const fs = require("node:fs");
const path = require("node:path");
const root = path.join(__dirname, "../CS2243Project/research/toy_experiments/critical_window_abc");
const read = name => fs.readFileSync(path.join(root, name), "utf8").trim();
const mean = xs => xs.reduce((sum, x) => sum+x, 0)/xs.length;
function csv(name) { // These particular files have no quoted commas.
  const [header,...rows] = read(name).split(/\r?\n/);
  const names = header.split(",");
  return rows.map(row => Object.fromEntries(row.split(",").map((v,i)=>[names[i],v])));
}
const alpha = csv("followup/e/representation.csv").map(row=>+row.alpha);
const diag = csv("experiment_c/mechanism_diagnostics.csv");
// Independent finite-step transport and analytic derivative (no FP32 table interpolation).
function clean(x,a) {
  const v=1-.75*a, t=Math.tanh(Math.sqrt(.75*a)*x/v);
  return [(Math.sqrt(a)*.25*x+(1-a)*Math.sqrt(.75)*t)/v,
    Math.sqrt(a)*.25/v+(1-a)*.75*Math.sqrt(a)*(1-t*t)/(v*v)];
}
function route(x,start,end) {
  let slope=1;
  for(let i=start;i<end;i++){
    const a=alpha[i], b=alpha[i+1]??1, p=Math.sqrt((1-b)/(1-a));
    const q=Math.sqrt(b)-p*Math.sqrt(a), [m,d]=clean(x,a);
    x=p*x+q*m; slope*=p+q*d;
  }
  return [x,slope];
}
function weightedMedian(points) {
  points.sort((a,b)=>a[0]-b[0]);
  const half=points.reduce((sum,p)=>sum+p[1],0)/2;
  let sum=0;
  for(const [v,p] of points) if((sum+=p)>=half) return v;
}
for(const k of [0,6]){
  const rows=diag.filter(r=>+r.k===k);
  const archived=[...new Set(rows.map(r=>[r.command_cond_median,r.command_route_norm,
    r.command_landing_norm,r.command_rank_loss].join(",")))];
  console.log("k, repeated archived summaries, unique summaries",k,rows.length,archived);
  const h=k?Math.sqrt(1-alpha[k]):1;
  let endpointSlope=.25*h;
  for(let j=k;j<alpha.length;j++){
    const a=alpha[j], b=alpha[j+1]??1;
    endpointSlope*=Math.sqrt(a*b)+Math.sqrt((1-a)*(1-b));
  }
  // Midpoint integration over N(0,1) seed and U[-1,1] route command.
  // Endpoint slope is constant. Task sign changes no norm.
  const probes=[];
  const nz=k?192:1, nw=512;
  for(let i=0;i<nz;i++){
    const z=-8+16*(i+.5)/nz, weight=Math.exp(-.5*z*z);
    const c=k?Math.sqrt(alpha[k])*clean(route(z,0,k-1)[0],alpha[k-1])[0]:0;
    for(let j=0;j<nw;j++){
      const v=-1+2*(j+.5)/nw;
      probes.push([.6*h*route(c+h*v,k,20)[1],weight]);
    }
  }
  for(const [ur,ue] of [[.35,.1],[1,1],[.35,.05]]){
    const cond=weightedMedian(probes.map(([r,p])=>{
      const ratio=(r/ur)/(Math.SQRT2*endpointSlope/ue);
      return [Math.max(ratio,1/ratio),p];
    }));
    console.log("k, margin units, population median condition",k,ur,ue,cond);
  }
  console.log("population median native row norms",weightedMedian(probes)/.35,endpointSlope/.1);
}
function interval(pp) {
  const m=mean(pp), se=Math.sqrt(pp.reduce((s,v)=>s+(v-m)**2,0)/(pp.length*(pp.length-1)));
  return [m,m-2.776445105*se,m+2.776445105*se];
}
for(const k of [0,6]){
  const final=[], areas=[];
  for(let seed=2243200;seed<=2243204;seed++){
    const cell = base => {
      const folder=base+"/runs/cpu_k"+k+"_s"+seed+"_native1_raw_n32768_u1/";
      const f=JSON.parse(read(folder+"final.json")), lines=read(folder+"curve.csv").split(/\r?\n/);
      const fields=lines.shift().split(","), j=fields.indexOf("J"), n=fields.indexOf("n");
      // First columns n and J precede the quoted by_task list.
      if(j>fields.indexOf("by_task") || n>fields.indexOf("by_task")) throw Error("column order");
      const pts=lines.map(l=>[+l.split(",")[n],+l.split(",")[j]]);
      const area=pts.slice(1).reduce((s,[x,y],i)=>s+(x-pts[i][0])*(y+pts[i][1])/2,0);
      if(pts.length!==33 || f.horizon!==32768 || f.warm!==1024) throw Error(folder);
      return [mean(f.untouched.by_task),area/32768];
    };
    const raw=cell("experiment_c"), pre=cell("followup/e");
    final.push(100*(pre[0]-raw[0])); areas.push(100*(pre[1]-raw[1]));
  }
  console.log("k, paired final differences (pp), t interval, AUC effect interval",k,final,interval(final),interval(areas));
}
const transfer=csv("followup/f/by_seed_and_task.csv");
for(const [d,b,g] of [[.25,.35,"original"],[.375,.4,"original"],[.25,.35,"changed"],[.375,.4,"changed"]]){
  console.log("transfer",d,b,g,[0,6,11].map(k=>{
    const rows=transfer.filter(r=>+r.k===k && +r.d===d && +r.b===b && r.goals===g && +r.tol===.05);
    if(rows.length!==40 || rows.some(r=>+r.paths!==4096)) throw Error("missing transfer strata");
    return ["joint","oracle_joint"].map(key=>100*mean(rows.map(r=>+r[key])));
  }));
}
