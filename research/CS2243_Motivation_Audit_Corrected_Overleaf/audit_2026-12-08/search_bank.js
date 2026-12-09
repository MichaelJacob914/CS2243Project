// Parse the small ZIP central directory and NPY v1 payloads in memory (no dependencies).
const fs = require("node:fs"), path = require("node:path"), zlib = require("node:zlib");
const archive=fs.readFileSync(path.join(__dirname,
  "../CS2243Project/research/toy_experiments/critical_window_abc/followup/critic_search.npz"));
const end=archive.lastIndexOf(Buffer.from("504b0506","hex"));
const entries=new Map();
let pos=archive.readUInt32LE(end+16);
for(let j=0;j<archive.readUInt16LE(end+10);j++){
  if(archive.readUInt32LE(pos)!==0x02014b50) throw Error("Invalid directory");
  const size=archive.readUInt32LE(pos+20), local=archive.readUInt32LE(pos+42);
  const n=archive.readUInt16LE(pos+28), name=archive.toString("ascii",pos+46,pos+46+n);
  const start=local+30+archive.readUInt16LE(local+26)+archive.readUInt16LE(local+28);
  entries.set(name,zlib.inflateRawSync(archive.subarray(start,start+size)));
  pos+=46+n+archive.readUInt16LE(pos+30)+archive.readUInt16LE(pos+32);
}
function npy(name,type,rows,cols){
  const buf=entries.get(name+".npy"), start=10+buf.readUInt16LE(8), hdr=buf.toString("ascii",10,start);
  if(!hdr.includes("'"+type+"'") || !hdr.includes("("+rows+", "+cols+")") || !hdr.includes("'fortran_order': False"))
    throw Error(hdr);
  return buf.subarray(start);
}
const obs=npy("obs","<f4",4096,7);
for(let seed=2243200;seed<=2243204;seed++){
  const out=npy(String(seed),"<i2",4096,6);
  let hard=0,available=0,actorSuccess=0,rescue=0,sameIndex=0,sameWhenAvailable=0;
  for(let i=0;i<4096;i++){
    if(Math.abs(obs.readFloatLE(4*(i*7+1)))<=.8) continue;
    const [actor,qa,qw,any,a,w]=Array.from({length:6},(_,k)=>out.readInt16LE(2*(i*6+k)));
    if(actor>any || qa!==any || qw!==any) throw Error("Rowwise recovery mismatch");
    hard++; available+=any; actorSuccess+=actor; rescue+=any-actor;
    sameIndex+=Number(a===w); sameWhenAvailable+=any*Number(a===w);
  }
  console.log({seed,hard,available,actorSuccess,rescue,sameIndex,sameWhenAvailable});
}
