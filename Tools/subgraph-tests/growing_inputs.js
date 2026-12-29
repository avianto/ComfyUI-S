const tick=async()=>{ for(let i=0;i<3;i++) await new Promise(r=>requestAnimationFrame(r)); for(let i=0;i<4;i++) await new Promise(r=>{const c=new MessageChannel();c.port1.onmessage=()=>r();c.port2.postMessage(0);});}; const T0=performance.now();
let seed=SEED; const rnd=()=>{seed=(seed*1103515245+12345)&0x7fffffff;return seed/0x7fffffff;};
const files=FILES; const res=[]; let n=0; const seen={};
const load=async f=>(await fetch("/view?filename="+f+"&type=input")).json();
// id-independent signature of everything that leads to the output nodes
async function sig(){ const p=(await app.graphToPrompt()).output; const memo={};
  const s=(id,st)=>{ if(st.has(id)) return "CYCLE"; if(memo[id]) return memo[id]; const x=p[id]; if(!x) return "MISSING"; const t=new Set(st); t.add(id);
    const r=x.class_type+"("+Object.keys(x.inputs).filter(k=>k!="upload").sort().map(k=>{const v=x.inputs[k]; return k+"="+(Array.isArray(v)&&v.length==2?s(String(v[0]),t)+"#"+v[1]:JSON.stringify(v));}).join(",")+")"; return memo[id]=r; };
  return {all:Object.keys(p).map(i=>s(i,new Set())).sort(), p}; }
const diff=(a,b)=>{const m=new Map();for(const x of a.all)m.set(x,(m.get(x)||0)+1);for(const x of b.all)m.set(x,(m.get(x)||0)-1);return [...m].filter(([,c])=>c!=0).length;};
// short wiring description: class.input <- class#slot
const nm=(p,id,d=0)=>{const x=p[id]; if(!x) return "MISSING"; const im=x.inputs.image; return x.class_type+(typeof im=="string"?"["+im+"]":(Array.isArray(im)&&d<3?"["+nm(p,im[0],d+1)+"]":""));};
const wires=p=>{const o=[];for(const id in p)for(const k in p[id].inputs){const v=p[id].inputs[k];o.push(nm(p,id)+"."+k+(Array.isArray(v)&&v.length==2?" <- "+nm(p,v[0])+"#"+v[1]:" = "+JSON.stringify(v).slice(0,40)));}return o.sort();};
const note=(what,f,ids,a,b)=>{const wa=wires(a.p),wb=wires(b.p);const ca=[...wa],extra=[];for(const x of wb){const i=ca.indexOf(x);if(i>=0)ca.splice(i,1);else extra.push(x);}
  const key=what+"|"+f+"|"+ca.join(";")+"|"+extra.join(";"); if(seen[key]){seen[key]++;return;} seen[key]=1; res.push({what,f,ids,lost:ca.slice(0,6),extra:extra.slice(0,6),cycle:b.all.some(x=>x.includes("CYCLE"))});};

const VUE=__VUE__; await app.ui.settings.setSettingValueAsync("Comfy.VueNodes.Enabled",VUE);
const clone=x=>JSON.parse(JSON.stringify(x));
const wfs=app.extensionManager.workflow; const trk=()=>wfs.activeWorkflow?.changeTracker;
const ser=()=>clone(app.graph.serialize?app.rootGraph?.serialize?.()??app.graph.serialize():null);
const root=()=>app.rootGraph??app.graph;
const allGraphs=()=>{const o=[root()];const go=g=>{for(const n of g.nodes) if(n.isSubgraphNode?.()){ if(!o.includes(n.subgraph)){o.push(n.subgraph);go(n.subgraph);} }};go(root());return o;};
// every link and slot must agree with each other
const broken=()=>{const o=[];for(const g of allGraphs()){for(const l of g.links.values()){const t=g.getNodeById(l.target_id),s=g.getNodeById(l.origin_id);
   if(l.target_id!=-20&&(!t||t.inputs[l.target_slot]?.link!==l.id)) o.push("link->"+(t?.type)+"["+l.target_slot+"]"+(t?.inputs?.[l.target_slot]?.name));
   if(l.origin_id!=-10&&(!s||!s.outputs[l.origin_slot]?.links?.includes(l.id))) o.push("link<-"+s?.type+"["+l.origin_slot+"]"); }
  for(const n of g.nodes) (n.inputs||[]).forEach((i,k)=>{ if(i.link!=null&&!g.links.get(i.link)) o.push("dead "+n.type+"."+i.name); });}
  return o;};
const trail=[]; const cnt={};

const growing=()=>allGraphs().flatMap(g=>g.nodes.filter(x=>x.comfyDynamic?.autogrow&&x.inputs.some(i=>i.link!=null&&/^images/.test(i.name))).map(x=>[g,x]));
// sources of a growing node in order, through subgraph borders
const srcs=async()=>{const p=(await app.graphToPrompt()).output;const o={};for(const id in p){const ks=Object.keys(p[id].inputs).filter(k=>/^images\./.test(k)).sort((a,b)=>parseInt(a.match(/\d+$/))-parseInt(b.match(/\d+$/)));if(ks.length)o[p[id].class_type]=ks.map(k=>nm(p,p[id].inputs[k][0]));}return o;};
const rest=p=>wires(p).filter(x=>!/\.images\.|upload/.test(x));
const J=x=>Array.isArray(x)||typeof x!='object'?JSON.stringify(x):JSON.stringify(Object.fromEntries(Object.entries(x).sort()));
const bad=(what,f,x)=>{const k=what; if(seen[k]){seen[k]++;return;} seen[k]=1; res.push({what,f,ids:clone(trail),e:x});};
for(const f of files){ const wf=await load(f);
 for(let t=0;t<RUNS;t++){ n++; trail.length=0;
  try{
   await app.loadGraphData(clone(wf)); await tick(); trk()?.captureCanvasState(); await sl(70);
   // a third picture on both growing nodes
   { const s5=app.graph.getNodeById(5); for(const id of [14,43]){const d=app.graph.getNodeById(id); const k=d.inputs.findLastIndex(i=>/^images/.test(i.name)&&i.link==null); s5.connect(0,d,k); await tick();} }
   trk()?.captureCanvasState(); await sl(70);
   const packed=rnd()<0.6; if(packed){ const ids=[[14,43],[14,43,9,5],[43,44,40,45],[14,10,23],[43,5,4,14],[14],[43]][Math.floor(rnd()*7)]; trail.push("pack "+ids); const b0=J(await srcs()); root().convertToSubgraph(new Set(ids.map(i=>root().getNodeById(i)))); await tick(); trk()?.captureCanvasState(); await sl(70); if(J(await srcs())!=b0) bad("pack",f,b0+" => "+J(await srcs())); }
   for(let step=0;step<4;step++){
     const before=await srcs(), r0=rest((await sig()).p); const op=["swap","swap","replace","replacesame","pull","undo","reload","unpack"][Math.floor(rnd()*6)]; const gr=growing(); if(!gr.length) break;
     const [g,d]=gr[Math.floor(rnd()*gr.length)]; const ks=d.inputs.map((i,k)=>[i,k]).filter(([i])=>/^images/.test(i.name)&&i.link!=null); const q=Math.floor(rnd()*ks.length); const [inp,k]=ks[q]; const cls=d.type; app.canvas.setGraph(g);
     trail.push(op+" "+cls+"."+inp.name+(g===root()?"":" in subgraph")); cnt[op]=(cnt[op]||0)+1;
     let want=clone(before);
     if(op=="pull"){ d.disconnectInput(k); await tick(); want[cls]?.splice(q,1); if(want[cls]&&!want[cls].length) delete want[cls]; }
     else if(op=="replace"){ const l=window.LiteGraph.createNode("LoadImage"); g.add(l); l.widgets[0].value="NEW"+step; l.connect(0,d,k); await tick(); want[cls][q]="LoadImage[NEW"+step+"]"; }
     else if(op=="swap"){ const nme=inp.name; d.disconnectInput(k); await tick(); await sl(70); const l=window.LiteGraph.createNode("LoadImage"); g.add(l); l.widgets[0].value="SW"+step; let kk=d.inputs.findIndex(i=>i.name==nme); if(kk<0) kk=d.inputs.findLastIndex(i=>/^images/.test(i.name)&&i.link==null); l.connect(0,d,kk); await tick(); want[cls][q]="LoadImage[SW"+step+"]"; }
     else if(op=="replacesame"){ const l=g.links.get(inp.link); if(String(l.origin_id)=="-10"){ g.inputNode.slots[l.origin_slot].connect(inp,d);} else g.getNodeById(l.origin_id).connect(l.origin_slot,d,k); await tick(); }
     else if(op=="reload"){ app.canvas.setGraph(root()); await app.loadGraphData(clone(root().serialize())); await tick(); }
     else if(op=="undo"){ app.canvas.setGraph(root()); const l=clone(before); d.disconnectInput(k); await tick(); trk().captureCanvasState(); await sl(70); await trk().undo(); await tick(); }
     else if(op=="unpack"){ app.canvas.setGraph(root()); const sg=root().nodes.find(x=>x.isSubgraphNode?.()); if(sg){root().unpackSubgraph(sg); await tick();} }
     app.canvas.setGraph(root()); await tick(); trk()?.captureCanvasState(); await sl(70);
     const after=await srcs(); if(J(after)!=J(want)) { bad(op+" "+cls+(g===root()?"":" in subgraph")+" slot"+q,f,"vorher "+J(before)+"\n  soll "+J(want)+"\n  ist "+J(after)); break; }
     const r1=rest((await sig()).p); if(!/^(replace|swap)$/.test(op)&&J(r0)!=J(r1)){ bad(op+" REST "+cls,f,J(r0.filter(x=>!r1.includes(x)))+J(r1.filter(x=>!r0.includes(x)))); break; }
     const b=broken(); if(b.length) bad("BROKEN "+op+(g===root()?"":" in subgraph"),f,b.join(","));
   }
  }catch(e){ bad("EXC "+String(e).slice(0,100),f,String(e.stack).slice(0,400)); }
 } }
return JSON.stringify({cnt,ms:performance.now()-T0,n,bad:Object.values(seen).reduce((a,b)=>a+b,0),kinds:res.length,res:res.slice(0,25)},null,1);
