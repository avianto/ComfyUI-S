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
for(const f of files){ const wf=await load(f);
 for(let t=0;t<RUNS;t++){ n++; trail.length=0;
  try{
   await app.loadGraphData(clone(wf)); await tick(); trk()?.captureCanvasState(); await sl(70);
   let base=await sig(); let hist=[base];
   for(let step=0;step<8;step++){
     const g0=allGraphs(); const sgs=root().nodes.filter(x=>x.isSubgraphNode?.());
     const ops=["reroute","reroute","rnode","pack","reload","undo","cut","visit","more","tab"]; if(sgs.length) ops.push("promote","promote","unpack","unpack","cutin","cutin","visit","outer");
     const op=OPS??ops[Math.floor(rnd()*ops.length)]; let expectSame=true, info="";
     if(op=="pack"){ const ns=root().nodes.filter(x=>!/Note/.test(x.type)); const want=1+Math.floor(rnd()*Math.min(ns.length-1,9)); const pick=new Set([ns[Math.floor(rnd()*ns.length)]]);
        for(let g=0;g<200&&pick.size<want;g++){const a=[...pick][Math.floor(rnd()*pick.size)];const nb=[...(a.inputs||[]).map(i=>root().links.get(i.link)?.origin_id),...(a.outputs||[]).flatMap(o=>(o.links||[]).map(l=>root().links.get(l)?.target_id))].filter(x=>x!=null);if(nb.length){const q=root().getNodeById(nb[Math.floor(rnd()*nb.length)]);if(q)pick.add(q);}}
        info=[...pick].map(x=>x.type+"#"+x.id).join(","); root().convertToSubgraph(pick); }
     else if(op=="unpack"){ const sg=sgs[Math.floor(rnd()*sgs.length)]; info="#"+sg.id; root().unpackSubgraph(sg); }
     else if(op=="reload"){ await app.loadGraphData(clone(root().serialize())); }
     else if(op=="visit"&&sgs.length){ const sg=sgs[Math.floor(rnd()*sgs.length)]; app.canvas.setGraph(sg.subgraph); await tick(); trk()?.captureCanvasState(); await sl(70); app.canvas.setGraph(root()); }
     else if(op=="undo"){ if(hist.length<2) continue; await trk().undo(); await tick(); const u=await sig(); const want=hist[hist.length-2]; if(diff(want,u)) note("UNDO after "+trail.at(-1)?.split(":")[0],f,clone(trail),want,u); await trk().redo(); await tick(); }
     else if(op=="tab"){ const a=wfs.activeWorkflow; const other=wfs.openWorkflows.find(x=>x!==a); if(!other) continue; const svc=app.extensionManager; await (window.__openWf??=(async w=>{await w.load?.(); await app.loadGraphData(clone(w.changeTracker.activeState),true,true,w);}))(other); await tick(); await window.__openWf(a); }
     else if(op=="cut"||op=="cutin"||op=="outer"){ // unplug a cable and plug it in again
        const gs=op=="cut"?[root()]:op=="outer"?[root()]:g0.slice(1); const g=gs[Math.floor(rnd()*gs.length)]; let ls=[...g.links.values()].filter(l=>l.origin_id>=0&&l.target_id>=0||typeof l.origin_id=="string"&&l.origin_id!="-10"&&l.target_id!="-20");
        if(op=="outer") ls=ls.filter(l=>g.getNodeById(l.target_id)?.isSubgraphNode?.()||g.getNodeById(l.origin_id)?.isSubgraphNode?.());
        if(!ls.length) continue; const l=ls[Math.floor(rnd()*ls.length)]; const o=g.getNodeById(l.origin_id),d=g.getNodeById(l.target_id); if(!o||!d) continue; const nme=d.inputs[l.target_slot].name; if(d.comfyDynamic?.autogrow&&nme.includes(".")||d.isSubgraphNode?.()&&0) continue; const os=l.origin_slot; info=o.type+"#"+os+"->"+d.type+"."+nme;
        app.canvas.setGraph(g); d.disconnectInput(l.target_slot); await tick(); await new Promise(r=>requestAnimationFrame?setTimeout(r,0):r());
        const k=d.inputs.findIndex(i=>i.name==nme); if(k<0){ note("slot gone "+d.type+"."+nme,f,clone(trail),base,await sig()); break; } o.connect(os,d,k); await tick(); app.canvas.setGraph(root()); }
     else if(op=="more"){ // one more picture on a growing node
        const gs=allGraphs(); const c=gs.flatMap(g=>g.nodes.filter(x=>x.comfyDynamic?.autogrow&&x.inputs.some(i=>/^images/.test(i.name)&&i.link==null)).map(x=>[g,x])); if(!c.length) continue; const [g,d]=c[Math.floor(rnd()*c.length)]; const src=g.nodes.find(x=>x.outputs?.some(o=>o.type=="IMAGE")&&!d.outputs.some(o=>o.links?.length&&false)&&x.type=="ImageScaleToTotalPixels"); if(!src) continue;
        const k=d.inputs.findLastIndex(i=>/^images/.test(i.name)&&i.link==null); info=src.type+"->"+d.type+"."+d.inputs[k].name; app.canvas.setGraph(g); const before=wires(base.p).length; src.connect(0,d,k); await tick(); app.canvas.setGraph(root()); const u=await sig(); const wa=wires(base.p),wb=wires(u.p); const ca=[...wb]; const lost=[]; for(const x of wa){const i=ca.indexOf(x); if(i>=0) ca.splice(i,1); else lost.push(x);} if(lost.length||ca.filter(x=>!x.includes("upload")).length!=1) note("MORE",f,clone(trail).concat(info),base,u); cnt.more=(cnt.more||0)+1; base=u; hist.push(u); trail.push(op+":"+info); trk()?.captureCanvasState(); await sl(70); continue; }
     else if(op=="reroute"){ const gs=allGraphs(); const g=gs[Math.floor(rnd()*gs.length)]; const ls=[...g.links.values()]; if(!ls.length) continue; const l=ls[Math.floor(rnd()*ls.length)]; info="link "+l.id+" "+l.type+(g===root()?"":" in subgraph"); app.canvas.setGraph(g); g.createReroute([rnd()*900,rnd()*900],l); await tick(); app.canvas.setGraph(root()); }
     else if(op=="rnode"){ const gs=allGraphs(); const g=gs[Math.floor(rnd()*gs.length)]; const ls=[...g.links.values()].filter(l=>g.getNodeById(l.origin_id)&&g.getNodeById(l.target_id)&&!g.getNodeById(l.target_id).comfyDynamic?.autogrow); if(!ls.length) continue; const l=ls[Math.floor(rnd()*ls.length)]; const o=g.getNodeById(l.origin_id),d=g.getNodeById(l.target_id),os=l.origin_slot,ts=l.target_slot; const r=window.LiteGraph.createNode(rnd()<0.5?"Reroute":"Reroute (rgthree)"); if(!r) continue; info=r.type+" "+o.type+"->"+d.type+"."+d.inputs[ts].name+(g===root()?"":" in subgraph"); app.canvas.setGraph(g); g.add(r); o.connect(os,r,0); r.connect(0,d,ts); await tick(); app.canvas.setGraph(root()); }
     else if(op=="promote"){ const sg=sgs[Math.floor(rnd()*sgs.length)]; const c=sg.subgraph.nodes.flatMap(x=>(x.inputs||[]).filter(i=>i.widget&&i.link==null&&!/upload/.test(i.name)).map(i=>[x,i])); if(!c.length) continue; const [x,i]=c[Math.floor(rnd()*c.length)]; info=x.type+"."+i.name; const si=sg.subgraph.addInput(i.name+"_"+step,String(i.type)); si.connect(i,x); }
     else continue;
     await tick(); trail.push(op+":"+info); cnt[op]=(cnt[op]||0)+1;
     const s=await sig(); const b=broken(); if(b.length){ const k="BROKEN "+op+"|"+b.slice(0,3).join(","); if(!seen[k]){seen[k]=1;res.push({what:k,f,ids:clone(trail)});} else seen[k]++; }
     if(diff(base,s)){ note(op,f,clone(trail),base,s); break; }
     trk()?.captureCanvasState(); await sl(70); if(op!="undo"&&op!="visit"&&op!="tab"&&op!="reload") hist.push(s);
     if(op=="reload"||op=="tab") hist=[s];
   }
  }catch(e){ const k="err"+String(e).slice(0,120)+trail.at(-1)?.split(":")[0]; if(!seen[k]){seen[k]=1;res.push({what:"EXC",f,ids:clone(trail),e:String(e)+" "+(e.stack||"").slice(0,400)});} else seen[k]++; }
 } }
return JSON.stringify({cnt,ms:performance.now()-T0,n,bad:Object.values(seen).reduce((a,b)=>a+b,0),kinds:res.length,res:res.slice(0,25)},null,1);
