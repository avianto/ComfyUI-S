const out=[]; const nap=ms=>new Promise(r=>{const t=performance.now(),c=new MessageChannel();c.port1.onmessage=()=>performance.now()-t>=ms?r():c.port2.postMessage(0);c.port2.postMessage(0);});
let down=0; Object.defineProperty(MouseEvent.prototype,"buttons",{configurable:true,get(){return down;}});
const mouse=(t,x,y)=>{down=t=="down"||t=="drag"?1:0; return webkit.messageHandlers.mouse.postMessage({t,x,y});};
const seen=[]; for(const t of ["pointerdown","pointerup","gotpointercapture"]) window.addEventListener(t,e=>seen.push(t+"@"+e.target?.tagName+(e.isTrusted?"":"!")),true);
const warn=console.warn; const warns=[]; console.warn=(...a)=>{warns.push(a.map(String).join(" ").slice(0,90));};
const wf=await (await fetch("/view?filename=sdmlx_qwen21_image_edit.json&type=input")).json();
const VUE=__VUE__; await app.ui.settings.setSettingValueAsync("Comfy.VueNodes.Enabled",VUE);
const drag=async(s,t)=>{ await mouse("move",...s); await nap(60); await mouse("down",...s); await nap(60); for(let i=1;i<=10;i++){await mouse("drag",s[0]+(t[0]-s[0])*i/10,s[1]+(t[1]-s[1])*i/10); await nap(20);} await nap(80); await mouse("up",...t); await nap(450); };
for (const state of ["fresh","unplugged","slotleft","reloaded"]) for (const [name,ox,oy] of [["images.image_2",30,0],["prompt",0,0],["prompt",120,15]]) {
  if(performance.now()>85000) return out.join("\n")+"\nTIMEOUT"; seen.length=0; warns.length=0;
  await app.loadGraphData(JSON.parse(JSON.stringify(wf))); await nap(400); await app.ui.settings.setSettingValueAsync("Comfy.LinkRenderMode",-1);
  const root=()=>app.rootGraph??app.graph; let n=root().nodes.find(n=>n.type=="SDMLXQwen21Conditioning");
  if(state=="fresh") n.disconnectInput(n.inputs.findIndex(i=>i.name=="prompt"));
  root().convertToSubgraph(new Set([n,root().nodes.find(n=>n.type=="SDMLX_KSampler")])); await nap(200);
  let sgn=root().nodes.find(n=>n.isSubgraphNode?.()), g=sgn.subgraph; const inner=()=>g.nodes.find(n=>n.type=="SDMLXQwen21Conditioning");
  if(state!="fresh"){ const c=inner(); c.disconnectInput(c.inputs.findIndex(i=>i.name=="prompt")); if(state!="slotleft"){const si=g.inputs.find(i=>/prompt|output|STRING/i.test(i.name)||i.type=="STRING"); if(si&&!si.linkIds.length) g.removeInput(si);} }
  if(state=="reloaded"){ await app.loadGraphData(JSON.parse(JSON.stringify(root().serialize()))); await nap(400); sgn=root().nodes.find(n=>n.isSubgraphNode?.()); g=sgn.subgraph; }
  app.canvas.setGraph(g); await nap(400); n=inner(); const io=g.inputNode; app.canvas.ds.scale=0.8; app.canvas.ds.offset[0]=-io.pos[0]+200; app.canvas.ds.offset[1]=-io.pos[1]+250; app.canvas.setDirty(true,true); await nap(500);
  const k=n.inputs.findIndex(i=>i.name==name); const es=io.emptySlot; const r=app.canvas.canvas.getBoundingClientRect(); const ds=app.canvas.ds; const c=p=>[r.x+(p[0]+ds.offset[0])*ds.scale, r.y+(p[1]+ds.offset[1])*ds.scale];
  let b; if(VUE){const s=[...document.querySelectorAll(`[data-node-id="${n.id}"] [data-slot-key]`)].find(e=>e.dataset.slotKey.endsWith(`in-${k}`)); const q=s?.getBoundingClientRect(); b=q&&[q.x+q.width/2,q.y+q.height/2];} else b=c(n.getInputPos(k));
  if(!b){out.push(`${state} ${name}: no slot, inputs ${n.inputs.map(i=>i.name)}`);continue;}
  b=[b[0]+ox*ds.scale,b[1]+oy*ds.scale]; const a=c(es.pos); const pre=n.inputs.filter(i=>i.link!=null).map(i=>i.name); const bi=g.inputs.map(i=>i.name);
  await drag(a,b);
  out.push(`${state} ${name}+${ox},${oy}: ${n.inputs[k].link!=null?"CONNECTED":"NOT"} linked+=${n.inputs.filter(i=>i.link!=null&&!pre.includes(i.name)).map(i=>i.name)} io ${bi}=>${g.inputs.map(i=>i.name)} at ${Math.round(b[0])},${Math.round(b[1])} ${document.elementFromPoint(...b)?.tagName} dlg=${!!document.querySelector("[role=dialog]")} ev=${seen.join(",")} ${warns.join("|")}`);
  app.canvas.linkConnector.reset(true); document.querySelector("[role=dialog]")?.remove(); app.canvas.setGraph(root());
}
return out.join("\n");
