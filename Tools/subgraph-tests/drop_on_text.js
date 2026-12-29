const out=[]; const nap=ms=>new Promise(r=>{const t=performance.now(),c=new MessageChannel();c.port1.onmessage=()=>performance.now()-t>=ms?r():c.port2.postMessage(0);c.port2.postMessage(0);});
const wf=await (await fetch("/view?filename=sdmlx_qwen21_image_edit.json&type=input")).json();
const ev=(el,t,x,y,b)=>el.dispatchEvent(new PointerEvent(t,{bubbles:true,cancelable:true,composed:true,clientX:x,clientY:y,button:t=="pointermove"?-1:0,buttons:b,pointerId:1,isPrimary:true,pointerType:"mouse"}));
for (const vue of [true]) { await app.ui.settings.setSettingValueAsync("Comfy.VueNodes.Enabled",vue);
 for (const how of ["fromEmpty"]) for (const [name,ox,oy] of [["images.image_2",40,0],["prompt",15,0],["prompt",60,0],["prompt",150,0],["prompt",150,25],["negative_prompt",150,0],["resolution",60,0]]) {
  if(performance.now()>90000) return out.join("\n")+"\nTIMEOUT";
  await app.loadGraphData(JSON.parse(JSON.stringify(wf))); await nap(400);
  const root=app.rootGraph??app.graph; let n=root.nodes.find(n=>n.type=="SDMLXQwen21Conditioning");
  n.disconnectInput(n.inputs.findIndex(i=>i.name=="prompt")); n.disconnectInput(n.inputs.findIndex(i=>i.name=="negative_prompt"));
  root.convertToSubgraph(new Set([n,root.nodes.find(n=>n.type=="SDMLX_KSampler")])); const sgn=root.nodes.find(n=>n.isSubgraphNode?.()); const g=sgn.subgraph; app.canvas.setGraph(g); n=g.nodes.find(n=>n.type=="SDMLXQwen21Conditioning"); await nap(400);
  const io=g.inputNode; app.canvas.ds.scale=0.8; app.canvas.ds.offset[0]=-io.pos[0]+150; app.canvas.ds.offset[1]=-io.pos[1]+200; app.canvas.setDirty(true,true); await nap(500);
  const k=n.inputs.findIndex(i=>i.name==name); if(k<0){out.push(name+" missing: "+n.inputs.map(i=>i.name));continue;} const inp=n.inputs[k]; const pre=new Set(n.inputs.filter(i=>i.link!=null).map(i=>i.name)); const es=io.emptySlot; let err="",extra="";
  const before=g.inputs.length;
  try{
   if(how=="api"){ const l=es.connect(inp,n); extra="link "+!!l; }
   else {
    const r=app.canvas.canvas.getBoundingClientRect(); const c=(p)=>[r.x+(p[0]+app.canvas.ds.offset[0])*app.canvas.ds.scale, r.y+(p[1]+app.canvas.ds.offset[1])*app.canvas.ds.scale];
    const a=c([es.pos?.[0]??0,es.pos?.[1]??0]); let b,slot;
    if(vue){ const d=document.querySelector(`[data-node-id="${n.id}"]`); slot=[...(d?.querySelectorAll("[data-slot-key]")??[])].find(e=>e.dataset.slotKey.endsWith(`in-${k}`)); const q=slot?.getBoundingClientRect(); b=q?[q.x+q.width/2,q.y+q.height/2]:null; extra=`slot ${!!slot} ${q?Math.round(q.width)+"x"+Math.round(q.height):""} el=${b&&document.elementFromPoint(...b)?.tagName}`; } else b=c(n.getInputPos(k));
    if(!b) throw Error("no slot element; keys "+n.inputs.map(i=>i.name).join());
    b=[b[0]+ox*app.canvas.ds.scale,b[1]+oy*app.canvas.ds.scale]; extra+=' at '+(()=>{const e=document.elementFromPoint(...b);return e?.tagName+'.'+(e?.className?.toString?.()??'').slice(0,30)})(); const was=n.inputs.filter(i=>i.link!=null).map(i=>i.name); const [s,t]=how=="fromEmpty"?[a,b]:[b,a]; const cv=app.canvas.canvas; const at=p=>document.elementFromPoint(...p)??cv;
    ev(how=="fromEmpty"||!vue?cv:(document.elementFromPoint(...s)??slot),"pointerdown",...s,1); await nap(50); const conn=app.canvas.linkConnector.isConnecting;
    for(let i=1;i<=8;i++){const p=[s[0]+(t[0]-s[0])*i/8,s[1]+(t[1]-s[1])*i/8]; ev(how=="fromEmpty"||!vue?cv:at(p),"pointermove",...p,1); await nap(25);} extra+=" connecting="+conn+" valid="+app.canvas.linkConnector.isInputValidDrop?.(n,inp);
    ev(how=="fromEmpty"||!vue?cv:at(t),"pointerup",...t,0); await nap(400);
   } }catch(e){err=String(e)+(e.stack||"").slice(0,200);}
  const s=g.inputs.at(-1); out.push(`vue=${vue} ${how} ${name}: `+(inp.link!=null||n.inputs[k].link!=null?"CONNECTED":"NOT connected")+` inputs ${before}->${g.inputs.length} new=${g.inputs.length>before?s.name+":"+s.type:"-"} nowlinked=${n.inputs.filter(i=>i.link!=null&&!pre.has(i.name)).map(i=>i.name)} off=${ox},${oy} ${extra} ${err}`);
  app.canvas.linkConnector.reset(); document.querySelector('[role=dialog]')?.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',bubbles:true})); await nap(200); app.canvas.setGraph(root);
 }}
return out.join("\n");
