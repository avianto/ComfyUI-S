const out=[]; const nap=ms=>new Promise(r=>{const t=performance.now(),c=new MessageChannel();c.port1.onmessage=()=>performance.now()-t>=ms?r():c.port2.postMessage(0);c.port2.postMessage(0);});
const wf=await (await fetch("/view?filename=sdmlx_qwen21_image_edit.json&type=input")).json();
const ev=(el,t,x,y,b)=>el.dispatchEvent(new PointerEvent(t,{bubbles:true,cancelable:true,composed:true,clientX:x,clientY:y,button:t=="pointermove"?-1:0,buttons:b,pointerId:1,isPrimary:true,pointerType:"mouse"}));
out.push("release action: "+app.ui.settings.getSettingValue("Comfy.LinkRelease.Action"));
for (const vue of [true]) { if(0)break; await app.ui.settings.setSettingValueAsync("Comfy.VueNodes.Enabled",vue);
 for (const inSub of [true]) for (const [dx,dy] of [[0,0],[2,0],[-4,0],[-8,0],[-20,0],[-60,0],[10,0],[30,5],[120,10]]) {
  if(performance.now()>100000) return out.join('\n')+'\nTIMEOUT'; const tt=performance.now();
  await app.loadGraphData(JSON.parse(JSON.stringify(wf))); await nap(500);
  const root=app.rootGraph??app.graph; let n=root.nodes.find(n=>n.type=="SDMLXQwen21Conditioning"); let g=root;
  if(inSub){ root.convertToSubgraph(new Set([n,root.nodes.find(n=>n.type=="SDMLX_KSampler")])); const sg=root.nodes.find(n=>n.isSubgraphNode?.()); g=sg.subgraph; app.canvas.setGraph(g); n=g.nodes.find(n=>n.type=="SDMLXQwen21Conditioning"); await nap(400); }
  app.canvas.ds.scale=1; app.canvas.ds.offset[0]=-n.pos[0]+500; app.canvas.ds.offset[1]=-n.pos[1]+300; app.canvas.setDirty(true,true); await nap(500);
  const k=n.inputs.findIndex(i=>i.name=="prompt"); const desc=()=>n.inputs.filter(i=>i.link!=null).map(i=>i.name).join(",");
  const before=desc(); let x,y,el;
  if(vue){ const d=document.querySelector(`[data-node-id="${n.id}"]`); const s=[...(d?.querySelectorAll("[data-slot-key]")??[])].find(e=>e.dataset.slotKey==`${n.id}-in-${k}`||e.dataset.slotKey.endsWith(`in-${k}`)); if(!s){out.push("no slot el "+[...(d?.querySelectorAll("[data-slot-key]")??[])].map(e=>e.dataset.slotKey).slice(0,4)+" node "+!!d);continue;} const r=s.getBoundingClientRect(); x=r.x+r.width/2;y=r.y+r.height/2; el=document.elementFromPoint(x,y)??s; }
  else { const p=n.getInputPos(k); const r=app.canvas.canvas.getBoundingClientRect(); x=r.x+p[0]+app.canvas.ds.offset[0]; y=r.y+p[1]+app.canvas.ds.offset[1]; el=app.canvas.canvas; }
  ev(el,"pointerdown",x,y,1); await nap(40);
  const tgt=()=>vue?(document.elementFromPoint(x+dx,y+dy)??document.body):el;
  if(dx||dy){ for(let i=1;i<=4;i++){ ev(tgt(),"pointermove",x+dx*i/4,y+dy*i/4,1); await nap(30);} }
  ev(tgt(),"pointerup",x+dx,y+dy,0); await nap(400);
  const menu=!!document.querySelector(".litecontextmenu,[role=dialog]"); const after1=desc();
  for(let q=0;q<3;q++){const d=document.querySelector('[role=dialog]'); if(!d) break; (document.activeElement&&d.contains(document.activeElement)?document.activeElement:d).dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',code:'Escape',bubbles:true})); await nap(300);} const toast=[...document.querySelectorAll('.p-toast-message')].map(t=>t.innerText.replace(/\s+/g,' ')).join('|'); document.querySelectorAll(".litecontextmenu").forEach(m=>m.close?.()??m.remove()); await nap(300);
  out.push(`${Math.round(performance.now()-tt)}ms vue=${vue} sub=${inSub} drag=${dx},${dy} `+(desc()==before?"ok":"CHANGED "+before+" => "+desc())+(menu?" menu("+after1+")":"")); out[out.length-1]+=(document.querySelector('[role=dialog]')?' DIALOG-STUCK':'')+' '+toast; app.extensionManager.toast.removeAll?.(); app.canvas.linkConnector.reset(); app.canvas.setGraph(root);
 }}
return out.join("\n");
