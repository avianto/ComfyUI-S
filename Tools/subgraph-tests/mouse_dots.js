const out=[]; const nap=ms=>new Promise(r=>{const t=performance.now(),c=new MessageChannel();c.port1.onmessage=()=>performance.now()-t>=ms?r():c.port2.postMessage(0);c.port2.postMessage(0);});
let down=0; Object.defineProperty(MouseEvent.prototype,"buttons",{configurable:true,get(){return down;}});
const mouse=(t,x,y)=>{down=t=="down"||t=="drag"?1:0; return webkit.messageHandlers.mouse.postMessage({t,x,y});};
const seen=[]; for(const t of ["pointerdown","pointerup","gotpointercapture"]) window.addEventListener(t,e=>seen.push(t+"@"+e.target?.tagName+(e.isTrusted?"":"!")),true);
const warn=console.warn; const warns=[]; console.warn=(...a)=>{warns.push(a.map(String).join(" ").slice(0,90));};
const wf=await (await fetch("/view?filename=sdmlx_qwen21_image_edit.json&type=input")).json();
const VUE=true; await app.ui.settings.setSettingValueAsync("Comfy.VueNodes.Enabled",VUE);
const drag=async(s,t)=>{ await mouse("move",...s); await nap(60); await mouse("down",...s); await nap(60); for(let i=1;i<=10;i++){await mouse("drag",s[0]+(t[0]-s[0])*i/10,s[1]+(t[1]-s[1])*i/10); await nap(20);} await nap(80); await mouse("up",...t); await nap(450); };

const names=[["prompt",0,0],["prompt",-4,0],["prompt",-10,0],["prompt","mid",0],["prompt",-60,0],["negative_prompt",-6,0],["images.image_2",0,0],["images.image_2",-6,0]]; 
for(const scale of [0.5]) for(const nm of names){ if(performance.now()>88000) return out.join("\n")+"\nTIMEOUT";
 document.querySelectorAll("[role=dialog]").forEach(d=>d.remove()); await app.loadGraphData(JSON.parse(JSON.stringify(wf))); await nap(350); await app.ui.settings.setSettingValueAsync("Comfy.LinkRenderMode",-1);
 const root=app.rootGraph??app.graph; let n=root.nodes.find(n=>n.type=="SDMLXQwen21Conditioning");
 for(const q of ["prompt","negative_prompt"]) n.disconnectInput(n.inputs.findIndex(i=>i.name==q));
 root.convertToSubgraph(new Set([n,root.nodes.find(n=>n.type=="SDMLX_KSampler")])); await nap(250);
 const g=root.nodes.find(n=>n.isSubgraphNode?.()).subgraph; app.canvas.setGraph(g); await nap(400); n=g.nodes.find(n=>n.type=="SDMLXQwen21Conditioning"); const io=g.inputNode, ds=app.canvas.ds;
 ds.scale=scale; ds.offset[0]=-io.pos[0]+130/scale; ds.offset[1]=-io.pos[1]+150/scale; app.canvas.setDirty(true,true); await nap(500);
 const at=x=>[...document.querySelectorAll(`[data-node-id="${n.id}"] [data-slot-key]`)].find(e=>e.dataset.slotKey.endsWith(`in-${n.inputs.findIndex(i=>i.name==x)}`));
 const [f,dx,dy]=nm; const s=at(f), q=s.getBoundingClientRect(), ta=s.closest(".lg-node-widget")?.querySelector("textarea")?.getBoundingClientRect();
 const b=dx=="mid"?[ta.x+ta.width/2,ta.y+ta.height/2]:[q.x+q.width/2+dx,q.y+q.height/2+dy];
 const r=app.canvas.canvas.getBoundingClientRect(); const a=[r.x+(io.emptySlot.pos[0]+ds.offset[0])*scale, r.y+(io.emptySlot.pos[1]+ds.offset[1])*scale];
 const before=n.inputs.filter(i=>i.link!=null).map(i=>i.name); await drag(a,b);
 out.push(`${scale} ${nm} => ${n.inputs.filter(i=>i.link!=null&&!before.includes(i.name)).map(i=>i.name)||"-"}${document.querySelector("[role=dialog]")?" dlg":""}`);
 app.canvas.linkConnector.reset(true); app.canvas.setGraph(root); }
return out.join("\n");
