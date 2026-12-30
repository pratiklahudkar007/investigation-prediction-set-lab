"use strict";
const el=id=>document.getElementById(id), fmt=x=>x==null?"—":(100*x).toFixed(1)+"%", names={top1:"Forced top-1",marginal:"Marginal",class_conditional:"Class conditional"};
let offset=0, frozen=null, current=null, request=0;
function add(parent,tag,text,cls){const node=document.createElement(tag);if(text!==undefined)node.textContent=text;if(cls)node.className=cls;parent.appendChild(node);return node}
function controls(){return {seed:el("seed").value,scenario:el("scenario").value,alpha:Number(el("alpha").value)/100}}
function params(more={}){return new URLSearchParams({...frozen,...more})}
function scoreCell(row,m,target){return add(row,"td",m.n?fmt(m.coverage)+" · n="+m.n:"No cases",m.coverage!=null&&m.coverage<target?"bad":"")}
function draw(z){
 const t=1-z.alpha;el("target").textContent=fmt(t);el("cards").replaceChildren();el("classRows").replaceChildren();el("regions").replaceChildren();
 for(const [key,name] of Object.entries(names)){const m=z.methods[key].overall,c=add(el("cards"),"div",undefined,"card");add(c,"h3",name);add(c,"strong",fmt(m.coverage));add(c,"p","Mean set: "+m.mean_size.toFixed(2));add(c,"p","Singleton: "+fmt(m.singleton_rate)+" · accuracy "+fmt(m.singleton_accuracy));add(c,"p","Empty: "+fmt(m.empty_rate));}
 const mc=z.methods.class_conditional;
 el("warning").textContent=mc.classes.some(v=>v.coverage!=null&&v.coverage<t)?"Review gate: at least one class misses the nominal target in this holdout. Diagnose evidence quality and collect fresh calibration data; do not use coverage alone for authorization.":"Holdout class rates meet the displayed target. This is empirical evidence, not an individual or operational guarantee; review singleton routing as well.";
 z.labels.forEach((name,i)=>{let row=add(el("classRows"),"tr");add(row,"td",name);add(row,"td",String(z.calibration_counts[i]));Object.keys(names).forEach(m=>scoreCell(row,z.methods[m].classes[i],t))});
 el("thresholds").textContent="Frozen score cutoffs: marginal "+z.marginal_cutoff.toFixed(3)+"; per class "+z.class_cutoffs.map(x=>x.toFixed(3)).join(" / ")+". A cutoff of 1 includes the class regardless of confidence.";
 [0,1].forEach(j=>{let b=add(el("regions"),"div",undefined,"region");add(b,"strong","Region "+"AB"[j]);for(const [m,name] of Object.entries(names)){let v=z.methods[m].class_regions[3][j];add(b,"p",name+": "+fmt(v.coverage)+" / n="+v.n);let bar=add(b,"div",undefined,"bar");add(bar,"span").style.width=((v.coverage||0)*100)+"%"}});
 drawQueue(z);
}
function drawQueue(z){let m=el("method").value;el("caseRows").replaceChildren();el("detail").textContent="Select a case to inspect its probabilities and feature values.";
 for(const c of z.cases){let row=add(el("caseRows"),"tr");add(row,"td",c.case_id+" / "+c.region);add(row,"td",c.synthetic_truth);add(row,"td",c.sets[m].join(" + ")||"Empty set");add(row,"td",c.dispositions[m],c.sets[m].length!==1?"bad":"");let b=add(add(row,"td"),"button","Inspect");b.addEventListener("click",()=>{const d=el("detail");d.replaceChildren();add(d,"strong",c.case_id+" · model probabilities");for(let i=0;i<z.labels.length;i++)add(d,"p",z.labels[i]+": "+fmt(c.probabilities[i])+" · "+(c.sets[m].includes(z.labels[i])?"included":"excluded"));add(d,"p","Synthetic features (amount deviation, document gap, control inconsistency, network complexity): "+c.features.map(v=>v.toFixed(2)).join(" / "));add(d,"p","Known synthetic truth: "+c.synthetic_truth+". This is not an operational finding.")});}
 el("queueInfo").textContent=z.total_cases?((z.offset+1)+"–"+(z.offset+z.cases.length)+" of "+z.total_cases+" fictional cases"):"No matching cases. Change the review filter.";
 el("prev").disabled=z.offset===0;el("next").disabled=z.offset+z.limit>=z.total_cases;el("export").href="/api/export?"+params({method:m});
}
async function load(newRun=false){if(newRun){if(!el("seed").checkValidity()||el("seed").value===""){el("seed").reportValidity();return}frozen=controls();offset=0;}if(!frozen)return;let id=++request;el("run").disabled=true;el("queueInfo").textContent="Computing synthetic holdout…";try{const r=await fetch("/api/evaluation?"+params({method:el("method").value,only_review:el("review").checked,offset,limit:25}));if(!r.ok)throw Error("Replay failed ("+r.status+")");let z=await r.json();if(id!==request)return;current=z;draw(z)}catch(e){if(id===request)el("queueInfo").textContent=e.message+"; previous results may be stale."}finally{if(id===request)el("run").disabled=false}}
el("run").addEventListener("click",()=>load(true));el("alpha").addEventListener("input",()=>el("alphaText").textContent=el("alpha").value+"%");
for(const id of ["review","method"])el(id).addEventListener("change",()=>{offset=0;load()});
el("prev").addEventListener("click",()=>{offset=Math.max(0,offset-25);load()});el("next").addEventListener("click",()=>{offset+=25;load()});
fetch("/api/benchmark").then(r=>{if(!r.ok)throw Error();return r.json()}).then(b=>{for(const [s,ms] of Object.entries(b.results))for(const [m,v] of Object.entries(ms)){let row=add(el("benchRows"),"tr");for(const a of [s.replaceAll("_"," ")+" / "+names[m],fmt(v.coverage),fmt(v.class_coverage[3]),fmt(v.referral_region_coverage[1]),v.mean_size.toFixed(2),fmt(v.singleton_rate)])add(row,"td",a)}}).catch(()=>add(el("benchRows"),"tr","Benchmark unavailable"));
load(true);
