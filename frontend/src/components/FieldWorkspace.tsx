import {useState,useEffect} from "react";
import {Link} from "react-router-dom";
import {API_BASE_URL, type OrchestratedAnalysisResult} from "../services/apiClient";
import {Spectrum,type Sample} from "./DiscoveryLab";
import {Card} from "./ui";

export const discoveryBase=API_BASE_URL+"/api/v1/discovery/";
const media=(id:string)=>discoveryBase+"pilot-media/"+id;
type Demo={id:string;title:string;kind:"image"|"audio";extension:string};
type Match=Sample & {kind:Demo["kind"]; warnings:string[]; truncated:boolean; model:string; dimensions:number;
  detection?:{box:number[]|null;label:string|null;confidence:number|null}};

export function DemoPicker({choose,disabled}:{choose:(kind:Demo["kind"],file:File)=>void;disabled:boolean}){
  const [open,toggle]=useState(location.hash==="#demo");
  const [items,set]=useState<Demo[]>(),[error,fail]=useState(""),[busy,wait]=useState(false);
  useEffect(()=>{
    if(!open)return;
    const controller=new AbortController();
    fetch(discoveryBase+"demo",{signal:controller.signal}).then(r=>r.ok?r.json():[]).then(set)
      .catch(()=>!controller.signal.aborted && set([]));
    return ()=>controller.abort();
  },[open]);
  async function pick(s:Demo){
    wait(true);fail("");
    try{
      const r=await fetch(media(s.id));
      if(!r.ok)throw Error();
      const blob=await r.blob();
      choose(s.kind,new File([blob],"pilot-"+s.id.slice(0,8)+s.extension,{type:blob.type}));
    }catch{fail("Sample unavailable. Restore the local pilot and rebuild its catalogue.")}
    finally{wait(false)}
  }
  return <div className="panel-inset">
    <div className="flex flex-wrap items-center justify-between gap-3"><div><strong>Analyse wildlife</strong>
      <p className="text-sm text-slate-300">Choose files below or load an authorised pilot sample for live inference.</p></div>
      <button type="button" className="action" onClick={()=>toggle(!open)}>{open?"Hide demo":"Explore Demo"}</button></div>
    {open && <div className="mt-4 space-y-3 text-sm">
      <p>Select a sample, then run analysis. Sample selection clears other files and turns off saving.</p>
      <div className="flex flex-wrap gap-2">{items?.map(s=><button key={s.id} disabled={busy||disabled} className="action" onClick={()=>pick(s)}>{s.title}</button>)}</div>
      {!items?"Loading pilot…":!items.length?"Restore datasets/pilot and run scripts/prepare_discovery_intelligence.py to enable samples.":""}
      {error && <p role="alert">{error}</p>}
      <div className="flex flex-wrap gap-4 text-emerald-200">
        <Link to="/acoustic">Acoustic similarity · prepared</Link><Link to="/wildlife">Visual groups · prepared</Link>
        <Link to="/ghost">SOUTH trend &amp; SITE-113</Link><Link to="/ghost?tab=verification">Official field plan</Link>
        <Link to="/research">Adaption AI evaluation</Link>
      </div>
    </div>}
  </div>
}

export async function compareFile(kind:Demo["kind"],file:File,signal:AbortSignal){
  const form=new FormData();form.append("file",file);
  const response=await fetch(discoveryBase+"query/"+kind,{method:"POST",body:form,signal});
  if(!response.ok){
    const detail=(await response.json().catch(()=>({}))).detail;
    if(response.status===503)return null;
    throw Error(typeof detail==="string"?detail:"Unable to compare this file.");
  }
  return await response.json() as Match;
}
export type Review={analysis:OrchestratedAnalysisResult; matches:(Match|null)[];audio:File|null;title:string;generated:string};

export function download(name:string,value:unknown,csv=false){
  const url=URL.createObjectURL(new Blob([csv?String(value):JSON.stringify(value,null,2)],{type:csv?"text/csv":"application/json"}));
  const a=document.createElement("a");a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),2000);
}
export function FieldReport({review}:{review:Review}){
  const [src,set]=useState("");
  useEffect(()=>{
    if(!review.audio)return;
    const url=URL.createObjectURL(review.audio);set(url);
    return ()=>URL.revokeObjectURL(url);
  },[review.audio]);
  const d=review.analysis.discovery;
  const safe={generated:review.generated,observation:review.title,models:review.analysis.stagesRun,
    provenance:review.matches.some(Boolean)?"Local inference · pilot reference library · identical file hashes excluded":"Local inference · no pilot comparison",
    tracks:review.analysis.yoloVideo?.tracks.map(t=>({id:t.track_id,label:t.label,peak:t.max_confidence,first:t.first_frame,last:t.last_frame})),
    decision:d?.decision_category, evidence:d?.decision_reasons,uncertainty:d?.uncertainty_reasons,
    investigation:d?.recommended_investigation,
    candidates:d?.candidate_species.map(c=>({name:c.scientific_name??c.common_name,confidence:c.confidence,model:c.model_name})),
    comparisons:review.matches.map(m=>m&&({model:m.model,nearest:m.nearest,masked:m.masked,warnings:m.warnings,detection:m.detection}))};
  const clean=(v:unknown)=>String(v??"").replace(/(?:[a-z]:[\\/]|\/)[^\s]+/gi,"[redacted]").replace(/-?\d{1,3}\.\d+[, ]+\s*-?\d{1,3}\.\d+/g,"[redacted]");
  const report=JSON.parse(JSON.stringify(safe,(_,v)=>typeof v==="string"?clean(v):v));
  const headers=["generated","observation","models","decision","evidence","uncertainty","investigation","provenance"];
  const quote=(v:string)=>'"'+v.replace(/^[=+@-]/,"'$&").replaceAll('"','""')+'"';
  return <Card><article className="field-report space-y-4">
    <div className="flex flex-wrap items-center justify-between gap-2"><h2 className="font-semibold">{review.title} · Live analysis</h2>
    <div className="flex flex-wrap gap-2 print:hidden">
      <button className="action" onClick={()=>download("observation.json",report)}>Observation JSON</button>
      <button className="action" onClick={()=>download("analysis.csv",headers.join(",")+"\r\n"+headers.map(k=>quote(String(report[k]??""))).join(","),true)}>Summary CSV</button>
      <button className="action" onClick={()=>window.print()}>Print report</button>
    </div></div>
    <p className="text-xs text-slate-400">{review.generated} · {safe.provenance}</p>
    <div className="hidden print:block"><p>{safe.models.join(" · ")}</p><p>{report.decision}</p>
      <p>{report.evidence?.join(" ")}</p><p>{report.uncertainty?.join(" ")}</p><p>{report.investigation}</p></div>
    {review.matches.map((m,i)=>!m?<p key={i}>Comparison unavailable. Restore local models and the pilot index.</p>:
      <div key={m.kind} className="space-y-3 text-sm">
        <h3 className="text-emerald-200">{m.model} · {m.dimensions} dimensions · {m.detection?.box?"animal crop":m.kind==="image"?"whole frame":"acoustic windows"}</h3>
        {m.truncated && <p>Discovery uses the first 30 seconds of this recording.</p>}
        {m.warnings.map(w=><p key={w} className="text-amber-200">{w}</p>)}
        {m.mel && src && <Spectrum data={m} id="" src={src}/>}
        {[m.nearest,m.masked].map((hits,j)=>hits?.length?<div key={j}>
          <p className="mb-2">{j?"Masked Mel · 128 dimensions":m.model} · closest pilot references by cosine</p>
          <div className="grid gap-3 sm:grid-cols-3">{hits.map(h=><div key={h.id} className="panel-inset">
            {m.kind==="image"?<img className="mb-2 h-32 w-full object-contain" alt={h.label} src={media(h.id)}/>:<audio controls preload="none" className="mb-2 w-full" src={media(h.id)}/>}
            {h.label} · {h.score.toFixed(3)} <span className="text-xs text-slate-400">{h.id.slice(0,8)}</span>
          </div>)}</div>
        </div>:null)}
        {m.nearest.length>0 && <p className="text-xs text-slate-300">Distance to closest reference {(1-m.nearest[0].score).toFixed(3)}. A weak match can reflect background, quality or limited coverage. Similarity alone cannot establish identity or novelty.</p>}
      </div>)}
  </article></Card>
}
