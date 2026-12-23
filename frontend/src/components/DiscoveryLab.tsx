import {usePilot} from "./usePilot";
import { useEffect, useRef, useState } from "react";
import { API_BASE_URL } from "../services/apiClient";
import { Card } from "./ui";

type Hit = { id:string; score:number; label:string };
type Point = { id:string; split:string; cluster:number; x:number; y:number; warnings:string[];
  decision:string; detection?:{label:string; box:number[]}; species?:{taxon:string;score:number}; represented:boolean };
type Group = { cluster:number; representative:string; size:number; distinct:number; priority:number; ids:string[] };
type Catalog = {points:Point[];groups:Group[]};
type Summary = {model:string;snr:number;changes:number;count:number;similarity:number};
export type Sample = { nearest:Hit[]; masked?:Hit[]; mel?:number[][]; hz:number[]; hop:number;
  events:{label:string;confidence:number;start:number}[];
  advice?:{added:string[];rules:string[];fallback:string;matches:{record_id:string}[]} };
const base = API_BASE_URL + "/api/v1/discovery/";
const media = (id:string) => base+"pilot-media/"+id;
async function get<T>(url:string, signal:AbortSignal, id?:string):Promise<T> {
  const res = await fetch(base+url, {signal, ...(id ? {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({sample_id:id})} : {})});
  if (!res.ok) throw Error("Pilot unavailable. Run local discovery preparation.");
  return res.json();
}

export function Spectrum({data,id,src}:{data:Sample;id:string;src?:string}) {
  const canvas=useRef<HTMLCanvasElement>(null), audio=useRef<HTMLAudioElement>(null);
  const [time,setTime]=useState(0), [hz,setHz]=useState(0);
  const frames=data.mel?.[0].length || 1;
  useEffect(()=>{
    const ctx=canvas.current?.getContext("2d");
    if (!ctx || !data.mel) return;
    const im=ctx.createImageData(frames,64);
    data.mel.forEach((row,f)=>row.forEach((v,x)=>{
      im.data.set([Math.max(0,3*v-300), v, Math.min(210,42+v),255],4*((63-f)*frames+x));
    }));
    ctx.putImageData(im,0,0);
  },[data,frames]);
  const seek=(t:number)=>{setTime(t);if(audio.current) audio.current.currentTime=t};
  const event=[...data.events].reverse().find(e=>e.start<=time && e.start+.96>=time);
  return <div className="space-y-2">
    <audio ref={audio} className="w-full" controls src={src || media(id)} onTimeUpdate={e=>setTime(e.currentTarget.currentTime)} />
    <div className="flex justify-between"><span>8 kHz · log-Mel energy</span><span>Click to seek</span></div>
    <div className="relative"><canvas ref={canvas} width={frames} height={64} className="h-40 w-full cursor-crosshair" onClick={e=>{
      const r=e.currentTarget.getBoundingClientRect();
      seek((e.clientX-r.left)/r.width*frames*data.hop);
      setHz(data.hz[Math.min(63,Math.max(0,Math.floor(64*(r.bottom-e.clientY)/r.height)))]);
    }}/><div className="pointer-events-none absolute inset-y-0 border-l border-yellow-200" style={{left:Math.min(100,100*time/(frames*data.hop))+"%"}}/></div>
    <div className="flex justify-between"><span>0 Hz · 0 s</span><span>{time.toFixed(2)} s {hz>0 && " · "+Math.round(hz)+" Hz"}</span><span>{(frames*data.hop).toFixed(2)} s</span></div>
    <p>YAMNet window · {event ? event.start+" s · "+event.label+" · "+event.confidence.toFixed(3) : "No active label"}</p>
    <div className="flex gap-2 overflow-auto pb-1">{data.events.map(e=><button key={e.start} className="shrink-0 rounded bg-slate-800 p-2" onClick={()=>seek(e.start)}>{e.start}s {e.label}</button>)}</div>
  </div>;
}

export function DiscoveryLab({kind}:{kind:"audio"|"image"}) {
  const [catalog,setCatalog]=useState<Catalog>(), [data,setData]=useState<Sample>();
  const [id,select]=useState(""), [filter,change]=useState("all"), [error,fail]=useState("");
  const [summary,setSummary]=useState<Summary[]>([]);
  const ready=usePilot();
  const sound=kind==="audio";
  useEffect(()=>{
    const c=new AbortController();
    if(!ready)return;
    get<Catalog>("clusters?kind="+kind,c.signal).then(v=>{
      setCatalog(v);select(v.points.find(p=>p.split==="test")?.id || v.points[0].id);
    }).catch(e=>!c.signal.aborted && fail(e.message));
    if(sound) get<{summary:Summary[]}>("robustness",c.signal).then(v=>setSummary(v.summary)).catch(e=>!c.signal.aborted && fail(e.message));
    return ()=>c.abort();
  },[kind,sound,ready]);
  useEffect(()=>{
    if(!id)return;
    const c=new AbortController();setData(undefined);fail("");
    get<Sample>((sound?"acoustic":"visual")+"-similarity",c.signal,id).then(setData).catch(e=>!c.signal.aborted && fail(e.message));
    return ()=>c.abort();
  },[id,sound]);
  if(!ready)return <Card>Restore datasets/pilot and run scripts/prepare_discovery_intelligence.py for live similarity.</Card>;
  const p=catalog?.points.find(v=>v.id===id);
  const group=catalog?.groups.find(g=>g.ids.includes(id));
  const points=catalog?.points.filter(v=>filter==="all" || String(v.cluster)===filter) || [];
  const scale=(v:number,k:"x"|"y")=>{
    const values=catalog!.points.map(q=>q[k]), min=Math.min(...values);
    return 5+90*(v-min)/(Math.max(...values)-min || 1);
  };
  return <Card><details open className="space-y-4 text-sm text-slate-300">
    <summary className="cursor-pointer font-semibold text-emerald-300">{sound?"Acoustic":"Visual"} discovery · pilot v2</summary>
    <p>Explore candidate groups for review. Proximity in this PCA projection does not establish species identity. Thresholds are provisional.</p>
    {error && <p role="alert">{error}</p>}
    {(!p || !catalog) && !error && <p>Loading pilot…</p>}
    {p && catalog && <div className="grid gap-5 lg:grid-cols-[2fr_3fr]">
      <section className="min-w-0 space-y-3">
        <select aria-label="Cluster" className="rounded bg-slate-800 p-2" value={filter} onChange={e=>{
          const v=e.target.value;change(v);select(catalog.points.find(q=>v==="all"||String(q.cluster)===v)!.id);
        }}><option value="all">All groups · {catalog.points.length}</option>
        {Array.from(new Set(catalog.points.map(q=>q.cluster))).map(c=><option key={c} value={c}>{c<0?"Outliers":"Group "+c}</option>)}</select>
        <div className="relative h-52 rounded-lg border border-slate-700 bg-[#081711]">
          {points.map(q=><button key={q.id} aria-label={q.id.slice(0,8)} title={q.decision+" · "+q.split} onClick={()=>select(q.id)}
            className={"absolute h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full "+(q.id===id?"ring-2 ring-white ring-offset-2 ring-offset-black":"")}
            style={{left:scale(q.x,"x")+"%",bottom:scale(q.y,"y")+"%",background:q.cluster<0?"#fbc877":"hsl("+(150+q.cluster*53)%360+" 65% 60%)"}}/>)}
        </div>
        <p>PC1 × PC2 · colors indicate DBSCAN groups · gold marks outliers</p>
        <select aria-label="Observation" className="w-full rounded bg-slate-800 p-2" value={id} onChange={e=>select(e.target.value)}>
          {points.map(q=><option key={q.id} value={q.id}>{q.id.slice(0,8)} · {q.split} · {q.decision.replaceAll("_"," ")}</option>)}</select>
        {group && <p>{group.size} items · {group.distinct} source groups · priority {group.priority} · <button className="underline" onClick={()=>select(group.representative)}>View representative</button></p>}
        <p className="text-emerald-200">{p.decision.replaceAll("_"," ")}</p>
        {p.warnings.map(w=><p key={w} className="text-amber-200">{w}</p>)}
        {!sound && <p>YOLO · {p.detection?.label || "whole frame"}<br/>SpeciesNet · {p.species ? p.species.taxon+" "+p.species.score.toFixed(3) : "No species score"}<br/>Local taxon match · {p.represented?"yes":"unconfirmed"}</p>}
      </section>
      <section className="min-w-0 space-y-3">
        {!data && !error && <p>Loading matches…</p>}
        {data && <>
          {sound ? <Spectrum key={id} data={data} id={id}/> : <img className="h-56 w-full rounded object-contain" src={media(id)} alt="Selected camera trap frame"/>}
          {[data.nearest,data.masked].map((hits,i)=>hits && <div key={i}>
            <p className="mb-2 font-medium">{sound?(i?"Masked Mel · 128":"YAMNet · 1024"):"YOLO layer 9 · 256"} · nearest references by cosine</p>
            <div className="grid grid-cols-3 gap-2">{hits.map(h=><button key={h.id} className="rounded bg-[#193129] p-2 text-xs" onClick={()=>{change("all");select(h.id)}}>
              {!sound && <img src={media(h.id)} alt={h.label} className="mb-1 h-20 w-full object-contain"/>}
              {h.label} · {h.score.toFixed(3)}</button>)}</div>
          </div>)}
          {data.advice && <div className="rounded border border-emerald-900 p-3 text-xs">
            <strong>Investigation · recorded comparison</strong><p>{data.advice.rules[0]}</p>
            <p>{data.advice.fallback || "Synthetic matches · "+data.advice.matches.map(m=>m.record_id).join(", ")}</p>
            {data.advice.added.map(a=><p key={a}>Additional method · {a}</p>)}
          </div>}
        </>}
      </section>
    </div>}
    {sound && summary.length>0 && <div><h3>Noise sensitivity · synthetic mixtures of six reference recordings</h3>
      <p className="mb-2 text-xs">Bars show changes in the biological vs. noise decision relative to clean audio.</p>
      {summary.map(s=><div key={s.model+s.snr} className="grid grid-cols-[9rem_1fr_3rem] items-center gap-2 text-xs">
        <span>{s.model} · {s.snr} dB</span><progress className="w-full accent-amber-300" max={s.count} value={s.changes}/><span>{s.changes}/{s.count}</span>
      </div>)}</div>}
  </details></Card>;
}
