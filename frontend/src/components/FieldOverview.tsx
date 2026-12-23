import {useState,useEffect} from "react";
import {appConfig} from "../config/appConfig";
import {Link} from "react-router-dom";
import {ScanSearch,Trees,ChartNoAxesCombined,ArrowUpRight} from "lucide-react";
import {apiClient,API_BASE_URL} from "../services/apiClient";
import type {AdaptionEvaluationResponse,GhostSamplingBiasResponse,GhostVerificationPlanResponse} from "../types/api";
import {Card} from "./ui";
import {ResearchPanel} from "./ResearchPanel";
import {discoveryBase,download} from "./FieldWorkspace";

type Status={ready:boolean;models:Record<string,boolean>;counts:{image?:number;audio?:number};candidates:number|null};
async function get<T>(name:string):Promise<T>{
  const r=await fetch(discoveryBase+name);
  if(!r.ok)throw Error("Local report unavailable");
  return r.json();
}
function useData<T>(load:()=>Promise<T>){
  const [value,set]=useState<T>(),[error,fail]=useState("");
  useEffect(()=>{let live=true;load().then(x=>live&&set(x)).catch(()=>live&&fail("Local report unavailable. Restore the pilot and evaluation reports."));return()=>{live=false}},[]);
  return {value,error};
}
const pct=(v?:number|null)=>v==null?"Unavailable":(100*v).toFixed(2)+"%";
const routes=[
  {icon:ScanSearch,to:"/analyze",name:"Analyse",text:"Identify species and compare field media."},
  {icon:ChartNoAxesCombined,to:"/ghost",name:"Ghost",text:"Compare survey effort and occupancy."},
  {icon:Trees,to:"/research",name:"Research",text:"Review recommendations and evidence."},
];
export function Welcome(){
  const {value}=useData(()=>Promise.all([get<Status>("representation-status").catch(()=>null),
      apiClient.fetchGhostStatus().catch(()=>null),apiClient.fetchResearchStatus().catch(()=>null)]));
  const [st,ghost,res]=value??[];
  return <section className="space-y-4">
    <div className="rounded-2xl border border-[#3d6652] bg-[#122f24] p-5 sm:p-7">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="max-w-2xl">
          <p className="text-xs font-semibold tracking-widest text-emerald-200">{appConfig.tagline}</p>
          <h2 className="mt-2 text-2xl font-semibold leading-tight text-[#faf7eb]">{appConfig.fullTitle}</h2>
          <p className="mt-3 text-sm leading-relaxed text-slate-200">EchoSpoor analyses wildlife images, recordings and ecological surveys to identify biodiversity patterns, investigate unfamiliar observations and distinguish ecological decline from monitoring bias.</p>
        </div>
        {st?.ready && <Link className="action primary" to="/analyze#demo">Explore Demo <ArrowUpRight size={16}/></Link>}
      </div>
      <div className="mt-5 grid gap-3 md:grid-cols-3">{routes.map(r=><Link key={r.to} className="rounded-xl bg-[#f3f3e9] p-4 text-[#133b31] transition-colors hover:bg-emerald-100" to={r.to}>
        <r.icon size={20}/><h3 className="mt-3 font-semibold">{r.name}</h3><p className="mt-1 text-xs leading-relaxed text-[#37534d]">{r.text}</p></Link>)}</div>
    </div>
    <div className="grid gap-3 text-sm sm:grid-cols-2 xl:grid-cols-4">
      <Link to="/settings" className="panel-inset"><strong>Local model files</strong>
        {st ? Object.entries(st.models).map(([name,ok])=><p key={name}>{name} {ok?"available":"missing"}</p>) : " Status unavailable"}</Link>
      <Link to="/acoustic" className="panel-inset"><strong>Wildlife pilot</strong><p>{st?.ready?"Ready":"Unavailable"}</p></Link>
      <Link to="/ghost" className="panel-inset"><strong>Ghost synthetic surveys</strong><p>{ghost?.corrected_occupancy_status==="pending_phase_4b"?"Unprepared":ghost?.corrected_occupancy_status??"Unavailable"}</p></Link>
      <Link to="/research" className="panel-inset"><strong>Adaption AI</strong><p>{res?.research_dataset.verified?res.research_dataset.indexed_rows+" synthetic examples indexed":"No verified index available"}</p></Link>
    </div>
    <p><a className="underline" href="/saved-results">Saved aggregate results (no live inference)</a> &middot; <a className="underline" href="/restore">Restore models and datasets</a></p>
    <h2 className="font-semibold">Local observation history</h2>
  </section>;
}

const pair={site_id:"SITE-113",species_id:"SP07"};
export function GhostSpotlight({trends,plan}:{trends:GhostSamplingBiasResponse|null;plan:GhostVerificationPlanResponse|null}){
  const {value,error}=useData(()=>Promise.all([apiClient.fetchGhostPredictions(pair),apiClient.fetchGhostFeatures(pair),apiClient.fetchGhostLocalLoss(pair)]));
  const south=trends?.regional_trend_classifications.find(r=>r.region==="SOUTH");
  const loss=value?.[2].items[0];
  return <Card><section className="space-y-4 text-sm">
    <div className="flex flex-wrap justify-between gap-2"><h3 className="font-semibold text-emerald-200">Synthetic survey · SITE-113 / SP07</h3>
      <div className="flex flex-wrap gap-2">{[["predictions","Occupancy"],["local-loss","Local loss"],["verification-plan","Field plan"]].map(([key,title])=>
        <a className="action" key={key} href={API_BASE_URL+"/api/v1/ghost/export?artifact="+key+"&format=csv"} download>{title} CSV</a>)}</div>
    </div>
    {south && <div className="panel-inset"><strong>SOUTH · Species richness per site, W0 to W3</strong>
      {[["Observed",south.observed_richness_delta],["Expected",south.corrected_richness_delta]].map(([key,val])=>
        <div key={key} className="mt-2 grid grid-cols-[5rem_1fr_4rem] items-center gap-2">
          <span>{key}</span><div className="relative h-3 rounded bg-[#273e35]"><div className="absolute h-full border-l left-1/2"/>
          <div className={"absolute h-full rounded "+(+val<0?"bg-amber-300":"bg-emerald-400")} style={{width:Math.min(50,Math.abs(+val)*30)+"%",[+val<0?"right":"left"]:"50%"}}/></div>
          <span>{+val>0?"+":""}{(+val).toFixed(3)}</span></div>)}
      <p className="mt-2 text-xs">Detection and model estimates can diverge as monitoring conditions change. This regional result does not establish a cause at an individual site.</p></div>}
    {error || (!value?"Loading survey…":!loss?"Site unavailable":<>
      <p>{loss.region} · {loss.partition==="BLIND"?"BLIND prediction · hidden outcomes unavailable":"CAL out-of-fold estimate"} · Estimated local loss {pct(loss.loss_probability)} · {plan?(plan.selected_sites.some(s=>s.site_id===pair.site_id)?"Selected for field verification":"Outside official plan"):"Plan pending"}</p>
      <div className="grid gap-2 sm:grid-cols-4">{value[0].items.map(r=><div key={r.wave} className="panel-inset">
        <strong>{r.wave} · {pct(r.occupancy_probability)}</strong>
        <progress aria-label={r.wave+" occupancy"} value={r.occupancy_probability} max={1} className="my-1 w-full accent-emerald-400"/>
        <p>Effort {pct(value[1].items.find(f=>f.wave===r.wave)?.operational_effort_ratio)}</p>
        <p className="text-xs">90% interval {pct(r.ci_lower_90)} – {pct(r.ci_upper_90)}</p>
      </div>)}</div>
      <ResearchPanel payload={{ghost:{...pair,wave:"W3",focus:"loss"}}}/>
    </>)}
  </section></Card>;
}

type Evaluation={training:{training_recordings:number;validation_recordings:number;epochs:number;mse:{validation:number}[]};
  visual:{ranks:number[];recall1:number;recall3:number};recognition:{metrics:Record<string,{correct:number;n:number;classes:Record<string,{correct:number;n:number}>}>}};
type Noise={summary:{snr:number;changes:number;count:number;model:string}[]};
export function Science({challenge}:{challenge:AdaptionEvaluationResponse["research_challenge"]|undefined}){
  const {value,error}=useData(()=>Promise.all([get<Status>("representation-status"),get<Evaluation>("evaluation"),
    get<Noise>("robustness"),apiClient.fetchGhostModelComparison().catch(()=>null),apiClient.fetchGhostVerificationPlan(30,"BLIND").catch(()=>null)]));
  const [status,ev,noise,mc,plan]=value??[];
  const metrics=ev?.recognition.metrics;
  return <Card><section className="space-y-4 text-sm leading-relaxed">
    <div className="flex flex-wrap items-center justify-between gap-2"><h2 className="text-lg font-semibold">Scientific evidence &amp; limitations</h2>
      <button disabled={!ev} className="action" onClick={()=>download("scientific-evaluation.json",{generated:new Date().toISOString(),scope:"Pilot and synthetic survey evaluation",status,training:ev?.training&&{recordings:ev.training.training_recordings,validation:ev.training.validation_recordings,epochs:ev.training.epochs,mse:ev.training.mse},metrics,visual:ev?.visual,noise:noise?.summary,challenge,occupancy:mc?.models,field:plan?.validation})}>Evaluation JSON</button></div>
    <p>How can we separate unfamiliar biology from interference and monitoring gaps? The pilot combines camera traps, ESC-50 and bird recordings. Synthetic Ghost surveys and Adaption guidance are evaluated separately.</p>
    {error || (!ev?"Loading reports…":<div className="grid gap-3 md:grid-cols-2">
      <div className="panel-inset"><strong>Offline representation learning</strong>
        <p>{Object.entries(status?.models??{}).map(([k,v])=>k+" "+(v?"ready":"missing")).join(" · ")}</p>
        <p>Masked Mel · 128 dimensions · {ev.training.training_recordings} training and {ev.training.validation_recordings} validation recordings · {ev.training.epochs} epochs · validation MSE {ev.training.mse.at(-1)?.validation.toFixed(6)}.</p>
        <p>YAMNet · 1,024 dimensions. YOLO · 256 dimensions. Visual Recall@1 {pct(ev.visual.recall1)}, Recall@3 {pct(ev.visual.recall3)} across {ev.visual.ranks.length} known queries.</p></div>
      <div className="panel-inset"><strong>Previously observed benchmark</strong>
        {Object.entries(metrics??{}).map(([key,m])=><p key={key}>{key==="previous"?"Production":"Experimental"} · {m.correct}/{m.n} correct · known {m.classes.known_species.correct}/{m.classes.known_species.n} · local holdouts {m.classes.potentially_unfamiliar_biology.correct}/{m.classes.potentially_unfamiliar_biology.n}</p>)}
        <p>Small pilot, one withheld visual taxon, no independent acoustic species holdout or synchronized field pairs. Local novelty cannot establish species discovery.</p></div>
      <div className="panel-inset"><strong>Noise stress test · synthetic mixtures</strong>
        {["YAMNet","Masked Mel"].map(m=><p key={m}>{m} changes · {noise?.summary.filter(s=>s.model===m).map(s=>s.snr+" dB "+s.changes+"/"+s.count).join(" · ")}</p>)}
        <p>Self-supervised reconstruction remains sensitive to masking. Mixtures reuse source recordings.</p></div>
      <div className="panel-inset"><strong>Synthetic occupancy · CAL development Brier</strong>
        <p>{mc?Object.entries(mc.models).map(([key,m])=>key.replaceAll("_"," ")+" "+m.cal_oof_metrics.brier_score?.toFixed(4)).join(" · "):"Report unavailable"}</p>
        <p>BLIND outcomes unavailable. {plan&&<>{plan.status} field plan · {plan.selected_sites.length} sites · {plan.total_cost}/{plan.budget} units · constraints {plan.validation.feasible?"met":"unmet"}</>}</p></div>
    </div>)}
    {challenge && <p className="text-emerald-200">Automated investigation method match across {challenge.retrieval_cases} eligible cases · rules {pct(challenge.baseline.expected_method_coverage)} · Adaption-assisted {pct(challenge.assisted.expected_method_coverage)}. This measures recommendation coverage only.</p>}
    <Link to="/ghost" className="underline">Inspect SITE-113 and generate Adaption recommendations</Link>
  </section></Card>
}
