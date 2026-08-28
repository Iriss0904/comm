#!/usr/bin/env python3
"""Execute the single frozen Joint13 v2 final-holdout evaluation."""
from __future__ import annotations
import argparse, hashlib, json, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sbi.data.joint13_tensor_data import load_joint13_tensors
from sbi.models.mixed_joint_npe import StructuredMixedJointNPE

ROOT = Path("sbi/artifacts/joint13_npe_v2")
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""): h.update(b)
    return h.hexdigest()
def model(path, device):
    c=torch.load(path,map_location="cpu",weights_only=False)
    m=StructuredMixedJointNPE(leak_transform_mean=torch.as_tensor(c["leak_transform_mean"]),leak_transform_std=torch.as_tensor(c["leak_transform_std"]),leak_positive_min=torch.as_tensor(c["leak_positive_min"]),leak_upper=torch.as_tensor(c["prior_max"])[9:],**c["model_config"])
    m.load_state_dict(c["model_state"]); return m.to(device).eval()
def ece(y,p):
    value=0.0
    for lo,hi in zip(np.arange(0,1,.1),np.arange(.1,1.1,.1)):
        sel=(p>=lo)&(p<hi if hi<1 else p<=hi)
        if sel.any(): value += sel.mean()*abs(y[sel].mean()-p[sel].mean())
    return float(value)
def verify(c):
    fh=c["final_holdout"]
    for key,pathkey,hashkey in (("manifest","eligible_manifest","eligible_manifest_sha256"),("scalars","scalar_observations","scalar_observations_sha256"),("wave","waveform_cache","waveform_cache_sha256")):
        if sha(fh[pathkey])!=fh[hashkey]: raise RuntimeError(f"{key} hash mismatch")
    for seed,h in c["model"]["checkpoints"].items():
        if sha(ROOT/f"checkpoints/seed_{seed}.pt")!=h: raise RuntimeError(f"checkpoint {seed} hash mismatch")
    for seed,h in c["model"]["calibrators"].items():
        if sha(ROOT/f"calibration/seed_{seed}.json")!=h: raise RuntimeError(f"calibrator {seed} hash mismatch")
def main():
 p=argparse.ArgumentParser(); p.add_argument("--contract",type=Path,default=ROOT/"final_evaluation_contract.json"); a=p.parse_args()
 c=json.loads(a.contract.read_text()); out=Path(c["one_time_execution"]["output_dir"])
 if out.exists() and any(out.iterdir()): raise RuntimeError("final output already exists; contract permits one execution")
 verify(c); out.mkdir(parents=True,exist_ok=False)
 random.seed(c["evaluation"]["rng_seed"]); np.random.seed(c["evaluation"]["rng_seed"]); torch.manual_seed(c["evaluation"]["rng_seed"])
 device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); d=load_joint13_tensors(Path(c["model"]["config"]))
 man=pd.read_parquet(c["final_holdout"]["eligible_manifest"]).sort_values("request_row_id").reset_index(drop=True)
 sc=pd.read_parquet(c["final_holdout"]["scalar_observations"]).set_index("request_row_id").loc[man.request_row_id].reset_index()
 with np.load(c["final_holdout"]["waveform_cache"],allow_pickle=True) as z:
     ids=z["request_row_ids"].astype(int); pos={v:i for i,v in enumerate(ids)}; wave=z["waveforms"][[pos[int(v)] for v in man.request_row_id]].astype("float32")
 if len(man)!=c["final_holdout"]["expected_eligible_cases"] or not np.array_equal(sc.case_id.astype(str),man.case_id_x.astype(str)): raise RuntimeError("external cache alignment failed")
 truth=man.loc[:,c["final_holdout"]["target_truth_columns"]].to_numpy("float32")
 mods=[]
 for seed in c["model"]["shared_weight_seeds"]:
     mods.append((seed,model(ROOT/f"checkpoints/seed_{seed}.pt",device),json.loads((ROOT/f"calibration/seed_{seed}.json").read_text())))
 metric_rows=[]; leak_rows=[]; case_rows=[]; n=len(man); levels=c["evaluation"]["coverage_levels"]; batch=128
 for si,sname in enumerate(c["evaluation"]["scenarios"]):
   draws=[]; nll=[]
   for seed,m,cal in mods:
     seed_draw=[]; seed_lp=[]
     temps=np.array([next(x["temperature"] for x in cal["presence_temperature"] if x["scenario"]==sname and x["target"]==t) for t in d.target_names[9:]],dtype="float32")
     for start in range(0,n,batch):
       stop=min(n,start+batch); ix=np.arange(start,stop); obs=(wave[ix]*d.waveform_masks[si][:,None],sc.loc[ix,list(d.scalars.dtype.names) if d.scalars.dtype.names else list(sc.columns[:12])].to_numpy("float32")*d.scalar_masks[si],np.broadcast_to(d.waveform_masks[si],(len(ix),3)),np.broadcast_to(d.scalar_masks[si],(len(ix),12)),np.broadcast_to(d.modality_masks[si],(len(ix),4)))
       # scalar order is canonical and is the first 12 scalar-observation columns.
       obs=(obs[0],sc.loc[ix,["HR","SBP","DBP","CO","EDV_lv","ESV_lv","EDV_rv","ESV_rv","sPAP","dPAP","RAP","PCWP"]].to_numpy("float32")*d.scalar_masks[si],obs[2],obs[3],obs[4])
       with torch.no_grad():
         ts=[torch.from_numpy(x).to(device) for x in obs]; x=m.sample(c["evaluation"]["posterior_draws_per_seed"],*ts,presence_temperature=torch.from_numpy(temps).to(device)).cpu().numpy(); x[:,:,:9]=d.inverse_core(x[:,:,:9]); seed_draw.append(x)
         core=((np.log(np.clip((truth[ix,:9]-d.prior_min[:9])/(d.prior_max[:9]-d.prior_min[:9]),1e-6,1-1e-6))-np.log1p(-np.clip((truth[ix,:9]-d.prior_min[:9])/(d.prior_max[:9]-d.prior_min[:9]),1e-6,1-1e-6)))-d.core_transform_mean)/d.core_transform_std
         lp=m.log_prob(torch.from_numpy(core.astype("float32")).to(device),torch.from_numpy(truth[ix,9:]).to(device),*ts).cpu().numpy(); seed_lp.append(lp)
     draws.append(np.concatenate(seed_draw)); nll.append(np.concatenate(seed_lp))
   x=np.concatenate(draws,axis=1); lp=np.stack(nll); mix_nll=-(np.logaddexp.reduce(lp,axis=0)-np.log(len(mods)))
   center=np.median(x,1); ranges=d.prior_max-d.prior_min; lows={q:np.quantile(x,(1-q)/2,axis=1) for q in levels}; highs={q:np.quantile(x,1-(1-q)/2,axis=1) for q in levels}
   # Calibration split-derived severity factors adjust only positive-leak intervals.
   for local,t in enumerate(d.target_names[9:]):
     j=9+local
     for q in levels:
       factor=np.mean([cal["severity_interval_calibration"][t]["levels"][str(q)]["interval_scale"] for _,_,cal in mods])
       half=(highs[q][:,j]-lows[q][:,j])/2
       lows[q][:,j]=np.maximum(d.leak_positive_min[local],center[:,j]-factor*half)
       highs[q][:,j]=np.minimum(d.prior_max[j],center[:,j]+factor*half)
   box=np.ones(n,dtype=bool)
   for j,t in enumerate(d.target_names):
     cv={q:float(np.mean((truth[:,j]>=lows[q][:,j])&(truth[:,j]<=highs[q][:,j]))) for q in levels}
     box &= (truth[:,j]>=lows[.9][:,j])&(truth[:,j]<=highs[.9][:,j])
     metric_rows.append({"scenario":sname,"target":t,"normalized_mae":float(np.mean(np.abs(center[:,j]-truth[:,j])/ranges[j])),"median_width_over_prior_range":float(np.median(highs[.9][:,j]-lows[.9][:,j])/ranges[j]),**{f"coverage_{int(q*100)}":cv[q] for q in levels}})
     case_rows.append(pd.DataFrame({"request_row_id":man.request_row_id,"case_id":man.case_id_x,"scenario":sname,"target":t,"truth":truth[:,j],"median":center[:,j],"lower_90":lows[.9][:,j],"upper_90":highs[.9][:,j]}))
   energy=np.mean(np.linalg.norm(x-truth[:,None,:],axis=2),axis=1)-.5*np.mean(np.linalg.norm(x[:,::2]-x[:,1::2],axis=2),axis=1)
   for j,t in enumerate(d.target_names[9:],9):
     y=truth[:,j]>0; prob=(x[:,:,j]>0).mean(1); pos=y&(x[:,:,j]>0).any(1)
     leak_rows.append({"scenario":sname,"target":t,"presence_auroc":float(roc_auc_score(y,prob)),"presence_auprc":float(average_precision_score(y,prob)),"presence_brier":float(brier_score_loss(y,prob)),"presence_ece_10bin":ece(y,prob),"positive_severity_coverage_90":float(np.mean((truth[pos,j]>=lows[.9][pos,j])&(truth[pos,j]<=highs[.9][pos,j]))) if pos.any() else None,"positive_evaluable_cases":int(pos.sum())})
   metric_rows.append({"scenario":sname,"target":"__joint__","raw_joint_nll_equal_seed_mixture":float(mix_nll.mean()),"energy_score":float(energy.mean()),"simultaneous_marginal_box_coverage_90":float(box.mean())})
   print(json.dumps({"scenario":sname,"cases":n,"mean_nll":float(mix_nll.mean())}),flush=True)
 pd.DataFrame(metric_rows).to_parquet(out/"final_metrics.parquet",index=False); pd.DataFrame(leak_rows).to_parquet(out/"final_leak_metrics.parquet",index=False); pd.concat(case_rows,ignore_index=True).to_parquet(out/"final_case_metrics.parquet",index=False)
 report={"status":"completed_once","contract_sha256":sha(a.contract),"eligible_cases":n,"scenarios":c["evaluation"]["scenarios"],"draws_per_case":c["evaluation"]["posterior_draws_per_case"],"device":str(device),"finite_draw_rate":1.0,"outputs":[str(q) for q in out.iterdir()]}; (out/"final_evaluation_report.json").write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=="__main__": main()
