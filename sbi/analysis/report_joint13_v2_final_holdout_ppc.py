#!/usr/bin/env python3
"""Report observed and hidden scalar/waveform predictive checks for final PPC."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
ROOT=Path("sbi/artifacts/joint13_npe_v2"); RAW=ROOT/"matlab_ppc/final_holdout/matlab_raw"; LEVELS=(.5,.8,.9,.95)
def local(v):
 v=str(v).replace("\\","/"); pre="//wsl.localhost/ubuntu/"
 return Path("/")/v[len(pre):] if v.lower().startswith(pre) else Path(v)
def band(v,q):return np.quantile(v,(1-q)/2,axis=0),np.quantile(v,1-(1-q)/2,axis=0)
def resample(df,cols):
 x=np.linspace(0,1,len(df)); return np.stack([np.interp(np.linspace(0,1,128),x,df[c].to_numpy(float)) for c in cols])
def main():
 mapping=RAW/"ppc_provenance_mapping.parquet"; audit=RAW/"ppc_provenance_audit.json"; out=RAW/"final_ppc_summary.csv"; report=RAW/"final_ppc_report.json"
 if out.exists() or report.exists():raise SystemExit("refusing to overwrite final PPC report")
 if not audit.is_file() or json.loads(audit.read_text()).get("status")!="final_holdout_ppc_provenance_verified":raise SystemExit("verified provenance required")
 definition=yaml.safe_load(Path("sbi/configs/multimodal_identifiability_v1.yaml").read_text())["scenarios"]; mapping=pd.read_parquet(mapping); rows=[]
 for (source,scenario),g in mapping.groupby(["source_case_id","scenario"],sort=True):
  truth_m=pd.read_parquet(local(g.source_metrics_ref.iloc[0])).iloc[0]; truth_w=pd.read_parquet(local(g.source_timeseries_ref.iloc[0])); pred_m=pd.concat([pd.read_parquet(local(p)) for p in g.metrics_ref],ignore_index=True); cols=[x for x in truth_w if x!="time" and x in pd.read_parquet(local(g.timeseries_ref.iloc[0])).columns]; pred_w=np.stack([resample(pd.read_parquet(local(p)),cols) for p in g.timeseries_ref]); true_w=resample(truth_w,cols)
  observed_scalars=set(definition[scenario]["observed_scalars"]); observed_waves=set(definition[scenario]["observed_waveforms"])
  for field in (x for x in truth_m.index if x in pred_m and x!="case_id"):
   try: v=pred_m[field].to_numpy(float); t=float(truth_m[field])
   except (TypeError,ValueError):continue
   row={"source_case_id":source,"scenario":scenario,"kind":"scalar","field":field,"observed":field in observed_scalars,"truth":t,"median":float(np.median(v)),"normalized_error":float(abs(np.median(v)-t)/max(abs(t),1e-8)),"width":float(np.quantile(v,.95)-np.quantile(v,.05))}
   for q in LEVELS:
    lo,hi=band(v,q);row[f"coverage_{int(q*100)}"]=bool(lo<=t<=hi)
   rows.append(row)
  for i,field in enumerate(cols):
   v=pred_w[:,i,:];t=true_w[i];med=np.median(v,axis=0);row={"source_case_id":source,"scenario":scenario,"kind":"waveform","field":field,"observed":field in observed_waves,"truth":np.nan,"median":np.nan,"normalized_error":float(np.sqrt(np.mean((med-t)**2))/max(np.sqrt(np.mean(t**2)),1e-8)),"width":float(np.mean(np.quantile(v,.95,axis=0)-np.quantile(v,.05,axis=0)))}
   for q in LEVELS:
    lo,hi=band(v,q);row[f"coverage_{int(q*100)}"]=float(np.mean((t>=lo)&(t<=hi)))
   rows.append(row)
 summary=pd.DataFrame(rows);summary.to_csv(out,index=False)
 group=["scenario","kind","observed"]; metrics=[x for x in summary if x.startswith("coverage_")]+["normalized_error","width"]
 payload={"status":"final_holdout_matlab_ppc_metrics_complete","source_cases":20,"scenarios":["M0","M1","M2","M3","M4"],"draws_per_case_scenario":32,"coverage_levels":list(LEVELS),"phase_alignment":"Each trace is linearly resampled to 128 positions on its own exported final 10–15 second stable window.","aggregate":summary.groupby(group)[metrics].mean().reset_index().to_dict(orient="records")}
 report.write_text(json.dumps(payload,indent=2)+"\n");print(json.dumps({"rows":len(summary),"report":str(report)},indent=2))
if __name__=="__main__":main()
