#!/usr/bin/env python3
"""Freeze and export the 3,200-row final-holdout joint posterior PPC table."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sbi.data.joint13_tensor_data import load_joint13_tensors
from sbi.models.mixed_joint_npe import StructuredMixedJointNPE

ROOT=Path("sbi/artifacts/joint13_npe_v2")
OUT=ROOT/"matlab_ppc"/"final_holdout"
SEEDS=(20260811,20260812,20260813)
SCENARIOS=("M0","M1","M2","M3","M4")
PARAMS=("Elv_max","Erv_max","scale_factor","Rpulm_scale","HR","leak_mi","leak_ao","leak_ti","leak_po","CQmi","CQao","CQtri","CQpo")
def sha(p):
 h=hashlib.sha256();
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1048576),b""):h.update(b)
 return h.hexdigest()
def load_model(seed,device):
 c=torch.load(ROOT/f"checkpoints/seed_{seed}.pt",map_location="cpu",weights_only=False)
 m=StructuredMixedJointNPE(leak_transform_mean=torch.as_tensor(c["leak_transform_mean"]),leak_transform_std=torch.as_tensor(c["leak_transform_std"]),leak_positive_min=torch.as_tensor(c["leak_positive_min"]),leak_upper=torch.as_tensor(c["prior_max"])[9:],**c["model_config"])
 m.load_state_dict(c["model_state"]); return m.to(device).eval()
def main():
 if OUT.exists(): raise RuntimeError(f"refusing to generate or overwrite final PPC registry: {OUT}")
 contract=json.loads((ROOT/"final_evaluation_contract.json").read_text())
 if sha(ROOT/"final_evaluation_contract.json") != json.loads((ROOT/"final_evaluation/final_evaluation_report.json").read_text())["contract_sha256"]: raise RuntimeError("final evaluation contract hash mismatch")
 rng_seed=20260817; rng=np.random.default_rng(rng_seed)
 manifest=pd.read_parquet(ROOT/"final_holdout/eligible_manifest.parquet").sort_values("request_row_id").reset_index(drop=True)
 chosen=np.sort(rng.choice(len(manifest),size=20,replace=False)); selected=manifest.iloc[chosen].copy().sort_values("request_row_id").reset_index(drop=True)
 scalars=pd.read_parquet(ROOT/"final_holdout/scalar_observations.parquet").set_index("request_row_id").loc[selected.request_row_id].reset_index()
 with np.load(ROOT/"final_holdout/waveform_cache_3ch_128.npz",allow_pickle=True) as z:
  loc={int(v):i for i,v in enumerate(z["request_row_ids"])}; wave=z["waveforms"][[loc[int(v)] for v in selected.request_row_id]].astype("float32")
 data=load_joint13_tensors(Path(contract["model"]["config"])); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
 models=[]
 for seed in SEEDS:
  calibrator=json.loads((ROOT/f"calibration/seed_{seed}.json").read_text()); models.append((seed,load_model(seed,device),calibrator))
 scalar_cols=["HR","SBP","DBP","CO","EDV_lv","ESV_lv","EDV_rv","ESV_rv","sPAP","dPAP","RAP","PCWP"]
 rows=[]; provenance=[]; allocations=(11,11,10)
 torch.manual_seed(rng_seed)
 for scenario_index,scenario in enumerate(SCENARIOS):
  obs=(wave*data.waveform_masks[scenario_index][:,None],scalars.loc[:,scalar_cols].to_numpy("float32")*data.scalar_masks[scenario_index],np.broadcast_to(data.waveform_masks[scenario_index],(len(selected),3)),np.broadcast_to(data.scalar_masks[scenario_index],(len(selected),12)),np.broadcast_to(data.modality_masks[scenario_index],(len(selected),4)))
  ts=[torch.from_numpy(x.copy() if not x.flags.writeable else x).to(device) for x in obs]
  parts=[]
  with torch.no_grad():
   for (seed,m,cal),count in zip(models,allocations):
    temp=np.asarray([next(r["temperature"] for r in cal["presence_temperature"] if r["scenario"]==scenario and r["target"]==t) for t in data.target_names[9:]],dtype="float32")
    draw=m.sample(count,*ts,presence_temperature=torch.from_numpy(temp).to(device)).cpu().numpy(); draw[:,:,:9]=data.inverse_core(draw[:,:,:9]); parts.append((seed,draw))
  for case_i in range(len(selected)):
   joint_index=0
   for seed,draw in parts:
    for local_i in range(draw.shape[1]):
     values=draw[case_i,local_i]; physical=dict(zip((x.removeprefix("param_") for x in data.target_names),values))
     row={name:physical[name] for name in PARAMS}; rows.append(row)
     provenance.append({"final_ppc_request_row_id":len(rows),"source_request_row_id":int(selected.request_row_id.iloc[case_i]),"source_case_id":str(selected.case_id_x.iloc[case_i]),"scenario":scenario,"joint_draw_index":joint_index,"model_seed":seed,"seed_draw_index":local_i,**row})
     joint_index+=1
 OUT.mkdir(parents=True)
 pd.DataFrame(rows,columns=PARAMS).to_csv(OUT/"joint13_final_holdout_parameters.csv",index=False)
 pd.DataFrame(provenance).to_parquet(OUT/"joint13_final_holdout_provenance.parquet",index=False)
 selected[["request_row_id","case_id_x"]].rename(columns={"request_row_id":"source_request_row_id","case_id_x":"source_case_id"}).to_csv(OUT/"selected_eligible_cases.csv",index=False)
 release={"status":"frozen_final_holdout_ppc_requests_ready_for_matlab","selection_rng":{"algorithm":"numpy.random.default_rng","seed":rng_seed,"source":"eligible_manifest sorted by request_row_id","selected_indices_before_request_id_sort":chosen.tolist()},"source_case_count":20,"scenarios":list(SCENARIOS),"joint_draws_per_case_scenario":32,"per_seed_draw_allocation":dict(zip(map(str,SEEDS),allocations)),"total_matlab_runs":len(rows),"continuous_hr_policy":"round_hr_from_table=false; continuous posterior HR values are passed to MATLAB exactly","same_joint_draw_rule":"Every simulator row is one complete 13D draw from one frozen seed model; no parameter-wise recombination or posterior mean fill.","final_evaluation_contract_sha256":sha(ROOT/"final_evaluation_contract.json"),"parameter_table":"joint13_final_holdout_parameters.csv","parameter_table_sha256":sha(OUT/"joint13_final_holdout_parameters.csv"),"provenance_table":"joint13_final_holdout_provenance.parquet","selected_cases":"selected_eligible_cases.csv"}
 (OUT/"final_holdout_ppc_contract.json").write_text(json.dumps(release,indent=2),encoding="utf-8")
 print(json.dumps(release,indent=2))
if __name__=="__main__":main()
