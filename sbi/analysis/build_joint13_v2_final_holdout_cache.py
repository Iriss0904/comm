#!/usr/bin/env python3
"""Build normalized external-holdout observations using v2 train-only stats."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sbi.data.multimodal_observation_builder import CANONICAL_SCALAR_COLUMNS, CANONICAL_WAVEFORM_CHANNELS

def main() -> None:
 p=argparse.ArgumentParser(); p.add_argument('--eligible',type=Path,required=True);p.add_argument('--config',type=Path,default=Path('sbi/configs/joint13_npe_v2.yaml'));p.add_argument('--output-root',type=Path,required=True);a=p.parse_args()
 outw=a.output_root/'waveform_cache_3ch_128.npz'; outs=a.output_root/'scalar_observations.parquet'; outm=a.output_root/'matlab_run_manifest.json'
 if any(x.exists() for x in (outw,outs,outm)): raise SystemExit('refusing to overwrite external-holdout cache artifacts')
 import yaml
 cfg=yaml.safe_load(a.config.read_text()); manifest=pd.read_parquet(cfg['cohort']['manifest']);manifest=manifest[manifest.scenario_eligible.fillna(False)]
 cases=pd.read_csv(cfg['cohort']['cases']); train_ids=set(manifest.loc[manifest.split.eq('train'),'case_id'].astype(str)); raw=np.load(cfg['cohort']['waveform_cache'],allow_pickle=False); ids=raw['case_ids'].astype(str); waves=raw['waveforms'].astype(np.float32); train=np.array([x in train_ids for x in ids]); wm=waves[train].mean(axis=(0,2)); ws=np.maximum(waves[train].std(axis=(0,2)),1e-8)
 table=cases.set_index('case_id'); train_scalars=table.loc[list(train_ids),list(CANONICAL_SCALAR_COLUMNS)].to_numpy(np.float32); sm=train_scalars.mean(0);ss=np.maximum(train_scalars.std(0),1e-8)
 elig=pd.read_parquet(a.eligible).sort_values('request_row_id'); case_column='case_id' if 'case_id' in elig else 'case_id_x'; values=np.empty((len(elig),3,128),np.float32); scalars=np.empty((len(elig),len(CANONICAL_SCALAR_COLUMNS)),np.float32)
 for i,row in enumerate(elig.itertuples()):
  wave=pd.read_parquet(row.timeseries_ref,columns=list(CANONICAL_WAVEFORM_CHANNELS)); x=np.arange(len(wave));grid=np.linspace(0,len(wave)-1,128); values[i]=np.stack([np.interp(grid,x,wave[c]) for c in CANONICAL_WAVEFORM_CHANNELS]); metric=pd.read_parquet(row.metrics_ref,columns=list(CANONICAL_SCALAR_COLUMNS)).iloc[0];scalars[i]=metric.to_numpy(np.float32)
 values=(values-wm[None,:,None])/ws[None,:,None]; scalars=(scalars-sm)/ss
 np.savez_compressed(outw,case_ids=elig[case_column].astype(str).to_numpy(),request_row_ids=elig.request_row_id.to_numpy(),channels=np.asarray(CANONICAL_WAVEFORM_CHANNELS),waveforms=values,normalization_source=np.asarray('joint13_v2_train_only'))
 pd.DataFrame(scalars,columns=CANONICAL_SCALAR_COLUMNS).assign(case_id=elig[case_column].to_numpy(),request_row_id=elig.request_row_id.to_numpy(),split='final_holdout').to_parquet(outs,index=False)
 outm.write_text(json.dumps({'split':'final_holdout','eligible_cases':len(elig),'normalization':'reused_joint13_v2_train_only','waveform_cache':str(outw),'scalar_observations':str(outs)},indent=2)+'\n')
 print(json.dumps({'eligible_cases':len(elig),'waveform_cache':str(outw)},indent=2))
if __name__=='__main__':main()
