"""All-channel frozen-model forecasts, common validation weights and message intervention."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'lowpass_training_seed42'
PROJECT=next(p for p in HERE.parents if p.name=='PhysicsRelationCTF')
sys.path.insert(0,str(PROJECT))
from physics import OriginalCTF
from relation_model import PhysicsRelationCTF


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(name,payload):
    (HERE/name).write_text(json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def load_model(kind,device):
    cp=torch.load(SOURCE/f'runs/{"CTF" if kind=="CTF" else "Physics"}_seed42/best.pth',map_location='cpu',weights_only=True)
    cfg=SimpleNamespace(**cp['config'])
    model=OriginalCTF(cfg) if kind=='CTF' else PhysicsRelationCTF(cfg,cp['graph'],cp['scalers'],**cp['options'])
    model.load_state_dict(cp['model'],strict=True)
    if kind=='NoEquation':
        # Override only gamma; beta and rho retain their checkpoint-learned values.
        for layer in model.encoder.layers:
            inner=layer.self_attention.inner_attention
            beta,gamma,rho=inner.strengths()
            inner.override=(float(beta.detach()),0.,float(rho.detach()))
    return model.eval().to(device)


@torch.inference_mode()
def infer(model,values,origins,kind,split,device,batch_size):
    p=HERE/f'{kind}_{split}.npz'
    if p.exists():
        with np.load(p) as a:
            np.testing.assert_array_equal(a['origins'],origins)
            return a['prediction'].copy()
    result=[];begin=time.perf_counter()
    for start in range(0,len(origins),batch_size):
        chunk=origins[start:start+batch_size]
        x=np.stack([values[t-96:t] for t in chunk]).copy()
        assert x.shape[1:]==(96,56)
        result.append(model(torch.from_numpy(x).to(device),None,None,None).cpu().numpy())
        print(kind,split,min(start+batch_size,len(origins)),len(origins),flush=True)
    result=np.concatenate(result)
    assert np.isfinite(result).all()
    np.savez_compressed(p,prediction=result,origins=origins)
    dump(f'{kind}_{split}_runtime.json',dict(seconds=time.perf_counter()-begin,windows=len(origins)))
    return result


def mse_by_lead(pred,origins,values,start,end):
    ii=origins[:,None]+np.arange(96)[None]
    valid=(ii>=start)&(ii<end)
    truth=np.zeros_like(pred,dtype=float)
    truth[valid]=values[ii[valid]]
    err=np.where(valid[...,None],(pred-truth)**2,0)
    return err.sum(0)/valid.sum(0)[:,None]


def common_weights(mse):
    """Nearer lead never receives lower reliability; no test-derived parameters."""
    assert mse.shape==(96,56) and np.isfinite(mse).all()
    monotone=np.stack([IsotonicRegression(increasing=True).fit_transform(np.arange(96),mse[:,j])
                       for j in range(56)],axis=1)
    weights=1/(monotone+1e-8)
    weights/=weights.sum(0,keepdims=True)
    assert np.all(np.diff(weights,axis=0)<=1e-12)
    return weights,monotone


def fuse(pred,origins,targets,weights):
    total=np.zeros((len(targets),56));denom=np.zeros_like(total)
    last=np.full(len(targets),-1,dtype=int)
    leads=np.zeros_like(total)
    for row,origin in zip(pred,origins):
        idx=origin+np.arange(96);good=(idx>=targets[0])&(idx<=targets[-1]);pos=idx[good]-targets[0]
        total[pos]+=row[good]*weights[good]
        denom[pos]+=weights[good]
        leads[pos]+=(np.arange(1,97)[good,None]*weights[good])
        last[pos]=origin-1
    assert (denom>0).all() and np.all(last<=targets-1)
    return total/denom,leads/denom,last


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--device',default='cuda:1');parser.add_argument('--batch-size',type=int,default=32)
    args=parser.parse_args()
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
    meta=json.loads((SOURCE/'data/metadata.json').read_text());graph=json.loads((SOURCE/'data/graph.json').read_text())
    scalers=json.loads((SOURCE/'data/scalers.json').read_text());channels=meta['channels']
    assert channels==graph['channels']
    split=meta['split'];vs,ve=split['val']['start_row'],split['val']['end_row_exclusive'];ts,te=split['test']['start_row'],split['test']['end_row_exclusive']
    values=np.load(SOURCE/'data/values.npy',mmap_mode='r');raw=np.load(SOURCE/'data/raw_values.npy',mmap_mode='r')
    protected=[SOURCE/f'runs/{k}_seed42/best.pth' for k in ('CTF','Physics')]
    protected+=[SOURCE/'data'/name for name in ('values.npy','raw_values.npy','scalers.json','metadata.json','graph.json')]
    protected+=[PROJECT/'physics.py',PROJECT/'relation_model.py',SOURCE/'complete_test_predictions_seed42.npz']
    protected_hashes={str(p):sha(p) for p in protected}
    protocol=dict(seed=42,training=False,selected_channel_count=56,input_length=96,output_length=96,update_stride=24,
                  minimum_lead=1,weights='per-channel shared inverse isotonic validation MSE; mean of CTF and PRCTF validation errors; non-increasing with lead',
                  weight_epsilon=1e-8,test_start=ts,test_end_exclusive=te,displayed_points=te-ts,warmup_excluded=96,
                  no_equation_intervention='same Physics checkpoint, gamma=0 only; beta/rho unchanged; equation features remain in bias/lag preparation',
                  selection='exploratory channel ranking on complete common test region, all channels retained; no model or weight tuning on test',
                  source_sha256=protected_hashes,script_sha256=sha(__file__))
    if (HERE/'protocol.json').exists():assert json.loads((HERE/'protocol.json').read_text())==protocol
    else:dump('protocol.json',protocol)
    vo=np.arange(vs,ve,24);to=np.arange(ts,te,24);targets=np.arange(ts,te);mask=targets>=ts+96
    models={};validation={}
    for kind in ('CTF','Physics'):
        model=load_model(kind,args.device);models[kind]=model
        pv=infer(model,values,vo,kind,'validation',args.device,args.batch_size)
        validation[kind]=mse_by_lead(pv,vo,values,vs,ve)
    weights,monotone=common_weights((validation['CTF']+validation['Physics'])/2)
    dump('validation_weights.json',dict(channels=channels,weights=weights.T.tolist(),isotonic_mse=monotone.T.tolist(),
        raw_mse_ctf=validation['CTF'].T.tolist(),raw_mse_physics=validation['Physics'].T.tolist(),selection_split='validation only',shared_across_all_models=True))
    locked=sha(HERE/'validation_weights.json')
    truth=np.asarray(raw[targets],dtype=float);scale=np.asarray(scalers['raw_scale']);mean=np.asarray(scalers['raw_mean'])
    arrays=dict(indices=targets,truth=truth,common_metric_mask=mask,channels=np.asarray(channels));metrics={};fixed=[]
    frozen=np.load(SOURCE/'complete_test_predictions_seed42.npz')
    for kind in ('CTF','Physics','NoEquation'):
        model=models.pop(kind) if kind in models else load_model(kind,args.device)
        prediction=infer(model,values,to,kind,'test',args.device,args.batch_size)
        if kind!='NoEquation':
            replay=np.concatenate([prediction[k*4] for k in range(51)])[:len(targets)]
            np.testing.assert_allclose(replay,frozen['ctf_prediction' if kind=='CTF' else 'physics_prediction'],atol=2e-5,rtol=1e-4)
        fused,lead,last=fuse(prediction,to,targets,weights)
        physical=fused*scale+mean;arrays[kind]=physical;arrays[kind+'_lead']=lead;arrays[kind+'_last_input']=last
        err=physical[mask]-truth[mask]
        metrics[kind]=dict(mse=np.mean(err**2,axis=0),mae=np.mean(abs(err),axis=0))
        full=to+96<=te;fulltruth=values[to[full,None]+np.arange(96)[None]]
        for h in (1,24,48,96):
            e=(prediction[full,h-1]-fulltruth[:,h-1])*scale
            for j,ch in enumerate(channels):fixed.append(dict(model=kind,channel=ch,horizon=h,points=int(full.sum()),mse=float(np.mean(e[:,j].astype(float)**2))))
        del model
        if args.device.startswith('cuda'):torch.cuda.empty_cache()
    frozen.close()
    rows=[]
    for j,ch in enumerate(channels):
        edges=[e for e in graph['edges'] if e['target']==j]
        features=sorted({e['feature'] for e in edges if e['feature']})
        r=dict(index_0based=j,channel=ch,description=meta['descriptions'][j],direct_edges=len(edges),direct_equation_features=';'.join(features))
        for kind in metrics:
            for metric in ('mse','mae'):r[kind+'_'+metric]=float(metrics[kind][metric][j])
        r['mse_gain_percent']=100*(1-r['Physics_mse']/r['CTF_mse'])
        r['mae_gain_percent']=100*(1-r['Physics_mae']/r['CTF_mae'])
        r['equation_message_mse_gain_percent']=100*(1-r['Physics_mse']/r['NoEquation_mse'])
        r['equation_message_mae_gain_percent']=100*(1-r['Physics_mae']/r['NoEquation_mae'])
        rows.append(r)
    ranked=sorted(rows,key=lambda r:r['mse_gain_percent'],reverse=True)
    direct=[r for r in ranked if r['direct_equation_features'] and r['mse_gain_percent']>0 and r['equation_message_mse_gain_percent']>0]
    dump('ranked_channels.json',ranked);dump('direct_equation_candidates.json',direct)
    with (HERE/'channel_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(ranked)
    with (HERE/'fixed_horizon_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(fixed[0]));w.writeheader();w.writerows(fixed)
    np.savez_compressed(HERE/'all_channel_forecasts.npz',**arrays)
    dump('summary.json',dict(points=int(mask.sum()),displayed_points=len(targets),stride=24,seed=42,training=False,
        improved_channels=sum(r['mse_gain_percent']>0 for r in rows),direct_equation_positive_candidates=len(direct),
        validation_weights_sha256=locked,original_sources_unchanged=True,
        overall_normalized_mse={kind:float(np.mean(metrics[kind]['mse']/scale**2)) for kind in metrics}))
    assert sha(HERE/'validation_weights.json')==locked
    assert all(sha(p)==v for p,v in protected_hashes.items())
    print('DIRECT EQUATION CANDIDATES',json.dumps(direct,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
