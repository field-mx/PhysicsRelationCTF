"""Exact matched-lead24 panel C strategy, generalized to all channels."""
import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
REVIEW=HERE.parent
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result

BASE_PATH=REVIEW/'rolling_all_channels_stride24_20261109/run_analysis.py'
REF_PATH=REVIEW/'rolling_inference_PT010003_20261108/run_strategies.py'
base=module('prior_model_loader',BASE_PATH)
base.HERE=HERE  # Redirect helper outputs only; original code and files remain untouched.
reference=module('original_panel_c_strategy',REF_PATH)
SOURCE=base.SOURCE
sha=base.sha
dump=base.dump


def fit_precision(prediction,origins,values,start,end):
    # Use exactly the original scalar-channel calculation, not a replacement fit.
    errors=np.stack([reference.validation_errors(prediction[:,:,j],origins,values,j,start,end)[0]
                     for j in range(56)],axis=1)
    return errors,1/(errors+1e-8)


def fuse_exact(prediction,origins,targets,precision):
    result=[reference.fuse(prediction[:,:,j],origins,targets,'weighted',24,precision[:,j]) for j in range(56)]
    return {name:np.stack([r[name] for r in result],axis=1)
            for name in ('prediction','mean_lead','last_input_row','count')}


def remove_computed_messages(model):
    keep=torch.tensor([e['feature'] is None for e in model.graph['edges']],
                      device=next(model.parameters()).device,dtype=torch.float32)
    def hook(inner,args):
        c=dict(inner.context);c['physics']=c['physics']*keep[None,:,None];inner.context=c
    return [layer.self_attention.inner_attention.register_forward_pre_hook(hook) for layer in model.encoder.layers]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--device',default='cuda:1');parser.add_argument('--batch-size',type=int,default=32)
    args=parser.parse_args()
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
    meta=json.loads((SOURCE/'data/metadata.json').read_text());graph=json.loads((SOURCE/'data/graph.json').read_text())
    scalers=json.loads((SOURCE/'data/scalers.json').read_text());channels=meta['channels']
    split=meta['split'];vs,ve=split['val']['start_row'],split['val']['end_row_exclusive'];ts,te=split['test']['start_row'],split['test']['end_row_exclusive']
    values=np.load(SOURCE/'data/values.npy',mmap_mode='r');raw=np.load(SOURCE/'data/raw_values.npy',mmap_mode='r')
    protected=[BASE_PATH,REF_PATH,base.PROJECT/'physics.py',base.PROJECT/'relation_model.py']
    protected += [SOURCE/f'runs/{k}_seed42/best.pth' for k in ('CTF','Physics')]
    protected += [SOURCE/'data'/name for name in ('values.npy','raw_values.npy','scalers.json','metadata.json','graph.json')]
    protected += [REVIEW/f'rolling_inference_{ch}_{date}'/'fused_forecasts.npz' for ch,date in [('PT010003','20261108'),('TT010305','20261109')]]
    hashes={str(p):sha(p) for p in protected}
    protocol=dict(reference_figure='PT010003_matched_lead24_full_test.pdf, panel C',
        strategy='weighted24',input_length=96,output_length=96,update_stride=12,minimum_lead=24,
        precision_rule='1/(per-model, per-channel validation normalized MSE at horizon h + 1e-8)',
        precision_epsilon=1e-8,shared_weights=False,isotonic=False,weights_for_interventions='Frozen full-PRCTF validation precision; never refit after intervention.',
        training=False,seed=42,test_start=ts,test_end_exclusive=te,displayed_points=te-ts,warmup_excluded=96,
        cold_start='No origins before test start; first 23 targets have no eligible prediction and are left unavailable.',
        corrections_to_previous='Update stride 12 rather than 24; minimum lead 24 rather than 1; original model-specific raw inverse validation errors, no pooled/isotonic weights.',
        source_sha256=hashes,script_sha256=sha(__file__))
    if (HERE/'protocol.json').exists():assert json.loads((HERE/'protocol.json').read_text())==protocol
    else:dump('protocol.json',protocol)
    vo=np.arange(vs,ve,12);to=np.arange(ts,te,12);targets=np.arange(ts,te);mask=targets>=ts+96
    models={};precision={};weight_records={}
    for kind in ('CTF','Physics'):
        models[kind]=base.load_model(kind,args.device)
        pred=base.infer(models[kind],values,vo,kind,'validation',args.device,args.batch_size)
        mse,precision[kind]=fit_precision(pred,vo,values,vs,ve)
        weight_records[kind]=dict(normalized_mse_by_horizon=mse.T.tolist(),precision=precision[kind].T.tolist())
    dump('validation_weights.json',dict(selection_data='validation only',channels=channels,models=weight_records))
    locked=sha(HERE/'validation_weights.json')
    scale=np.asarray(scalers['raw_scale']);mean=np.asarray(scalers['raw_mean'])
    truth=np.asarray(raw[targets],dtype=float)
    arrays=dict(indices=targets,truth=truth,common_metric_mask=mask,channels=np.asarray(channels));metrics={};fixed=[]
    for kind in ('CTF','Physics','NoEquation','NoComputedFeatures'):
        if kind in models:model=models.pop(kind)
        else:model=base.load_model('NoEquation' if kind=='NoEquation' else 'Physics',args.device)
        if kind=='NoComputedFeatures':handles=remove_computed_messages(model)
        pred=base.infer(model,values,to,kind,'test',args.device,args.batch_size)
        use_precision=precision['CTF' if kind=='CTF' else 'Physics']
        fused=fuse_exact(pred,to,targets,use_precision)
        physical=fused['prediction']*scale+mean
        assert np.isfinite(physical[mask]).all()
        assert np.isnan(physical[:23]).all()
        assert np.all(fused['last_input_row'][mask]<=targets[mask,None]-24)
        arrays[kind]=physical;arrays[kind+'_lead']=fused['mean_lead'];arrays[kind+'_last_input']=fused['last_input_row']
        err=physical[mask]-truth[mask];metrics[kind]=dict(mse=np.mean(err**2,axis=0),mae=np.mean(abs(err),axis=0))
        full=to+96<=te;fulltruth=values[to[full,None]+np.arange(96)[None]]
        for h in (24,48,96):
            e=(pred[full,h-1]-fulltruth[:,h-1])*scale
            for j,ch in enumerate(channels):fixed.append(dict(model=kind,channel=ch,horizon=h,points=int(full.sum()),mse=float(np.mean(e[:,j].astype(float)**2))))
        del model
        if args.device.startswith('cuda'):torch.cuda.empty_cache()
    records=[]
    for j,ch in enumerate(channels):
        edges=[e for e in graph['edges'] if e['target']==j]
        features=sorted({e['feature'] for e in edges if e['feature']})
        r=dict(index_0based=j,channel=ch,description=meta['descriptions'][j],direct_edges=len(edges),direct_equation_features=';'.join(features))
        for kind in metrics:
            for name in ('mse','mae'):r[kind+'_'+name]=float(metrics[kind][name][j])
        r['mse_gain_percent']=100*(1-r['Physics_mse']/r['CTF_mse'])
        r['mae_gain_percent']=100*(1-r['Physics_mae']/r['CTF_mae'])
        r['equation_message_mse_gain_percent']=100*(1-r['Physics_mse']/r['NoEquation_mse'])
        r['computed_feature_gain_percent']=100*(1-r['Physics_mse']/r['NoComputedFeatures_mse'])
        records.append(r)
    ranked=sorted(records,key=lambda r:r['mse_gain_percent'],reverse=True)
    dump('ranked_channels.json',ranked)
    with (HERE/'channel_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(ranked)
    with (HERE/'fixed_horizon_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(fixed[0]));w.writeheader();w.writerows(fixed)
    np.savez_compressed(HERE/'all_channel_forecasts.npz',**arrays)
    checks=[]
    for ch,date in [('PT010003','20261108'),('TT010305','20261109')]:
        folder=REVIEW/f'rolling_inference_{ch}_{date}';j=channels.index(ch)
        prior_weights=json.loads((folder/'validation_weights.json').read_text())['models']
        with np.load(folder/'fused_forecasts.npz') as old:
            for kind in ('CTF','Physics'):
                np.testing.assert_allclose(precision[kind][:,j],prior_weights[kind]['precision'],rtol=2e-5,atol=1e-10)
                difference=float(np.nanmax(abs(arrays[kind][:,j]-old['weighted24_'+kind])))
                np.testing.assert_allclose(arrays[kind][:,j],old['weighted24_'+kind],rtol=1e-7,atol=scale[j]*5e-6,equal_nan=True)
                checks.append(dict(channel=ch,model=kind,max_abs_physical_difference=difference,reference_strategy='weighted24',passed=True))
    dump('reference_equivalence.json',checks)
    assert sha(HERE/'validation_weights.json')==locked and all(sha(p)==v for p,v in hashes.items())
    dump('summary.json',dict(points=int(mask.sum()),displayed_points=len(targets),strategy='weighted24',update_stride=12,minimum_lead=24,
        seed=42,training=False,improved_channels=sum(r['mse_gain_percent']>0 for r in records),
        overall_normalized_mse={k:float(np.mean(metrics[k]['mse']/scale**2)) for k in metrics},
        validation_weights_sha256=locked,original_sources_unchanged=True,reference_equivalence_passed=True))
    print(json.dumps(ranked[:14],ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
