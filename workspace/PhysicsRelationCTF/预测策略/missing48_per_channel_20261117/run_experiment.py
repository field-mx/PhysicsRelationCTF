"""Independent per-channel dropout scenarios; frozen checkpoints and policies."""
from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import os
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from scipy.signal import butter, sosfilt, sosfilt_zi

HERE=Path(__file__).resolve().parent
PROJECT=next(p for p in HERE.parents if p.name=='PhysicsRelationCTF')
REVIEW=PROJECT/'paper/eaai_draft/review/section_4_2'
SOURCE=REVIEW/'lowpass_training_seed42'
CACHE=REVIEW/'rolling_all_channels_weighted24_20261110'
OLD=HERE.parent/'validation_three_strategies_20261112'
FUSION=OLD/'full96_stride12_three_channels'
COMPARE=OLD/'matched_ctf_prctf_lowpass_comparison_20261112'
PRIOR=HERE.parent/'missing48_three_channels_20261117'
SCENARIOS=[('FT010304',[('a',96,192)]),
           ('TT010403',[('b',1824,1920),('c',1920,2016)]),
           ('PIC010306_PV',[('d',192,288)])]
CHANNELS=[x[0] for x in SCENARIOS]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(name,payload):
    (HERE/name).write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


helper=module('frozen_model_and_filter_helpers',PRIOR/'run_experiment.py')


@torch.inference_mode()
def simulate(kind,original,target,events,origins,start,cached,sentinel=False):
    model=helper.load_model(kind)
    state={k:v.detach().clone() for k,v in model.state_dict().items()}
    mask=np.zeros_like(original,dtype=bool)
    for _,a,_ in events:
        mask[start+a:start+a+48,target]=True
    assert mask.sum()==48*len(events)
    assert not np.delete(mask,target,axis=1).any()
    stream=original.copy()
    if sentinel:
        stream[mask]=-np.float32(1e8)
    stream[mask]=np.nan
    prediction=cached.copy()
    inputs=[];changed=[];feedback=[];from_origin=np.full(len(stream),-1,dtype=int)
    # Reproduce one unmodified cache window on this runtime.
    origin=int(origins[0]);x=original[origin-96:origin].copy()
    fresh=model(torch.from_numpy(x)[None],None,None,None)[0].numpy()
    np.testing.assert_allclose(fresh,cached[0],rtol=2e-4,atol=3e-5)
    replay_error=float(np.max(abs(fresh-cached[0])))
    begin=time.perf_counter()
    for k,origin in enumerate(origins):
        origin=int(origin)
        hidden=mask[origin-96:origin]
        x=stream[origin-96:origin].copy()
        assert x.shape==(96,56) and np.isfinite(x).all()
        np.testing.assert_array_equal(x[~hidden],original[origin-96:origin][~hidden])
        if hidden.any():
            assert np.all(from_origin[origin-96:origin][hidden[:,target]]<origin)
            assert np.all(from_origin[origin-96:origin][hidden[:,target]]>=start)
            prediction[k]=model(torch.from_numpy(x)[None],None,None,None)[0].numpy()
            assert np.isfinite(prediction[k]).all()
            changed.append(origin);inputs.append(x)
            if kind=='PRCTF':
                np.testing.assert_array_equal(model.raw_context[0].numpy(),
                    x*model.raw_scale.numpy()+model.raw_mean.numpy())
        else:
            np.testing.assert_array_equal(x,original[origin-96:origin])
        for label,a,_ in events:
            if origin-start==a:
                assert np.isnan(stream[origin:origin+48,target]).all()
                stream[origin:origin+48,target]=prediction[k,:48,target]
                from_origin[origin:origin+48]=origin
                feedback.append((label,origin,prediction[k].copy()))
    assert len(feedback)==len(events)
    assert np.isfinite(stream).all()
    np.testing.assert_array_equal(stream[~mask],original[~mask])
    for label,origin,y in feedback:
        np.testing.assert_array_equal(stream[origin:origin+48,target],y[:48,target])
    assert all(torch.equal(model.state_dict()[k],v) for k,v in state.items())
    print(kind,CHANNELS[[s[0] for s in SCENARIOS].index(next(s[0] for s in SCENARIOS if s[1]==events))],
          'sentinel' if sentinel else 'main','rerun',len(changed),
          'seconds',round(time.perf_counter()-begin,3),flush=True)
    return dict(prediction=prediction,modified_stream=stream,mask=mask,
                rerun_origins=np.array(changed),rerun_inputs=np.stack(inputs),
                feedback_labels=np.array([x[0] for x in feedback]),
                feedback_origins=np.array([x[1] for x in feedback]),
                feedback_forecasts=np.stack([x[2] for x in feedback])),replay_error


def main():
    torch.set_num_threads(2);torch.manual_seed(42);np.random.seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    if (HERE/'experiment_data.npz').exists():
        raise FileExistsError('Existing experiment protected; use saved arrays or a new folder.')
    protected=[SOURCE/'data'/n for n in ['metadata.json','scalers.json','graph.json','values.npy','raw_values.npy']]
    protected += [SOURCE/f'runs/{k}_seed42/best.pth' for k in ['CTF','Physics']]
    protected += [CACHE/f'{k}_{s}.npz' for k in ['CTF','Physics'] for s in ['validation','test']]
    protected += [FUSION/'validation_weights.json',COMPARE/'comparison_data.npz',PROJECT/'physics.py',PROJECT/'relation_model.py']
    protected += [OLD/f'{stem}.{ext}' for stem in ['four_cases_full_validation','three_channels_CTF_PRCTF_matched_lowpass_comparison'] for ext in ['pdf','png','svg']]
    protected += [HERE.parent/f'PRCTF_CTF_four_selected_intervals.{ext}' for ext in ['pdf','png','svg']]
    protected += list(PRIOR.glob('*.pdf'))+[PRIOR/'experiment_data.npz',PRIOR/'run_experiment.py']
    hashes={str(p):sha(p) for p in protected}
    meta=json.loads((SOURCE/'data/metadata.json').read_text());scalers=json.loads((SOURCE/'data/scalers.json').read_text())
    original=np.load(SOURCE/'data/values.npy');raw=np.load(SOURCE/'data/raw_values.npy')
    ids=np.array([meta['channels'].index(ch) for ch in CHANNELS])
    start,end=[meta['split']['test'][k] for k in ['start_row','end_row_exclusive']]
    targets=np.arange(start,end);elapsed=targets-start;origins=np.arange(start,end,12)
    scale=np.asarray(scalers['raw_scale'])[ids];mean=np.asarray(scalers['raw_mean'])[ids]
    weight_meta=json.loads((FUSION/'validation_weights.json').read_text())
    assert weight_meta['channels']==CHANNELS and weight_meta['shared_between_models']
    weights=np.asarray(weight_meta['weights']);assert weights.shape==(96,3)
    fuse=module('frozen_overlap_fusion',FUSION/'render_full96.py')
    dtw=module('verified_existing_dtw',REVIEW/'transition_metric_screen_20261112/analyze.py')
    sos=butter(2,.05,fs=1,btype='lowpass',output='sos')
    arrays=dict(elapsed_s=elapsed,channels=np.array(CHANNELS),truth=raw[start:end,ids].copy(),
                origins=origins,weights=weights,sos=sos)
    # Each column is a DIFFERENT single-channel scenario, not a joint trajectory.
    array_names=[f'{kind}_{cond}_{stage}' for kind in ['CTF','PRCTF']
                 for cond in ['no_gap','missing48'] for stage in ['raw','filtered']]
    array_names += ['CTF_feedback','PRCTF_feedback']
    for name in array_names:
        arrays[name]=np.empty((len(elapsed),3))
    arrays['dropout_mask']=np.zeros((len(elapsed),3),dtype=bool)
    checks=[]
    for kind,prefix in [('CTF','CTF'),('PRCTF','Physics')]:
        with np.load(CACHE/f'{prefix}_test.npz') as z:
            np.testing.assert_array_equal(z['origins'],origins);cached=z['prediction'].copy()
        for j,(ch,events) in enumerate(SCENARIOS):
            result,replay_error=simulate(kind,original,int(ids[j]),events,origins,start,cached)
            repeated,_=simulate(kind,original,int(ids[j]),events,origins,start,cached,sentinel=True)
            np.testing.assert_array_equal(result['prediction'],repeated['prediction'])
            np.testing.assert_array_equal(result['modified_stream'],repeated['modified_stream'])
            np.savez_compressed(HERE/f'{kind}_{ch}_dropout_inference.npz',**result)
            arrays['dropout_mask'][:,j]=result['mask'][start:end,ids[j]]
            arrays[kind+'_feedback'][:,j]=result['modified_stream'][start:end,ids[j]]*scale[j]+mean[j]
            for condition,pred in [('no_gap',cached),('missing48',result['prediction'])]:
                # Restrict to this scenario's target output only; other outputs
                # are preserved in its full inference cache, not mixed as data.
                fused=fuse.fuse(pred[:,:,ids[j:j+1]].astype(float),origins,targets,weights[:,j:j+1])
                fuse.check_fusion(pred[:,:,ids[j:j+1]].astype(float),origins,targets,weights[:,j:j+1],fused)
                physical=fused['prediction'][:,0]*scale[j]+mean[j]
                arrays[f'{kind}_{condition}_raw'][:,j]=physical
                filtered=sosfilt(sos,physical,zi=sosfilt_zi(sos)*physical[0])[0]
                arrays[f'{kind}_{condition}_filtered'][:,j]=filtered
                # Independently verify streaming filter state across12s chunks.
                state=sosfilt_zi(sos)*physical[0];parts=[]
                for t in range(0,len(physical),12):
                    out,state=sosfilt(sos,physical[t:t+12],zi=state);parts.append(out)
                np.testing.assert_array_equal(np.concatenate(parts),filtered)
            checks.append(dict(model=kind,scenario=ch,missing_cells=int(result['mask'].sum()),
                rerun_windows=len(result['rerun_origins']),cache_replay_error=replay_error,
                other55_channels_and_all_nonmissing_cells_unchanged=True,
                hidden_value_sentinel_invariance=True,model_weights_unchanged=True))
        with np.load(COMPARE/'comparison_data.npz') as z:
            np.testing.assert_array_equal(z['truth'],arrays['truth'])
            np.testing.assert_array_equal(arrays[kind+'_no_gap_filtered'],z[kind+'_filtered'])
            np.testing.assert_array_equal(arrays[kind+'_no_gap_raw'],z[kind+'_original'])
    np.testing.assert_array_equal(arrays['dropout_mask'].sum(0),[48,96,48])
    np.savez_compressed(HERE/'experiment_data.npz',**arrays)
    records=[]
    for j,(ch,events) in enumerate(SCENARIOS):
        scopes={'displayed_after96':(elapsed>=96)&(elapsed<=2880),
                'full_test_after96':elapsed>=96,'own_missing_times':arrays['dropout_mask'][:,j]}
        for label,a,b in events:
            scopes[label+'_forecast96']=(elapsed>=a)&(elapsed<b)
            scopes[label+'_missing48']=(elapsed>=a)&(elapsed<a+48)
            scopes[label+'_resumed48']=(elapsed>=a+48)&(elapsed<b)
        for condition in ['no_gap','missing48']:
            for stage in ['raw','filtered']:
                for scope,m in scopes.items():
                    r=dict(scenario=ch,channel=ch,condition=condition,stage=stage,scope=scope,points=int(m.sum()))
                    for kind in ['CTF','PRCTF']:
                        pred=arrays[f'{kind}_{condition}_{stage}'][m,j];truth=arrays['truth'][m,j]
                        err=pred-truth
                        r[kind+'_mse']=float(np.mean(err**2));r[kind+'_mae']=float(np.mean(abs(err)));r[kind+'_tdi']=None
                        if scope.endswith('forecast96'):
                            r[kind+'_tdi']=float(dtw.dtw_batch(pred[None],truth[None])[0,1])
                    r['mse_gain_percent']=100*(1-r['PRCTF_mse']/r['CTF_mse'])
                    records.append(r)
    with (HERE/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');w.writeheader();w.writerows(records)
    local=[]
    for ch,events in SCENARIOS:
        for label,a,b in events:
            for condition in ['no_gap','missing48']:
                r=next(x.copy() for x in records if x['channel']==ch and x['condition']==condition
                       and x['stage']=='filtered' and x['scope']==label+'_forecast96')
                r['panel']=label;r['start_s']=a;r['end_exclusive_s']=b
                r['tdi_gain_percent']=100*(1-r['PRCTF_tdi']/r['CTF_tdi']) if r['CTF_tdi'] else None
                local.append(r)
    local.sort(key=lambda r:(r['panel'],r['condition']))
    dump('local_metrics.json',local)
    with (HERE/'source_data.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['independent_scenario','elapsed_test_s','observation','CTF_missing48_filtered',
                    'PRCTF_missing48_filtered','CTF_no_gap_filtered','PRCTF_no_gap_filtered',
                    'own_channel_observation_missing','CTF_input_or_feedback','PRCTF_input_or_feedback'])
        for j,ch in enumerate(CHANNELS):
            for t in range(len(elapsed)):
                w.writerow([ch,int(elapsed[t]),arrays['truth'][t,j],arrays['CTF_missing48_filtered'][t,j],
                    arrays['PRCTF_missing48_filtered'][t,j],arrays['CTF_no_gap_filtered'][t,j],
                    arrays['PRCTF_no_gap_filtered'][t,j],int(arrays['dropout_mask'][t,j]),
                    arrays['CTF_feedback'][t,j],arrays['PRCTF_feedback'][t,j]])
    assert all(sha(p)==h for p,h in hashes.items())
    dump('verification.json',dict(scenarios=checks,original_sources_unchanged=True,
        original_figures_unchanged=True,prior_joint_dropout_experiment_unchanged=True,
        missing_points_per_scenario=[48,96,48],total_hidden_cells_across_three_scenarios=192,
        no_gap_matches_original_figure_exactly=True,causal_filter_chunk_equivalence=True,
        independent_scenarios_not_joint_telemetry=True,new_training=False,new_recursive_inference=True))
    dump('protocol.json',dict(seed=42,device='cpu',training=False,tuning=False,
        history_seconds=96,horizon_seconds=96,update_seconds=12,
        independent_scenarios=[dict(channel=ch,other55_channels='always measured',
            gaps=[dict(label=l,start_s=a,end_exclusive_s=a+48) for l,a,_ in events]) for ch,events in SCENARIOS],
        feedback='own raw single forecast at each gap onset; first48of96points',
        physical_features='computed only from actual scenario input, no hidden true values',
        recover='resume real observations; never backfill hidden past with truth',
        temperature_scenario='two events in one continuous replay, no reset between b and c',
        fusion='unchanged frozen shared inverse isotonic validation MSE over leads1..96',
        output_filter=dict(order=2,cutoff_hz=.05,sample_hz=1,causal=True,initialization='own first prediction'),
        displayed_seconds=[0,2880],full_test_points=len(elapsed),source_sha256=hashes,
        correction='Only the scenario target channel loses its own designated observations; not simultaneous three-channel gaps.'))
    print('COMPLETE',json.dumps(local,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
