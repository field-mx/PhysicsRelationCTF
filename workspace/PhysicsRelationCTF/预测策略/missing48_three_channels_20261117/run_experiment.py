"""Frozen-checkpoint, causal 48-second telemetry dropout; no source mutations."""
from pathlib import Path
from types import SimpleNamespace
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

HERE = Path(__file__).resolve().parent
PROJECT = next(p for p in HERE.parents if p.name == 'PhysicsRelationCTF')
REVIEW = PROJECT / 'paper/eaai_draft/review/section_4_2'
SOURCE = REVIEW / 'lowpass_training_seed42'
CACHE = REVIEW / 'rolling_all_channels_weighted24_20261110'
OLD = HERE.parent / 'validation_three_strategies_20261112'
FUSION = OLD / 'full96_stride12_three_channels'
COMPARE = OLD / 'matched_ctf_prctf_lowpass_comparison_20261112'
CHANNELS = ['FT010304', 'TT010403', 'PIC010306_PV']
EVENTS = [('a', 96, 192), ('d', 192, 288), ('b', 1824, 1920), ('c', 1920, 2016)]
sys.path.insert(0, str(PROJECT))
from physics import OriginalCTF
from relation_model import PhysicsRelationCTF


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(name, content):
    (HERE / name).write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def load_model(kind):
    name = 'CTF' if kind == 'CTF' else 'Physics'
    checkpoint = torch.load(SOURCE / f'runs/{name}_seed42/best.pth', map_location='cpu', weights_only=True)
    cfg = SimpleNamespace(**checkpoint['config'])
    model = (OriginalCTF(cfg) if kind == 'CTF' else
             PhysicsRelationCTF(cfg, checkpoint['graph'], checkpoint['scalers'], **checkpoint['options']))
    model.load_state_dict(checkpoint['model'], strict=True)
    model.eval()
    assert not model.training
    return model


def output_filter(values, sos):
    return np.column_stack([sosfilt(sos, values[:, j], zi=sosfilt_zi(sos)*values[0, j])[0]
                            for j in range(values.shape[1])])


@torch.inference_mode()
def simulate(kind, original, ids, mask, origins, start, cached, altered_hidden=False):
    """Only histories with masked input cells require new model execution."""
    model = load_model(kind)
    stream = original.copy()
    if altered_hidden:
        # These sentinel values must be erased before any model can see them.
        stream[mask] = np.float32(1e7)
    stream[mask] = np.nan
    prediction = cached.copy()
    filled_from_origin = np.full(original.shape, -1, dtype=np.int32)
    event_forecasts = []
    inputs, changed_origins, checks = [], [], []
    initial_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    probe_rows = [0, 8, 13]
    # Validate CPU/batch-1 reproduction before trusting unchanged cache windows.
    for index in probe_rows:
        origin = int(origins[index])
        fresh = model(torch.from_numpy(original[origin-96:origin].copy())[None], None, None, None)[0].numpy()
        delta = float(np.max(abs(fresh-cached[index])))
        np.testing.assert_allclose(fresh, cached[index], rtol=2e-4, atol=3e-5)
        checks.append(dict(origin=origin, max_abs_normalized_difference=delta, passed=True))
    begin = time.perf_counter()
    for index, origin in enumerate(origins):
        origin = int(origin)
        x = stream[origin-96:origin].copy()
        assert x.shape == (96, 56) and np.isfinite(x).all()
        hidden_in_history = mask[origin-96:origin]
        np.testing.assert_array_equal(x[~hidden_in_history], original[origin-96:origin][~hidden_in_history])
        if hidden_in_history.any():
            known_origins = filled_from_origin[origin-96:origin][hidden_in_history]
            assert np.all((known_origins >= start) & (known_origins < origin))
            y = model(torch.from_numpy(x)[None], None, None, None)[0].numpy()
            assert np.isfinite(y).all()
            prediction[index] = y
            changed_origins.append(origin)
            inputs.append(x)
            if kind == 'PRCTF':
                # All equation features are recomputed inside forward from this input.
                np.testing.assert_allclose(model.raw_context[0].numpy(),
                                           x*model.raw_scale.numpy()+model.raw_mean.numpy(),
                                           rtol=1e-6, atol=1e-6)
        else:
            np.testing.assert_array_equal(x, original[origin-96:origin])
        relative = origin-start
        for label, a, _ in EVENTS:
            if relative == a:
                assert np.isnan(stream[origin:origin+48, ids]).all()
                # These values are known forecasts issued before the outage;
                # future imputed rows never enter a history before their timestamp.
                stream[origin:origin+48, ids] = prediction[index, :48, ids].T
                filled_from_origin[origin:origin+48, ids] = origin
                event_forecasts.append(dict(label=label, origin=origin,
                                            source_forecast=prediction[index].copy()))
    assert np.isfinite(stream).all()
    np.testing.assert_array_equal(stream[~mask], original[~mask])
    assert len(event_forecasts) == 4
    for label, a, _ in EVENTS:
        origin = start+a
        record = next(r for r in event_forecasts if r['label'] == label)
        np.testing.assert_array_equal(stream[origin:origin+48, ids], record['source_forecast'][:48, ids])
    assert all(torch.equal(model.state_dict()[k], v) for k, v in initial_state.items())
    result = dict(prediction=prediction, modified_stream=stream, changed_origins=np.array(changed_origins),
                  rerun_inputs=np.stack(inputs), feedback_forecasts=np.stack([e['source_forecast'] for e in event_forecasts]),
                  feedback_labels=np.array([e['label'] for e in event_forecasts]),
                  feedback_origins=np.array([e['origin'] for e in event_forecasts]))
    print(kind, 'sentinel_check' if altered_hidden else 'dropout', 'rerun windows', len(changed_origins),
          'seconds', round(time.perf_counter()-begin, 3), flush=True)
    return result, checks


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    if (HERE/'experiment_data.npz').exists():
        raise FileExistsError('Existing new experiment is protected; use the saved arrays or a new directory.')
    protected = [SOURCE/'data'/n for n in ['metadata.json','scalers.json','graph.json','values.npy','raw_values.npy']]
    protected += [SOURCE/f'runs/{k}_seed42/best.pth' for k in ['CTF','Physics']]
    protected += [CACHE/f'{k}_{s}.npz' for k in ['CTF','Physics'] for s in ['validation','test']]
    protected += [FUSION/'validation_weights.json', FUSION/'full_horizon_fused_test.npz', COMPARE/'comparison_data.npz']
    protected += [OLD/f'{stem}.{ext}' for stem in ['four_cases_full_validation','three_channels_CTF_PRCTF_matched_lowpass_comparison'] for ext in ['pdf','png','svg']]
    protected += [HERE.parent/f'PRCTF_CTF_four_selected_intervals.{ext}' for ext in ['pdf','png','svg']]
    protected += [PROJECT/'physics.py', PROJECT/'relation_model.py']
    hashes = {str(p): sha(p) for p in protected}
    meta = json.loads((SOURCE/'data/metadata.json').read_text())
    scalers = json.loads((SOURCE/'data/scalers.json').read_text())
    ids = np.array([meta['channels'].index(ch) for ch in CHANNELS])
    original = np.load(SOURCE/'data/values.npy').copy()
    raw = np.load(SOURCE/'data/raw_values.npy')
    start, end = [meta['split']['test'][k] for k in ['start_row','end_row_exclusive']]
    targets = np.arange(start, end)
    elapsed = targets-start
    origins = np.arange(start,end,12)
    mask = np.zeros(original.shape, dtype=bool)
    for _, a, _ in EVENTS:
        mask[start+a:start+a+48, ids] = True
    assert mask.sum() == 4*48*3
    assert not mask[:,np.setdiff1d(np.arange(56),ids)].any()
    weights_meta = json.loads((FUSION/'validation_weights.json').read_text())
    assert weights_meta['channels'] == CHANNELS and weights_meta['shared_between_models']
    weights = np.asarray(weights_meta['weights'])
    assert weights.shape == (96,3)
    fuse_module = load_module('existing_full96_fusion', FUSION/'render_full96.py')
    metric_module = load_module('existing_dtw_metric', REVIEW/'transition_metric_screen_20261112/analyze.py')
    sos = butter(2,.05,fs=1.,btype='lowpass',output='sos')
    scale = np.asarray(scalers['raw_scale'])[ids]
    mean = np.asarray(scalers['raw_mean'])[ids]
    truth = raw[start:end,ids].copy()
    arrays = dict(elapsed_s=elapsed, channels=np.array(CHANNELS), truth=truth,
                  dropout_mask=mask[start:end,ids], origins=origins, weights=weights, sos=sos)
    verification = dict(cache_replay_checks={}, hidden_value_sentinel_invariance={}, all_model_weights_unchanged=True)
    for kind, prefix in [('CTF','CTF'),('PRCTF','Physics')]:
        with np.load(CACHE/f'{prefix}_test.npz') as z:
            np.testing.assert_array_equal(z['origins'], origins)
            cached = z['prediction'].copy()
        missing, checks = simulate(kind,original,ids,mask,origins,start,cached)
        # A second full sequential replay replaces hidden true values with a
        # huge sentinel before masking. Identical outputs prove no hidden-value read.
        repeated, _ = simulate(kind,original,ids,mask,origins,start,cached,altered_hidden=True)
        np.testing.assert_array_equal(missing['prediction'], repeated['prediction'])
        np.testing.assert_array_equal(missing['modified_stream'], repeated['modified_stream'])
        verification['hidden_value_sentinel_invariance'][kind] = True
        verification['cache_replay_checks'][kind] = checks
        np.savez_compressed(HERE/f'{kind}_dropout_inference.npz', **missing)
        arrays[kind+'_feedback'] = missing['modified_stream'][start:end,ids]*scale+mean
        for condition,pred in [('no_gap',cached),('missing48',missing['prediction'])]:
            fused = fuse_module.fuse(pred[:,:,ids].astype(float),origins,targets,weights)
            fuse_module.check_fusion(pred[:,:,ids].astype(float),origins,targets,weights,fused)
            physical = fused['prediction']*scale+mean
            arrays[f'{kind}_{condition}_raw'] = physical
            arrays[f'{kind}_{condition}_filtered'] = output_filter(physical,sos)
        with np.load(COMPARE/'comparison_data.npz') as z:
            np.testing.assert_array_equal(z['truth'],truth)
            np.testing.assert_array_equal(arrays[kind+'_no_gap_filtered'],z[kind+'_filtered'])
            np.testing.assert_array_equal(arrays[kind+'_no_gap_raw'],z[kind+'_original'])
        # Verify causal output filtering also works in independently delivered chunks.
        for j in range(3):
            x=arrays[kind+'_missing48_raw'][:,j]
            state=sosfilt_zi(sos)*x[0]; parts=[]
            for t in range(0,len(x),12):
                y,state=sosfilt(sos,x[t:t+12],zi=state);parts.append(y)
            np.testing.assert_array_equal(np.concatenate(parts),arrays[kind+'_missing48_filtered'][:,j])
    np.savez_compressed(HERE/'experiment_data.npz',**arrays)
    scopes = {'displayed_after96':(elapsed>=96)&(elapsed<=2880), 'full_test_after96':elapsed>=96,
              'all_missing_times':mask[start:end,ids[0]]}
    for label,a,b in EVENTS:
        scopes[label+'_forecast96']=(elapsed>=a)&(elapsed<b)
        scopes[label+'_missing48']=(elapsed>=a)&(elapsed<a+48)
        scopes[label+'_resumed48']=(elapsed>=a+48)&(elapsed<b)
    records=[]
    for condition in ['no_gap','missing48']:
        for stage in ['raw','filtered']:
            for j,ch in enumerate(CHANNELS):
                for scope,selected in scopes.items():
                    r=dict(condition=condition,stage=stage,channel=ch,scope=scope,points=int(selected.sum()))
                    for kind in ['CTF','PRCTF']:
                        p=arrays[f'{kind}_{condition}_{stage}'][selected,j]
                        e=p-truth[selected,j]
                        r[kind+'_mse']=float(np.mean(e**2));r[kind+'_mae']=float(np.mean(abs(e)))
                        r[kind+'_tdi']=None
                        if scope.endswith('forecast96'):
                            r[kind+'_tdi']=float(metric_module.dtw_batch(p[None],truth[selected,j][None])[0,1])
                    r['mse_gain_percent']=100*(1-r['PRCTF_mse']/r['CTF_mse'])
                    records.append(r)
    with (HERE/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');w.writeheader();w.writerows(records)
    local=[]
    for label,ch in [('a',CHANNELS[0]),('b',CHANNELS[1]),('c',CHANNELS[1]),('d',CHANNELS[2])]:
        for condition in ['no_gap','missing48']:
            r=next(r.copy() for r in records if r['condition']==condition and r['stage']=='filtered'
                   and r['channel']==ch and r['scope']==label+'_forecast96')
            r['panel']=label
            r['tdi_gain_percent']=100*(1-r['PRCTF_tdi']/r['CTF_tdi']) if r['CTF_tdi'] else None
            local.append(r)
    dump('local_metrics.json',local)
    with (HERE/'source_data.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['channel','elapsed_test_s','observation_unmodified','CTF_missing48_filtered',
                    'PRCTF_missing48_filtered','CTF_no_gap_filtered','PRCTF_no_gap_filtered',
                    'observation_missing','CTF_input_or_feedback','PRCTF_input_or_feedback'])
        for j,ch in enumerate(CHANNELS):
            for i in range(len(elapsed)):
                w.writerow([ch,int(elapsed[i]),truth[i,j],arrays['CTF_missing48_filtered'][i,j],
                            arrays['PRCTF_missing48_filtered'][i,j],arrays['CTF_no_gap_filtered'][i,j],
                            arrays['PRCTF_no_gap_filtered'][i,j],int(arrays['dropout_mask'][i,j]),
                            arrays['CTF_feedback'][i,j],arrays['PRCTF_feedback'][i,j]])
    assert all(sha(p)==h for p,h in hashes.items())
    verification.update(original_sources_unchanged=True,original_figures_unchanged=True,
                        all_unmasked_inputs_unchanged=True,three_channel_missing_cells=int(mask.sum()),
                        other_53_channels_unchanged=True,causal_filter_chunk_equivalence=True,
                        no_gap_matches_original_figure_exactly=True,new_training=False,
                        new_recursive_inference=True,device='cpu',seed=42)
    dump('verification.json',verification)
    dump('protocol.json',dict(seed=42,device='cpu',training=False,tuning=False,
        input_seconds=96,output_seconds=96,update_seconds=12,missing_channels=CHANNELS,
        missing_scope='all three selected telemetry channels synchronously, four48-second events',
        other_53_channels='observed',events=[dict(label=l,start_s=a,end_exclusive_s=a+48) for l,a,_ in EVENTS],
        feedback='own original single 96-step model output at each gap start, first48points; no smoothing or fusion',
        no_backfill_after_recovery=True,continuous_trajectory=True,independent_case_resets=False,
        dropout_boundary='already-preprocessed telemetry delivered to model; hidden values never enter forward',
        physical_features='recomputed inside forward from available+feedback histories, never cached from hidden measurements',
        fusion='unchanged shared inverse isotonic validation MSE; all leads1..96',
        output_filter=dict(order=2,cutoff_hz=.05,sample_hz=1,causal=True,initialization='first prediction'),
        displayed_seconds=[0,2880],full_test_points=len(elapsed),
        selection='same four post hoc cases, no new interval/model selection',source_sha256=hashes))
    print('COMPLETE',json.dumps(local,ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
