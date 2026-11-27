"""Causal Butterworth data preparation, isolated from all existing experiments."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from openpyxl import load_workbook
import torch
from scipy.signal import welch, sosfreqz, group_delay, sos2tf
from causal_lowpass import causal_lowpass, filter_sos, SAMPLE_HZ, CUTOFF_HZ, ORDER

ROOT = next(p for p in Path(__file__).resolve().parents if p.name == 'PhysicsRelationCTF')
OUT = Path(__file__).resolve().parents[1]
DATA = OUT/'data'
SOURCE = ROOT.parent/'CIST-MAE/data/SensorData.xlsx'
REFERENCE = ROOT/'runs/random_gaps_v1/train100/Physics_seed42'
CACHE = ROOT.parent/'PhysicsGuidedCTF/data/industrial'
sys.path.insert(0,str(ROOT))
from physics import equation_features, FEATURES
from experiment import Windows


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def fit_scalers(raw, train_end, channels, graph):
    """Fit all empirical quantities on the training prefix, never val/test."""
    # Stable reduction order independent of a caller's C/F memory layout.
    train = np.ascontiguousarray(raw[:train_end],dtype=np.float64)
    mean = train.mean(0)
    scale = train.std(0)
    scale = np.where(scale < 1e-5,1.,scale)
    eq = equation_features(torch.tensor(train),channels).numpy()
    gains = []
    for edge in graph['edges']:
        x = train[:,edge['source']] if edge['feature'] is None else eq[:,FEATURES.index(edge['feature'])]
        y = train[:,edge['target']]
        cov = np.mean((x-x.mean())*(y-y.mean()))
        gain = cov/max(float(x.var()),1e-15)
        gains.append(1. if edge['relation_type']=='state_consistency' else float(gain))
    return dict(raw_mean=mean.tolist(),raw_scale=scale.tolist(),
                eq_mean=eq.mean(0).tolist(),eq_scale=np.maximum(eq.std(0),1e-12).tolist(),
                gains=gains)


def prepare():
    DATA.mkdir(parents=True,exist_ok=True)
    if (DATA/'metadata.json').exists():
        meta = json.loads((DATA/'metadata.json').read_text())
        assert sha(SOURCE) == meta['source_sha256']
        return meta
    source_hash = sha(SOURCE)
    original = json.loads((CACHE/'metadata.json').read_text())
    assert source_hash == original['source_sha256'], 'Original source changed'
    channels = original['channels']
    graph = json.loads((REFERENCE/'graph.json').read_text())
    assert channels == graph['channels'] and len(graph['edges']) == 73
    source_meta=json.loads((ROOT.parent/'GNN_Transformer/runs/sensor_96s_96s_stride96/data_summary.json').read_text())
    all_channels=source_meta['channels']
    book = load_workbook(SOURCE,read_only=True,data_only=True)
    rows = list(book.active.iter_rows(values_only=True))
    book.close()
    header = rows[0]
    positions = [header.index(c) for c in all_channels]
    observed=np.asarray([[r[k] for k in positions] for r in rows[3:]],dtype=np.float64)
    times=[r[1] for r in rows[3:]]
    utc_times=[r[0] for r in rows[3:]]
    assert observed.shape==(24234,61) and np.isfinite(observed).all()
    assert all((b-a).total_seconds()==1 for a,b in zip(times[:-1],times[1:]))
    # Filter all 61 channels continuously, explicitly carrying causal state
    # through the unchanged train/validation/test boundaries.
    blocks=[];state=None
    for lo,hi in ((0,14540),(14540,19387),(19387,24234)):
        block,state=causal_lowpass(observed[lo:hi],zi=state)
        blocks.append(block)
    lowpass=np.concatenate(blocks)
    full,_=causal_lowpass(observed)
    np.testing.assert_array_equal(lowpass,full)
    changed=observed.copy();changed[14540:]+=12345.
    mutated,_=causal_lowpass(changed)
    np.testing.assert_array_equal(lowpass[:14540],mutated[:14540])
    select=[all_channels.index(c) for c in channels]
    raw=lowpass[:,select]
    assert raw.shape==(24234,56) and np.isfinite(raw).all()
    np.save(DATA/'observed_all_channels.npy',observed)
    np.save(DATA/'lowpass_all_channels.npy',lowpass)
    np.save(DATA/'all_channels.npy',np.asarray(all_channels))
    # Export the transformed dataset without touching the source workbook.
    import pandas as pd
    export=pd.DataFrame(lowpass,columns=all_channels)
    export.insert(0,'LocalTimeCol',times);export.insert(0,'UtcTimeCol',utc_times)
    export.to_csv(DATA/'lowpass_sensor_data.csv',index=False)
    frequencies,p0=welch(observed[:14540],fs=SAMPLE_HZ,nperseg=1024,axis=0,detrend='linear')
    _,p1=welch(lowpass[:14540],fs=SAMPLE_HZ,nperseg=1024,axis=0,detrend='linear')
    diagnostic=[]
    for j,c in enumerate(all_channels):
        total=p0[:,j].sum();high=p0[frequencies>=CUTOFF_HZ,j].sum()
        after=p1[frequencies>=CUTOFF_HZ,j].sum()
        diagnostic.append(dict(channel=c,train_raw_high_frequency_fraction=high/total if total>0 else 0.,
            train_high_frequency_power_reduction=1-after/high if high>0 else 0.,
            train_raw_std=float(observed[:14540,j].std()),
            train_lowpass_std=float(lowpass[:14540,j].std())))
    pd.DataFrame(diagnostic).to_csv(DATA/'train_frequency_diagnostics.csv',index=False)
    f,h=sosfreqz(filter_sos(),worN=np.asarray([.005,.01,.05,.1,.2]),fs=SAMPLE_HZ)
    numerator,denominator=sos2tf(filter_sos())
    _,delay=group_delay((numerator,denominator),w=np.asarray([.005]),fs=SAMPLE_HZ)
    filter_settings=dict(kind='causal Butterworth SOS',order=ORDER,sample_hz=SAMPLE_HZ,
        cutoff_hz=CUTOFF_HZ,cutoff_period_seconds=1/CUTOFF_HZ,sos=filter_sos().tolist(),
        initial_state='steady-state at first actual measurement; no added samples',
        split_boundary_state='carried forward continuously',uses_future=False,
        uses_filtfilt=False,time_shift_seconds=0,frequency_selection='fixed before training; training PSD sanity check only',
        frequency_response_db={str(float(freq)):float(db) for freq,db in zip(f,20*np.log10(abs(h)))},
        group_delay_seconds_at_0p005hz=float(delay[0]))
    dump(DATA/'filter_settings.json',filter_settings)
    dump(DATA/'filter_verification.json',dict(passed=True,filtered_channels=61,rows=24234,
        full_vs_split_exact=True,future_mutation_prefix_exact=True,added_rows=0,
        backward_smoothing=False,time_shift_seconds=0))
    scalers = fit_scalers(raw,14540,channels,graph)
    mean,scale = np.asarray(scalers['raw_mean']),np.asarray(scalers['raw_scale'])
    values = ((raw-mean)/scale).astype('float32')
    np.save(DATA/'raw_values.npy',raw)
    np.save(DATA/'values.npy',values)
    np.save(DATA/'local_times.npy',np.asarray([t.isoformat() for t in times]))
    for split in ('train','val','test'):
        origins = np.load(CACHE/f'{split}_origins.npy')
        np.save(DATA/f'{split}_origins.npy',origins)
    descriptions=rows[1]
    names=[' '.join(str(descriptions[header.index(c)] or c).split()) for c in channels]
    meta = dict(dataset='industrial_causal_lowpass',source=str(SOURCE),source_sha256=source_hash,
                rows=len(raw),channels=channels,descriptions=names,sample_seconds=1,
                train_end=14540,split=original['split'],exclusions=original['exclusions'],
                input_and_target='both causal low-pass filtered',calibration='training prefix only',
                filtering='second-order Butterworth, cutoff 0.05 Hz; causal, no backward smoothing',
                filter_settings=filter_settings,filtered_source_channels=61,
                normalization_layout='contiguous train float64',
                original_graph_sha256=sha(REFERENCE/'graph.json'))
    dump(DATA/'scalers.json',scalers)
    dump(DATA/'graph.json',graph)
    dump(DATA/'metadata.json',meta)
    return meta


@lru_cache(maxsize=1)
def load_filtered(ratio=1.,sampling='prefix',subset_seed=20260922):
    if ratio != 1. or sampling != 'prefix':
        raise ValueError('This isolated experiment permits full training data only')
    meta = prepare()
    values = np.load(DATA/'values.npy',mmap_mode='r')
    graph = json.loads((DATA/'graph.json').read_text())
    scalers = json.loads((DATA/'scalers.json').read_text())
    datasets = {}
    for split in ('train','val','test'):
        origins = np.load(DATA/f'{split}_origins.npy')
        datasets[split] = Windows(values,origins,np.zeros(56),np.ones(56))
    selection = dict(sampling='full_lowpass_pool',source=meta['source'],
                     source_sha256=meta['source_sha256'],train_end=14540,rows=14540,
                     filter_settings=meta['filter_settings'],
                     windows={s:len(d) for s,d in datasets.items()},
                     origins_sha256={s:hashlib.sha256(d.origins.tobytes()).hexdigest()
                                     for s,d in datasets.items()},
                     scaler_fit='filtered training timestamps only')
    return datasets,graph,meta,selection,scalers
