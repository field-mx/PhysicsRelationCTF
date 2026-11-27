"""Read-only diagnostics of frozen 96-step forecasts; selection is exploratory."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
DATA = BASE / 'lowpass_training_seed42/data'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def dtw_batch(pred, target, batch_size=128):
    """Squared-Euclidean DTW; diagonal-first ties; DILATE TDI=sum((i-j)^2)/H^2.

    Antidiagonal vectorization avoids external DTW packages. MAE/signed path
    offsets are additional diagnostics, not event detection times.
    """
    total, h = pred.shape
    out = np.empty((total, 5))
    for start in range(0, total, batch_size):
        x, y = pred[start:start+batch_size], target[start:start+batch_size]
        b = len(x)
        d = np.full((b, h+1, h+1), np.inf)
        d[:, 0, 0] = 0
        for s in range(2, 2*h+1):
            i = np.arange(max(1, s-h), min(h, s-1)+1)
            j = s-i
            best = np.minimum(np.minimum(d[:, i-1, j-1], d[:, i-1, j]), d[:, i, j-1])
            d[:, i, j] = (x[:, i-1]-y[:, j-1])**2+best
        i, j = np.full(b, h), np.full(b, h)
        tdi, abs_shift, signed_shift, n = [np.zeros(b) for _ in range(4)]
        while np.any(i > 0):
            rows = np.flatnonzero(i > 0)
            ii, jj = i[rows], j[rows]
            delta = ii-jj
            tdi[rows] += delta**2
            abs_shift[rows] += abs(delta)
            signed_shift[rows] += delta
            n[rows] += 1
            predecessor = np.stack([d[rows, ii-1, jj-1], d[rows, ii-1, jj], d[rows, ii, jj-1]], axis=1).argmin(1)
            i[rows] -= predecessor != 2
            j[rows] -= predecessor != 1
        assert np.all(j == 0)
        out[start:start+b] = np.stack([d[:, h, h], tdi/h**2, abs_shift/n, signed_shift/n, n], axis=1)
    return out


def safe_corr(x, y):
    a, b = x-x.mean(), y-y.mean()
    denom = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a, b)/denom) if denom > 1e-16 else None


def slope(x):
    t = np.arange(len(x), dtype=float)
    t -= t.mean()
    return float(t @ (x-x.mean())/(t@t))


def side(value, eps):
    return 1 if value > eps else (-1 if value < -eps else 0)


def main():
    paths = [DATA/'raw_values.npy', DATA/'metadata.json', DATA/'scalers.json', DATA/'graph.json',
             BASE/'physical_channel_screen_block96_20261110/block96_all_channels.npz',
             BASE/'rolling_all_channels_stride24_20261109/all_channel_forecasts.npz',
             BASE/'rolling_all_channels_stride24_20261109/validation_weights.json']
    protected = {str(p): sha(p) for p in paths}
    meta, scaler, graph = [json.loads(p.read_text()) for p in paths[1:4]]
    raw = np.load(paths[0], mmap_mode='r')
    with np.load(paths[4]) as archive:
        arrays = {k: archive[k] for k in archive.files}
    channels = meta['channels']
    y_all = arrays['truth']
    ts = meta['split']['test']['start_row']
    train = raw[:meta['train_end']]
    threshold = np.empty(56)
    eps = np.empty(56)
    for j in range(56):
        a = np.asarray(train[:, j], dtype=float)
        sums = np.r_[0., np.cumsum(a)]
        starts = np.arange(len(a)-95)
        change = (sums[starts+96]-sums[starts+84]-sums[starts+12]+sums[starts])/12
        threshold[j] = np.quantile(abs(change), .90)
        eps[j] = max(np.quantile(abs(np.diff(a)), .95), np.std(a)*1e-8, 1e-12)
    nblocks = len(y_all)//96
    truth_blocks = y_all[:nblocks*96].reshape(nblocks, 96, 56)
    # Test DP implementation against exact matches and an independent scalar DP.
    test = np.array([[1., 2., 3., 4.], [0., 0., 1., 1.]])
    assert np.allclose(dtw_batch(test, test)[:, :3], 0)
    def scalar_dtw(x, y):
        d = np.full((len(x)+1, len(y)+1), np.inf); d[0, 0] = 0
        for i in range(1, len(x)+1):
            for j in range(1, len(y)+1):
                d[i, j] = (x[i-1]-y[j-1])**2+min(d[i-1,j-1],d[i-1,j],d[i,j-1])
        return d[-1,-1]
    test_x = np.array([[0., .1, 1., 1.], [1., 3., 2., 5.]])
    assert np.allclose(dtw_batch(test_x, test)[:, 0], [scalar_dtw(a,b) for a,b in zip(test_x,test)])
    scale = np.asarray(scaler['raw_scale'])
    targets = (truth_blocks / scale[None, None, :]).transpose(0, 2, 1).reshape(-1, 96)
    dtw = {}
    for model in ('CTF', 'PRCTF'):
        pred = arrays[model][:nblocks*96].reshape(nblocks, 96, 56)
        pred_windows = (pred/scale[None,None,:]).transpose(0,2,1).reshape(-1,96)
        dtw[model] = dtw_batch(pred_windows, targets).reshape(nblocks,56,5)
        print('DTW complete', model, flush=True)
    records = []
    channel_rows = []
    for j, channel in enumerate(channels):
        incoming = [e for e in graph['edges'] if e['target_name'] == channel]
        for b in range(nblocks):
            s, e = b*96, (b+1)*96
            y = y_all[s:e, j]
            last = float(raw[ts+s-1, j])
            dy = float(y[-12:].mean()-y[:12].mean())
            r = dict(channel=channel, description=meta['descriptions'][j], start=s, end_exclusive=e,
                     physical_indegree=len(incoming), computed_incoming=sum(x['feature'] is not None for x in incoming),
                     observed_change=dy, event_threshold=float(threshold[j]), direction_tolerance=float(eps[j]),
                     event=bool(abs(dy) >= max(threshold[j], 2*eps[j])), observed_slope=slope(y),
                     last_observation=last, observed_range=float(np.ptp(y)),
                     history_change24=float(raw[ts+s-1,j]-raw[ts+s-25,j]))
            for model in ('CTF','PRCTF','NoEquation','NoComputedFeatures'):
                p = arrays[model][s:e,j]
                r[model+'_mse'] = float(np.mean((p-y)**2))
                r[model+'_mae'] = float(np.mean(abs(p-y)))
                r[model+'_change'] = float(p[-12:].mean()-p[:12].mean())
                r[model+'_change_error'] = abs(r[model+'_change']-dy)
                r[model+'_slope'] = slope(p)
                r[model+'_pcc'] = safe_corr(p,y)
                std = np.std(y)
                r[model+'_fit_percent'] = 100*(1-np.sqrt(r[model+'_mse'])/std) if std > 1e-12 else None
                r[model+'_direction_hit'] = side(r[model+'_change'], eps[j]) == side(dy,eps[j])
                yd, pd = y[12:]-y[:-12], p[12:]-p[:-12]
                valid = abs(yd) > eps[j]
                r[model+'_diff12_direction_count'] = int(valid.sum())
                r[model+'_diff12_direction_hits'] = int(np.sum(np.sign(yd[valid]) == np.sign(pd[valid])))
                if model in dtw:
                    for key, val in zip(('dtw_std_squared_sum','tdi','dtw_path_abs_offset_s','dtw_path_signed_offset_s','dtw_path_length'), dtw[model][b,j]):
                        r[model+'_'+key] = float(val)
            r['mse_gain_percent'] = 100*(1-r['PRCTF_mse']/max(r['CTF_mse'],1e-30))
            r['computed_message_mse_gain_percent'] = 100*(1-r['PRCTF_mse']/max(r['NoComputedFeatures_mse'],1e-30))
            r['rms_model_separation_over_observed_range'] = float(np.sqrt(np.mean((arrays['CTF'][s:e,j]-arrays['PRCTF'][s:e,j])**2))/max(np.ptp(y),eps[j]))
            r['change_error_reduction'] = r['CTF_change_error']-r['PRCTF_change_error']
            records.append(r)
        rows = records[-nblocks:]
        events = [r for r in rows if r['event']]
        cr = dict(channel=channel, description=meta['descriptions'][j], physical_indegree=len(incoming),
                  computed_incoming=sum(x['feature'] is not None for x in incoming), n_blocks=nblocks, n_events=len(events),
                  threshold=float(threshold[j]))
        for model in ('CTF','PRCTF'):
            for group, data in [('all',rows),('event',events)]:
                cr[model+'_'+group+'_mse_std'] = np.mean([r[model+'_mse']/scale[j]**2 for r in data]) if data else None
                cr[model+'_'+group+'_tdi'] = np.mean([r[model+'_tdi'] for r in data]) if data else None
                cr[model+'_'+group+'_change_mae'] = np.mean([r[model+'_change_error'] for r in data]) if data else None
                cr[model+'_'+group+'_direction_accuracy'] = np.mean([r[model+'_direction_hit'] for r in data]) if data else None
                cr[model+'_'+group+'_direction_hits'] = sum(r[model+'_direction_hit'] for r in data)
        channel_rows.append(cr)
    write_csv(HERE/'all_2800_complete_windows.csv',records)
    write_csv(HERE/'all_56_channel_metrics.csv',channel_rows)
    candidates=[r for r in records if r['physical_indegree']>0 and r['mse_gain_percent']>15 and r['PRCTF_pcc'] is not None
                and r['PRCTF_pcc']>.45 and r['rms_model_separation_over_observed_range']>.05
                and abs(r['observed_change'])>2*r['direction_tolerance']]
    candidates.sort(key=lambda r:(r['event'],r['mse_gain_percent']*min(r['rms_model_separation_over_observed_range'],1)),reverse=True)
    distinct=[]
    for r in candidates:
        if r['channel'] not in [x['channel'] for x in distinct]:distinct.append(r)
    (HERE/'ranked_candidates.json').write_text(json.dumps(dict(distinct_channels=distinct,all_candidates=candidates),indent=2,ensure_ascii=False)+'\n')
    (HERE/'all_window_metrics.json').write_text(json.dumps(records,indent=2,ensure_ascii=False)+'\n')
    (HERE/'channel_metrics.json').write_text(json.dumps(channel_rows,indent=2,ensure_ascii=False)+'\n')
    summary={}
    for name, rows in [('all',records),('physical_targets',[r for r in records if r['physical_indegree']>0]),('events',[r for r in records if r['event']]),('physical_events',[r for r in records if r['event'] and r['physical_indegree']>0])]:
        summary[name]=dict(n=len(rows))
        for model in ('CTF','PRCTF'):
            summary[name][model]=dict(tdi=np.mean([r[model+'_tdi'] for r in rows]), direction_accuracy=np.mean([r[model+'_direction_hit'] for r in rows]),
                mse_standardized=np.mean([r[model+'_mse']/scale[channels.index(r['channel'])]**2 for r in rows]))
    assert all(sha(p)==v for p,v in protected.items())
    (HERE/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (HERE/'provenance.json').write_text(json.dumps(dict(seed=42,training=False,inference=False,sources=protected,complete_blocks=nblocks,partial_tail_points=len(y_all)%96,
        selection='Post hoc exploratory screening of all channels; complete negative results retained.',dtw='Squared Euclidean cost in train-standardized units; fixed endpoints; diagonal-first ties; TDI=sum squared index offsets /96^2 as in DILATE 2019, not original area-TDI.'),indent=2)+'\n')
    print(json.dumps(summary,indent=2))
    print('DISTINCT PHYSICAL CANDIDATES')
    for r in distinct[:18]:
        print(r['channel'],r['description'],r['start'],r['end_exclusive'],'event',r['event'],'MSEgain',round(r['mse_gain_percent'],2),'PCC',round(r['CTF_pcc'],3) if r['CTF_pcc'] is not None else None,round(r['PRCTF_pcc'],3),'changes',round(r['observed_change'],4),round(r['CTF_change'],4),round(r['PRCTF_change'],4),'featuregain',round(r['computed_message_mse_gain_percent'],2))


if __name__=='__main__':
    main()
