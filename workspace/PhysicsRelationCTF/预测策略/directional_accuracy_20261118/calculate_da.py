"""Read-only DA evaluation of the two author-selected figures; no metric search."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
SINGLE=BASE/'four_selected_intervals_20261112'
MISSING=BASE/'missing48_per_channel_20261117'
CASES=[('a','FT010304','Hydrogen outlet flow',96),
       ('b','TT010403','Hydrogen-side stack outlet temperature 1, Case 1',1824),
       ('c','TT010403','Hydrogen-side stack outlet temperature 1, Case 2',1920),
       ('d','PIC010306_PV','Hydrogen-minus-oxygen separator level',192)]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_csv(name,rows):
    with (HERE/name).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


def main():
    if (HERE/'results.json').exists():
        raise FileExistsError('Existing results protected; use saved results or a new output directory.')
    protected=[SINGLE/'source_data.csv',SINGLE/'provenance.json',MISSING/'experiment_data.npz',
               MISSING/'local_metrics.json',MISSING/'protocol.json']
    protected += [BASE/f'PRCTF_CTF_four_selected_intervals.{e}' for e in ['pdf','png','svg']]
    protected += list(MISSING.glob('*.pdf'))
    hashes={str(p):sha(p) for p in protected}
    with (SINGLE/'source_data.csv').open(encoding='utf-8-sig',newline='') as f:
        single=list(csv.DictReader(f))
    with np.load(MISSING/'experiment_data.npz') as z:
        missing={k:z[k].copy() for k in z.files}
    old_single=json.loads((SINGLE/'provenance.json').read_text())['panels']
    old_missing=json.loads((MISSING/'local_metrics.json').read_text())
    results=[];evaluated=[]
    for panel,ch,name,start in CASES:
        rows=sorted([r for r in single if r['panel']==panel],key=lambda r:int(r['elapsed_s']))
        history=[r for r in rows if r['region']=='observed_history']
        future=[r for r in rows if r['region']!='observed_history']
        assert len(history)==96 and len(future)==96
        np.testing.assert_array_equal([int(r['elapsed_s']) for r in future],np.arange(start,start+96))
        anchor=float(history[-1]['filtered_observation'])
        truth=np.array([float(r['filtered_observation']) for r in future])
        j=list(missing['channels']).index(ch)
        np.testing.assert_array_equal(truth,missing['truth'][start:start+96,j])
        assert anchor==missing['truth'][start-1,j]
        assert not missing['dropout_mask'][start-1,j]
        conditions=[('single96',None),('missing48_rolling_filtered','missing48'),
                    ('no_gap_rolling_filtered','no_gap')]
        for experiment,key in conditions:
            for model in ['CTF','PRCTF']:
                pred=(np.array([float(r[model]) for r in future]) if key is None else
                      missing[f'{model}_{key}_filtered'][start:start+96,j])
                assert pred.shape==truth.shape==(96,)
                assert np.isfinite(pred).all() and np.isfinite(truth).all()
                observed_sign=np.sign(truth-anchor)
                predicted_sign=np.sign(pred-anchor)
                hits=observed_sign==predicted_sign
                # Secondary definition: differences between adjacent points of
                # the same forecast trajectory, never substituted future truth.
                dy=np.diff(truth);dp=np.diff(pred)
                increment_hits=np.sign(dy)==np.sign(dp)
                row=dict(experiment=experiment,panel=panel,channel=ch,name=name,model=model,
                    forecast_start_s=start,forecast_end_exclusive_s=start+96,
                    anchor_observation_s=start-1,anchor_value=anchor,
                    anchored_correct=int(hits.sum()),anchored_points=96,
                    anchored_DA_percent=float(hits.mean()*100),
                    adjacent_correct=int(increment_hits.sum()),adjacent_pairs=95,
                    adjacent_MDA_percent=float(increment_hits.mean()*100),
                    true_positive_steps=int((observed_sign>0).sum()),
                    true_negative_steps=int((observed_sign<0).sum()),
                    true_zero_steps=int((observed_sign==0).sum()),
                    predicted_zero_steps=int((predicted_sign==0).sum()),
                    mse=float(np.mean((pred-truth)**2)))
                if key is None:
                    ref=next(r for r in old_single if r['panel']==panel)['mse_'+model]
                else:
                    ref=next(r for r in old_missing if r['panel']==panel and r['condition']==key)[model+'_mse']
                np.testing.assert_allclose(row['mse'],ref,rtol=1e-12,atol=1e-12)
                # Independently count classification matches without a vectorized mean.
                count=sum(1 for p,y in zip(pred,truth) if np.sign(p-anchor)==np.sign(y-anchor))
                assert count==row['anchored_correct']
                results.append(row)
                for h in range(96):
                    evaluated.append(dict(experiment=experiment,panel=panel,channel=ch,model=model,
                        elapsed_s=start+h,lead_from_case_start=h+1,anchor=anchor,
                        truth=float(truth[h]),prediction=float(pred[h]),
                        observed_direction=int(observed_sign[h]),predicted_direction=int(predicted_sign[h]),
                        direction_correct=int(hits[h])))
    pooled=[]
    for experiment in ['single96','missing48_rolling_filtered','no_gap_rolling_filtered']:
        for model in ['CTF','PRCTF']:
            selected=[r for r in results if r['experiment']==experiment and r['model']==model]
            n=sum(r['anchored_points'] for r in selected);n1=sum(r['adjacent_pairs'] for r in selected)
            pooled.append(dict(experiment=experiment,model=model,cases=len(selected),
                anchored_correct=sum(r['anchored_correct'] for r in selected),anchored_points=n,
                anchored_DA_percent=100*sum(r['anchored_correct'] for r in selected)/n,
                adjacent_correct=sum(r['adjacent_correct'] for r in selected),adjacent_pairs=n1,
                adjacent_MDA_percent=100*sum(r['adjacent_correct'] for r in selected)/n1))
    # Also score the actual displayed 2881-point rolling traces with the
    # trajectory-difference definition; do not call these fixed-origin DA.
    full=[]
    shown=missing['elapsed_s']<=2880
    assert shown.sum()==2881
    for j,ch in enumerate(missing['channels']):
        truth=missing['truth'][shown,j]
        for condition in ['missing48','no_gap']:
            for model in ['CTF','PRCTF']:
                pred=missing[f'{model}_{condition}_filtered'][shown,j]
                hits=np.sign(np.diff(truth))==np.sign(np.diff(pred))
                full.append(dict(condition=condition,channel=str(ch),model=model,
                    scope='displayed_test_0_to2880',adjacent_pairs=len(hits),
                    adjacent_correct=int(hits.sum()),adjacent_MDA_percent=100*float(hits.mean())))
    assert all(sha(p)==h for p,h in hashes.items())
    write_csv('case_directional_accuracy.csv',results)
    write_csv('pooled_case_accuracy.csv',pooled)
    write_csv('pointwise_direction_evaluation.csv',evaluated)
    write_csv('displayed_rolling_adjacent_MDA.csv',full)
    payload=dict(primary_definition='mean over the96forecast targets of sign(prediction-last_observed_at_case_start)==sign(truth-last_observed_at_case_start)',
        secondary_definition='agreement of signs of adjacent predicted differences and adjacent observed differences within each96point forecast;95pairs',
        no_flat_tolerance_selected=True,flat_rule='np.sign, exact zero is a separate class; a match requires both zero',
        predictions_not_smoothed_again=True,models_not_retrained=True,original_sources_unchanged=True,
        interval_selection_unchanged=True,
        aggregation='descriptive pooling of384correlated target points, not384independent experiments; four cases from three channels and one checkpoint pair',
        long_plot='each displayed channel is an independent single-channel dropout scenario; other55channels remain measured',
        source_sha256=hashes,cases=results,pooled=pooled,displayed_rolling_adjacent_mda=full)
    (HERE/'results.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(cases=[{k:r[k] for k in ['experiment','panel','model','anchored_DA_percent','adjacent_MDA_percent']} for r in results],pooled=pooled),indent=2))


if __name__=='__main__':main()
