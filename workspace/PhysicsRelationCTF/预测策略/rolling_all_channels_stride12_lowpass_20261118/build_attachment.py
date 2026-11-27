"""Full56channel stride12 weighted rolling forecasts with causal output lowpass."""
from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import sys

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import ticker
import numpy as np
from sklearn.isotonic import IsotonicRegression
from scipy.signal import butter,sosfilt,sosfilt_zi

HERE=Path(__file__).resolve().parent
PROJECT=next(p for p in HERE.parents if p.name=='PhysicsRelationCTF')
REVIEW=PROJECT/'paper/eaai_draft/review/section_4_2'
DATA=REVIEW/'lowpass_training_seed42/data'
CACHE=REVIEW/'rolling_all_channels_weighted24_20261110'
REFERENCE=HERE.parent/'validation_three_strategies_20261112'
FUSION=REFERENCE/'full96_stride12_three_channels'
COMPARE=REFERENCE/'matched_ctf_prctf_lowpass_comparison_20261112'
OLD_FIGURE=REVIEW/'rolling_all_channels_stride24_20261109/all_56_channels_truth_PRCTF_full_test.pdf'
STEM='all_56_channels_truth_PRCTF_stride12_lowpass_full_test'
sys.path.insert(0,str(Path.home()/'.codex/skills/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


def main():
    if (HERE/f'{STEM}.pdf').exists():
        raise FileExistsError('Previous export protected; choose a new output folder.')
    sources=[DATA/n for n in ['metadata.json','scalers.json','raw_values.npy','values.npy']]
    sources += [CACHE/f'{m}_{s}.npz' for m in ['CTF','Physics'] for s in ['validation','test']]
    sources += [FUSION/'validation_weights.json',COMPARE/'comparison_data.npz',OLD_FIGURE]
    sources += [REFERENCE/f'{stem}.{ext}' for stem in ['four_cases_full_validation','three_channels_CTF_PRCTF_matched_lowpass_comparison'] for ext in ['pdf','png','svg']]
    protected={str(p):sha(p) for p in sources}
    meta=json.loads((DATA/'metadata.json').read_text());scalers=json.loads((DATA/'scalers.json').read_text())
    channels=meta['channels'];assert len(channels)==56
    raw=np.load(DATA/'raw_values.npy',mmap_mode='r')
    values=np.load(DATA/'values.npy',mmap_mode='r')
    vs,ve=[meta['split']['val'][k] for k in ['start_row','end_row_exclusive']]
    ts,te=[meta['split']['test'][k] for k in ['start_row','end_row_exclusive']]
    errors={};counts=None
    for model in ['CTF','Physics']:
        with np.load(CACHE/f'{model}_validation.npz') as z:
            origins=z['origins'].copy();pred=z['prediction'].astype(float)
        np.testing.assert_array_equal(origins,np.arange(vs,ve,12))
        time=origins[:,None]+np.arange(96)[None,:]
        valid=(time>=vs)&(time<ve)
        y=values[time.clip(vs,ve-1)].astype(float)
        counts=valid.sum(0)
        errors[model]=(((pred-y)**2)*valid[:,:,None]).sum(0)/counts[:,None]
    pooled=(errors['CTF']+errors['Physics'])/2
    monotone=np.stack([IsotonicRegression(increasing=True).fit_transform(np.arange(1,97),pooled[:,j])
                       for j in range(56)],axis=1)
    weights=1/(monotone+1e-8)
    old_weights=json.loads((FUSION/'validation_weights.json').read_text())
    ref_ids=[channels.index(ch) for ch in old_weights['channels']]
    np.testing.assert_allclose(weights[:,ref_ids],old_weights['weights'],rtol=2e-12,atol=1e-8)
    # Preserve the exact previously frozen three-channel values, including
    # harmless array-layout rounding, rather than silently refitting them.
    weights[:,ref_ids]=np.array(old_weights['weights'])
    assert np.isfinite(weights).all() and np.all(weights>0)
    assert np.all(np.diff(weights,axis=0)<=np.abs(weights[:-1])*1e-12)
    weights_record=dict(calibration_split='validation',calibration_rows=[vs,ve],channels=channels,
        CTF_mse=errors['CTF'].tolist(),PRCTF_mse=errors['Physics'].tolist(),counts_by_horizon=counts.tolist(),
        pooled_mse=pooled.tolist(),isotonic_mse=monotone.tolist(),weights=weights.tolist(),
        shared_between_models=True,epsilon=1e-8,existing_three_channels_preserved_exactly=True)
    (HERE/'validation_weights.json').write_text(json.dumps(weights_record,indent=2)+'\n')
    weights_hash=sha(HERE/'validation_weights.json')
    fuse=module('established_stride12_fusion',FUSION/'render_full96.py')
    style=module('established_all_channel_labels',REVIEW/'rolling_all_channels_stride24_20261109/plot_results.py')
    target=np.arange(ts,te);elapsed=target-ts
    assert len(target)==4847
    truth=np.asarray(raw[ts:te],dtype=float)
    scale=np.asarray(scalers['raw_scale']);mean=np.asarray(scalers['raw_mean'])
    sos=butter(2,.05,fs=1,btype='lowpass',output='sos')
    arrays=dict(elapsed_s=elapsed,source_rows=target,channels=np.array(channels),truth=truth,weights=weights,sos=sos)
    diagnostics=[]
    for model,prefix in [('CTF','CTF'),('PRCTF','Physics')]:
        with np.load(CACHE/f'{prefix}_test.npz') as z:
            origins=z['origins'].copy();pred=z['prediction'].astype(float)
        np.testing.assert_array_equal(origins,np.arange(ts,te,12))
        result=fuse.fuse(pred,origins,target,weights)
        fuse.check_fusion(pred,origins,target,weights,result)
        physical=result['prediction']*scale+mean
        filtered=np.column_stack([sosfilt(sos,physical[:,j],zi=sosfilt_zi(sos)*physical[0,j])[0]
                                  for j in range(56)])
        assert np.isfinite(filtered).all()
        for j in range(56):
            state=sosfilt_zi(sos)*physical[0,j];pieces=[]
            for t in range(0,len(elapsed),12):
                chunk,state=sosfilt(sos,physical[t:t+12,j],zi=state);pieces.append(chunk)
            np.testing.assert_array_equal(np.concatenate(pieces),filtered[:,j])
            perturbed=physical[:,j].copy();perturbed[2400:]+=1000
            causal=sosfilt(sos,perturbed,zi=sosfilt_zi(sos)*perturbed[0])[0]
            np.testing.assert_array_equal(causal[:2400],filtered[:2400,j])
        arrays[model+'_fused']=physical;arrays[model+'_filtered']=filtered
        arrays['effective_lead_s']=result['mean_lead'];arrays['forecast_count']=result['count']
        arrays['latest_input_row']=result['latest_input'];arrays['origins']=origins
        with np.load(COMPARE/'comparison_data.npz') as z:
            np.testing.assert_array_equal(truth[:,ref_ids],z['truth'])
            np.testing.assert_array_equal(physical[:,ref_ids],z[model+'_original'])
            np.testing.assert_array_equal(filtered[:,ref_ids],z[model+'_filtered'])
        diagnostics.append(dict(model=model,existing_three_channel_match_exact=True,
                                all56_chunked_causal_filter_match=True,all56_future_perturbation_invariant=True))
    np.savez_compressed(HERE/'all_channel_predictions.npz',**arrays)
    mask=elapsed>=96
    metrics=[]
    for j,ch in enumerate(channels):
        row=dict(channel=ch,name=style.TITLES[j],points=int(mask.sum()),scope='full_test_excluding_first96')
        for model in ['CTF','PRCTF']:
            err=arrays[model+'_filtered'][mask,j]-truth[mask,j]
            row[model+'_mse']=float(np.mean(err**2));row[model+'_mae']=float(np.mean(abs(err)))
        row['mse_gain_percent']=100*(1-row['PRCTF_mse']/row['CTF_mse'])
        metrics.append(row)
    with (HERE/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(metrics[0]),lineterminator='\n');w.writeheader();w.writerows(metrics)
    mpl.rcParams.update({'font.family':['Liberation Serif','DejaVu Sans','Liberation Sans'],
        'font.size':8.5,'axes.labelsize':8.5,'axes.titlesize':8.5,'xtick.labelsize':8,'ytick.labelsize':8,
        'legend.fontsize':8.5,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'axes.linewidth':.75,'axes.spines.top':False,'axes.spines.right':False,
        'axes.formatter.useoffset':False,'figure.facecolor':'white','savefig.facecolor':'white','path.simplify':False})
    page_map=[]
    output=HERE/f'{STEM}.pdf'
    with PdfPages(output,metadata={'Title':'All56channels: observations and PRCTF, stride12, causal output lowpass',
                                  'Subject':'Full4847testpoints;96/96forecast;shared validation-weighted overlap;no simulated missingness'}) as pdf:
        for j,ch in enumerate(channels):
            fig,ax=plt.subplots(figsize=(7.20472440945,3.14960629921))
            fig.subplots_adjust(left=.145,right=.975,top=.72,bottom=.26)
            obs,=ax.plot(elapsed,truth[:,j],color='#2677AB',lw=.85,label='Filtered observation',zorder=2)
            pred,=ax.plot(elapsed,arrays['PRCTF_filtered'][:,j],color='#F1766C',lw=.95,
                          label='PRCTF (rolling + low-pass)',zorder=3)
            limits=np.r_[truth[:,j],arrays['PRCTF_filtered'][:,j],arrays['CTF_filtered'][:,j]]
            lo,hi=limits.min(),limits.max();span=max(hi-lo,abs(hi)*1e-9,1e-10)
            ax.set_ylim(lo-.08*span,hi+.12*span);ax.set_xlim(0,4846)
            ax.set_xticks(np.arange(0,4801,960))
            ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
            ax.yaxis.set_major_formatter(ticker.ScalarFormatter(useOffset=False))
            ax.tick_params(direction='out',length=3,width=.65,pad=2)
            ax.grid(axis='y',color='#E8E2BF',alpha=.55,lw=.55);ax.set_axisbelow(True)
            y_label='Level difference (mm)' if ch=='PIC010306_PV' else style.ylabel(j)
            ax.set_ylabel(y_label,labelpad=5)
            ax.set_title(f'{style.TITLES[j]} ({ch})',pad=8)
            ax.set_xlabel('Time since test start (s)',labelpad=4)
            fig.legend(handles=[obs,pred],loc='upper center',bbox_to_anchor=(.52,.985),ncol=2,
                       frameon=False,handlelength=2.7,columnspacing=2)
            fig.text(.52,.035,'96 s history / 96 s forecast | Update:12 s | Weighted overlap + causal low-pass',
                     ha='center',va='center',fontsize=8,color='#555555')
            fig.canvas.draw();renderer=fig.canvas.get_renderer();bbox=ax.get_tightbbox(renderer)
            shift=.5-(bbox.x0+bbox.x1)/(2*fig.bbox.width)
            pos=ax.get_position();ax.set_position([pos.x0+shift,pos.y0,pos.width,pos.height])
            fig.canvas.draw()
            require_matplotlib_panel_alignment(fig,json_out=HERE/'qa'/f'{j+1:02d}_{ch}.alignment.json',
                                               require_panel_labels=False,tolerance_pt=1.5,strict=True)
            assert len(ax.lines)==2 and len(obs.get_xdata())==len(pred.get_xdata())==4847
            np.testing.assert_array_equal(obs.get_ydata(),truth[:,j])
            np.testing.assert_array_equal(pred.get_ydata(),arrays['PRCTF_filtered'][:,j])
            pdf.savefig(fig)
            if ch in ['SCRDLFK','FT010304','TT010403','PIC010306_PV']:
                fig.savefig(HERE/'qa'/f'{ch}_preview.png',dpi=300)
                fig.savefig(HERE/'qa'/f'{ch}_preview.svg')
            plt.close(fig)
            page_map.append(dict(page=j+1,channel=ch,name=style.TITLES[j],ylabel=y_label,
                                 points_per_curve=4847,plotted_curves=['Filtered observation','PRCTF (rolling + low-pass)']))
    assert sha(HERE/'validation_weights.json')==weights_hash
    assert all(sha(p)==h for p,h in protected.items())
    protocol=dict(seed=42,training=False,new_inference=False,new_tuning=False,
        input_length=96,output_length=96,update_seconds=12,lead_range_seconds=[1,96],
        channels=56,full_test_points=4847,displayed_seconds=[0,4846],excluded_observations=0,
        artificial_missing_data=False,dropout_experiments='separate, not applied to this attachment',
        fusion='shared per-channel inverse isotonic pooled validation MSE; epsilon1e-8; no test fitting',
        output_filter=dict(order=2,cutoff_hz=.05,sample_hz=1,causal=True,initialization='own first prediction'),
        upstream_data='separate seed42causal-lowpass experiment; not original-data three-seed benchmark',
        raw_arrays_to_be_published=False,source_sha256=protected,weight_file_sha256=weights_hash,
        model_and_data_unchanged=True,pages=page_map,checks=diagnostics,
        output_sha256=sha(output))
    (HERE/'provenance.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+'\n')
    (HERE/'README.md').write_text('''# 全56通道：12秒滚动预测、重叠融合与因果输出滤波

PDF每页一个通道，共56页，每条曲线保留完整4847个测试点（0–4846秒）。蓝色为已低通预处理的实测参考值，珊瑚红为PRCTF滚动融合后再低通的输出。

每次96秒历史→96秒预测，每12秒更新；同一时刻所有提前1–96秒的输出按共享的验证集误差权重融合，通常8次预测重叠。权重为CTF和PRCTF验证误差均值的单调回归倒数，不使用测试集拟合。最后使用二阶因果Butterworth滤波，fs=1Hz、截止0.05Hz、各自首预测初始化。

全通道图没有人为缺失。三通道各自48秒中断是另一个独立实验，没有扩展到其他通道。附件只展示真值与PRCTF，不用于声称优于CTF或固定提前96秒的精度。局部数组、验证权重与metrics.csv保留两模型结果以便核验，但仅公开完成的PDF。

与当前三通道无缺失长图的权重、融合结果及滤波值逐点一致，原数据、模型、旧图片和缓存保持不变。不重训、不重新推理、不改论文。不上传工业原始时间序列或论文文件。
''')
    print('Saved56pages,4847points/curve,exact reference match; all sources unchanged.',flush=True)


if __name__=='__main__':main()
