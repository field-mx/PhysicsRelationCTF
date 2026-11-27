"""Three distinct channels, full-horizon stride12 validation-calibrated fusion."""
from pathlib import Path
import csv
import hashlib
import json
import shutil
import sys

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.transforms import ScaledTranslation
import numpy as np
from sklearn.isotonic import IsotonicRegression

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
PROJECT=next(p for p in HERE.parents if p.name=='PhysicsRelationCTF')
REVIEW=PROJECT/'paper/eaai_draft/review/section_4_2'
DATA=REVIEW/'lowpass_training_seed42/data'
CACHE=REVIEW/'rolling_all_channels_weighted24_20261110'
STEM='three_channels_full96_stride12_test'
CASES=[('FT010304','Hydrogen outlet flow','Flow (m³/h)'),
       ('TT010403','Hydrogen-side stack outlet temperature 1','Temperature (°C)'),
       ('PIC010306_PV','Hydrogen-minus-oxygen separator level','Level difference (mm)')]
HIGHLIGHTS=[('A',96,192),('B',1824,2016),('C',192,288)]
sys.path.insert(0,str(Path.home()/'.codex/skills/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fuse(prediction,origins,targets,weights):
    n,c=len(targets),prediction.shape[-1]
    total=np.zeros((n,c));denom=np.zeros((n,c));lead_total=np.zeros((n,c))
    count=np.zeros(n,dtype=int);latest=np.full(n,-1,dtype=np.int64)
    contribution_count=np.zeros(96,dtype=int)
    for pred,origin in zip(prediction,origins):
        h=np.arange(1,97)
        time=origin+h-1
        ok=(time>=targets[0])&(time<=targets[-1])
        pos=time[ok]-targets[0];k=h[ok]-1;w=weights[k]
        total[pos]+=pred[k]*w
        denom[pos]+=w
        lead_total[pos]+=h[ok,None]*w
        count[pos]+=1;latest[pos]=origin-1;contribution_count[k]+=1
    assert np.all(denom>0) and np.all(latest<targets)
    mean_lead=lead_total/denom
    assert np.all(mean_lead>=1-1e-8) and np.all(mean_lead<=96+1e-8)
    return dict(prediction=total/denom,mean_lead=mean_lead,count=count,latest_input=latest,
                contributions_by_lead=contribution_count)


def check_fusion(pred,origins,targets,weights,result):
    points=np.unique(np.r_[np.arange(110),len(targets)-1,np.linspace(110,len(targets)-1,51).astype(int)])
    for i in points:
        h=targets[i]-origins+1
        valid=(h>=1)&(h<=96)
        model_rows=np.flatnonzero(valid)
        k=h[valid]-1
        values=pred[model_rows,k]
        w=weights[k]
        expected=(values*w).sum(axis=0)/w.sum(axis=0)
        np.testing.assert_allclose(result['prediction'][i],expected,rtol=1e-12,atol=1e-12)
        assert np.all(origins[valid]-1<=targets[i]-h[valid])
        assert result['latest_input'][i]==max(origins[valid]-1)


def main():
    sources=[DATA/n for n in ('metadata.json','scalers.json','raw_values.npy','values.npy')]
    sources += [CACHE/f'{model}_{split}.npz' for model in ('CTF','Physics') for split in ('validation','test')]
    protected={str(p):sha(p) for p in sources}
    meta=json.loads((DATA/'metadata.json').read_text());scaler=json.loads((DATA/'scalers.json').read_text())
    ids=[meta['channels'].index(ch) for ch,_,_ in CASES]
    scale=np.asarray(scaler['raw_scale'])[ids];mean=np.asarray(scaler['raw_mean'])[ids]
    raw=np.load(DATA/'raw_values.npy',mmap_mode='r');values=np.load(DATA/'values.npy',mmap_mode='r')
    vs,ve=[meta['split']['val'][k] for k in ('start_row','end_row_exclusive')]
    ts,te=[meta['split']['test'][k] for k in ('start_row','end_row_exclusive')]
    val_errors={}
    val_counts=None
    for model in ('CTF','Physics'):
        with np.load(CACHE/f'{model}_validation.npz') as z:
            origins=z['origins'];pred=z['prediction'][:,:,ids].astype(float)
        np.testing.assert_array_equal(origins,np.arange(vs,ve,12))
        times=origins[:,None]+np.arange(96)[None,:]
        valid=(times>=vs)&(times<ve)
        y=values[times.clip(vs,ve-1)][:,:,ids].astype(float)
        val_counts=valid.sum(axis=0)
        val_errors[model]=(((pred-y)**2)*valid[:,:,None]).sum(axis=0)/val_counts[:,None]
    pooled=(val_errors['CTF']+val_errors['Physics'])/2
    monotone=np.stack([IsotonicRegression(increasing=True).fit_transform(np.arange(1,97),pooled[:,j]) for j in range(3)],axis=1)
    weights=1/(monotone+1e-8)
    assert np.isfinite(weights).all() and np.all(weights>0) and np.all(np.diff(weights,axis=0)<=1e-7)
    weight_file=HERE/'validation_weights.json'
    weight_file.write_text(json.dumps(dict(calibration_split='validation',calibration_rows=[vs,ve],
        channels=[c[0] for c in CASES],CTF_mse=val_errors['CTF'].tolist(),PRCTF_mse=val_errors['Physics'].tolist(),
        counts_by_horizon=val_counts.tolist(),pooled_mse=pooled.tolist(),isotonic_mse=monotone.tolist(),weights=weights.tolist(),
        shared_between_models=True,epsilon=1e-8),indent=2)+'\n')
    locked_weights=sha(weight_file)
    targets=np.arange(ts,te);elapsed=targets-ts;truth=np.asarray(raw[ts:te,ids],dtype=float)
    fused={};preds={};test_origins=None
    for model in ('CTF','Physics'):
        with np.load(CACHE/f'{model}_test.npz') as z:
            origins=z['origins'].copy();pred=z['prediction'][:,:,ids].astype(float)
        np.testing.assert_array_equal(origins,np.arange(ts,te,12))
        result=fuse(pred,origins,targets,weights)
        check_fusion(pred,origins,targets,weights,result)
        assert np.all(result['contributions_by_lead']>0)
        preds[model]=result['prediction']*scale+mean
        fused[model]=result
        test_origins=origins
    for key in ('count','mean_lead','latest_input','contributions_by_lead'):
        np.testing.assert_array_equal(fused['CTF'][key],fused['Physics'][key])
    assert sha(weight_file)==locked_weights
    shown=elapsed<=2880
    assert shown.sum()==2881
    np.savez_compressed(HERE/'full_horizon_fused_test.npz',elapsed_s=elapsed,source_rows=targets,
        channels=np.array([c[0] for c in CASES]),truth=truth,CTF=preds['CTF'],PRCTF=preds['Physics'],
        mean_lead_s=fused['CTF']['mean_lead'],latest_input=fused['CTF']['latest_input'],
        forecast_count=fused['CTF']['count'],origins=test_origins)
    with (HERE/'source_data.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f);writer.writerow(['channel','elapsed_test_s','source_row','filtered_observation','CTF','PRCTF','effective_mean_lead_s','latest_input_row','contributing_forecasts'])
        for j,(ch,_,_) in enumerate(CASES):
            writer.writerows([ch,int(t),int(targets[t]),truth[t,j],preds['CTF'][t,j],preds['Physics'][t,j],
                              fused['CTF']['mean_lead'][t,j],int(fused['CTF']['latest_input'][t]),int(fused['CTF']['count'][t])] for t in np.flatnonzero(shown))
    records=[]
    for j,(ch,_,_) in enumerate(CASES):
        for label,mask in [('displayed_0_to2880_excluding_first96',shown&(elapsed>=96)),('complete_test_excluding_first96',elapsed>=96)]:
            record=dict(channel=ch,scope=label,points=int(mask.sum()))
            for model,key in [('CTF','CTF'),('PRCTF','Physics')]:
                err=preds[key][mask,j]-truth[mask,j]
                record[model+'_mse']=float(np.mean(err**2));record[model+'_mae']=float(np.mean(abs(err)))
            record['mse_gain_percent']=100*(1-record['PRCTF_mse']/record['CTF_mse'])
            records.append(record)
    with (HERE/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    mpl.rcParams.update({'font.family':['Liberation Serif','DejaVu Sans','Liberation Sans'],
        'font.size':8.5,'axes.labelsize':8.5,'axes.titlesize':9,'xtick.labelsize':8,'ytick.labelsize':8,
        'legend.fontsize':8.5,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'axes.linewidth':.75,'axes.spines.right':False,'axes.spines.top':False,
        'axes.formatter.useoffset':False,'path.simplify':False,'figure.facecolor':'white','savefig.facecolor':'white'})
    fig,axes=plt.subplots(3,1,figsize=(183/25.4,174/25.4))
    fig.subplots_adjust(left=.145,right=.965,top=.89,bottom=.09,hspace=.51)
    for letter,ax,j in zip('abc',axes,range(3)):
        ch,title,ylabel=CASES[j]
        mark,start,end=HIGHLIGHTS[j]
        ax.axvspan(start,end,facecolor='#F3E5BF',alpha=.55,zorder=0)
        for boundary in (start,end):
            ax.axvline(boundary,color='#A58F5B',lw=.65,ls=(0,(3,3)),zorder=1)
        if mark=='B':
            ax.axvline(1920,color='#A58F5B',lw=.55,ls=(0,(1,3)),zorder=1)
        ax.text((start+end)/2,1.025,mark,transform=ax.get_xaxis_transform(),ha='center',va='bottom',
                color='#6E5A2E',fontweight='bold',fontsize=9,zorder=5,clip_on=False)
        blue,=ax.plot(elapsed[shown],truth[shown,j],color='#2677AB',lw=.9,label='Ground truth',zorder=2)
        gray,=ax.plot(elapsed[shown],preds['CTF'][shown,j],color='#85858B',lw=.85,ls='-',label='Original CTF',zorder=3)
        coral,=ax.plot(elapsed[shown],preds['Physics'][shown,j],color='#F1766C',lw=.95,label='PRCTF',zorder=4)
        assert len(blue.get_xdata())==len(gray.get_xdata())==len(coral.get_xdata())==2881
        combined=np.r_[truth[shown,j],preds['CTF'][shown,j],preds['Physics'][shown,j]]
        lo,hi=combined.min(),combined.max();span=max(hi-lo,abs(hi)*1e-10,1e-12)
        ax.set_ylim(lo-.08*span,hi+.12*span);ax.set_xlim(0,2880);ax.set_xticks(np.arange(0,2881,480))
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4));ax.yaxis.set_major_formatter(ticker.ScalarFormatter(useOffset=False))
        ax.grid(axis='y',color='#E8E2BF',alpha=.55,lw=.55);ax.set_axisbelow(True)
        ax.tick_params(direction='out',length=3,width=.65,pad=2)
        ax.set_ylabel(ylabel,labelpad=5);ax.set_title(title,pad=23)
        ax.text(0,1,letter,transform=ax.transAxes+ScaledTranslation(-23/72,8/72,fig.dpi_scale_trans),ha='left',va='bottom',fontsize=9,fontweight='bold')
    axes[-1].set_xlabel('Time since test start (s)',labelpad=4)
    fig.legend(handles=[blue,coral,gray],loc='upper center',bbox_to_anchor=(.53,.995),ncol=3,frameon=False,handlelength=2.7,columnspacing=2.)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=HERE/'qa'/f'{STEM}.alignment.json',require_panel_labels=True,
        tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    for suffix in ('pdf','svg','png'):
        fig.savefig(PARENT/(STEM+'.'+suffix),**({'dpi':600} if suffix=='png' else {}))
    plt.close(fig)
    assert all(sha(p)==s for p,s in protected.items())
    # Keep the user-selected legacy filename while recording the actual TEST split.
    for suffix in ('pdf','png','svg'):
        shutil.copy2(PARENT/(STEM+'.'+suffix),PARENT/('four_cases_full_validation.'+suffix))
    provenance=dict(split='test',legacy_filename_mentions_validation=True,displayed_seconds_inclusive=[0,2880],displayed_points=2881,
        total_test_points=len(targets),seed=42,input_seconds=96,output_seconds=96,update_seconds=12,minimum_lead=1,maximum_lead=96,
        channels=[c[0] for c in CASES],weights='Shared inverse isotonic pooled validation MSE, all96 horizons positive',
        highlighted_intervals=[dict(label=a,start_s=s,end_s_exclusive=e) for a,s,e in HIGHLIGHTS],
        validation_weights_sha256=locked_weights,online_error_adaptation=False,local_zooms=False,additional_smoothing=False,
        new_training=False,new_model_inference=False,hyperparameter_search=False,source_sha256=protected,sources_unchanged=True,
        independent_pointwise_reference_checks=True,causality_checks=True,all96_horizons_used=True,
        contributions_by_horizon=fused['CTF']['contributions_by_lead'].tolist(),
        figure_sha256={s:sha(PARENT/(STEM+'.'+s)) for s in ('pdf','png','svg')})
    (HERE/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    (HERE/'README.md').write_text('''# 三通道同页、全96提前量重叠融合\n\n成品位于上一级：three_channels_full96_stride12_test.pdf/.png/.svg，并覆盖用户指定four_cases_full_validation.pdf（及同名PNG/SVG）。注意该旧文件名含validation，但本次与其前一版一样展示TEST0–2880s，不是验证集。\n\n三个不同通道同页纵排a–c；两个温度案例合并为一个完整温度通道，无局部放大图。CTF灰色实线，小标题仅为通道名称。显示全部2881点，不截取有利局部。\n\n每12s用新观测更新96→96预测，每次全部h=1..96均可参与重叠融合。每通道权重来自两模型验证MSE均值的单调拟合倒数；两模型权重完全相同，测试标签不参与权重拟合，不采用前一版在线EWMA误差更新。仅处理旧预测缓存，不训练或重新推理。\n\n保留完整4847点融合缓存；图保持旧文件显示的0–2880s。source_data.csv含所绘三通道全部数据，metrics.csv同时区分显示区间与完整测试区间。旧PDF与旧说明保存在before_full96_stride12；其他验证图、模型、实验和论文未改。\n''',encoding='utf-8')
    print('Rendered one page with three channels; no zooms; displayedTEST0–2880s; full96-horizon stride12 shared validation weighting.')
    print(json.dumps(records,indent=2))


if __name__=='__main__':main()
