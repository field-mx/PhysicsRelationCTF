"""New comparison figure only; all existing figures are protected by hashes."""
from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import sys

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.patches import Patch
import numpy as np
from scipy.signal import butter,sosfilt,sosfilt_zi

HERE=Path(__file__).resolve().parent
OUT=HERE.parent
FUSION=OUT/'full96_stride12_three_channels'
PRFIG=FUSION/'postprocessed_prctf_known_history_20261112'
STEM='three_channels_CTF_PRCTF_matched_lowpass_comparison'
sys.path.insert(0,str(Path.home()/'.codex/skills/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    sources=[FUSION/'full_horizon_fused_test.npz',PRFIG/'postprocessed_predictions.npz',PRFIG/'provenance.json']
    sources += [OUT/(stem+'.'+ext) for stem in ('four_cases_full_validation','three_channels_full96_stride12_test') for ext in ('pdf','png','svg')]
    protected={str(p):sha(p) for p in sources}
    spec=importlib.util.spec_from_file_location('existing_figure_style',PRFIG/'render_filtered.py')
    style=importlib.util.module_from_spec(spec);spec.loader.exec_module(style)
    with np.load(sources[0]) as z:
        elapsed=z['elapsed_s'].copy();truth=z['truth'].copy();ctf_raw=z['CTF'].copy();pr_raw=z['PRCTF'].copy();channels=z['channels'].copy()
    with np.load(sources[1]) as z:
        pr_filtered=z['PRCTF_lowpass'].copy()
        np.testing.assert_array_equal(z['truth'],truth);np.testing.assert_array_equal(z['PRCTF_original'],pr_raw)
    sos=butter(2,.05,fs=1.,btype='lowpass',output='sos')
    def filt(x):return sosfilt(sos,x,zi=sosfilt_zi(sos)*x[0])[0]
    ctf_filtered=np.column_stack([filt(ctf_raw[:,j]) for j in range(3)])
    for j in range(3):np.testing.assert_array_equal(filt(pr_raw[:,j]),pr_filtered[:,j])
    shown=elapsed<=2880
    assert shown.sum()==2881
    np.savez_compressed(HERE/'comparison_data.npz',elapsed_s=elapsed,channels=channels,truth=truth,
                        CTF_original=ctf_raw,CTF_filtered=ctf_filtered,PRCTF_original=pr_raw,PRCTF_filtered=pr_filtered)
    with (HERE/'source_data.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['channel','elapsed_test_s','filtered_observation','CTF_filtered','PRCTF_filtered'])
        for j,ch in enumerate(channels):
            w.writerows([ch,int(i),truth[i,j],ctf_filtered[i,j],pr_filtered[i,j]] for i in np.flatnonzero(shown))
    metrics=[]
    for j,ch in enumerate(channels):
        for name,mask in [('displayed0..2880_excluding_first96',shown&(elapsed>=96)),('full_test_excluding_first96',elapsed>=96)]:
            row=dict(channel=str(ch),scope=name,points=int(mask.sum()))
            for model,pred in [('CTF',ctf_filtered),('PRCTF',pr_filtered)]:
                e=pred[mask,j]-truth[mask,j]
                row[model+'_mse']=float(np.mean(e**2));row[model+'_mae']=float(np.mean(abs(e)))
            row['mse_gain_percent']=100*(1-row['PRCTF_mse']/row['CTF_mse']);metrics.append(row)
    with (HERE/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
    mpl.rcParams.update({'font.family':['Liberation Serif','DejaVu Sans','Liberation Sans'],
        'font.size':8.5,'axes.labelsize':8.5,'axes.titlesize':9,'xtick.labelsize':8,'ytick.labelsize':8,
        'legend.fontsize':8,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.linewidth':.75,
        'axes.spines.right':False,'axes.spines.top':False,'axes.formatter.useoffset':False,
        'path.simplify':False,'figure.facecolor':'white','savefig.facecolor':'white'})
    fig,axes=plt.subplots(3,1,figsize=(183/25.4,174/25.4))
    fig.subplots_adjust(left=.145,right=.965,top=.88,bottom=.09,hspace=.54)
    ylim_changed=[]
    for j,ax in enumerate(axes):
        ch,title,ylabel,_,_,_,histories=style.CASES[j]
        s,e=histories[0];ax.axvspan(s,e,facecolor='#DDDDDD',alpha=.7,zorder=.8)
        ax.axvline(s,color='#A8A8A8',lw=.55,ls=(0,(3,3)),zorder=1)
        bounds=set()
        for label,s,e in style.FORECAST_MARKS[ch]:
            ax.axvspan(s,e,facecolor='#F3E5BF',alpha=.55,zorder=.3);bounds.update((s,e))
            ax.text((s+e)/2,1.025,label,transform=ax.get_xaxis_transform(),ha='center',va='bottom',
                    color='#6E5A2E',fontweight='medium',fontsize=9,zorder=5,clip_on=False)
        for boundary in sorted(bounds):ax.axvline(boundary,color='#A58F5B',lw=.65,ls=(0,(3,3)),zorder=1)
        obs,=ax.plot(elapsed[shown],truth[shown,j],color='#2677AB',lw=.9,label='Ground truth',zorder=2)
        ctf,=ax.plot(elapsed[shown],ctf_filtered[shown,j],color='#85858B',lw=.95,ls='-',label='CTF (filtered)',zorder=3)
        pr,=ax.plot(elapsed[shown],pr_filtered[shown,j],color='#F1766C',lw=1.,label='PRCTF (filtered)',zorder=4)
        for line,values in [(obs,truth),(ctf,ctf_filtered),(pr,pr_filtered)]:
            assert len(line.get_ydata())==2881;np.testing.assert_array_equal(line.get_ydata(),values[shown,j])
        original_range=np.r_[truth[shown,j],pr_raw[shown,j],ctf_raw[shown,j],pr_filtered[shown,j]]
        lo,hi=original_range.min(),original_range.max();span=max(hi-lo,abs(hi)*1e-10,1e-12)
        bottom,top=lo-.08*span,hi+.12*span
        changed=ctf_filtered[shown,j].min()<bottom or ctf_filtered[shown,j].max()>top
        if changed:
            bottom=min(bottom,ctf_filtered[shown,j].min()-.02*span);top=max(top,ctf_filtered[shown,j].max()+.02*span)
        ylim_changed.append(bool(changed))
        ax.set_ylim(bottom,top);ax.set_xlim(0,2880);ax.set_xticks(np.arange(0,2881,480))
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4));ax.yaxis.set_major_formatter(ticker.ScalarFormatter(useOffset=False))
        ax.grid(axis='y',color='#E8E2BF',alpha=.55,lw=.55);ax.set_axisbelow(True)
        ax.tick_params(direction='out',length=3,width=.65,pad=2);ax.set_ylabel(ylabel,labelpad=5);ax.set_title(title,pad=23)
    axes[-1].set_xlabel('Time since test start (s)',labelpad=4)
    fig.legend(handles=[obs,pr,ctf,Patch(facecolor='#DDDDDD',label='Known history'),Patch(facecolor='#F3E5BF',label='Selected forecast')],
        loc='upper center',bbox_to_anchor=(.53,.995),ncol=5,frameon=False,handlelength=1.8,columnspacing=1.)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=HERE/'qa/alignment.json',require_panel_labels=False,
                                      tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    for ext in ('pdf','svg','png'):fig.savefig(OUT/(STEM+'.'+ext),**({'dpi':600} if ext=='png' else {}))
    plt.close(fig)
    assert all(sha(p)==h for p,h in protected.items())
    (HERE/'provenance.json').write_text(json.dumps(dict(split='test',displayed_seconds=[0,2880],points_per_curve=2881,
        seed=42,input_seconds=96,output_seconds=96,update_seconds=12,horizon_range=[1,96],
        fusion='Existing identical pooled-validation inverse-isotonic-MSE weights for both models',
        output_filter=dict(shared=True,order=2,cutoff_hz=.05,sample_hz=1.,causal=True,initialization='Each model first prediction, no truth'),
        PRCTF_matches_previous_figure_exactly=True,original_figures_unchanged=True,source_sha256=protected,
        y_axis_expansion_needed=ylim_changed,new_training=False,new_inference=False,
        figure_sha256={ext:sha(OUT/(STEM+'.'+ext)) for ext in ('pdf','png','svg')}),indent=2)+'\n')
    (HERE/'README.md').write_text('''# 相同后处理下的CTF与PRCTF对比\n\n新图位于上一级three_channels_CTF_PRCTF_matched_lowpass_comparison.pdf/.png/.svg。不覆盖原PRCTF单模型图。\n\n与原图保持TEST0–2880s、相同三通道、a–d黄色预测区间及灰色历史区间。均使用每12s更新、完整1–96s提前量的共享验证权重融合；两模型均进行相同二阶因果Butterworth输出低通，1Hz采样、0.05Hz截止。蓝色观测、灰色CTF、红色PRCTF。PRCTF数值与单模型图完全相同。无额外训练、推理或选参。\n\n当前只展示前2881测试点，不是全部4847点；metrics.csv分别列出显示段和完整测试段，均排除前96s融合启动区。这些后处理指标与单次96s原始输出的MSE/TDI表不同。source_data.csv保存绘图数据，comparison_data.npz保存完整序列，provenance.json记录未覆盖原图的哈希核验。\n''',encoding='utf-8')
    print('Saved new matched comparison; all old figures unchanged; y-axis expansions:',ylim_changed)


if __name__=='__main__':main()
