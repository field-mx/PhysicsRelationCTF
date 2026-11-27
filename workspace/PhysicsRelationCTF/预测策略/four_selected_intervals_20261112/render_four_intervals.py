"""Four author-selected forecasts, each with the complete preceding96s history."""
from pathlib import Path
import csv
import hashlib
import json
import sys

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.transforms import ScaledTranslation
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE.parent
PROJECT=next(p for p in HERE.parents if p.name=='PhysicsRelationCTF')
REVIEW=PROJECT/'paper/eaai_draft/review/section_4_2'
STEM='PRCTF_CTF_four_selected_intervals'
sys.path.insert(0,str(Path.home()/'.codex/skills/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment

CASES=[
    ('FT010304',96,'Hydrogen outlet flow','Flow (m³/h)'),
    ('TT010403',1824,'Hydrogen-side stack outlet temperature 1','Temperature (°C)'),
    ('TT010403',1920,'Hydrogen-side stack outlet temperature 1','Temperature (°C)'),
    ('PIC010306_PV',192,'Hydrogen-minus-oxygen separator level','Liquid level difference (mm)'),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    paths=[REVIEW/'lowpass_training_seed42/data/metadata.json',
           REVIEW/'lowpass_training_seed42/data/raw_values.npy',
           REVIEW/'physical_channel_screen_block96_20261110/block96_all_channels.npz',
           REVIEW/'transition_metric_screen_20261112/all_window_metrics.json']
    protected={str(p):sha(p) for p in paths}
    meta=json.loads(paths[0].read_text())
    raw=np.load(paths[1],mmap_mode='r')
    with np.load(paths[2]) as f:
        block={k:f[k] for k in f.files}
    metrics=json.loads(paths[3].read_text())
    ts=meta['split']['test']['start_row']
    mpl.rcParams.update({
        'font.family':['Liberation Serif','DejaVu Sans','Liberation Sans'],
        'font.size':8.5,'axes.labelsize':8.5,'axes.titlesize':9,
        'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8.5,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'axes.linewidth':.75,'axes.spines.right':False,'axes.spines.top':False,
        'axes.formatter.useoffset':False,'path.simplify':False,
        'figure.facecolor':'white','savefig.facecolor':'white',
    })
    # Two-by-two manuscript grid; each panel retains the full192-point span.
    width_mm,height_mm=183.,170.
    fig,grid=plt.subplots(2,2,figsize=(width_mm/25.4,height_mm/25.4))
    axes=grid.ravel()
    fig.subplots_adjust(left=.105,right=.965,top=.86,bottom=.10,hspace=.53,wspace=.38)
    csv_rows=[]
    records=[]
    for letter,ax,(ch,start,title,ylabel) in zip('abcd',axes,CASES):
        j=meta['channels'].index(ch)
        end=start+96
        lo=start-96
        time=np.arange(lo,end)
        future=np.arange(start,end)
        observed=np.asarray(raw[ts+lo:ts+end,j],dtype=float)
        ctf=block['CTF'][start:end,j]
        prctf=block['PRCTF'][start:end,j]
        assert len(observed)==192 and len(ctf)==len(prctf)==96
        np.testing.assert_array_equal(observed[96:],block['truth'][start:end,j])
        ax.axvspan(lo,start-.5,color='#F1F1F0',zorder=0)
        ax.axvline(start-.5,color='#777777',linewidth=.75,linestyle=(0,(2,2)),zorder=1)
        truth_line,=ax.plot(time,observed,color='#2677AB',linewidth=1.,label='Ground truth',zorder=2)
        ctf_line,=ax.plot(future,ctf,color='#85858B',linewidth=1.,linestyle='-',label='Original CTF',zorder=3)
        pr_line,=ax.plot(future,prctf,color='#F1766C',linewidth=1.05,label='PRCTF',zorder=4)
        np.testing.assert_array_equal(ctf_line.get_ydata(),ctf)
        np.testing.assert_array_equal(pr_line.get_ydata(),prctf)
        vals=np.r_[observed,ctf,prctf]
        lower,upper=float(vals.min()),float(vals.max())
        span=max(upper-lower,abs(upper)*1e-10,1e-12)
        ax.set_ylim(lower-.08*span,upper+.12*span)
        ax.set_xlim(lo,end)
        ax.set_xticks(np.arange(lo,end+1,48))
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
        ax.yaxis.set_major_formatter(ticker.ScalarFormatter(useOffset=False))
        ax.grid(axis='y',color='#E8E2BF',alpha=.55,linewidth=.55)
        ax.set_axisbelow(True)
        ax.tick_params(direction='out',length=3,width=.65,pad=2)
        ax.set_ylabel(ylabel,labelpad=5)
        ax.set_title(title,pad=10,fontsize=8.5)
        ax.text(0,1,letter,transform=ax.transAxes+ScaledTranslation(-23/72,10/72,fig.dpi_scale_trans),
                ha='left',va='bottom',fontweight='bold',fontsize=10)
        metric=next(x for x in metrics if x['channel']==ch and x['start']==start)
        for model,pred in [('CTF',ctf),('PRCTF',prctf)]:
            np.testing.assert_allclose(np.mean((pred-observed[96:])**2),metric[model+'_mse'],rtol=1e-12)
        records.append(dict(panel=letter,channel=ch,name=title,history_start=lo,history_end_exclusive=start,
            forecast_start=start,forecast_end_exclusive=end,last_observed_s=start-1,
            history_points=96,forecast_points=96,mse_CTF=metric['CTF_mse'],mse_PRCTF=metric['PRCTF_mse']))
        for t,y in zip(time,observed):
            lead=int(t-start+1) if t>=start else ''
            csv_rows.append([letter,ch,int(t),float(y),float(ctf[t-start]) if t>=start else '',
                             float(prctf[t-start]) if t>=start else '',
                             'forecast' if t>=start else 'observed_history',lead,start-1])
    for ax in axes[2:]:
        ax.set_xlabel('Time since test start (s)',labelpad=5)
    fig.legend(handles=[truth_line,pr_line,ctf_line],loc='upper center',bbox_to_anchor=(.53,.995),
               ncol=3,frameon=False,handlelength=2.7,columnspacing=1.4)
    fig.text(.53,.947,'Shaded: 96 s observed history  |  Unshaded: 96 s forecast',
             ha='center',va='top',fontsize=8,color='#444444')
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=HERE/'qa'/f'{STEM}.alignment.json',
        require_panel_labels=True,tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    fig.savefig(OUT/(STEM+'.pdf'))
    fig.savefig(OUT/(STEM+'.svg'))
    fig.savefig(OUT/(STEM+'.png'),dpi=600)
    plt.close(fig)
    with (HERE/'source_data.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(['panel','channel','elapsed_s','filtered_observation','CTF','PRCTF','region','lead_s','last_observed_s'])
        w.writerows(csv_rows)
    assert len(csv_rows)==4*192
    assert all(sha(Path(p))==v for p,v in protected.items())
    (HERE/'provenance.json').write_text(json.dumps(dict(seed=42,training=False,new_inference=False,
        data='Previously trained causal-lowpass experiment',policy='Single96→96 non-overlapping forecasts; complete96-point prior history shown',
        figure_dimensions_mm=[width_mm,height_mm],layout='2x2, row-major a,b,c,d',
        CTF_line='solid gray',titles='Channel names only',points_per_panel=dict(history=96,forecast=96),
        panels=records,source_sha256=protected,
        figure_sha256={suffix:sha(OUT/(STEM+'.'+suffix)) for suffix in ('pdf','png','svg')}),indent=2)+'\n')
    (HERE/'caption.txt').write_text(
        'Representative single-origin96-second forecasts with the complete preceding96 seconds of observations. '
        'Panels(a)–(d) show hydrogen outlet flow, two consecutive hydrogen-side stack outlet temperature forecasts, '
        'and the hydrogen-minus-oxygen separator liquid-level difference. Gray shading indicates observed history; '
        'the vertical dashed line separates history from the forecast region. Each model generates all96 future '
        'points from the same preceding96-point input, without updates within the forecast region. Blue, coral and '
        'solid gray curves denote filtered observations, PRCTF and Original CTF, respectively. '
        'All cases are author-selected illustrations from the existing seed42 low-pass experiment.\n',encoding='utf-8')
    print('Exported',str(OUT/(STEM+'.pdf')))
    print('4 panels;96 history+96 future observations per panel; all prediction arrays and source MSEs verified.')


if __name__=='__main__':main()
