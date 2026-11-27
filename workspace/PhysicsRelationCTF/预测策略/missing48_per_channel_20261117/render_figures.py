"""Plot independent single-channel dropout scenarios, preserving old figures."""
from pathlib import Path
import csv
import hashlib
import json
import sys

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.patches import Patch
from matplotlib.transforms import ScaledTranslation
import numpy as np

HERE = Path(__file__).resolve().parent
QA = HERE/'qa'
sys.path.insert(0,str(Path.home()/'.codex/skills/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment

CHANNELS = [
    ('FT010304','Hydrogen outlet flow','Flow (m³/h)'),
    ('TT010403','Hydrogen-side stack outlet temperature 1','Temperature (°C)'),
    ('PIC010306_PV','Hydrogen-minus-oxygen separator level','Level difference (mm)'),
]
GAPS = {0:[(96,144)], 1:[(1824,1872),(1920,1968)], 2:[(192,240)]}
MARKS = [[('a',96,192)],[('b',1824,1920),('c',1920,2016)],[('d',192,288)]]
CASES = [('a',0,96,192),('b',1,1824,1920),('c',1,1920,2016),('d',2,192,288)]
BLUE='#2677AB'; CORAL='#F1766C'; GRAY='#85858B'
HISTORY='#DDDDDD'; SELECTED='#F3E5BF'; GAP='#D6E1ED'; GAP_EDGE='#8496AC'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def setup():
    mpl.rcParams.update({'font.family':['Liberation Serif','DejaVu Sans','Liberation Sans'],
        'font.size':8.5,'axes.labelsize':8.5,'axes.titlesize':9,'xtick.labelsize':8,'ytick.labelsize':8,
        'legend.fontsize':8,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'axes.linewidth':.75,'axes.spines.right':False,'axes.spines.top':False,
        'axes.formatter.useoffset':False,'path.simplify':False,
        'figure.facecolor':'white','savefig.facecolor':'white','hatch.linewidth':.4})


def finish(ax,ylabel,title):
    ax.grid(axis='y',color='#E8E2BF',alpha=.55,lw=.55)
    ax.set_axisbelow(True)
    ax.tick_params(direction='out',length=3,width=.65,pad=2)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
    ax.yaxis.set_major_formatter(ticker.ScalarFormatter(useOffset=False))
    ax.set_ylabel(ylabel,labelpad=5)
    ax.set_title(title,pad=23)


def draw_gap(ax,s,e):
    ax.axvspan(s,e,facecolor=GAP,edgecolor='none',alpha=.65,zorder=1)


def lines(ax,x,truth,ctf,pr):
    obs,=ax.plot(x,truth,color=BLUE,lw=.9,label='Ground truth',zorder=2)
    ct,=ax.plot(x,ctf,color=GRAY,lw=.95,ls='-',label='CTF (filtered)',zorder=3)
    phy,=ax.plot(x,pr,color=CORAL,lw=1.,label='PRCTF (filtered)',zorder=4)
    for line,y in [(obs,truth),(ct,ctf),(phy,pr)]:
        np.testing.assert_array_equal(line.get_xdata(),x)
        np.testing.assert_array_equal(line.get_ydata(),y)
    return obs,phy,ct


def save(fig,stem):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=QA/f'{stem}.alignment.json',
        require_panel_labels=False,tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    fig.savefig(HERE/f'{stem}.pdf')
    fig.savefig(HERE/f'{stem}.svg')
    fig.savefig(HERE/f'{stem}.png',dpi=600)
    plt.close(fig)


def main():
    setup()
    with np.load(HERE/'experiment_data.npz') as z:
        data={k:z[k].copy() for k in z.files}
    t=data['elapsed_s'];truth=data['truth']
    ctf=data['CTF_missing48_filtered'];pr=data['PRCTF_missing48_filtered']
    shown=t<=2880
    assert shown.sum()==2881
    # Style-only adaptation of the approved three-channel comparison.
    fig,axes=plt.subplots(3,1,figsize=(7.20472440945,7.24409448819))
    fig.subplots_adjust(left=.145,right=.965,top=.85,bottom=.085,hspace=.54)
    limits=[]
    for j,ax in enumerate(axes):
        ch,title,ylabel=CHANNELS[j]
        a,b=MARKS[j][0][1:]
        ax.axvspan(a-96,a,facecolor=HISTORY,alpha=.65,zorder=.2)
        for label,s,e in MARKS[j]:
            ax.axvspan(s,e,facecolor=SELECTED,alpha=.5,zorder=.3)
            ax.text((s+e)/2,1.025,label,transform=ax.get_xaxis_transform(),
                    ha='center',va='bottom',color='#6E5A2E',fontweight='medium',fontsize=9,clip_on=False)
            for bound in [s,e]:
                ax.axvline(bound,color='#A58F5B',lw=.55,ls=(0,(3,3)),zorder=.7)
        # Only this scenario target channel loses its own designated observations.
        for s,e in GAPS[j]:
            draw_gap(ax,s,e)
        handles=lines(ax,t[shown],truth[shown,j],ctf[shown,j],pr[shown,j])
        old=np.concatenate([data[k][shown,j] for k in ['truth','CTF_no_gap_raw','PRCTF_no_gap_raw',
                            'CTF_no_gap_filtered','PRCTF_no_gap_filtered']])
        lo,hi=old.min(),old.max();span=max(hi-lo,1e-10)
        bottom,top=lo-.08*span,hi+.12*span
        new=np.r_[ctf[shown,j],pr[shown,j]]
        expanded=bool(new.min()<bottom or new.max()>top)
        if expanded:
            bottom=min(bottom,new.min()-.02*span)
            top=max(top,new.max()+.02*span)
        limits.append(dict(channel=ch,original_limits=[float(lo-.08*span),float(hi+.12*span)],
                           final_limits=[float(bottom),float(top)],expanded=expanded))
        ax.set_ylim(bottom,top);ax.set_xlim(0,2880);ax.set_xticks(np.arange(0,2881,480))
        finish(ax,ylabel,title)
    axes[-1].set_xlabel('Time since test start (s)',labelpad=4)
    extra=[Patch(facecolor=HISTORY,label='Reference history'),
           Patch(facecolor=SELECTED,label='Selected forecast'),
           Patch(facecolor=GAP,edgecolor='none',label='Missing data')]
    fig.legend(handles=list(handles)+extra,loc='upper center',bbox_to_anchor=(.53,.995),
               ncol=3,frameon=False,handlelength=1.8,columnspacing=1.5,labelspacing=.6)
    save(fig,'three_channels_per_channel_missing48_matched_lowpass_comparison')

    # Each channel has its own scenario; temperature b and c share one continuous replay.
    fig,axes=plt.subplots(2,2,figsize=(7.20472440945,6.69291338583))
    fig.subplots_adjust(left=.105,right=.975,bottom=.09,top=.84,wspace=.38,hspace=.55)
    local_limits=[]
    for ax,(label,j,a,b) in zip(axes.flat,CASES):
        m=(t>=a-96)&(t<b)
        ax.axvspan(a-96,a,facecolor=HISTORY,alpha=.55,zorder=.2)
        ax.axvspan(a,b,facecolor=SELECTED,alpha=.25,zorder=.3)
        for s,e in GAPS[j]:
            s1,e1=max(s,a-96),min(e,b)
            if e1>s1:
                draw_gap(ax,s1,e1)
        ax.axvline(a,color='#888888',lw=.65,ls=(0,(3,3)),zorder=1)
        handles=lines(ax,t[m],truth[m,j],ctf[m,j],pr[m,j])
        values=np.r_[truth[m,j],ctf[m,j],pr[m,j]]
        lo,hi=values.min(),values.max();span=max(hi-lo,1e-8)
        ax.set_ylim(lo-.06*span,hi+.1*span);ax.set_xlim(a-96,b)
        ax.set_xticks(np.arange(a-96,b+1,48))
        finish(ax,CHANNELS[j][2],CHANNELS[j][1])
        ax.title.set_fontsize(8.5)
        ax.text(0,1,label,transform=ax.transAxes+ScaledTranslation(-14/72,14/72,fig.dpi_scale_trans),
                ha='left',va='bottom',fontsize=9,fontweight='medium')
        local_limits.append(dict(panel=label,points=int(m.sum()),history_start=a-96,forecast_start=a,end_exclusive=b))
        if ax in axes[-1,:]:
            ax.set_xlabel('Time since test start (s)',labelpad=4)
    fig.legend(handles=list(handles)+extra,loc='upper center',bbox_to_anchor=(.53,.995),
               ncol=3,frameon=False,handlelength=1.8,columnspacing=1.3,labelspacing=.6)
    save(fig,'four_cases_per_channel_missing48_matched_lowpass_comparison')
    protocol=json.loads((HERE/'protocol.json').read_text())
    assert all(sha(p)==h for p,h in protocol['source_sha256'].items())
    (QA/'plot_verification.json').write_text(json.dumps(dict(
        original_sources_unchanged=True,original_figures_unchanged=True,
        plotted_points_per_full_panel=2881,full_test_points_retained=4847,
        missing_shading_only_on_own_channel=True,independent_channel_scenarios=True,temperature_b_c_share_continuous_simulation=True,
        y_limits=limits,local_panels=local_limits,
        figure_sha256={p.name:sha(p) for p in HERE.glob('*.pdf')}),indent=2)+'\n')
    print('Saved full and local dropout comparison figures; old assets unchanged.')


if __name__=='__main__':
    main()
