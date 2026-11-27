"""Full-channel figures and explicitly exploratory, physically routed illustrations."""
import csv
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import ticker
from matplotlib.transforms import ScaledTranslation
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.home()/'.codex/skills/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment

TITLES=[
'Rectifier current','Rectifier voltage','Hydrogen in oxygen','Oxygen in hydrogen',
'Electrolyte cooler outlet temperature','Hydrogen-minus-oxygen separator level',
'Oxygen cooler outlet pressure, upstream of valve','Electrolyte circulation flow',
'Mean cell voltage','Maximum cell voltage','Oxygen separator temperature','Hydrogen separator temperature',
'Oxygen-side stack outlet temperature 1','Oxygen-side stack outlet temperature 2',
'Hydrogen cooler outlet pressure, upstream of valve','Mean separator liquid level','Instrument air header flow',
'Hydrogen-side makeup-water flow','Oxygen-side makeup-water flow','Oxygen outlet flow','Hydrogen outlet flow',
'Oxygen separator balance-electrolyte flow','Oxygen separator liquid level','Hydrogen separator liquid level',
'Electrolyte recovery tank liquid level','Seal-water tank liquid level','Electrolyte preparation tank liquid level',
'Electrolyte storage tank liquid level','Oxygen separator differential-pressure level','Hydrogen separator differential-pressure level',
'Nitrogen header pressure','Compressed air pressure','Instrument air header pressure','Cooling-water supply header pressure',
'Medium-pressure nitrogen header pressure','Oxygen separator pressure','Hydrogen separator pressure',
'Oxygen scrubber inlet pressure','Hydrogen scrubber inlet pressure','Electrolyte filter inlet pressure',
'Oxygen-side stack outlet pressure 1','Oxygen-side stack outlet pressure 2','Hydrogen-side stack outlet pressure 1',
'Hydrogen-side stack outlet pressure 2','Oxygen cooler outlet pressure, downstream of valve 1',
'Oxygen cooler outlet pressure, downstream of valve 2','Electrolyte recovery tank pressure','Cooling-water supply temperature',
'Cooling-water return temperature','Electrolyte tank temperature','Oxygen cooler outlet temperature',
'Hydrogen cooler outlet temperature','Hydrogen-side stack outlet temperature 1','Hydrogen-side stack outlet temperature 2',
'Seal-water temperature','Pure-water supply pressure']

SELECTED=['TT010002','FT010304','TT010402','TT010302']


def ylabel(j):
    if j==0:return 'Current (A)'
    if j in (1,8,9):return 'Voltage (V)'
    if j in (2,3):return 'Concentration (%)'
    if j in (4,10,11,12,13,47,48,49,50,51,52,53,54):return 'Temperature (°C)'
    if j in (26,27):return 'Liquid level (recorded units)'
    if j in (5,15,22,23,24,25,28,29):return 'Liquid level (mm)'
    if j in (16,17,18,19,20):return 'Flow (m³/h)'
    if j in (7,21):return 'Recorded flow'
    return 'Pressure (MPa)'


def configure():
    mpl.rcParams.update({'font.family':['Liberation Serif','DejaVu Sans','Liberation Sans'],
        'font.size':8.5,'axes.labelsize':8.5,'axes.titlesize':9,'xtick.labelsize':8,'ytick.labelsize':8,
        'legend.fontsize':8.5,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.linewidth':.75,
        'figure.facecolor':'white','savefig.facecolor':'white','axes.formatter.useoffset':False,'path.simplify':False})


def draw(ax,a,j,start=0,end=4846,intervention=None):
    t=a['indices']-a['indices'][0]
    observed,=ax.plot(t,a['truth'][:,j],color='#2677AB',linewidth=.85,label='Filtered observation',zorder=2)
    baseline,=ax.plot(t,a['CTF'][:,j] if intervention is None else intervention[:,j],color='#85858B',linewidth=.85,
                     linestyle=(0,(4,2)),label='Original CTF' if intervention is None else 'PRCTF without equation features',zorder=3)
    proposed,=ax.plot(t,a['Physics'][:,j],color='#F1766C',linewidth=.95,label='PRCTF',zorder=4)
    shown=(t>=start)&(t<=end)
    values=np.concatenate([a['truth'][shown,j],a['Physics'][shown,j],
                          a['CTF'][shown,j] if intervention is None else intervention[shown,j]])
    low,high=values.min(),values.max();span=max(high-low,abs(high)*1e-9,1e-10)
    ax.set_ylim(low-.08*span,high+.12*span);ax.set_xlim(start,end)
    if start==0 and end==4846:ax.set_xticks(np.arange(0,4801,960))
    else:ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
    ax.yaxis.set_major_formatter(ticker.ScalarFormatter(useOffset=False))
    ax.grid(axis='y',color='#E8E2BF',alpha=.55,linewidth=.55);ax.set_axisbelow(True)
    ax.tick_params(direction='out',length=3,width=.65,pad=2)
    ax.set_ylabel(ylabel(j),labelpad=5)
    return [observed,proposed,baseline]


def export(fig,folder,stem,labels=False,pdfpages=None,selected=False):
    qa=HERE/'qa';qa.mkdir(exist_ok=True)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=qa/(stem+'.alignment.json'),
        require_panel_labels=labels,tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    fig.savefig(folder/(stem+'.pdf'))
    if selected:fig.savefig(folder/(stem+'.svg'))
    fig.savefig(folder/(stem+'.png'),dpi=600 if selected else 300)
    if pdfpages is not None:pdfpages.savefig(fig)
    plt.close(fig)


def one_panel(a,j,folder,pages):
    fig,ax=plt.subplots(figsize=(183/25.4,76/25.4))
    fig.subplots_adjust(left=.145,right=.985,top=.72,bottom=.20)
    handles=draw(ax,a,j)
    ax.set_title(TITLES[j],loc='left',pad=8)
    ax.set_xlabel('Time since test start (s)',labelpad=4)
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.55,.985),ncol=3,frameon=False,handlelength=2.8,columnspacing=2)
    export(fig,folder,f'{j+1:02d}_{a["channels"][j]}_full_test',pdfpages=pages,selected=str(a['channels'][j]) in SELECTED)


def detail_window(truth):
    starts=np.arange(96,len(truth)-600+1,24)
    # Predetermined width and observation-only amplitude criterion, not model advantage.
    ranges=np.array([np.ptp(truth[s:s+600]) for s in starts])
    start=int(starts[np.argmax(ranges)])
    return start,start+599


def main():
    configure()
    with np.load(HERE/'all_channel_forecasts.npz') as f:a={k:f[k].copy() for k in f.files}
    with np.load(HERE/'no_computed_features_fused.npz') as f:intervention=f['prediction'].copy()
    allfolder=HERE/'all_channels';allfolder.mkdir(exist_ok=True)
    selectedfolder=HERE/'selected_channels';selectedfolder.mkdir(exist_ok=True)
    records=[]
    with PdfPages(HERE/'all_56_channels_full_test.pdf') as pages:
        for j in range(56):one_panel(a,j,allfolder,pages)
    for channel in SELECTED:
        j=a['channels'].tolist().index(channel);start,end=detail_window(a['truth'][:,j])
        fig,axes=plt.subplots(2,1,figsize=(183/25.4,128/25.4))
        fig.subplots_adjust(left=.145,right=.985,top=.80,bottom=.105,hspace=.62)
        for letter,ax,limits in zip('ab',axes,[(0,4846),(start,end)]):
            handles=draw(ax,a,j,*limits)
            ax.set_title('Full test series' if letter=='a' else f'Observed-change detail: {start}–{end} s',loc='left',pad=7)
            ax.text(0,1,letter,transform=ax.transAxes+ScaledTranslation(-18/72,7/72,fig.dpi_scale_trans),
                    ha='left',va='bottom',fontweight='bold',fontsize=9)
        axes[-1].set_xlabel('Time since test start (s)',labelpad=4)
        fig.suptitle(TITLES[j],y=.99,fontsize=10)
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.55,.945),ncol=3,frameon=False,handlelength=2.8,columnspacing=2)
        export(fig,selectedfolder,channel+'_full_and_detail',labels=True,selected=True)
        records.append(dict(channel=channel,index=j,english_name=TITLES[j],detail_seconds=[start,end],
            detail_selection='maximum observed range within a fixed 600 s interval; starts from 96 s, 24 s grid; no model errors used'))
        with (selectedfolder/(channel+'_source_data.csv')).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.writer(f);w.writerow(['elapsed_s','observation','CTF','PRCTF','PRCTF_gamma_zero','PRCTF_without_computed_features','unit_label'])
            w.writerows(zip(a['indices']-a['indices'][0],a['truth'][:,j],a['CTF'][:,j],a['Physics'][:,j],a['NoEquation'][:,j],intervention[:,j],[ylabel(j)]*4847))
    for suffix,which in [('CTF_comparison',None),('formula_message_intervention',intervention)]:
        fig,axes=plt.subplots(4,1,figsize=(183/25.4,224/25.4),sharex=True)
        fig.subplots_adjust(left=.145,right=.985,top=.905,bottom=.075,hspace=.55)
        for letter,ax,channel in zip('abcd',axes,SELECTED):
            j=a['channels'].tolist().index(channel);handles=draw(ax,a,j,intervention=which)
            ax.set_title(TITLES[j],loc='left',pad=7)
            ax.text(0,1,letter,transform=ax.transAxes+ScaledTranslation(-18/72,7/72,fig.dpi_scale_trans),
                    ha='left',va='bottom',fontweight='bold',fontsize=9)
        axes[-1].set_xlabel('Time since test start (s)',labelpad=4)
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.55,.985),ncol=3,frameon=False,
                   handlelength=2.5,columnspacing=1.3,fontsize=8 if which is not None else 8.5)
        export(fig,selectedfolder,'selected_four_'+suffix,labels=True,selected=True)
    (HERE/'illustration_selection.json').write_text(json.dumps(records,indent=2,ensure_ascii=False)+'\n')
    print('Exported 56 individual/full-test pages, four selected full/detail figures and two selected composite figures.')


if __name__=='__main__':main()
