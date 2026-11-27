#!/usr/bin/env python3
"""All channels, all filtered test points, and unchanged model predictions."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import dates as mdates, ticker, font_manager
from matplotlib.backends.backend_pdf import PdfPages
from filtered_data import OUT, DATA, sha, dump

sys.path.insert(0,str(Path.home()/'.codex/skills/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment


def main():
    meta=json.loads((DATA/'metadata.json').read_text())
    scalers=json.loads((DATA/'scalers.json').read_text())
    protocol=json.loads((OUT/'protocol.json').read_text())
    assert all(sha(p)==h for p,h in protocol['immutable_sources_sha256'].items())
    with np.load(OUT/'complete_test_predictions_seed42.npz') as a:
        full={k:a[k].copy() for k in a.files}
    indices=full['indices'];channels=full['channels'].tolist()
    assert channels==meta['channels'] and len(indices)==4847
    assert np.array_equal(indices,np.arange(19387,24234))
    raw=np.load(DATA/'raw_values.npy')[indices]
    mean,scale=np.asarray(scalers['raw_mean']),np.asarray(scalers['raw_scale'])
    truth=full['truth'].astype(float)
    pred=[full[k].astype(float) for k in ('ctf_prediction','physics_prediction')]
    plot_pred=[p*scale+mean for p in pred]
    bound=4*np.finfo(np.float32).eps*np.maximum(np.abs(truth),1)*scale+2e-4
    assert np.all(np.abs(truth*scale+mean-raw)<=bound)
    for kind,p in zip(('CTF','Physics'),pred):
        with np.load(OUT/'runs'/f'{kind}_seed42/predictions.npz') as saved:
            np.testing.assert_array_equal(p[:4800],saved['prediction'].reshape(-1,56))
    errors=[np.mean((p-truth)**2,axis=0) for p in pred]
    gains=(errors[0]-errors[1])/errors[0]*100
    times=np.load(DATA/'local_times.npy')[indices].astype('datetime64[s]')
    clock=mdates.date2num(times)
    (OUT/'channels').mkdir(exist_ok=True);(OUT/'qa').mkdir(exist_ok=True)
    font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    font_manager.fontManager.addfont(str(font))
    family=font_manager.FontProperties(fname=str(font)).get_name()
    mpl.rcParams.update({'font.family':['Liberation Sans',family],'font.size':10,
        'xtick.labelsize':9,'ytick.labelsize':9,'axes.labelsize':10,'legend.fontsize':10,
        'axes.linewidth':.7,'pdf.fonttype':42,'svg.fonttype':'none',
        'axes.formatter.useoffset':False,'figure.facecolor':'white','savefig.facecolor':'white'})
    rows=[]
    with PdfPages(OUT/'all_channels_full_test_seed42.pdf') as pdf:
        pdf.infodict().update(Title='因果低通数据训练与测试：Original CTF vs PRCTF',
                              Subject='种子42，完整测试段4847点，56通道，无预测平滑。')
        for j,(channel,name) in enumerate(zip(channels,meta['descriptions'])):
            fig,ax=plt.subplots(figsize=(297/25.4,180/25.4))
            fig.subplots_adjust(left=.10,right=.965,top=.76,bottom=.19)
            fig.text(.075,.965,f'{j+1:02d} / 56   {channel}',fontsize=15,fontweight='bold',va='top')
            fig.text(.075,.914,name,fontsize=11,va='top')
            fig.text(.075,.862,f'完整4847点归一化MSE  CTF: {errors[0][j]:.6g}    '
                     f'PRCTF: {errors[1][j]:.6g}    改善: {gains[j]:+.2f}%',fontsize=10,va='top')
            ax.plot(clock,raw[:,j],color='#2677AB',lw=.75,label='低通滤波观测',zorder=2)
            ax.plot(clock,plot_pred[0][:,j],color='#81818A',lw=.8,ls=(0,(4,2)),label='Original CTF',zorder=3)
            ax.plot(clock,plot_pred[1][:,j],color='#E66C62',lw=.8,label='PRCTF',zorder=4)
            for t in range(96,len(indices),96):
                ax.axvline(clock[t],color='#DDDEE1',lw=.45,ls=(0,(2,3)),zorder=0)
            ax.axvspan(clock[4800],clock[-1],facecolor='#F8E4BE',alpha=.6,zorder=0)
            ax.grid(axis='y',color='#ECE7D2',lw=.5);ax.set_axisbelow(True)
            ax.set_xlim(clock[0],clock[-1]);ax.set_xticks(clock[np.linspace(0,4846,7,dtype=int)])
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
            ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=6));ax.margins(y=.08)
            if channel.startswith('TT'):unit='°C'
            elif 'MPa' in name or 'Mpa' in name:unit='MPa'
            elif 'mm' in name:unit='mm'
            elif '%' in name:unit='%'
            elif 'm3/h' in name:unit='m³/h'
            elif channel=='SCRDLFK':unit='A'
            elif channel in ('SCRDYFK','avg','max'):unit='V'
            else:unit='原记录单位'
            ax.set_ylabel(unit,labelpad=7);ax.set_xlabel('北京时间 UTC+8',labelpad=7)
            ax.set_title('完整测试集  2025-03-30 16:25:07—17:45:53  |  4847点',loc='left',pad=10,fontsize=10)
            handles,labels=ax.get_legend_handles_labels()
            fig.legend(handles,labels,loc='upper right',bbox_to_anchor=(.97,.975),ncol=3,frameon=False)
            fig.text(.075,.070,'输入与目标均为因果低通数据（Butterworth二阶，0.05 Hz）；种子42；96→96；预测不平移、不后处理。',fontsize=9)
            fig.text(.075,.031,'细竖线为预测窗口边界；浅黄色尾段为末尾47点。原始数据实验及论文指标未被替换。',fontsize=9)
            fig.canvas.draw()
            stem=f'{j+1:02d}_{channel}'
            require_matplotlib_panel_alignment(fig,json_out=OUT/'qa'/f'{stem}.alignment.json',strict=True)
            pdf.savefig(fig);fig.savefig(OUT/'channels'/f'{stem}.png',dpi=300)
            fig.savefig(OUT/'channels'/f'{stem}.svg');plt.close(fig)
            rows.append(dict(page=j+1,channel=channel,measurement=name,ctf_mse=float(errors[0][j]),
                             prctf_mse=float(errors[1][j]),gain_percent=float(gains[j]),
                             points=4847,png=f'channels/{stem}.png'))
            if (j+1)%8==0 or j==55:print(f'filtered plots {j+1}/56',flush=True)
    with (OUT/'channel_index.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# 因果低通数据训练与测试：全通道索引','',
           '[完整56页PDF](all_channels_full_test_seed42.pdf)','',
           '从原始61通道作二阶Butterworth低通（0.05 Hz），保留56个非恒定通道预测。'
           '训练、验证、测试输入与目标均为本轮低通数据，不是仅替换绘图参考线。'
           'CTF和PRCTF均重新训练，种子42、100%训练段、96→96，通道token解码。','',
           '每页一条完整测试时间轴：2025年3月30日16:25:07—17:45:53，共4847点。'
           '原50个完整测试窗口的指标见[实验结果](RESULTS.md)；本索引按完整4847点计算。','',
           '请用“页码或通道名＋北京时间起止”指定论文展示范围。改善为正表示PRCTF误差降低。','',
           '| 页码 | 通道 | 测量量 | CTF MSE | PRCTF MSE | 改善 | 单图 |',
           '|---|---|---|---:|---:|---:|---|']
    for r in rows:
        lines.append(f"| {r['page']} | {r['channel']} | {r['measurement']} | {r['ctf_mse']:.6g} | "
                     f"{r['prctf_mse']:.6g} | {r['gain_percent']:+.2f}% | [查看]({r['png']}) |")
    (OUT/'INDEX.md').write_text('\n'.join(lines)+'\n')
    dump(OUT/'plot_manifest.json',dict(seed=42,channels=56,points=4847,
         omitted_test_points=0,all_splits_filtered=True,predictions_postprocessed=False,
         first_local_time=str(times[0]),last_local_time=str(times[-1]),
         normalized_full_test_mse=dict(ctf=float(errors[0].mean()),prctf=float(errors[1].mean()))))


if __name__=='__main__':main()
