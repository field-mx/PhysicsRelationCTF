#!/usr/bin/env python3
"""Run one predeclared filtered-data pair; never change the original project."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from filtered_data import ROOT, OUT, DATA, SOURCE, REFERENCE, load_filtered, sha, dump
import numpy as np
import scipy
import torch
import run_experiment as runner

OPTIONS = dict(beta=.05,gamma=.75,rho=.001,representation='centered',lag_mode='physical')


def status(stage,**kwargs):
    dump(OUT/'run_status.json',dict(stage=stage,updated=time.time(),**kwargs))


def configuration():
    return json.loads((REFERENCE/'config.json').read_text())['config']


def prepare_protocol(device):
    datasets,graph,meta,selection,scalers = load_filtered()
    tracked = [SOURCE,ROOT/'physics.py',ROOT/'relation_model.py',ROOT/'run_experiment.py',
               ROOT.parent/'PhysicsGuidedCTF/model.py',REFERENCE/'graph.json',
               REFERENCE/'predictions.npz',REFERENCE.parent/'CTF_seed42/predictions.npz',
               ROOT/'paper/eaai_draft/manuscript/main_zh.tex',
               ROOT/'paper/eaai_draft/review/section_4_2/section_4_2.tex']
    protocol = dict(seed=42,training_budget=1.,device=device,
                    source=str(SOURCE),source_sha256=meta['source_sha256'],
                    input_and_target='both causal low-pass filtered',filter_settings=meta['filter_settings'],
                    train_val_test='same original chronological boundaries and origins',
                    ctf_config=configuration(),physics_options=OPTIONS,
                    optimizer='Adam',epochs_max=16,learning_rate=1e-4,
                    schedule='6 constant epochs then cosine to .1lr; patience5 after epoch8',
                    selection='lowest validation MSE; checkpoints frozen before final test',
                    training_order=['CTF','Physics'],hyperparameter_search=False,
                    test_primary_points=4800,test_full_display_points=4847,
                    tail='same 96-step forecast; evaluate/display first 47 available targets only',
                    channels=meta['channels'],edges=len(graph['edges']),selection_data=selection,
                    software=dict(python=platform.python_version(),pytorch=torch.__version__,
                                  numpy=np.__version__,scipy=scipy.__version__,cuda_build=torch.version.cuda),
                    immutable_sources_sha256={str(p):sha(p) for p in tracked},
                    experiment_code_sha256={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')})
    path = OUT/'protocol.json'
    if path.exists():
        old = json.loads(path.read_text())
        for key in ('seed','source_sha256','ctf_config','physics_options','epochs_max','learning_rate'):
            assert old[key] == protocol[key],key
        return old
    dump(path,protocol)
    return protocol


def finish_predictions(device):
    datasets,graph,meta,selection,scalers = load_filtered()
    values = np.load(DATA/'values.npy')
    end = meta['split']['test']['end_row_exclusive']
    complete = {}
    for kind in ('CTF','Physics'):
        folder = OUT/'runs'/f'{kind}_seed42'
        with np.load(folder/'predictions.npz') as archive:
            saved = {k:archive[k].copy() for k in archive.files}
        origin = int(saved['origins'][-1,1])+96
        count = end-origin
        assert count == 47
        checkpoint = torch.load(folder/'best.pth',map_location='cpu',weights_only=False)
        model = runner.make_model(kind,checkpoint['config'],graph,scalers,42,
                                  OPTIONS if kind=='Physics' else {}).to(device).eval()
        model.load_state_dict(checkpoint['model'])
        x = torch.from_numpy(values[origin-96:origin].copy())[None].to(device)
        with torch.no_grad():
            tail = model(x,None,None,None).cpu().numpy()[0]
        prediction = np.concatenate([saved['prediction'].reshape(-1,56),tail[:count]])
        truth = np.concatenate([saved['truth'].reshape(-1,56),values[origin:end]])
        np.testing.assert_array_equal(prediction[:4800],saved['prediction'].reshape(-1,56))
        if 'truth' in complete:
            np.testing.assert_array_equal(complete['truth'],truth)
        complete.update(truth=truth,channels=saved['channels'],
                        indices=np.arange(meta['split']['test']['start_row'],end),
                        forecast_origins=np.append(saved['origins'][:,1],origin))
        complete[kind.lower()+'_prediction'] = prediction
        del model
        if device.startswith('cuda'):torch.cuda.empty_cache()
    np.savez_compressed(OUT/'complete_test_predictions_seed42.npz',**complete)


def report():
    rows=[]
    for kind in ('CTF','Physics'):
        folder = OUT/'runs'/f'{kind}_seed42'
        metrics = json.loads((folder/'metrics.json').read_text())
        training = json.loads((folder/'training.json').read_text())
        rows.append(dict(model='Original CTF' if kind=='CTF' else 'PRCTF',seed=42,
                         mse=metrics['mse'],mae=metrics['mae'],best_epoch=training['best_epoch'],
                         epochs_completed=training['epochs_completed'],training_seconds=training['seconds']))
    with (OUT/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary=dict(models=rows,mse_gain_percent=(rows[0]['mse']-rows[1]['mse'])/rows[0]['mse']*100,
                 mae_gain_percent=(rows[0]['mae']-rows[1]['mae'])/rows[0]['mae']*100,
                 metric_scope='50 complete 96-step windows, 4800 points, 56 channels',
                 metric_units='filtered training per-channel standard deviations',
                 limitations='one fixed seed; no superiority or significance guarantee')
    dump(OUT/'summary.json',summary)
    lines=['# 因果低通滤波数据配对实验结果','',
           '从原始观测对61通道作二阶Butterworth低通，截止频率0.05 Hz，因果连续计算；保留56个非恒定通道预测。'
           '两模型训练、验证和测试输入与目标均为本轮低通数据。'
           '种子42，100%训练段，96→96，通道token解码；无调参。','',
           '| 模型 | MSE | MAE | 最佳轮次 | 训练秒数 |','|---|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['model']} | {r['mse']:.8f} | {r['mae']:.8f} | {r['best_epoch']} | {r['training_seconds']:.1f} |")
    lines += ['',f"PRCTF的MSE改善率为{summary['mse_gain_percent']:+.3f}%，MAE改善率为{summary['mae_gain_percent']:+.3f}%；正值表示误差降低。",'',
              '上述指标遵循原50个完整窗口的4800点评价。完整浏览图另补末尾47点，共4847点，图中误差明确标为完整段指标。',
              '这是新的滤波实验，不替换论文中原始数据实验，不将单种子结果表述为稳定优越。',
              '本次预测目标为低通后的信号，不是未经滤波的原始信号。滤波会抑制高频成分，也可能削弱快速真实变化并产生相位延迟。'
              '不使用双向滤波、补造观测或事后左移预测。',
              '不同预处理实验使用各自训练数据标准差，不能用归一化MSE的绝对大小直接证明去噪收益。','',
              '[全通道图册](all_channels_full_test_seed42.pdf) · [通道索引](INDEX.md)']
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--device',default='cuda:1')
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'worker.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.use_deterministic_algorithms(True)
        protocol = prepare_protocol(args.device)
        if args.prepare_only:
            status('prepared',protocol='protocol.json');return
        if args.device.startswith('cuda'):
            torch.zeros(1,device=args.device)
        # Reuse the original trainer unchanged; replace only its data provider
        # within this isolated process. No source file is monkey-edited.
        runner.get_data=load_filtered
        runner.config=lambda channels,lr=1e-4:configuration()
        for kind in ('CTF','Physics'):
            status('training',model=kind,device=args.device)
            runner.train(kind,1.,42,OUT/'runs'/f'{kind}_seed42',args.device,
                         OPTIONS if kind=='Physics' else {},epochs=16,lr=1e-4,sampling='prefix')
        paths=[OUT/'runs'/f'{kind}_seed42' for kind in ('CTF','Physics')]
        dump(OUT/'selection_lock.json',dict(checkpoints={str(p.resolve()):sha(p/'best.pth') for p in paths}))
        status('testing_frozen_checkpoints')
        for folder in paths:runner.test(folder,args.device,OUT/'selection_lock.json')
        finish_predictions(args.device)
        report()
        status('rendering_all_channels')
        subprocess.run([sys.executable,str(Path(__file__).with_name('plot_filtered_results.py'))],check=True)
        status('figure_quality_checks')
        skill=Path.home()/'.codex/skills/nature-figure/scripts'
        pdf=OUT/'all_channels_full_test_seed42.pdf'
        with (OUT/'qa/glyph_audit.json').open('w') as log:
            subprocess.run([sys.executable,str(skill/'audit_pdf_text.py'),str(pdf),'--min-pt','5','--json'],stdout=log,check=True)
        environment=os.environ.copy()
        environment['PYTHONPATH']=str(ROOT/'paper/eaai_draft/figures/_qa_deps')+os.pathsep+environment.get('PYTHONPATH','')
        subprocess.run([sys.executable,str(skill/'audit_figure_collisions.py'),str(pdf),
                        '--json-out',str(OUT/'qa/collision_audit.json')],env=environment,check=True)
        assert all(sha(p)==checksum for p,checksum in protocol['immutable_sources_sha256'].items())
        dump(OUT/'verification.json',dict(passed=True,all_splits_filtered=True,
             primary_points=4800,complete_display_points=4847,channels=56,seed=42,
             original_sources_and_results_unchanged=True,test_used_for_selection=False))
        status('complete',summary='summary.json',figures='all_channels_full_test_seed42.pdf')
        print('COMPLETE',flush=True)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        status('error',error_type=type(exc).__name__,message=str(exc))
        raise
