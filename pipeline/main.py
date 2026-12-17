"""CG_R2SN 主入口。直接运行完成两个队列的全部常规分析。"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
STEPS=('predict','demographics','heatmap','misclassification','paired_auc','ablation','mmse','shap','verify')

def call(name,*args):
    print(f'\n===== {name} {" ".join(args)} =====',flush=True)
    subprocess.run([sys.executable,'-B','-X','utf8','-u',str(HERE/(name+'.py')),*args],
                   check=True,cwd=HERE)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--step',choices=('all','train',*STEPS),default='all',
                        help='单独运行某一阶段。依赖预测表的阶段会先生成缺失的预测表。')
    parser.add_argument('--output',type=Path,help='另设独立输出目录')
    parser.add_argument('--dpi',type=int,default=300)
    parser.add_argument('--retrain',action='store_true',help='原逻辑重新拟合并校验，结果写入独立目录')
    parser.add_argument('--recompute-shap',action='store_true',help='按人重新计算 SHAP，支持断点续算')
    parser.add_argument('--permutations',type=int,default=30)
    parser.add_argument('--cohort',choices=['Internal','MCAD','both'],default='both',help='仅在 --step shap 下分队列运行')
    args=parser.parse_args()
    if args.dpi<50 or args.permutations<1:
        parser.error('DPI 至少为 50，置换预算必须为正')
    if args.cohort!='both' and args.step!='shap':
        parser.error('--cohort 请配合 --step shap 使用')
    if args.permutations!=30 and not args.recompute_shap:
        parser.error('调整置换预算请加入 --recompute-shap')
    if (args.retrain or args.step=='train') and args.step not in ('all','train','predict'):
        parser.error('重训请使用 --step train 或 --retrain')
    if args.recompute_shap and args.step not in ('all','shap','verify'):
        parser.error('SHAP 重算适用于全部流程或 SHAP 步骤')
    from config import DEFAULT_OUT as default
    dest=(args.output or default).resolve()
    refit=args.retrain or args.step=='train'
    if refit:
        dest=dest/'reproduction'
    os.environ.update(CG_PROJECT_OUT=str(dest),CG_DPI=str(args.dpi),CG_REFIT=str(int(refit)))
    from config import COHORTS,TASKS
    OUT=dest
    PRED=OUT/'01_predictions'
    if OUT.is_relative_to(HERE):
        parser.error('输出路径请与源代码目录分开')
    print('Results',OUT,flush=True)
    start=time.monotonic()
    if refit:
        call('train')
    steps=STEPS if args.step=='all' else (() if args.step=='train' else (args.step,))
    if args.step in ('paired_auc','ablation','mmse','misclassification') and (
        not all((PRED/cohort/key/'paired.csv').exists() for cohort in COHORTS for key,*_ in TASKS)
        or not all((PRED/'Train'/key/'oof.csv').exists() for key,*_ in TASKS)):
        call('predict')
    for step in steps:
        if step=='heatmap':
            call('plot_radiomics_heatmap')
        elif step=='shap':
            for name in COHORTS:
                if args.cohort in ('both',name):
                    flags=['--dpi',str(args.dpi)]
                    if args.recompute_shap:
                        flags.extend(['--recompute','--permutations',str(args.permutations)])
                    if name=='MCAD':
                        flags.append('--raw-mcad')
                    call('shap_analysis',name,*flags)
        elif step=='verify':
            call('verify',str(args.permutations if args.recompute_shap else 0))
        else:
            call(step)
    print(f'完成，耗时 {time.monotonic()-start:.1f} 秒。结果目录 {OUT}',flush=True)

if __name__=='__main__':
    main()
