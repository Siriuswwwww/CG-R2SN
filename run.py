"""从本目录运行 python run.py check。"""
import argparse, os, sys, subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
P=HERE/'pipeline'
ROOT=Path(os.getenv('CG_ROOT','example/project')).resolve()
DATA=Path(os.getenv('CG_DATA','example/data')).resolve()
REF=ROOT/'result/e5/result_4'
EXT=ROOT/'result/e5/MCAD_external_result_4'
CL=DATA/'data_nii/MCAD_info_809_fmriprep_withTIV.xlsx'
tasks=['MCI_vs_NC','AD_vs_MCI','AD_vs_NC']
supp={'e6':'e6/MCAD_误.py','adjusted':'e7/new4.py','overlap':'e7/误分类重合.py','separate':'e7/误分类不重叠箱型图.py','groups':'e7/误分类2.py'}
steps='predict demographics heatmap paired_auc ablation mmse shap verify misclassification train all'.split()
def main():
 a=argparse.ArgumentParser(description=__doc__)
 a.add_argument('action',choices=['check','paper','test',*steps,*supp],nargs='?',default='check')
 a.add_argument('--output',type=Path,default=HERE.parent/'CG_results')
 a.add_argument('--paired',type=Path,help='E6 三个任务预测文件夹的共同父目录')
 a.add_argument('--fresh-shap',action='store_true')
 a.add_argument('--dry-run',action='store_true')
 opt=a.parse_args()
 out=opt.output.resolve()
 if any(out.is_relative_to(x) for x in [HERE,ROOT,DATA]):a.error('输出目录必须与源码和数据目录分开')
 pair=(opt.paired or (out/'e6' if (out/'e6').is_dir() else ROOT/'result/e6/result2_误分类')).resolve()
 env=dict(os.environ,CG_ROOT=str(ROOT),CG_DATA=str(DATA),MPLBACKEND='Agg',CG_INTERNAL_EXCEL=str(DATA/'data_nii/特征汇总.xlsx'),CG_INTERNAL_ROOT=str(DATA/'data_clean/R2SN'),CG_MCAD_ROOT=str(DATA/'data_clean/MCAD'),CG_MCAD_EXCEL=str(CL),CG_CLINICAL_FILE=str(CL),CG_PRED_ROOT=str(pair),CG_SAVE_ROOT=str(out/'e6'),CG_OUT=str(out/opt.action))
 def call(script,*args):
  cmd=[sys.executable,'-B','-X','utf8',str(script),*args]
  print(subprocess.list2cmdline(cmd),flush=True)
  if not opt.dry_run:subprocess.run(cmd,cwd=script.parent,env=env,check=True)
 if opt.action=='check':
  paths=[REF/'global_patient_split.csv',EXT,CL,DATA/'data_nii/特征汇总.xlsx',DATA/'data_clean/R2SN',DATA/'data_clean/MCAD',ROOT/'code/sMRI_net/画图/node_three_row_assets']
  for task in tasks:paths.extend([REF/task/'system.joblib',REF/'hippocampus_comparison'/task/'H_paired/system.joblib',pair/task/'全部配对预测.csv'])
  for f in paths:print('OK' if f.exists() else 'MISSING',f)
  return int(not all(f.exists() for f in paths))
 if opt.action=='test':call(HERE/'test_synthetic.py')
 elif opt.action in supp:
  if opt.action!='e6' and not opt.dry_run and any(not (pair/t/'全部配对预测.csv').is_file() for t in tasks):a.error('缺少 E6 配对预测，请指定 --paired 或运行 e6')
  call(HERE/'experiments'/supp[opt.action])
 else:
  for step in ('predict demographics heatmap paired_auc ablation mmse shap'.split() if opt.action=='paper' else [opt.action]):
   args=['--step',step,'--output',str(out/'primary')]
   if opt.fresh_shap and step in ('all','shap'):args.append('--recompute-shap')
   call(P/'main.py',*args)
if __name__=='__main__':sys.exit(main())

