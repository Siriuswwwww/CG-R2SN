"""项目只读取 e5 与原始特征，全部新结果写入独立目录。"""
import os
import os
from pathlib import Path

ROOT = Path(os.environ.get('CG_ROOT', r'example/project'))
BASE = ROOT/'result/e5'
REFERENCE = BASE/'result_4'
EXTERNAL = BASE/'MCAD_external_result_4'
RAW = (Path(os.environ.get('CG_DATA', 'example/data')) / 'data_clean/MCAD')
CLINICAL = (Path(os.environ.get('CG_DATA', 'example/data')) / 'data_nii/MCAD_info_809_fmriprep_withTIV.xlsx')
DEFAULT_OUT = Path(__file__).resolve().parents[2] / 'CG_results' / 'primary'
OUT = Path(os.environ.get('CG_PROJECT_OUT', DEFAULT_OUT)).resolve()
if OUT.is_relative_to(ROOT) or OUT == DEFAULT_OUT.parent:
    raise ValueError('请使用独立结果目录，避免覆盖旧分析。')
MODEL = OUT/'refit' if os.environ.get('CG_REFIT') == '1' else REFERENCE
PRED = OUT/'01_predictions'
TABLES = OUT/'02_tables'
FIG = OUT/'03_figures'
SHAP_DIR = OUT/'04_SHAP'
TASKS = (('MCI_vs_NC','MCI vs NC','NC','MCI'),
         ('AD_vs_MCI','MCI vs AD','MCI','AD'),
         ('AD_vs_NC','AD vs NC','NC','AD'))
COHORTS = ('Internal','MCAD')
DPI = int(os.environ.get('CG_DPI',300))

def model_file(key, region, root=MODEL):
    folder = root/key if region=='CG' else root/'hippocampus_comparison'/key/'H_paired'
    return folder/'system.joblib'

def save(df,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(path,index=False,encoding='utf-8-sig')
