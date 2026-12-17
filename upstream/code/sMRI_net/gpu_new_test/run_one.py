"""One real case, CUDA stages 01/05/06. No MRI reconstruction is rerun.

--reuse-prepared preserves the old cohort's common-node set while selecting one
subject for testing; without it, --input must contain exactly one completed case.
"""
import copy
import importlib.util
import shutil
import subprocess
from analysis_common import *


def subset_prepared(old_out,source,out,subject,seed):
    old=old_out/STAGES['01']
    if not (old/'DONE.json').is_file():
        raise FileNotFoundError('原统计目录缺少01_prepare/DONE.json')
    m=read_json(old/'manifest.json')
    if str(source)!=m['input_root']:
        raise ValueError('--input应与原manifest中的input_root一致；可不传--input自动读取')
    selected=[r for r in m['subjects'] if subject is None or r['subject']==subject]
    if subject is None:selected=selected[:1]
    if len(selected)!=1:
        raise ValueError('--subject需精确匹配原manifest中的一例，例如AD_S01/mwp11_NC001')
    r=copy.deepcopy(selected[0])
    for name in ['features','matrix','original','validation']:
        if fingerprint(r[name]['path'])!=r[name]:
            raise ValueError(f"原输入已改变：{r[name]['path']}")
    manifest=copy.deepcopy(m)
    manifest.update(version=VERSION,parent_dataset_id=m['dataset_id'],
        dataset_id=digest(dict(parent=m['dataset_id'],subject=r['subject'],version=VERSION)),
        seed=seed,subjects=[r],test_mode='single subject, original full-cohort common nodes retained')
    r['index']=0
    dest,done=stage(out,'01',manifest,dict(seed=seed,reuse_prepared=str(old_out),subject=r['subject']))
    if done:return
    for name in ['common_xyz.npy','common_nodes.csv']:
        shutil.copy2(old/name,dest/name)
    coords=np.load(dest/'common_xyz.npy',allow_pickle=False)
    if coords.shape!=(m['common_nodes'],3):raise ValueError('原共同坐标尺寸无效')
    cache_dir=dest/r['cache'];cache_dir.mkdir(exist_ok=True)
    for name in ['mapping.npy','normalized.npy','standardized.npy','pooled_ijk.npy']:
        source_file=old/r['cache']/name
        shutil.copy2(source_file,cache_dir/name)
    mapping=np.load(cache_dir/'mapping.npy',allow_pickle=False)
    if len(mapping)!=m['common_nodes'] or len(np.unique(mapping))!=len(mapping):
        raise ValueError('原mapping与共同节点数不符')
    matrix=np.load(r['matrix']['path'],mmap_mode='r',allow_pickle=False)
    z=np.load(cache_dir/'normalized.npy',mmap_mode='r',allow_pickle=False)
    ids=np.linspace(0,len(mapping)-1,min(16,len(mapping)),dtype=int)
    actual=np.stack([np.array(matrix[int(mapping[i])],copy=True)[mapping[ids]] for i in ids])
    if not np.allclose(actual,z[ids]@z[ids].T,atol=1e-4,rtol=0):
        raise ValueError('原mapping/特征与矩阵抽查不一致')
    del matrix,z
    json_write(dest/'manifest.json',manifest)
    csv_write(dest/'subject_order.csv',[dict(index=0,subject=r['subject'])])
    csv_write(dest/'excluded_subjects.csv',[],['subject','file','reason'])
    finish(dest,subjects=1,common_nodes=m['common_nodes'],common_edges=m['common_edges'],
           reuse_prepared=str(old_out),subject=r['subject'],preserved_common_nodes=True)
    log(f"单例测试：{r['subject']}；保留原群体全部{m['common_nodes']:,}个共同节点")


def main():
    p=parser(__doc__)
    p.add_argument('--reuse-prepared',type=Path,help='原统计输出根目录，不是01_prepare子目录')
    p.add_argument('--subject',help='复用准备目录时精确选一例；不传则选原manifest第一例')
    args=p.parse_args()
    if args.reuse_prepared:
        args.reuse_prepared=args.reuse_prepared.expanduser().resolve()
        old_m=read_json(args.reuse_prepared/STAGES['01']/'manifest.json')
        if not args.input:args.input=old_m['input_root']
    source,out=roots(args)
    if not args.reuse_prepared:
        if args.subject:
            raise ValueError('不复用准备目录时，请直接将--input指向一个病例的构网结果目录，不使用--subject')
        spec=importlib.util.spec_from_file_location('prepare_module',Path(__file__).with_name('01_prepare.py'))
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        records,_=module.discover(source,out)
        if len(records)!=1:
            raise ValueError(f'单例测试要求恰好1例完整01-04结果，当前发现{len(records)}例；请缩小--input或使用--reuse-prepared')
        steps=['01','05','06']
        log('单例自有节点测试：不是原920例共同节点集；仅验证流程和评估耗时')
    else:
        with OutputLock(out/'.run_all.lock'):
            subset_prepared(args.reuse_prepared,source,out,args.subject,args.seed)
        steps=['05','06']
    env=os.environ.copy();env['PYTHONIOENCODING']='utf-8'
    command=[sys.executable,'-u',str(Path(__file__).with_name('run_all.py')),
        '--input',str(source),'--output',str(out),'--density',str(args.density),
        '--random-graphs',str(args.random_graphs),'--seed',str(args.seed),
        '--block-rows',str(args.block_rows),'--device',args.device,'--gpu-id',str(args.gpu_id),
        '--gpu-batch-sources',str(args.gpu_batch_sources),'--gpu-cache-mb',str(args.gpu_cache_mb),
        '--extra-batch-sources',str(args.extra_batch_sources),'--steps',*steps]
    command.extend(['--progress-seconds',str(args.progress_seconds)])
    return subprocess.run(command,env=env,cwd=Path(__file__).parent).returncode


if __name__=='__main__':run(main)
