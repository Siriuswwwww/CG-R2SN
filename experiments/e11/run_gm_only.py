#!/usr/bin/env python3
"""CPU pipeline: exact cohort -> conservative cerebral-GM masks -> unchanged 6mm 01-04.

Default: plan only. Outputs never overwrite original data or old network results.
"""
from pathlib import Path
import argparse,json,os,shutil,subprocess,sys,time,traceback
import numpy as np
import nibabel as nib
from gm_common import (VERSION,sha,write_json,write_csv,select_cohort,atlas_definition,
                       calculate_mask,save_image,anatomy_6mm,qc_figure)

FILES=('feat39_nz.npz','feat39_meta.json','feat39_6mm_nz.npz','feat39_6mm_meta.json','corr_6mm.npy','validate.json')

def check_network(folder):
    for name in FILES:
        if not (folder/name).is_file():raise ValueError('Missing network output '+str(folder/name))
    r=np.load(folder/'corr_6mm.npy',mmap_mode='r',allow_pickle=False)
    with np.load(folder/'feat39_6mm_nz.npz',allow_pickle=False) as z:n=len(z['features'])
    if r.shape!=(n,n) or r.dtype!=np.float32 or (folder/'corr_6mm.npy').stat().st_size!=r.offset+r.nbytes:raise ValueError('Network shape/dtype/length mismatch')
    del r
    json.loads((folder/'validate.json').read_text(encoding='utf-8'))
    return {name:dict(bytes=(folder/name).stat().st_size,mtime_ns=(folder/name).stat().st_mtime_ns) for name in FILES}

def mask_one(item,a,atlas,include,names,definition,make_figure):
    dest=a.mask_root/item['subject'];marker=dest/'extraction.json'
    sig=dict(version=VERSION,input_sha256=sha(item['path']),atlas_sha256=definition['atlas_sha256'],labels_sha256=definition['labels_sha256'],included_ids=include.tolist(),space_confirmed=a.space_confirmed)
    paths=dict(mask=dest/'GM_mask_cerebral_GM_only.nii.gz',selected_labels=dest/'GM_selected_labels.nii.gz',anatomy=dest/'node_gm_anatomy_6mm.csv',anatomy_counts=dest/'node_gm_anatomy_6mm.npz')
    if a.save_extracted:paths['extracted_gm']=dest/(Path(item['subject']).name+'_GM_only.nii.gz')
    if marker.exists():
        old=json.loads(marker.read_text(encoding='utf-8'))
        if old.get('signature')!=sig:raise ValueError('Existing mask signature changed; use a new --mask-root')
        if all(p.is_file() and sha(p)==old.get('hashes',{}).get(k) for k,p in paths.items()):
            print('[MASK RESUME] '+item['subject'],flush=True);return old
        raise ValueError('Existing mask incomplete/changed; preserve it and use a new --mask-root')
    if dest.exists() and any(dest.iterdir()):raise ValueError('Partial mask folder exists; use a new --mask-root or move the partial folder aside')
    ref,gm,labels,keep=calculate_mask(item['path'],atlas,include)
    dest.mkdir(parents=True,exist_ok=True)
    save_image(keep.astype(np.uint8),ref,paths['mask'],np.uint8)
    save_image(np.where(keep,labels,0).astype(np.uint16),ref,paths['selected_labels'],np.uint16)
    if a.save_extracted:save_image(np.where(keep,gm,0).astype(np.float32),ref,paths['extracted_gm'],np.float32)
    nodes=anatomy_6mm(keep,labels,ref.affine,names,paths['anatomy'])
    warnings=[];fraction=float(keep.sum()/(gm!=0).sum())
    if fraction<.15 or fraction>.95:warnings.append('UNUSUAL_RETAINED_FRACTION_REVIEW')
    if np.sum(keep,axis=(1,2))[:keep.shape[0]//2].sum()==0 or np.sum(keep,axis=(1,2))[keep.shape[0]//2:].sum()==0:warnings.append('ONE_IMAGE_HALF_EMPTY_REVIEW')
    qc=dest/'mask_QC.png'
    if make_figure or warnings:qc_figure(ref,gm,keep,qc)
    if sha(item['path'])!=sig['input_sha256']:raise RuntimeError('Input changed during mask extraction')
    report=dict(subject=item['subject'],input=str(item['path']),mask=str(paths['mask']),signature=sig,technical_status='PASS',
        original_nonzero_voxels=int((gm!=0).sum()),GM_selected_voxels=int(keep.sum()),retained_fraction=fraction,nodes_6mm=nodes,
        matrix_estimated_GB=4*nodes*nodes/1e9,warnings=warnings,anatomy_certified=False,space_confirmed=a.space_confirmed,
        selected_label_counts={str(k):int(np.sum(keep&(labels==k))) for k in include if np.any(keep&(labels==k))},
        mask_rule=definition['rule'],hashes={k:sha(p) for k,p in paths.items()},outputs={k:str(p) for k,p in paths.items()},
        qc_image=str(qc) if qc.exists() else '',
        network_input='original mwp1 + individual GM-only mask; do NOT substitute the zeroed extracted image',completed_at=time.strftime('%Y-%m-%d %H:%M:%S'))
    write_json(marker,report)
    print(f'[MASK] {item["subject"]}: {report["original_nonzero_voxels"]:,} -> {report["GM_selected_voxels"]:,} voxels; {nodes:,} nodes; matrix ~{report["matrix_estimated_GB"]:.3f} GB',flush=True)
    return report

def network_one(item,rec,a,engine_hash):
    source=item['path'];mask=Path(rec['mask']);dest=a.output_root/item['subject'];marker=dest/'GM_only_complete.json'
    # A technical PASS is not individual anatomical certification; QC warnings
    # are retained and NEVER silently used to drop subjects from the cohort.
    if rec.get('technical_status')!='PASS' or not mask.is_file():raise ValueError('Missing technically verified GM-only mask')
    if sha(source)!=rec['signature']['input_sha256'] or sha(mask)!=rec['hashes']['mask']:raise ValueError('Source/mask changed since extraction')
    ref=nib.load(str(source));mi=nib.load(str(mask));m=np.asarray(mi.dataobj)
    if mi.shape!=ref.shape or not np.allclose(mi.affine,ref.affine,atol=1e-4,rtol=0) or not np.isin(m,[0,1]).all() or not m.any():raise ValueError('Invalid mask geometry/content')
    sig=dict(input_sha256=sha(source),mask_sha256=sha(mask),engine_sha256=engine_hash,version=VERSION)
    if marker.exists():
        old=json.loads(marker.read_text(encoding='utf-8'))
        if old.get('signature')==sig and check_network(dest)==old.get('outputs'):
            print('[NETWORK RESUME] '+item['subject'],flush=True);return dict(subject=item['subject'],status='COMPLETE_RESUMED')
        raise ValueError('Existing completed output changed; use a new --output-root')
    if any((dest/n).exists() for n in FILES):raise ValueError('Incomplete old outputs exist; preserve them and use a new --output-root or move this subject folder aside')
    nodes=int(rec['nodes_6mm']);need=4*nodes*nodes+156*(int(m.sum())+nodes)+20_000_000
    free=shutil.disk_usage(a.output_root).free
    if free<need+a.reserve_gb*1e9:raise OSError(f'Insufficient space for NEXT subject: need <= {need/1e9:.2f} GB + reserve {a.reserve_gb:.1f} GB, free {free/1e9:.2f} GB')
    dest.mkdir(parents=True,exist_ok=True)
    command=[sys.executable,'-u',str(a.runner),'--input',str(source),'--mask',str(mask),'--output',str(dest)]
    write_json(dest/'GM_only_request.json',dict(signature=sig,command=command,warnings=rec.get('warnings',[])))
    env=os.environ.copy();env['PYTHONIOENCODING']='utf-8'
    for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:env[k]=str(a.threads)
    print('[NETWORK] '+item['subject']+'; log='+str(dest/'run_01_04.log'),flush=True)
    with (dest/'run_01_04.log').open('w',encoding='utf-8') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=env,cwd=str(a.runner.parent),check=True)
    outputs=check_network(dest)
    rr=np.load(dest/'corr_6mm.npy',mmap_mode='r')
    if rr.shape!=(nodes,nodes):raise ValueError('Network node count differs from selected-mask 6mm blocks')
    del rr
    write_json(marker,dict(signature=sig,outputs=outputs,completed_at=time.strftime('%Y-%m-%d %H:%M:%S')))
    return dict(subject=item['subject'],status='COMPLETE',nodes=nodes,matrix_GB=(dest/'corr_6mm.npy').stat().st_size/1e9,output=str(dest))

def main():
    here=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['plan','masks','networks','all'],default='plan')
    p.add_argument('--input-root',type=Path,default=Path('/data5/kzhao/Neuroimage_T1/MCAD/MCAD_T1'))
    p.add_argument('--atlas-dir',type=Path,default=Path('/data1/demo/sMRI/mask'))
    p.add_argument('--subjects-csv',type=Path,default=here/'expected_subjects_808.csv')
    p.add_argument('--exclude-csv',type=Path,default=here/'未匹配网络.csv')
    p.add_argument('--mask-root',type=Path,default=None,help='Default: OUTPUT_ROOT/_GM_masks')
    p.add_argument('--output-root',type=Path,default=Path('/data1/demo/sMRI/result/result2/MCAD'))
    p.add_argument('--runner',type=Path,default=here/'run_6mm.py')
    p.add_argument('--expected-count',type=int,default=808)
    p.add_argument('--limit',type=int,default=0,help='Test only first N AFTER checking the complete authoritative cohort; 0=all')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--reserve-gb',type=float,default=5.)
    p.add_argument('--space-confirmed',action='store_true',help='Inputs and atlas use compatible template space, checked separately; grid resampling is not registration')
    p.add_argument('--save-extracted',action='store_true',help='Additionally write zeroed GM-only image for review; never used as the network input')
    p.add_argument('--qc-images',choices=['first','all'],default='first',help='first=first two subjects per center plus all warnings')
    a=p.parse_args()
    if a.expected_count<=0 or a.limit<0 or a.threads<1 or a.reserve_gb<0:p.error('Invalid numeric argument')
    for k in ['input_root','atlas_dir','subjects_csv','exclude_csv','output_root','runner']:setattr(a,k,getattr(a,k).expanduser().resolve())
    a.mask_root=(a.mask_root or a.output_root/'_GM_masks').expanduser().resolve()
    for source in [a.input_root,a.atlas_dir]:
        for target in [a.output_root,a.mask_root]:
            if target==source or target.is_relative_to(source):raise ValueError('Outputs must be outside source-image and atlas directories')
    if a.output_root==a.mask_root or a.output_root.is_relative_to(a.mask_root):raise ValueError('Network output-root cannot equal or be inside mask-root')
    a.output_root.mkdir(parents=True,exist_ok=True);audit=a.output_root/'_gm_only_audit';audit.mkdir(exist_ok=True)
    items=select_cohort(a.input_root,a.exclude_csv,a.subjects_csv,a.expected_count,audit)
    selected=items[:a.limit] if a.limit else items
    write_csv(audit/'selected_for_this_run.csv',[dict(subject=i['subject'],input=str(i['path'])) for i in selected])
    if a.stage=='plan':
        print(f'[PLAN ONLY] Authoritative cohort={len(items)}; this run={len(selected)}; no masks or networks computed.',flush=True);return 0
    if a.stage in ['masks','all'] and not a.space_confirmed:raise ValueError('Check atlas/CAT template-space compatibility, then add --space-confirmed. This flag does not perform registration.')
    atlas,include,names,definition=atlas_definition(a.atlas_dir)
    write_json(audit/'GM_mask_definition.json',definition)
    if a.stage in ['networks','all']:
        code=[a.runner]+[a.runner.parent/'scripts'/n for n in ['01_features.py','02_pool6mm.py','03_network.py','04_validate.py']]+sorted((a.runner.parent/'brain2net').rglob('*.py'))
        for f in code:
            if not f.is_file():raise FileNotFoundError(f)
        engine_hash=__import__('hashlib').sha256(json.dumps({str(f.relative_to(a.runner.parent)):sha(f) for f in code},sort_keys=True).encode()).hexdigest()
    statuses=[];seen={};start=time.time();errors=0
    for j,item in enumerate(selected,1):
        subject=item['subject'];rec=None
        print(f'[START {j}/{len(selected)}] {subject}',flush=True)
        try:
            if a.stage in ['masks','all']:
                seen[item['group']]=seen.get(item['group'],0)+1
                rec=mask_one(item,a,atlas,include,names,definition,a.qc_images=='all' or seen[item['group']]<=2)
            else:
                rec=json.loads((a.mask_root/subject/'extraction.json').read_text(encoding='utf-8'))
                if rec['signature'].get('included_ids')!=include.tolist() or rec['signature'].get('atlas_sha256')!=definition['atlas_sha256'] or rec['signature'].get('labels_sha256')!=definition['labels_sha256']:raise ValueError('Mask uses a different atlas/selection definition')
            if a.stage in ['networks','all']:status=network_one(item,rec,a,engine_hash)
            else:status=dict(subject=subject,status='MASK_COMPLETE',nodes=rec['nodes_6mm'],GM_voxels=rec['GM_selected_voxels'])
            status['QC_warnings']=';'.join(rec.get('warnings',[]))
        except Exception as e:
            errors+=1;status=dict(subject=subject,status='FAILED',error=str(e))
            print('[FAILED] '+subject+': '+str(e),flush=True)
            with (audit/'errors.log').open('a',encoding='utf-8') as f:f.write('\n'+subject+'\n'+traceback.format_exc())
            # A full disk is global: stop instead of trying all remaining cases.
            if isinstance(e,OSError) and ('Insufficient space' in str(e) or getattr(e,'errno',None)==28):
                statuses.append(status);write_csv(audit/('status_'+a.stage+'.csv'),statuses);return 3
        statuses.append(status);write_csv(audit/('status_'+a.stage+'.csv'),statuses)
    summary=dict(stage=a.stage,authoritative_cohort=len(items),requested_this_run=len(selected),succeeded=len(statuses)-errors,failed=errors,limited_test=bool(a.limit),elapsed_seconds=time.time()-start)
    write_json(audit/('completion_'+a.stage+'.json'),summary)
    print('[DONE] '+json.dumps(summary,ensure_ascii=False),flush=True)
    if errors:print('[ATTENTION] Failed subjects remain in the roster; they were NOT silently excluded. See status/errors.',flush=True)
    return 1 if errors else 0

if __name__=='__main__':
    try:sys.exit(main())
    except Exception as e:print('[FATAL] '+str(e),flush=True);sys.exit(2)
