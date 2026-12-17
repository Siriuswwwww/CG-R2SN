#!/usr/bin/env python3
"""Run unchanged 6mm steps 01-04 with original mwp1 + individual cerebral-GM mask."""
from __future__ import annotations
import argparse,csv,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
import nibabel as nib
import numpy as np

EXPECTED=('feat39_nz.npz','feat39_meta.json','feat39_6mm_nz.npz',
          'feat39_6mm_meta.json','corr_6mm.npy','validate.json')


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()


def save(path,value):
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(temp,path)


def write_table(path,rows):
    temp=path.with_name(path.name+'.tmp')
    keys=list(dict.fromkeys(k for r in rows for k in r)) or ['subject','status']
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    os.replace(temp,path)


def target_subjects(path):
    with path.open('r',encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    if not rows or 'subject' not in rows[0]:raise ValueError('Target CSV must contain a subject column')
    values={str(r['subject']).strip().replace('\\','/') for r in rows if str(r.get('subject','')).strip()}
    if len(values)!=808 or len(values)!=len(rows):
        raise ValueError(f'Target CSV must contain exactly 808 unique subjects; found rows={len(rows)}, unique={len(values)}')
    return values


def checked_outputs(out):
    for name in EXPECTED:
        if not (out/name).is_file():raise ValueError('Missing output: '+name)
    r=np.load(out/'corr_6mm.npy',mmap_mode='r',allow_pickle=False)
    with np.load(out/'feat39_6mm_nz.npz',allow_pickle=False) as d:
        n=len(d['features'])
    if r.shape!=(n,n) or r.dtype!=np.float32:raise ValueError('Matrix/pooled feature size or dtype mismatch')
    if (out/'corr_6mm.npy').stat().st_size!=r.offset+r.nbytes:raise ValueError('Matrix file length mismatch')
    json.loads((out/'validate.json').read_text(encoding='utf-8'))
    return {name:dict(bytes=(out/name).stat().st_size,mtime_ns=(out/name).stat().st_mtime_ns) for name in EXPECTED}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mask-root',type=Path,default=Path('/data1/demo/sMRI/result/result2/MCAD/masks'))
    p.add_argument('--input-root',type=Path,default=Path('/data5/kzhao/Neuroimage_T1/MCAD/MCAD_T1'))
    p.add_argument('--output-root',type=Path,default=Path('/data1/demo/sMRI/result/result2/MCAD/networks_6mm'))
    p.add_argument('--subjects-csv',type=Path,default=Path(__file__).resolve().parent/'subjects_808.csv')
    p.add_argument('--runner',type=Path,default=Path(__file__).resolve().parent/'run_6mm.py')
    p.add_argument('--include-review',action='store_true',help='Explicitly include REVIEW_REQUIRED cases after review')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--limit',type=int,default=0,help='0=all eligible, 1=first eligible case')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--reserve-gb',type=float,default=5.)
    a=p.parse_args()
    for k in ('mask_root','input_root','output_root','runner'):setattr(a,k,getattr(a,k).expanduser().resolve())
    if a.limit<0 or a.threads<1 or a.reserve_gb<0:p.error('Invalid numeric option')
    if not a.subjects_csv.is_file():raise FileNotFoundError(a.subjects_csv)
    cohort=target_subjects(a.subjects_csv)
    summary=a.mask_root/'_cerebrum_qc'/'processing_summary.csv'
    with summary.open(encoding='utf-8-sig',newline='') as f:source=list(csv.DictReader(f))
    source_ids={r.get('subject','') for r in source}
    if source_ids!=cohort:
        missing=sorted(cohort-source_ids);extra=sorted(source_ids-cohort)
        raise ValueError(f'Mask report must contain exactly the frozen 808 IDs; missing={len(missing)} {missing[:8]}, extra={len(extra)} {extra[:8]}')
    eligible=[];skipped=[];seen=set()
    for r in source:
        subject=r['subject'];parts=subject.split('/')
        if len(parts)!=2 or parts[0] not in [f'AD_S0{i}' for i in range(1,8)] or parts[1] in ('','.','..'):
            raise ValueError('Unexpected subject identity: '+subject)
        if subject in seen:raise ValueError('Duplicate summary subject: '+subject)
        seen.add(subject)
        allowed=r.get('qc_status')=='AUTO_CHECK_PASS' or (a.include_review and r.get('qc_status')=='REVIEW_REQUIRED')
        if r.get('technical_status')!='PASS' or not allowed:
            skipped.append(dict(subject=subject,status=r.get('qc_status','UNKNOWN')))
            if not a.dry_run:
                raise ValueError(f'{subject} is not eligible for network construction (technical={r.get("technical_status")}, QC={r.get("qc_status")}). Review the mask audit before proceeding.')
            continue
        group,name=parts
        candidates=[a.input_root/group/'mri'/(name+ext) for ext in ('.nii','.nii.gz')]
        found=[f for f in candidates if f.is_file()]
        if len(found)!=1:raise ValueError('Expected exactly one original input: '+subject)
        mask=a.mask_root/group/name/'GM_mask_cerebral_gm.nii.gz'
        if not mask.is_file():raise FileNotFoundError(mask)
        if r.get('input') and found[0].resolve()!=Path(r['input']).resolve():
            raise ValueError('Summary source differs from requested input root: '+subject)
        if r.get('mask') and mask.resolve()!=Path(r['mask']).resolve():raise ValueError('Summary mask differs: '+subject)
        eligible.append(dict(subject=subject,input=found[0],mask=mask,out=a.output_root/group/name))
    if not a.runner.is_file():raise FileNotFoundError(a.runner)
    scripts=a.runner.parent/'scripts'
    for name in ('01_features.py','02_pool6mm.py','03_network.py','04_validate.py'):
        if not (scripts/name).is_file():raise FileNotFoundError(scripts/name)
    if a.limit:eligible=eligible[:a.limit]
    a.output_root.mkdir(parents=True,exist_ok=True)
    audit=a.output_root/'_batch';audit.mkdir(exist_ok=True)
    write_table(audit/'skipped.csv',skipped)
    write_table(audit/'plan.csv',[dict(subject=i['subject'],input=str(i['input']),mask=str(i['mask']),output=str(i['out'])) for i in eligible])
    print(f'[PLAN] frozen cohort=808; selected={len(eligible)}, skipped={len(skipped)}, include_review={a.include_review}',flush=True)
    print(f'[OUTPUT] {a.output_root}',flush=True)
    if a.dry_run:
        print(f'[DRY RUN] No network computed. Plan: {audit / "plan.csv"}',flush=True);return 0
    if not eligible:raise ValueError('No eligible subjects')
    # Include package sources as well as scripts in the reproducibility signature.
    code=[a.runner]+sorted(scripts.glob('*.py'))+sorted((a.runner.parent/'brain2net').rglob('*.py'))
    code_hash=hashlib.sha256(json.dumps({str(f.relative_to(a.runner.parent)):sha(f) for f in code},sort_keys=True).encode()).hexdigest()
    rows=[]; failed=0;start=time.time()
    env=os.environ.copy();env['PYTHONIOENCODING']='utf-8'
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):env[key]=str(a.threads)
    for j,item in enumerate(eligible,1):
        name=item['subject'];out=item['out'];marker=out/'batch_complete.json'
        rec=dict(subject=name,input=str(item['input']),mask=str(item['mask']),output=str(out))
        print(f'[START {j}/{len(eligible)}] {name}',flush=True)
        try:
            ref=nib.load(str(item['input']));mi=nib.load(str(item['mask']))
            if len(ref.shape)!=3 or mi.shape!=ref.shape or not np.allclose(mi.affine,ref.affine,atol=1e-4,rtol=0):
                raise ValueError('Input/mask grid mismatch')
            if not np.allclose(nib.affines.voxel_sizes(ref.affine),(1,1,1),atol=1e-4,rtol=0):
                raise ValueError('Existing 6mm runner requires 1mm inputs')
            mask=np.asarray(mi.dataobj)
            if not np.isin(mask,[0,1]).all() or not mask.any():raise ValueError('Nonbinary or empty mask')
            sig=dict(input_sha256=sha(item['input']),mask_sha256=sha(item['mask']),code_sha256=code_hash)
            if marker.is_file():
                old=json.loads(marker.read_text(encoding='utf-8'))
                if old.get('signature')==sig and checked_outputs(out)==old.get('outputs'):
                    rec['status']='RESUMED_COMPLETE';rows.append(rec)
                    print(f'[SKIP COMPLETE {j}/{len(eligible)}] {name}',flush=True)
                    write_table(audit/'status.csv',rows);continue
                raise ValueError('Existing completion signature/output changed; use a new output directory')
            if any((out/n).exists() for n in EXPECTED):
                raise ValueError('Partial/pre-existing output: original runner refuses overwrite. Preserve it and use a new output-root for retries')
            coords=np.column_stack(np.nonzero(mask));block=coords//6
            dims=(np.array(ref.shape)+5)//6
            codes=np.ravel_multi_index(block.T,tuple(dims));nodes=len(np.unique(codes));voxels=len(coords)
            del coords,block,codes,mask
            # Conservative raw-array bound; NPZ compression normally reduces feature storage.
            need=4*nodes*nodes+156*(voxels+nodes)+10_000_000
            free=shutil.disk_usage(a.output_root).free
            if free<need+a.reserve_gb*1e9:
                rec.update(status='STOPPED_LOW_DISK',error=f'free={free/1e9:.2f} GB, next estimate={need/1e9:.2f} GB, reserve={a.reserve_gb:.2f} GB')
                rows.append(rec);write_table(audit/'status.csv',rows)
                print('[STOP] '+rec['error'],flush=True);return 3
            out.mkdir(parents=True,exist_ok=True)
            log=out/'run_01_04.log';rec['log']=str(log)
            print(f'[RUN] nodes_estimate={nodes:,}; weighted_matrix={4*nodes*nodes/1e9:.3f} GB; log={log}',flush=True)
            command=[sys.executable,'-u',str(a.runner),'--input',str(item['input']),
                     '--mask',str(item['mask']),'--output',str(out)]
            save(out/'batch_request.json',dict(signature=sig,command=command))
            with log.open('w',encoding='utf-8') as f:
                result=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,env=env,cwd=str(a.runner.parent))
            if result.returncode:raise RuntimeError(f'01-04 exit code {result.returncode}; see {log}')
            outputs=checked_outputs(out)
            save(marker,dict(signature=sig,outputs=outputs,completed_at=time.strftime('%Y-%m-%d %H:%M:%S')))
            rec.update(status='COMPLETE',nodes=nodes,matrix_gb=(out/'corr_6mm.npy').stat().st_size/1e9)
            print(f'[OK {j}/{len(eligible)}] {name}; matrix={rec["matrix_gb"]:.3f} GB',flush=True)
        except Exception as e:
            failed+=1;rec.update(status='FAIL',error=str(e));print(f'[FAIL {j}/{len(eligible)}] {name}: {e}',flush=True)
        rows.append(rec);write_table(audit/'status.csv',rows)
    print(f'[DONE] complete={sum(r["status"]=="COMPLETE" for r in rows)}, resumed={sum(r["status"]=="RESUMED_COMPLETE" for r in rows)}, failed={failed}, seconds={time.time()-start:.1f}',flush=True)
    return 1 if failed else 0


if __name__=='__main__':
    try:sys.exit(main())
    except Exception as e:print(f'[FATAL] {e}',flush=True);sys.exit(2)
