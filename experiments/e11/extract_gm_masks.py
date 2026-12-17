#!/usr/bin/env python3
"""Extract CAT-space cerebral GM, exclude unmatched subjects, and keep an auditable manifest.

CPU only. Dependencies: numpy scipy nibabel matplotlib. No input files are changed.
Atlas resampling changes grids, NOT anatomical registration.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback
import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to
from scipy.ndimage import distance_transform_edt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

VERSION = '2.0-cerebral-gray-only'
MATCHING_VERSION = '3-exact-subject-allowlist'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024), b''): h.update(b)
    return h.hexdigest()


def atomic_json(path, value):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(tmp,path)


def table(path, rows):
    keys=list(dict.fromkeys(k for row in rows for k in row)) or ['subject','status']
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
    os.replace(tmp,path)


def stem(s):
    s=s.removesuffix('.gz').removesuffix('.nii')
    return s


def identity(value):
    text=str(value).strip().strip('"\'').replace('\\','/')
    groups=re.findall(r'(?i)(?<![A-Za-z0-9])AD_S0[1-7](?!\d)',text)
    group=groups[-1].upper() if groups else None
    name=stem(text.rstrip('/').split('/')[-1]).lower()
    aliases={name}
    if name.startswith('mwp1'): aliases.add(name[4:])
    # Terminal clinical identifier is accepted only if it resolves uniquely.
    m=re.search(r'(?:^|_)((?:nc|mci|mc|ad)\d+)$',name)
    if m: aliases.add(m.group(1))
    return group,aliases


def exclusion_rows(path):
    raw=path.read_bytes()
    for encoding in ('utf-8-sig','gb18030'):
        try: text=raw.decode(encoding); break
        except UnicodeDecodeError: continue
    else: raise ValueError('Cannot decode exclusion CSV as UTF-8 or GB18030')
    try: dialect=csv.Sniffer().sniff(text[:16384],delimiters=',;\t')
    except csv.Error: dialect=csv.excel
    reader=csv.DictReader(io.StringIO(text),dialect=dialect)
    fields={str(k).strip().lower():k for k in (reader.fieldnames or [])}
    if 'subject' not in fields: raise ValueError('Exclusion CSV must contain a subject column')
    return list(dict.fromkeys(str(r.get(fields['subject'],'')).strip() for r in reader
                              if str(r.get(fields['subject'],'')).strip()))


def read_target_subjects(path):
    """Read the frozen 808-person cohort; keys must be AD_S0x/mwp1_* stems."""
    raw=path.read_bytes()
    for encoding in ('utf-8-sig','gb18030'):
        try: text=raw.decode(encoding); break
        except UnicodeDecodeError: continue
    else: raise ValueError('Cannot decode target-subject CSV as UTF-8 or GB18030')
    try: dialect=csv.Sniffer().sniff(text[:16384],delimiters=',;\t')
    except csv.Error: dialect=csv.excel
    reader=csv.DictReader(io.StringIO(text),dialect=dialect)
    fields={str(k).strip().lower():k for k in (reader.fieldnames or [])}
    if 'subject' not in fields: raise ValueError('Target CSV must contain a subject column')
    values=[]
    for row in reader:
        value=str(row.get(fields['subject'],'')).strip().replace('\\','/')
        if not value: continue
        parts=value.split('/')
        if len(parts)!=2 or not re.fullmatch(r'AD_S0[1-7]',parts[0],re.I):
            raise ValueError('Target subject must be AD_S0x/filename_stem: '+value)
        if not parts[1].lower().startswith('mwp1'):
            raise ValueError('Target filename must retain the full mwp1 stem: '+value)
        values.append(parts[0].upper()+'/'+parts[1])
    if len(values)!=len(set(values)): raise ValueError('Duplicate target subject in CSV')
    if len(values)!=808: raise ValueError(f'Target list must contain exactly 808 unique subjects; found {len(values)}')
    return set(values)


def find_exclusion_matches(value, items):
    """Never let a weak clinical-ID alias override a complete filename match."""
    group,_=identity(value)
    name=stem(str(value).strip().strip('"\'').replace('\\','/').rstrip('/').split('/')[-1]).lower()
    candidates=[i for i in items if group is None or i['group']==group]
    exact=[i for i in candidates if stem(i['path'].name).lower()==name]
    if exact: return exact,'EXACT_FILENAME'
    # A supplied mwp filename contains identity details: do not discard them.
    if name.startswith('mwp1'): return [],'EXACT_FILENAME_NOT_FOUND'
    raw=[i for i in candidates if stem(i['path'].name).lower().removeprefix('mwp1')==name]
    if raw: return raw,'FULL_NAME_WITHOUT_MWP1_PREFIX'
    # Only a genuinely bare clinical ID may use terminal-ID matching.
    if re.fullmatch(r'(?:nc|mci|mc|ad)\d+',name):
        return [i for i in candidates if name in i['aliases']],'BARE_CLINICAL_ID'
    return [],'NO_MATCH'


def inventory(args, audit):
    items=[]; missing=[]
    for x in range(1,8):
        group=f'AD_S0{x}'; folder=args.input_root/group/'mri'
        if not folder.is_dir(): missing.append(str(folder)); continue
        files=sorted(p for p in folder.iterdir() if p.is_file() and
                     p.name.startswith('mwp1') and p.name.endswith(('.nii','.nii.gz')))
        if not files: missing.append(str(folder)+' [no mwp1]')
        for path in files:
            _,aliases=identity(path.name)
            items.append(dict(subject=group+'/'+stem(path.name),group=group,path=path,aliases=aliases))
    if missing: raise ValueError('Missing/empty expected folders: '+ '; '.join(missing))
    if not items: raise ValueError('No mwp1 inputs found')
    names=[i['subject'] for i in items]
    if len(set(names))!=len(names): raise ValueError('Duplicate subject stem (.nii and .nii.gz?): '+str(names))
    target=read_target_subjects(args.subjects_csv)
    available=set(names)
    missing=sorted(target-available)
    if missing:
        table(audit/'missing_target_subjects.csv',[dict(subject=s,status='MISSING_INPUT') for s in missing])
    matches=[]; matched_exclusions=set(); errors=[]
    if args.exclude_csv:
        for value in exclusion_rows(args.exclude_csv):
            found,method=find_exclusion_matches(value,items)
            if len(found)>1:
                errors.append(value+' -> '+', '.join(i['subject'] for i in found))
                matches.append(dict(csv_subject=value,status='AMBIGUOUS',matched_subject='',match_method=method))
            elif found:
                matched_exclusions.add(found[0]['subject'])
                matches.append(dict(csv_subject=value,status='MATCHED',matched_subject=found[0]['subject'],match_method=method))
            else: matches.append(dict(csv_subject=value,status='NOT_FOUND',matched_subject='',match_method=method))
        table(audit/'exclusion_matching.csv',matches)
        overlap=sorted(target & matched_exclusions)
        print(f'[EXCLUSIONS] rows={len(matches)}, matched={len(matched_exclusions)}, target_overlap={len(overlap)}, ambiguous={len(errors)}',flush=True)
        if errors: raise ValueError('Ambiguous exclusions; use center plus complete filename: '+'; '.join(errors))
        if overlap: raise ValueError('Some subjects in the frozen 808 list also appear in the exclusion list: '+', '.join(overlap[:20]))
    if missing:
        raise ValueError(f'{len(missing)} of the frozen 808 subjects are missing from input folders; see {audit / "missing_target_subjects.csv"}. No subjects processed.')
    for i in items:
        i['target']=i['subject'] in target
        i['excluded']=i['subject'] in matched_exclusions
    table(audit/'input_inventory.csv',[dict(subject=i['subject'],input=str(i['path']),
            action='PROCESS' if i['target'] else 'OUTSIDE_FROZEN_808_COHORT') for i in items])
    return items


def save_image(data, ref, path, dtype):
    h=ref.header.copy(); h.set_data_dtype(dtype); h.set_slope_inter(1,0)
    image=nib.Nifti1Image(data.astype(dtype),ref.affine,h)
    q,qc=ref.get_qform(coded=True); s,sc=ref.get_sform(coded=True)
    if qc: image.set_qform(q,int(qc))
    if sc: image.set_sform(s,int(sc))
    tmp=path.with_name(path.name.replace('.nii.gz','.tmp.nii.gz'))
    nib.save(image,str(tmp)); os.replace(tmp,path)
    check=nib.load(str(path))
    if check.shape!=ref.shape or not np.allclose(check.affine,ref.affine,atol=1e-5,rtol=0):
        raise RuntimeError('Saved image geometry mismatch')
    if not np.array_equal(np.asarray(check.dataobj),data.astype(dtype)):
        raise RuntimeError('Saved image voxel verification failed')


def qc_plot(gm, keep, noncerebral, other_excluded, unknown, ref, path):
    imgs=[nib.as_closest_canonical(nib.Nifti1Image(x.astype(np.float32),ref.affine))
          for x in (gm,keep,noncerebral,other_excluded,unknown)]
    a,k,e,o,u=[np.asarray(i.dataobj) for i in imgs]; k=k>0; e=e>0; o=o>0; u=u>0
    aff=imgs[0].affine; sizes=nib.affines.voxel_sizes(aff)
    vmax=max(float(np.percentile(a[a>0],99)),1e-6)
    fig,axes=plt.subplots(3,6,figsize=(15,9))
    for row,(axis,cuts) in enumerate(((2,[-60,-45,-30,-15,0,20]),
                                    (1,[-90,-70,-50,-30,-10,20]),
                                    (0,[-50,-30,-10,10,30,50]))):
        dims=[j for j in range(3) if j!=axis]; aspect=sizes[dims[1]]/sizes[dims[0]]
        for col,mm in enumerate(cuts):
            ax=axes[row,col]; coord=np.zeros(3); coord[axis]=mm
            idx=round(nib.affines.apply_affine(np.linalg.inv(aff),coord)[axis])
            if 0<=idx<a.shape[axis]:
                sl=lambda x:np.take(x,idx,axis=axis).T
                ax.imshow(sl(a),origin='lower',cmap='gray',vmin=0,vmax=vmax,aspect=aspect)
                for mask,color in ((e & (a>0),'#E59B37'),(o & (a>0),'#4779A8'),
                                   (u & (a>0),'#BC43BE')):
                    z=sl(mask); ax.imshow(np.ma.masked_where(~z,z),origin='lower',
                        cmap=ListedColormap([color]),alpha=.55,aspect=aspect)
                z=sl(k)
                if z.any() and not z.all(): ax.contour(z,[.5],colors=['#00CED1'],linewidths=.4)
            ax.set_title(f'{"xyz"[axis]}={mm} mm'); ax.axis('off')
    fig.suptitle('Cerebral GM QC | cyan: retained GM; orange: cerebellum/brainstem; blue: other non-GM; purple: unlabelled\n'
                 'Atlas support is conservative; unlabelled voxels can include valid cerebral tissue.')
    fig.tight_layout(rect=(0,0,1,.93)); fig.savefig(path,dpi=130); plt.close(fig)


def process(item, args, atlas, include, exclude, noncerebral_ids, names, signature, audit):
    src=item['path']; dest=args.output_root/item['group']/stem(src.name)
    report_path=dest/'extraction.json'
    source_hash=sha(src)
    sig=dict(signature,input_sha256=source_hash)
    expected={'mask':dest/'GM_mask_cerebral_gm.nii.gz',
              'gm':dest/(stem(src.name)+'_cerebrum.nii.gz')}
    if report_path.exists() and not args.overwrite:
        old=json.loads(report_path.read_text(encoding='utf-8'))
        if old.get('signature')==sig and old.get('technical_status')=='PASS' and all(
            p.is_file() and sha(p)==old.get('output_hashes',{}).get(k) for k,p in expected.items()):
            return old,True
        raise RuntimeError('Existing outputs incomplete or signature changed; use a NEW output root or --overwrite')
    ref=nib.load(str(src)); gm=np.asarray(ref.dataobj,dtype=np.float32)
    if gm.ndim!=3 or not np.isfinite(gm).all() or (gm<0).any() or not (gm>0).any():
        raise ValueError('Expected nonempty, finite, nonnegative 3D mwp1')
    if not np.isfinite(ref.affine).all() or abs(np.linalg.det(ref.affine[:3,:3]))<1e-8:
        raise ValueError('Invalid affine')
    q,qc=ref.get_qform(coded=True); s,sc=ref.get_sform(coded=True)
    if qc and sc and not np.allclose(q,s,atol=.01,rtol=0):
        raise ValueError('qform and sform disagree; spatial interpretation needs correction')
    if not qc and not sc: raise ValueError('No coded NIfTI spatial transform')
    labels=np.rint(np.asarray(resample_from_to(atlas,(ref.shape,ref.affine),order=0).dataobj)).astype(np.int16)
    positive=gm!=0; support=np.isin(labels,include); forbidden=np.isin(labels,noncerebral_ids)
    excluded_other=~support & ~forbidden & (labels!=0)
    keep=positive & support; unknown=labels==0
    if not keep.any(): raise ValueError('No cerebral voxels remain; check atlas space and field of view')
    if (keep & forbidden).any(): raise RuntimeError('Excluded label leakage')
    gm_out=np.where(keep,gm,0)
    total=int(positive.sum()); count=int(keep.sum()); mass=float(gm.sum(dtype=np.float64))
    retained_fraction=count/total; unknown_mass=float(gm[unknown].sum(dtype=np.float64)/mass)
    warnings=[]
    description=bytes(ref.header['descrip']).decode(errors='replace').lower()
    if 'cat' not in description or 'gm' not in description:
        warnings.append('CAT_GM_HEADER_DESCRIPTION_UNCONFIRMED')
    if not np.allclose(nib.affines.voxel_sizes(ref.affine),(1,1,1),atol=1e-4,rtol=0):
        warnings.append('NOT_1MM_INPUT_FOR_EXISTING_6MM_BLOCK_PIPELINE')
    if not args.min_retained<=retained_fraction<=args.max_retained:
        warnings.append('RETAINED_FRACTION_OUTSIDE_SCREENING_RANGE')
    if unknown_mass>args.max_unknown_mass: warnings.append('HIGH_UNLABELLED_GM_MASS')
    absent=[int(i) for i in noncerebral_ids if not np.any(positive & (labels==i))]
    if absent: warnings.append('EXPECTED_CEREBELLUM_OR_BRAINSTEM_LABEL_HAS_NO_INPUT_SIGNAL')
    spacing=nib.affines.voxel_sizes(ref.affine)
    dist=distance_transform_edt(~forbidden,sampling=spacing)
    boundary_unknown=int(np.sum(positive & unknown & (dist<=2) & (gm>.1)))
    # The boundary count is descriptive only, never a claim that these are residual cerebellum.
    dest.mkdir(parents=True,exist_ok=True)
    save_image(keep,ref,expected['mask'],np.uint8)
    save_image(gm_out,ref,expected['gm'],np.float32)
    if int(keep.sum())+int((positive & ~keep).sum())!=total: raise RuntimeError('Voxel accounting failure')
    if sha(src)!=source_hash: raise RuntimeError('Source changed during processing')
    plot=audit/'review_images'/item['group']/(stem(src.name)+'.png')
    if warnings or args.qc_images=='all':
        plot.parent.mkdir(parents=True,exist_ok=True); qc_plot(gm,keep,forbidden,excluded_other,unknown,ref,plot)
    if args.sample_previews>0 and not plot.exists():
        # Always generate a few first-subject previews per center for initial validation.
        sampled=list((audit/'review_images'/item['group']).glob('*.png'))
        if len(sampled)<args.sample_previews:
            plot.parent.mkdir(parents=True,exist_ok=True);qc_plot(gm,keep,forbidden,excluded_other,unknown,ref,plot)
    rec=dict(subject=item['subject'],group=item['group'],input=str(src),mask=str(expected['mask']),
        extracted_gm=str(expected['gm']),signature=sig,technical_status='PASS',
        qc_status='REVIEW_REQUIRED' if warnings else 'AUTO_CHECK_PASS',warnings=warnings,
        anatomy_certified=False,shape=list(ref.shape),affine=ref.affine.tolist(),
        voxel_sizes_mm=spacing.tolist(),positive_before=total,positive_retained=count,
        retained_fraction=retained_fraction,unknown_mass_fraction=unknown_mass,
        removed_cerebellum_brainstem=int((positive & forbidden).sum()),
        removed_unlabelled=int((positive & unknown).sum()),
        removed_other_labels=int((positive & ~support & ~forbidden & ~unknown).sum()),
        boundary_unknown_above_0p1_review_only=boundary_unknown,
        absent_excluded_labels=absent,
        retained_deep_gray={names[i]:int(np.sum(keep & (labels==i))) for i in include
            if any(t in names[i].lower() for t in ('hippocamp','thalam','caudate','putamen','pallid','amygdal'))},
        qc_image=str(plot) if plot.exists() else '',
        output_hashes={k:sha(p) for k,p in expected.items()},
        network_input_note='Recommended: original input + mask. Zeroed extracted GM changes local-neighbourhood features.',
        completed_at=time.strftime('%Y-%m-%d %H:%M:%S'))
    atomic_json(report_path,rec)
    return rec,False


def flat(rec):
    keys=('subject','group','technical_status','qc_status','input','mask','extracted_gm',
          'positive_before','positive_retained','retained_fraction','unknown_mass_fraction',
          'removed_cerebellum_brainstem','removed_unlabelled','removed_other_labels',
          'boundary_unknown_above_0p1_review_only','qc_image','error','warnings','cohort_outliers')
    return {k:(';'.join(map(str,rec[k])) if isinstance(rec.get(k),list) else rec.get(k,'')) for k in keys}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-root',type=Path,default=Path('/data5/kzhao/Neuroimage_T1/MCAD/MCAD_T1'))
    p.add_argument('--output-root',type=Path,default=Path('/data1/demo/sMRI/result/result2/MCAD/masks'))
    p.add_argument('--subjects-csv',type=Path,default=Path(__file__).resolve().parent/'subjects_808.csv')
    p.add_argument('--exclude-csv',type=Path,default=None,help='Optional earlier exclusion list; target cohort already freezes the 808 included cases')
    p.add_argument('--atlas-dir',type=Path,default=Path('/data1/demo/sMRI/mask'))
    p.add_argument('--dry-run',action='store_true',help='Only inventory inputs and match exclusion identities')
    p.add_argument('--space-confirmed',action='store_true',help='Confirm inputs use the supplied CAT atlas template space')
    p.add_argument('--overwrite',action='store_true')
    p.add_argument('--qc-images',choices=('flagged','all'),default='flagged')
    p.add_argument('--sample-previews',type=int,default=2)
    p.add_argument('--min-retained',type=float,default=.50)
    p.add_argument('--max-retained',type=float,default=.98)
    p.add_argument('--max-unknown-mass',type=float,default=.05)
    args=p.parse_args()
    for key in ('input_root','output_root','subjects_csv','atlas_dir'):
        setattr(args,key,getattr(args,key).expanduser().resolve())
    if args.exclude_csv:
        args.exclude_csv=args.exclude_csv.expanduser().resolve()
        if not args.exclude_csv.is_file(): raise FileNotFoundError(args.exclude_csv)
    if not 0<args.min_retained<args.max_retained<=1 or not 0<=args.max_unknown_mass<=1:
        p.error('Invalid screening limits')
    audit=args.output_root/'_cerebrum_qc';audit.mkdir(parents=True,exist_ok=True)
    if not args.subjects_csv.is_file(): raise FileNotFoundError(args.subjects_csv)
    items=inventory(args,audit); selected=[i for i in items if i.get('target')]
    print(f'[PLAN] found={len(items)}, excluded={len(items)-len(selected)}, selected={len(selected)}',flush=True)
    for x in range(1,8):
        group=f'AD_S0{x}'; total=sum(i['group']==group for i in items)
        print(f'[PLAN] {group}: found={total}, selected={sum(i["group"]==group for i in selected)}',flush=True)
    if args.dry_run:
        print(f'[DRY RUN] Inventory report: {audit / "input_inventory.csv"}; no images processed',flush=True)
        if args.exclude_csv:
            print(f'[DRY RUN] Exclusion matching: {audit / "exclusion_matching.csv"}',flush=True)
        return 0
    if not args.space_confirmed:
        raise ValueError('Confirm CAT template-space compatibility first, then pass --space-confirmed. Resampling is NOT registration.')
    if not selected: raise ValueError('No selected subjects')
    ap=args.atlas_dir/'neuromorphometrics.nii'; cp=args.atlas_dir/'neuromorphometrics.csv'
    tp=args.atlas_dir/'neuromorphometrics.txt'
    definitions=list(csv.DictReader(cp.open(encoding='utf-8-sig'),delimiter=';'))
    names={int(r['ROIid']):r['ROIname'] for r in definitions}
    by_id={int(r['ROIid']):r for r in definitions}
    noncerebral_ids=[i for i,n in names.items() if any(t in n.lower() for t in
                      ('cerebell','vermal','vermis','brain stem','brainstem'))]
    forbidden_terms=('cerebell','vermal','vermis','brain stem','brainstem','optic chiasm','white matter','vessel')
    exclude=[i for i,n in names.items() if any(t in n.lower() for t in forbidden_terms)
             or float(by_id[i]['Vwm'])!=0 or float(by_id[i]['Vcsf'])!=0]
    include=[i for i in names if i not in exclude and float(by_id[i]['Vgm'])==1
             and float(by_id[i]['Vwm'])==0 and float(by_id[i]['Vcsf'])==0]
    if not include or not any('brain' in names[i].lower() for i in noncerebral_ids) or not any('cerebell' in names[i].lower() for i in noncerebral_ids):
        raise ValueError('Expected cerebral and cerebellum/brainstem label definitions')
    atlas=nib.load(str(ap)); ad=np.asarray(atlas.dataobj)
    if ad.ndim!=3 or not np.isfinite(ad).all() or not np.allclose(ad,np.rint(ad)):
        raise ValueError('Atlas must contain finite integer labels')
    atlas_ids=set(np.unique(ad).astype(int))
    missing_required=(set(include)|set(noncerebral_ids))-atlas_ids
    if missing_required:
        raise ValueError('Atlas is missing gray-matter or cerebellum/brainstem labels required by the mask rule: '+str(sorted(missing_required)))
    if not tp.is_file(): raise FileNotFoundError('Missing atlas provenance TXT: '+str(tp))
    signature=dict(version=VERSION,atlas_sha256=sha(ap),labels_sha256=sha(cp),atlas_doc_sha256=sha(tp),
                   included_ids=include,excluded_ids=exclude,noncerebral_ids=noncerebral_ids,
                   screening=[args.min_retained,args.max_retained,args.max_unknown_mass],
                   target_subjects_sha256=sha(args.subjects_csv))
    atomic_json(audit/'run_definition.json',dict(signature=signature,matching_version=MATCHING_VERSION,arguments={k:str(v) for k,v in vars(args).items()},
        included_names={i:names[i] for i in include},excluded_names={i:names[i] for i in exclude},
        noncerebral_names={i:names[i] for i in noncerebral_ids},
        rule='mwp1 != 0 AND Neuromorphometrics label Vgm=1, Vwm=0, Vcsf=0; cerebral WM, mixed GM/WM, CSF, vessels, optic chiasm, cerebellum and brainstem excluded.',
        limitations='This is an atlas-label-constrained mask, not an individual CAT tissue posterior threshold; atlas boundaries and partial volume remain. '
                    'Mixed tissue labels (including Ventral DC) are excluded as whole labels. Unknown and non-cerebral labels excluded; valid cerebral boundary tissue may be lost. '
                    'Automatic checks are heuristic screening and cannot certify anatomy. '
                    'Clinical labels are not used for QC. No dilation, erosion, smoothing or new registration.'))
    rows=[]
    for r in rows: print(f'[EXCLUDED] {r["subject"]}',flush=True)
    failed=0;start=time.time()
    for index,item in enumerate(selected,1):
        print(f'[START {index}/{len(selected)}] {item["subject"]}',flush=True)
        try:
            rec,resumed=process(item,args,atlas,include,exclude,noncerebral_ids,names,signature,audit)
            print(f'[{"RESUME" if resumed else "OK"} {index}/{len(selected)}] {item["subject"]}: '
                  f'{rec["positive_before"]:,} -> {rec["positive_retained"]:,}; {rec["qc_status"]}',flush=True)
        except Exception as e:
            failed+=1; rec=dict(subject=item['subject'],group=item['group'],input=str(item['path']),
                technical_status='FAIL',qc_status='DO_NOT_USE',error=str(e))
            print(f'[FAIL {index}/{len(selected)}] {item["subject"]}: {e}',flush=True)
            with (audit/'errors.log').open('a',encoding='utf-8') as f:
                f.write('\n'+item['subject']+'\n'+traceback.format_exc())
        rows.append(rec);table(audit/'processing_summary.csv',[flat(r) for r in rows])
    # Within-center robust outliers. Screening only; do not automatically discard.
    for x in range(1,8):
        valid=[r for r in rows if r['group']==f'AD_S0{x}' and r['technical_status']=='PASS']
        if len(valid)<10: continue
        for key in ('retained_fraction','unknown_mass_fraction'):
            vals=np.array([r[key] for r in valid]); med=float(np.median(vals));mad=float(np.median(abs(vals-med)))
            if mad<=0: continue
            for r in valid:
                if abs(r[key]-med)>5*1.4826*mad:
                    r.setdefault('cohort_outliers',[]).append(key);r['qc_status']='REVIEW_REQUIRED'
                    dest=args.output_root/r['group']/stem(Path(r['input']).name)
                    atomic_json(dest/'extraction.json',r)
    for r in rows:
        if r.get('technical_status')!='PASS' or r.get('qc_status')!='REVIEW_REQUIRED' or r.get('qc_image'): continue
        try:
            ref=nib.load(r['input']); gm=np.asarray(ref.dataobj,dtype=np.float32)
            lab=np.rint(np.asarray(resample_from_to(atlas,(ref.shape,ref.affine),order=0).dataobj)).astype(np.int16)
            plot=audit/'review_images'/r['group']/(stem(Path(r['input']).name)+'.png')
            plot.parent.mkdir(parents=True,exist_ok=True)
            support=np.isin(lab,include); noncerebral=np.isin(lab,noncerebral_ids)
            other_excluded=~support & ~noncerebral & (lab!=0)
            qc_plot(gm,np.asarray(nib.load(r['mask']).dataobj)>0,noncerebral,other_excluded,lab==0,ref,plot)
            r['qc_image']=str(plot)
            atomic_json(args.output_root/r['group']/stem(Path(r['input']).name)/'extraction.json',r)
        except Exception as e:
            r.setdefault('warnings',[]).append('QC_PREVIEW_FAILED: '+str(e))
    table(audit/'processing_summary.csv',[flat(r) for r in rows])
    table(audit/'review_required.csv',[flat(r) for r in rows if r['qc_status'] in ('REVIEW_REQUIRED','DO_NOT_USE')])
    ready=[r for r in rows if r['technical_status']=='PASS' and r['qc_status']=='AUTO_CHECK_PASS']
    table(audit/'network_inputs.csv',[dict(subject=r['subject'],input=r['input'],mask=r['mask'],
          extracted_gm=r['extracted_gm'],qc_status=r['qc_status']) for r in ready])
    print(f'[DONE] automatic_check_pass={len(ready)}, review={sum(r["qc_status"]=="REVIEW_REQUIRED" for r in rows)}, '
          f'failed={failed}, excluded={len(items)-len(selected)}, seconds={time.time()-start:.1f}',flush=True)
    print(f'[REPORT] {audit / "processing_summary.csv"}',flush=True)
    return 1 if failed else 0


if __name__=='__main__':
    try: sys.exit(main())
    except Exception as e:
        print(f'[FATAL] {e}',flush=True);sys.exit(2)
