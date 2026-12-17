"""Shared, auditable cohort and atlas helpers. Original images are read-only."""
from pathlib import Path
import csv, hashlib, json, os, re
import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to

VERSION = 'e11-cerebral-GM-labels-only-1.0'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024), b''): h.update(b)
    return h.hexdigest()

def write_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(temp,path)

def write_csv(path, rows, fields=None):
    rows=list(rows);path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fields=fields or list(dict.fromkeys(k for row in rows for k in row)) or ['subject','status']
    temp=path.with_name(path.name+'.tmp')
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    os.replace(temp,path)

def read_csv(path):
    raw=Path(path).read_bytes()
    for encoding in ('utf-8-sig','gb18030'):
        try: txt=raw.decode(encoding);break
        except UnicodeDecodeError: continue
    else: raise ValueError('Cannot decode CSV: '+str(path))
    import io
    try: dialect=csv.Sniffer().sniff(txt[:16384],delimiters=',;\t')
    except csv.Error: dialect=csv.excel
    rows=list(csv.DictReader(io.StringIO(txt),dialect=dialect))
    if rows and 'subject' not in rows[0]: raise ValueError('CSV needs subject column: '+str(path))
    return rows

def stem(name): return name.removesuffix('.gz').removesuffix('.nii')

def canonical(value):
    text=str(value).strip().strip('"\'').replace('\\','/')
    groups=re.findall(r'(?i)(?<![A-Za-z0-9])AD_S0[1-7](?!\d)',text)
    name=stem(text.rstrip('/').split('/')[-1]).lower()
    return (groups[-1].upper() if groups else None),name

def full_subject(value):
    group,name=canonical(value)
    if not group or not name: raise ValueError('Need center AND complete filename: '+str(value))
    return group+'/'+name

def select_cohort(input_root, exclude_csv, subjects_csv, expected, audit):
    items=[]
    for x in range(1,8):
        group=f'AD_S0{x}';folder=Path(input_root)/group/'mri'
        if not folder.is_dir(): raise FileNotFoundError(folder)
        files=sorted(p for p in folder.iterdir() if p.is_file() and p.name.startswith('mwp1') and p.name.endswith(('.nii','.nii.gz')))
        if not files: raise ValueError('No mwp1 files in '+str(folder))
        items += [dict(subject=group+'/'+stem(p.name),group=group,path=p) for p in files]
    bykey={full_subject(i['subject']):i for i in items}
    if len(bykey)!=len(items): raise ValueError('Duplicate center/filename, possibly both .nii and .nii.gz')
    roster=read_csv(subjects_csv);wanted=[full_subject(r['subject']) for r in roster]
    if len(wanted)!=len(set(wanted)) or len(wanted)!=expected:
        raise ValueError(f'Authoritative roster must contain {expected} unique subjects; got {len(wanted)}')
    # Exact center + filename matching; bare IDs cannot silently match several centers.
    excluded=set();matching=[];errors=[]
    for r in read_csv(exclude_csv):
        value=r['subject'];group,name=canonical(value)
        candidates=[i for i in items if (group is None or i['group']==group) and stem(i['path'].name).lower()==name]
        if not candidates and not name.startswith('mwp1'):
            candidates=[i for i in items if (group is None or i['group']==group) and stem(i['path'].name).lower().removeprefix('mwp1')==name]
        if len(candidates)>1: errors.append('Ambiguous exclusion: '+value)
        elif len(candidates)==1: excluded.add(full_subject(candidates[0]['subject']))
        matching.append(dict(subject=value,status='MATCHED' if len(candidates)==1 else 'AMBIGUOUS' if candidates else 'NOT_FOUND',matched_subject=candidates[0]['subject'] if len(candidates)==1 else ''))
    write_csv(audit/'exclusion_matching.csv',matching,['subject','status','matched_subject'])
    selected={k for k in bykey if k not in excluded};wanted=set(wanted)
    differences=[dict(subject=k,status='EXPECTED_BUT_MISSING' if k not in bykey else 'EXPECTED_BUT_EXCLUDED') for k in sorted(wanted-selected)]
    differences += [dict(subject=bykey[k]['subject'],status='NOT_IN_808_ROSTER') for k in sorted(selected-wanted)]
    write_csv(audit/'cohort_differences.csv',differences,['subject','status'])
    write_csv(audit/'input_inventory.csv',[dict(subject=i['subject'],input=str(i['path']),action='EXCLUDE' if full_subject(i['subject']) in excluded else 'SELECT') for i in items])
    result=dict(found=len(items),excluded=len(excluded),selected=len(selected),expected=expected,roster_sha256=sha(subjects_csv),exclude_sha256=sha(exclude_csv),identity_match=not differences and not errors)
    write_json(audit/'cohort_check.json',result)
    print('[COHORT] '+json.dumps(result,ensure_ascii=False),flush=True)
    if differences or errors: raise ValueError('Cohort identities differ. See cohort_differences.csv / exclusion_matching.csv. '+ '; '.join(errors))
    return [bykey[k] for k in sorted(selected)]

def atlas_definition(atlas_dir):
    atlas_dir=Path(atlas_dir);path=atlas_dir/'neuromorphometrics.nii';csvpath=atlas_dir/'neuromorphometrics.csv'
    rows=list(csv.DictReader(csvpath.open(encoding='utf-8-sig'),delimiter=';'))
    names={int(r['ROIid']):r['ROIname'] for r in rows}
    if len(names)!=len(rows): raise ValueError('Duplicate atlas label IDs')
    include=[];excluded={}
    for r in rows:
        k=int(r['ROIid']);name=r['ROIname'].lower()
        flags=[float(r[f]) for f in ['Vgm','Vwm','Vcsf']]
        if not np.isfinite(flags).all() or not set(flags)<={0.,1.}: raise ValueError('Invalid atlas tissue flags')
        if any(t in name for t in ['cerebell','vermal','vermis','brain stem','brainstem']): reason='CEREBELLUM_OR_BRAINSTEM'
        elif 'optic chiasm' in name: reason='OPTIC_CHIASM_NOT_TARGET_GM'
        elif flags[0]!=1: reason='NOT_GM_LABEL'
        elif flags[1]!=0 or flags[2]!=0: reason='MIXED_TISSUE_LABEL'
        else: include.append(k);continue
        excluded[k]=dict(name=names[k],reason=reason)
    forbidden=set(names)-set(include)
    assert not {35,38,39,40,41,44,45,61,62,69,71,72,73}.intersection(include)
    if not {31,32,47,48,55,56,57,58,59,60}.issubset(include): raise ValueError('Expected deep GM labels missing')
    atlas=nib.load(str(path));data=np.asarray(atlas.dataobj)
    if data.ndim!=3 or not np.isfinite(data).all() or not np.allclose(data,np.rint(data)): raise ValueError('Expected integer 3D anatomical atlas')
    present=set(np.unique(data).astype(int))
    if not set(include)<=present or not (present-{0})<=set(names): raise ValueError('Atlas and CSV label IDs differ')
    definition=dict(version=VERSION,atlas=str(path),atlas_sha256=sha(path),labels_sha256=sha(csvpath),included={i:names[i] for i in include},excluded=excluded,
        rule='Vgm=1 AND Vwm=0 AND Vcsf=0; exclude cerebellum/brainstem and optic chiasm; intersect mwp1 != 0',
        absent_unused_table_labels=sorted(set(names)-present),
        mixed_label_policy='Conservative exclusion: ventral DC (61/62) is mixed GM/WM; some true GM in mixed regions is also excluded.',
        limitations='Categorical atlas-supported GM, not a guarantee of 100% individual tissue purity. Nearest-neighbour resampling is not registration. No intensity/probability cutoff is applied to modulated mwp1.')
    return atlas,np.array(include),names,definition

def calculate_mask(source, atlas, include):
    ref=nib.load(str(source));gm=np.asarray(ref.dataobj,dtype=np.float32)
    if gm.ndim!=3 or not np.isfinite(gm).all() or (gm<0).any() or not (gm>0).any(): raise ValueError('Expected finite nonnegative nonempty 3D GM image')
    if not np.isfinite(ref.affine).all() or abs(np.linalg.det(ref.affine[:3,:3]))<1e-8: raise ValueError('Invalid affine')
    if not np.allclose(nib.affines.voxel_sizes(ref.affine),(1,1,1),atol=1e-4,rtol=0): raise ValueError('Unchanged 6mm pipeline requires 1mm input')
    q,qc=ref.get_qform(coded=True);s,sc=ref.get_sform(coded=True)
    if not qc and not sc: raise ValueError('No coded NIfTI spatial transform')
    if qc and sc and not np.allclose(q,s,atol=.01,rtol=0): raise ValueError('qform/sform disagree')
    labels=np.rint(np.asarray(resample_from_to(atlas,(ref.shape,ref.affine),order=0).dataobj)).astype(np.int16)
    keep=(gm!=0)&np.isin(labels,include)
    if not keep.any(): raise ValueError('Empty GM-only mask: check image/atlas space')
    if not set(np.unique(labels[keep]))<=set(include): raise RuntimeError('Excluded labels leaked into mask')
    return ref,gm,labels,keep

def save_image(data, ref, path, dtype):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    h=ref.header.copy();h.set_data_dtype(dtype);h.set_slope_inter(1,0)
    im=nib.Nifti1Image(np.asarray(data,dtype=dtype),ref.affine,h)
    q,qc=ref.get_qform(coded=True);s,sc=ref.get_sform(coded=True)
    if qc: im.set_qform(q,int(qc))
    if sc: im.set_sform(s,int(sc))
    temp=path.with_name(path.name.replace('.nii.gz','.tmp.nii.gz'));nib.save(im,str(temp));os.replace(temp,path)
    check=nib.load(str(path))
    if check.shape!=ref.shape or not np.allclose(check.affine,ref.affine) or not np.array_equal(np.asarray(check.dataobj),data): raise RuntimeError('Saved mask verification failed')

def anatomy_6mm(keep, labels, affine, names, path):
    ijk=np.column_stack(np.nonzero(keep));blocks=ijk//6;dims=(np.array(keep.shape)+5)//6
    codes=np.ravel_multi_index(blocks.T,tuple(dims));unique,inv=np.unique(codes,return_inverse=True)
    label_ids=np.array(sorted(np.unique(labels[keep])),int);lookup=np.zeros(1+max(label_ids),int);lookup[label_ids]=np.arange(len(label_ids))
    hist=np.bincount(inv*len(label_ids)+lookup[labels[keep]],minlength=len(unique)*len(label_ids)).reshape(len(unique),len(label_ids)).astype(np.int32)
    centers=np.minimum(np.array(np.unravel_index(unique,tuple(dims))).T*6+3,np.array(keep.shape)-1)
    xyz=nib.affines.apply_affine(affine,centers)
    winners=label_ids[hist.argmax(1)];counts=hist.sum(1)
    write_csv(path,[dict(node=i,i=int(centers[i,0]),j=int(centers[i,1]),k=int(centers[i,2]),x=float(xyz[i,0]),y=float(xyz[i,1]),z=float(xyz[i,2]),GM_voxels=int(counts[i]),dominant_label=int(winners[i]),dominant_name=names[int(winners[i])],dominant_fraction=float(hist[i].max()/counts[i])) for i in range(len(unique))])
    np.savez_compressed(Path(path).with_suffix('.npz'),ijk=centers,label_ids=label_ids,counts=hist)
    return len(unique)

def qc_figure(ref, gm, keep, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    a,k=[nib.as_closest_canonical(nib.Nifti1Image(v.astype(np.float32),ref.affine)) for v in [gm,keep]]
    data=np.asarray(a.dataobj);mask=np.asarray(k.dataobj)>0;fig,axes=plt.subplots(3,6,figsize=(15,8))
    vmax=max(float(np.percentile(data[data>0],99)),1e-6)
    for row,(axis,cuts) in enumerate([(2,[-45,-30,-15,0,30,60]),(1,[-80,-50,-20,0,30,60]),(0,[-50,-30,-10,10,30,50])]):
        for ax,mm in zip(axes[row],cuts):
            p=np.zeros(3);p[axis]=mm;index=round(nib.affines.apply_affine(np.linalg.inv(a.affine),p)[axis]);ax.axis('off')
            if 0<=index<data.shape[axis]:
                image=np.take(data,index,axis=axis).T;sl=np.take(mask,index,axis=axis).T
                ax.imshow(image,origin='lower',cmap='gray',vmin=0,vmax=vmax)
                ax.imshow(np.ma.masked_where(~sl,sl),origin='lower',cmap=ListedColormap(['#219AB8']),alpha=.45)
            ax.set_title(f'{"xyz"[axis]}={mm}')
    fig.suptitle('GM-only atlas support on individual mwp1: cyan = selected voxels; check boundaries')
    fig.tight_layout();fig.savefig(path,dpi=120);plt.close(fig)
