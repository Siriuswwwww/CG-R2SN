#!/usr/bin/env python3
"""Five E11 connection heatmaps; all common nodes, Neuromorphometrics ordering.

Default paths below can be edited in PyCharm. Alternatively use --input/--output.
Group means: arithmetic mean of individual weighted Pearson connections.
Differences: raw-r OLS, HC3 SE and t reference, joint BH across both contrasts
and every undirected edge. Display = sign(beta)*-log10(p), masked by joint FDR.
"""
from pathlib import Path
import argparse,csv,gc,hashlib,json,time
import numpy as np
import nibabel as nib
from scipy.linalg.blas import ssyrk
from scipy.special import stdtr
from threadpoolctl import threadpool_limits
import statsmodels.api as sm
from PIL import Image,ImageDraw,ImageFont
from matplotlib import colormaps

INPUT_DIR=Path(r'example/project\result\e11\network')
OUTPUT_DIR=Path(r'example/project\result\e11\figure')
CLINICAL_CSV=Path(r'example/project\result\e11\figure\node_subject_matching.csv')
REFERENCE_DIR=Path(r'example/project\result\e11\mwp11_NC001')
ATLAS_DIR=Path(r'example/data\gradiend\test')
FONT_PATH=Path(r'example/local\Fonts\msyh.ttc')

# These are display parent groups, not a claim that the atlas itself defines
# this exact lobe hierarchy. Subregion labels remain separate in node ordering.
PARENTS=[
 ('额叶',[104,105,120,121,124,125,136,137,140,141,142,143,146,147,150,151,152,153,162,163,164,165,178,179,182,183,190,191,192,193,204,205]),
 ('颞叶',[116,117,122,123,132,133,154,155,170,171,180,181,184,185,200,201,202,203,206,207]),
 ('顶叶',[106,107,148,149,168,169,176,177,194,195,198,199]),
 ('枕叶',[108,109,114,115,128,129,134,135,144,145,156,157,160,161,196,197]),
 ('岛叶及脑盖',[102,103,112,113,118,119,172,173,174,175]),
 ('扣带相关区',[100,101,138,139,166,167,186,187]),
 ('海马',[47,48]),('杏仁核',[31,32]),('基底节',[23,30,36,37,55,56,57,58]),
 ('丘脑',[59,60]),('基底前脑',[75,76])]
FILENAMES=['NC_mean_e11.png','MCI_mean_e11.png','AD_mean_e11.png','AD_NC_difference_e11.png','MCI_NC_difference_e11.png']

def log(s):print(s,flush=True)
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump_json(path,value):
 temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(path)

def joint_bh_cutoff(pvalues,alpha):
 """Exact BH rejection cutoff by monotone fixed-point counting; no sampling."""
 cutoff=float(alpha);last=-1
 for _ in range(1000):
  count=sum(int(np.count_nonzero(row<=cutoff)) for row in pvalues)
  if count==last:return cutoff,count
  last=count;cutoff=alpha*count/pvalues.size
 raise RuntimeError('BH cutoff did not converge')

def read_inputs(a):
 prep=a.input/'01_prepare';manifest=json.loads((prep/'manifest.json').read_text(encoding='utf-8'))
 subjects=manifest['subjects'];xyz=np.load(prep/'common_xyz.npy');N=len(xyz)
 clinical=list(csv.DictReader(a.clinical.open(encoding='utf-8-sig',newline='')))
 if len({r['subject'] for r in clinical})!=len(clinical):raise ValueError('Clinical CSV has duplicate subject identities')
 lookup={r['subject']:r for r in clinical};keys=[s['subject'] for s in subjects]
 if len(set(keys))!=len(keys) or len(keys)!=a.expected_subjects:raise ValueError('Manifest subject count/identity differs from expected cohort')
 missing=sorted(set(keys)-set(lookup))
 if missing:raise ValueError('Clinical identities missing: '+str(missing))
 rows=[lookup[k] for k in keys]
 if N<2 or xyz.shape!=(N,3) or not np.isfinite(xyz).all():raise ValueError('Invalid common coordinates')
 G=np.array([int(float(r['Group'])) for r in rows]);ns=[int(np.sum(G==k)) for k in [1,2,3]]
 if not set(G)<={1,2,3} or min(ns)<2:raise ValueError('Need NC=1, MCI=2, AD=3, at least two per group')
 for sub in subjects:
  f=np.load(prep/sub['cache']/'normalized.npy',mmap_mode='r')
  if f.shape!=(N,39):raise ValueError('Wrong normalized-factor shape: '+sub['subject'])
  del f
 age,sex,tiv,center=[np.array([float(r[k]) for r in rows]) for k in ['Age','Gender','TIV','center']]
 if not all(np.isfinite(v).all() for v in [age,sex,tiv,center]) or not set(sex)<={1,2}:raise ValueError('Invalid/missing adjustment covariates; Gender must be 1/2')
 if age.std(ddof=1)==0 or tiv.std(ddof=1)==0:raise ValueError('Age/TIV standard deviation is zero')
 x=np.column_stack([np.ones(len(rows)),G==3,G==2,(age-age.mean())/age.std(ddof=1),sex==2,(tiv-tiv.mean())/tiv.std(ddof=1)]+[center==k for k in sorted(set(center))[1:]]).astype(float)
 if np.linalg.matrix_rank(x)!=x.shape[1] or len(rows)<=x.shape[1]:raise ValueError('Regression design is rank-deficient or lacks residual degrees of freedom')
 return prep,manifest,subjects,rows,xyz,G,ns,x

def anatomical_order(a,prep,subjects,xyz):
 """Fixed ordering from actual retained reference-GM voxels, not full cubes."""
 refs=[s for s in subjects if s['subject']==a.reference_subject]
 if len(refs)!=1:raise ValueError('Reference identity is not uniquely in the manifest')
 with np.load(a.reference/'feat39_nz.npz',allow_pickle=False) as z:ijk=z['ijk'];aff=z['affine'];shape=z['shape']
 with np.load(a.reference/'feat39_6mm_nz.npz',allow_pickle=False) as z:pooledxyz=z['xyz'];original_counts=z['counts']
 mapping=np.load(prep/refs[0]['cache']/'mapping.npy');np.testing.assert_array_equal(pooledxyz[mapping],xyz)
 atlas=nib.load(a.atlas/'neuromorphometrics.nii');v=np.asarray(atlas.dataobj)
 if v.ndim!=3 or not np.isfinite(v).all() or not np.allclose(v,np.rint(v)):raise ValueError('Atlas must contain finite 3D integer labels')
 world=nib.affines.apply_affine(aff,ijk);ai=np.rint(nib.affines.apply_affine(np.linalg.inv(atlas.affine),world)).astype(int)
 if not np.all((ai>=0)&(ai<np.array(v.shape))):raise ValueError('Some reference GM voxels lie outside the supplied atlas')
 lab=np.rint(v[tuple(ai.T)]).astype(int)
 definitions=list(csv.DictReader((a.atlas/'neuromorphometrics.csv').open(encoding='utf-8-sig'),delimiter=';'))
 names={int(r['ROIid']):r['ROIname'] for r in definitions}
 allowed={int(r['ROIid']) for r in definitions if float(r['Vgm'])==1 and float(r['Vwm'])==0 and float(r['Vcsf'])==0 and not any(t in r['ROIname'].lower() for t in ['cerebell','vermal','vermis','brain stem','brainstem','optic chiasm'])}
 if not set(lab)<=allowed:raise ValueError('Reference voxel selection contains labels outside the stated GM-only rule; verify reference/mask/atlas')
 codes=np.ravel_multi_index((ijk//6).T,tuple((shape+5)//6));unique,inv=np.unique(codes,return_inverse=True)
 np.testing.assert_array_equal(np.bincount(inv),original_counts)
 L=max(names)+1;hist=np.bincount(inv*L+lab,minlength=len(unique)*L).reshape(len(unique),L)
 dom=hist.argmax(1)[mapping];counts=hist.sum(1)[mapping];fractions=hist.max(1)[mapping]/counts
 parent=np.full(len(xyz),-1)
 for k,(_,ids) in enumerate(PARENTS):parent[np.isin(dom,ids)]=k
 if (parent<0).any():raise ValueError('An atlas label lacks a display-parent definition')
 order=np.lexsort((np.arange(len(xyz)),dom,parent));regions=[]
 for k,(name,_) in enumerate(PARENTS):
  ix=np.flatnonzero(parent[order]==k)
  if len(ix):regions.append((int(ix[0]),int(ix[-1]+1),name))
 assert sum(b-c for c,b,_ in regions)==len(xyz)
 records=[dict(new_index=i,original_index=int(j),x=float(xyz[j,0]),y=float(xyz[j,1]),z=float(xyz[j,2]),label=int(dom[j]),name=names[int(dom[j])],display_parent=PARENTS[int(parent[j])][0],reference_GM_voxels=int(counts[j]),dominant_fraction=float(fractions[j])) for i,j in enumerate(order)]
 return order,regions,records

class Renderer:
 def __init__(self,a,N,regions,ns):
  self.a=a;self.N=N;self.ns=ns;self.cmap=colormaps['RdBu_r'];self.S=1400;self.left=650;self.right=300;self.top=200;self.bottom=550
  self.font=lambda n:ImageFont.truetype(str(a.font),n);self.YP=[];ends=[];boxes=[]
  for b,e,name in regions:
   ya=self.top+(b+.5)*self.S/N;yb=self.top+(e-.5)*self.S/N;mid=(ya+yb)/2;lo,hi=mid-20,mid+20
   lane=next((k for k,v in enumerate(ends) if v<lo),len(ends))
   if lane==len(ends):ends.append(hi)
   else:ends[lane]=hi
   bx=self.left-14-lane*150;tw=self.font(28).getlength(name);box=(bx-9-tw,mid-17,bx-9,mid+17)
   if box[0]<0 or any(box[0]<q[2] and box[2]>q[0] and box[1]<q[3] and box[3]>q[1] for q in boxes):raise ValueError('Display labels overlap; enlarge label margins')
   boxes.append(box);self.YP.append((ya,yb,mid,bx,name))
  self.XP=[];ends=[]
  for b,e,name in regions:
   xa=self.left+(b+.5)*self.S/N;xb=self.left+(e-.5)*self.S/N;mid=(xa+xb)/2;tw=self.font(28).getlength(name);lo,hi=mid-tw/2-10,mid+tw/2+10
   lane=next((k for k,v in enumerate(ends) if v<lo),len(ends))
   if lane==len(ends):ends.append(hi)
   else:ends[lane]=hi
   by=self.top+self.S+14+lane*47
   if by+55>=self.top+self.S+self.bottom-145:raise ValueError('Increase bottom margin for bracket labels')
   self.XP.append((xa,xb,mid,by,name))

 def save(self,data,title,limit,name,difference=False):
  W=self.left+self.S+self.right;H=self.top+self.S+self.bottom;im=Image.new('RGB',(W,H),'white');im.paste(data,(self.left,self.top));d=ImageDraw.Draw(im)
  d.text((self.left+self.S/2,60),title,font=self.font(52),fill='black',anchor='mm')
  d.text((self.left+self.S/2,132),f'e11 · {sum(self.ns)}例 · {self.N:,}共同节点 · Neuromorphometrics排序',font=self.font(28),fill='#555555',anchor='mm')
  for ya,yb,mid,bx,txt in self.YP:
   d.line([(bx+7,ya),(bx,ya),(bx,yb),(bx+7,yb)],fill='#777777',width=2);d.text((bx-9,mid),txt,font=self.font(28),fill='black',anchor='rm')
  for xa,xb,mid,by,txt in self.XP:
   d.line([(xa,by-7),(xa,by),(xb,by),(xb,by-7)],fill='#777777',width=2);d.text((mid,by+26),txt,font=self.font(28),fill='black',anchor='mm')
  cbx=self.left+self.S+35;cby=self.top+120;cbh=self.S-240;grad=self.cmap(np.linspace(1,0,cbh),bytes=True)[:,:3]
  im.paste(Image.fromarray(np.repeat(grad[:,None,:],40,axis=1)),(cbx,cby))
  for val in [-limit,-limit/2,0,limit/2,limit]:d.text((cbx+52,cby+(limit-val)/(2*limit)*(cbh-1)),f'{val:.3g}',font=self.font(25),fill='black',anchor='lm')
  txt=f'方向 × −log10(P)（显示饱和于±{limit:g}）' if difference else '平均Pearson相关系数 r（三组相同色标）'
  box=d.textbbox((0,0),txt,font=self.font(28));lab=Image.new('RGBA',(box[2]-box[0]+20,box[3]-box[1]+20),(255,255,255,0))
  ImageDraw.Draw(lab).text((10-box[0],10-box[1]),txt,font=self.font(28),fill='black');lab=lab.rotate(90,expand=True);im.paste(lab,(cbx+140,cby+(cbh-lab.height)//2),lab)
  line=f'年龄、性别、TIV及中心调整；两组比较、全部连接联合BH-FDR < {self.a.alpha:g}' if difference else f'逐被试加权连接的算术平均；NC {self.ns[0]}例、MCI {self.ns[1]}例、AD {self.ns[2]}例'
  d.text((W/2,H-120),line,font=self.font(25),fill='#555555',anchor='mm')
  refname=self.a.reference_subject.split('/')[-1]
  d.text((W/2,H-76),f'以{refname}实际入网灰质体素作固定解剖参考；节点不合并，括号为汇总解剖名称。',font=self.font(24),fill='#555555',anchor='mm')
  d.text((W/2,H-34),'缩小预览；差异图红色高于NC、蓝色低于NC、灰色未通过FDR。',font=self.font(23),fill='#555555',anchor='mm')
  path=self.a.output/name;im.save(path);log('[wrote] '+str(path));return path

def compute(a,prep,subjects,rows,G,ns,x,order,renderer,metadata):
 N=len(order);E=N*(N-1)//2;cmap=renderer.cmap;means=[];ranges=[]
 with threadpool_limits(limits=a.threads):
  for g,group in enumerate(['NC','MCI','AD'],1):
   ss=[s for s,r in zip(subjects,rows) if int(float(r['Group']))==g];F=np.empty((N,len(ss)*39),np.float32,order='F')
   for k,sub in enumerate(ss):
    f=np.load(prep/sub['cache']/'normalized.npy',mmap_mode='r')
    if not np.isfinite(f).all():raise ValueError('Nonfinite features: '+sub['subject'])
    F[:,k*39:(k+1)*39]=f[order];del f
   log('[mean] '+group);M=ssyrk(1./len(ss),F,lower=1,trans=0)
   for b in range(0,N,128):
    e=min(N,b+128);M[:b,b:e]=M[b:e,:b].T;block=M[b:e,b:e];ii,jj=np.tril_indices(e-b,-1);block[jj,ii]=block[ii,jj]
   for i,j in [(0,1),(N-2,N-1)]:np.testing.assert_allclose(M[i,j],np.dot(F[i].astype(float),F[j].astype(float))/len(ss),rtol=2e-5,atol=2e-6)
   if not np.isfinite(M).all():raise ValueError('Nonfinite group mean')
   np.fill_diagonal(M,np.nan);ranges.append([float(np.nanmin(M)),float(np.nanmax(M))]);np.fill_diagonal(M,1);means.append(M);del F
  cap=max(abs(v) for pair in ranges for v in pair)
  if cap<=0:raise ValueError('Group mean color range is zero')
  metadata.update(mean_color_limit=cap,mean_off_diagonal_ranges=dict(zip(['NC','MCI','AD'],ranges)))
  for g,group in enumerate(['NC','MCI','AD']):
   rgb=np.empty((N,N,3),np.uint8)
   for b in range(0,N,64):
    e=min(N,b+64);rgb[b:e]=cmap((np.clip(means[g][b:e],-cap,cap)+cap)/(2*cap),bytes=True)[:,:,:3]
   raw=Image.fromarray(rgb);small=raw.resize((renderer.S,renderer.S),Image.Resampling.BOX);renderer.save(small,group+'平均连接矩阵',cap,FILENAMES[g]);del rgb,raw,small;means[g]=None;gc.collect()
  del means,M,block;gc.collect()
  A=np.linalg.solve(x.T@x,x.T);h=np.einsum('ij,ji->i',x,A)
  if np.any(1-h<=1e-12):raise ValueError('HC3 leverage is effectively 1')
  weights=(A[[1,2]]/(1-h)[None,:])**2;df=len(rows)-x.shape[1];Z=np.empty((len(rows),N,39),np.float32)
  for k,sub in enumerate(subjects):
   f=np.load(prep/sub['cache']/'normalized.npy',mmap_mode='r');Z[k]=f;del f
  P=np.empty((2,E),np.float64);D=np.empty((2,E),np.int8);r0=np.arange(N,dtype=np.int64);rowstart=r0*N-r0*(r0+1)//2;t0=time.time()
  for b in range(0,N,a.block_rows):
   e=min(N,b+a.block_rows);Y=(Z[:,b:e]@Z[:,b:].transpose(0,2,1)).reshape(len(rows),-1).astype(float);B=A@Y
   if b==0:
    check=sm.OLS(Y[:,1],x).fit(cov_type='HC3',use_t=True);res=Y[:,1]-x@B[:,1]
    np.testing.assert_allclose(B[[1,2],1]/np.sqrt(weights@res**2),check.tvalues[[1,2]],rtol=1e-8,atol=1e-9);log('[check] HC3 agrees with statsmodels')
   for k in range(0,len(rows),64):Y[k:k+64]-=x[k:k+64]@B
   np.square(Y,out=Y);se=np.sqrt(np.maximum(weights@Y,0));T=np.divide(B[[1,2]],se,out=np.zeros_like(se),where=se>0)
   pp=(2*stdtr(df,-np.abs(T))).reshape(2,e-b,N-b);dd=np.sign(B[[1,2]]).astype(np.int8).reshape(2,e-b,N-b)
   for local,r in enumerate(range(b,e)):
    size=N-r-1;off=r-b+1;dest=rowstart[r];P[:,dest:dest+size]=pp[:,local,off:];D[:,dest:dest+size]=dd[:,local,off:]
   if b%(64*a.block_rows)==0 or e==N:log(f'[tests] {(2*N*e-e*e)/(N*N):.1%}; {(time.time()-t0)/60:.1f} min')
   del Y,B,se,T,pp,dd
  del Z;gc.collect();cut,total=joint_bh_cutoff(P,a.alpha);summary=[]
  for c in range(2):
   keep=P[c]<=cut;summary.append(dict(contrast=['AD-NC','MCI-NC'][c],total=int(keep.sum()),higher=int(np.sum(keep&(D[c]>0))),lower=int(np.sum(keep&(D[c]<0)))));del keep
  metadata.update(tests=2*E,residual_df=df,raw_p_cutoff=cut,FDR_discoveries=total,contrasts=summary)
  for c,title in enumerate(['AD − NC','MCI − NC']):
   rgb=np.empty((N,N,3),np.uint8)
   for b in range(0,N,32):
    e=min(N,b+32);rr=order[b:e,None];cc=order[None,:];lo=np.minimum(rr,cc);hi=np.maximum(rr,cc);diag=lo==hi;ind=np.maximum(rowstart[lo]+hi-lo-1,0)
    ps=P[c,ind];sgn=D[c,ind];score=sgn*-np.log10(np.maximum(ps,np.finfo(float).tiny));cols=cmap((np.clip(score,-a.diff_limit,a.diff_limit)+a.diff_limit)/(2*a.diff_limit),bytes=True)[:,:,:3].copy();cols[(ps>cut)|diag]=[238,238,238];rgb[b:e]=cols
   raw=Image.fromarray(rgb);small=raw.resize((renderer.S,renderer.S),Image.Resampling.BOX);renderer.save(small,title+'连接差异',a.diff_limit,FILENAMES[3+c],True);del rgb,raw,small;gc.collect()

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for flag,default in [('input',INPUT_DIR),('output',OUTPUT_DIR),('clinical',CLINICAL_CSV),('reference',REFERENCE_DIR),('atlas',ATLAS_DIR),('font',FONT_PATH)]:p.add_argument('--'+flag,type=Path,default=default)
 p.add_argument('--reference-subject',default='AD_S01/mwp11_NC001');p.add_argument('--threads',type=int,default=8);p.add_argument('--block-rows',type=int,default=8)
 p.add_argument('--expected-subjects',type=int,default=808);p.add_argument('--alpha',type=float,default=.05);p.add_argument('--diff-limit',type=float,default=3)
 p.add_argument('--check-inputs',action='store_true',help='Validate cohort/geometry/anatomy without computing or writing images')
 p.add_argument('--no-show',action='store_true',help='Save images without opening plt.show() windows')
 a=p.parse_args()
 if a.threads<1 or a.block_rows<1 or a.expected_subjects<1 or not 0<a.alpha<1 or a.diff_limit<=0:p.error('Invalid numeric option')
 for name in ['input','output','clinical','reference','atlas','font']:setattr(a,name,getattr(a,name).expanduser().resolve())
 if a.output==a.input or a.output.is_relative_to(a.input):raise ValueError('Use an output folder outside the network input tree')
 started=time.time();prep,manifest,subjects,rows,xyz,G,ns,x=read_inputs(a);order,regions,records=anatomical_order(a,prep,subjects,xyz);renderer=Renderer(a,len(xyz),regions,ns)
 log(f'[inputs OK] subjects={len(rows)}, nodes={len(xyz)}, NC/MCI/AD={ns}; reference-GM labels only; all nodes retained')
 if a.check_inputs:return 0
 a.output.mkdir(parents=True,exist_ok=True)
 metadata=dict(version='e11-five-heatmaps-1.0',input=str(a.input),output=str(a.output),subjects=len(rows),nodes=len(xyz),groups=dict(zip(['NC','MCI','AD'],ns)),
  source_manifest_sha256=sha(prep/'manifest.json'),clinical_sha256=sha(a.clinical),atlas_sha256=sha(a.atlas/'neuromorphometrics.nii'),atlas_labels_sha256=sha(a.atlas/'neuromorphometrics.csv'),
  reference_subject=a.reference_subject,reference=str(a.reference),reference_voxels_sha256=sha(a.reference/'feat39_nz.npz'),anatomical_order='Actual retained reference GM voxel overlap; fixed order across groups; not individual anatomy certification',
  display_parent_counts={name:b-c for c,b,name in regions},mean_method='Arithmetic mean of individual Pearson Gram matrices, not correlation of averaged features',
  difference_method='Raw-r OLS with NC reference; age, Gender(2), TIV, center; HC3 SE; Student t reference',
  correction='Joint BH across ALL undirected edges and both contrasts',FDR_alpha=a.alpha,difference_color='sign(beta) * -log10(raw p); colors shown only when joint BH passes',difference_display_limit=a.diff_limit,
  display='All-node matrix rasterized using BOX reduction; preview pixels aggregate cells; full numerical arrays are not saved',files=FILENAMES,status='RUNNING')
 dump_json(a.output/'connection_heatmap_settings.json',metadata)
 with (a.output/'connection_heatmap_node_order.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 compute(a,prep,subjects,rows,G,ns,x,order,renderer,metadata)
 metadata.update(status='COMPLETE',elapsed_seconds=time.time()-started);dump_json(a.output/'connection_heatmap_settings.json',metadata)
 log('[DONE] Five PNGs and method/node-order records saved. Original network data unchanged.')
 if not a.no_show:
  import matplotlib.pyplot as plt
  for name in FILENAMES:
   im=Image.open(a.output/name);fig,ax=plt.subplots(figsize=(11,10));ax.imshow(im);ax.set_axis_off();fig.tight_layout(pad=0)
  plt.show()
 return 0

if __name__=='__main__':
 try:raise SystemExit(main())
 except (OSError,ValueError,AssertionError) as e:
  import sys
  print('[ERROR] '+str(e),file=sys.stderr);raise SystemExit(1)
