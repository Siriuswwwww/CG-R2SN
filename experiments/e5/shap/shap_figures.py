"""从 e10 的两份画图脚本整理，使用本机 fsLR 32k 脑表面与 Brainnetome 标签。"""
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.sparse import coo_matrix, diags
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb, LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch, Wedge
from matplotlib.cm import ScalarMappable
import vtk
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
import shap
from frozen_shap import ROOT

SURFACE_DIR = ROOT / 'code/sMRI_net/画图/node_three_row_assets'
TASKS = [
    ('MCI_vs_NC', 'MCI vs NC'),
    ('AD_vs_MCI', 'MCI vs AD'),
    ('AD_vs_NC', 'AD vs NC'),
]
REGION_IDS = np.arange(175, 189)
DISPLAY_BLEND_ITERATIONS = 4
DISPLAY_BLEND_WEIGHT = 0.45
DISPLAY_BLEND_POWER = 3
SURFACE_SUBDIVISIONS = 1
RENDER_SIZE = (1400, 1050)
# ----------------------------------------------------------



def atlas():
    atlas_table = pd.read_excel(ROOT / '材料参考/BNA_subregions.xlsx')
    assert len(atlas_table) == 123
    atlas_table['Lobe'] = atlas_table['Lobe'].ffill()
    INFO = {}
    for _, row in atlas_table.iterrows():
        short = str(row['Unnamed: 5']).split(',')[0].strip()
        assert short and short != 'nan'
        for hemi, col in [('L','Label ID.L'),('R','Label ID.R')]:
            key = int(row[col])
            assert key not in INFO
            INFO[key] = (str(row['Lobe']).strip(), short + '_' + hemi)
    assert set(INFO) == set(range(1,247))
    assert len({v[1] for v in INFO.values()}) == 246

    return INFO


def brain_maps(maps, output_dir, dpi):
    vmin, vmax = 2.5, 10.5
    norm = Normalize(vmin,vmax)
    cmap = LinearSegmentedColormap.from_list("brain",['#88C5E7','#CDECFA','#FFEEC0','#FACAC6','#DB6B6A','#C75354'])
    renderer = BrainRenderer(load_surfaces(), norm, cmap)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})
    try:
        for filename, values in maps.items():
            fig = plt.figure(figsize=(17.5, 4), facecolor='white')
            fig.text(.009,.92,"B",fontsize=22,weight="bold")
            grid = fig.add_gridspec(
                1, 3, left=.012, right=.988, bottom=.19, top=.86, wspace=.075,
            )
            for k, (_, title) in enumerate(TASKS):
                left = trim_horizontal(renderer.render(values[k], 'left'))
                right = trim_horizontal(renderer.render(values[k], 'right'))
                gap = np.full((left.shape[0], 22, 3), 255, dtype=np.uint8)
                pair = np.concatenate([left, gap, right], axis=1)
                ax = fig.add_subplot(grid[0, k])
                ax.imshow(pair, interpolation='lanczos')
                ax.axis('off')
                ax.text(.025, .94, 'L', transform=ax.transAxes, ha='left', weight='bold', fontsize=12)
                ax.text(.975, .94, 'R', transform=ax.transAxes, ha='right', weight='bold', fontsize=12)
                pos = grid[0, k].get_position(fig)
                fig.text((pos.x0 + pos.x1) / 2, .91, title, ha='center', fontsize=20, weight='bold')
            cax = fig.add_axes([.34, .12, .32, .024])
            colorbar = fig.colorbar(
                ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation='horizontal',
            )
            ticks = sorted(set([vmin] + [v for v in [4, 6, 8] if vmin < v < vmax] + [vmax]))
            colorbar.set_ticks(ticks)
            colorbar.ax.tick_params(labelsize=10, length=3)
            colorbar.set_label('Contribution (%)', fontsize=11, labelpad=3)
            fig.savefig(output_dir/filename, dpi=dpi,facecolor='white')
            plt.close(fig)
    finally:
        renderer.close()


def make_polydata(vertices, faces):
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(vertices, deep=True))
    cells = vtk.vtkCellArray()
    connectivity = np.column_stack((np.full(len(faces), 3), faces))
    cells.ImportLegacyFormat(
        numpy_to_vtkIdTypeArray(connectivity.astype(np.int64).ravel(), deep=True)
    )
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(poly)
    normals.SplittingOff()
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOn()
    normals.Update()
    output = vtk.vtkPolyData()
    output.DeepCopy(normals.GetOutput())
    return output


def load_surfaces():
    """使用原生表面标签；左右半球各32492个顶点，键88—94对应7个亚区。"""
    hemispheres = {}
    for hemi, side in [('left', 'L'), ('right', 'R')]:
        mesh_path = SURFACE_DIR / f'tpl-fsLR_den-32k_hemi-{side}_midthickness.surf.gii'
        label_path = SURFACE_DIR / f'Fan_2016.32k.{side}.label.gii'
        mesh = nib.load(mesh_path).darrays
        vertices, faces = mesh[0].data, mesh[1].data
        annotation = nib.load(label_path)
        expected_structure = 'CortexLeft' if side == 'L' else 'CortexRight'
        if annotation.meta.get('AnatomicalStructurePrimary') != expected_structure:
            raise ValueError(f'标签文件的半球信息不匹配：{label_path}')
        keys = annotation.darrays[0].data
        if keys.shape != (len(vertices),) or len(vertices) != 32492:
            raise ValueError(f'表面标签与32k网格顶点数不匹配：{label_path}')
        if not np.isin(np.arange(88, 95), keys).all():
            raise ValueError(f'表面中缺少扣带回亚区标签：{label_path}')

        labels = np.zeros(len(vertices), dtype=int)
        local_labels = np.zeros(len(vertices), dtype=int)
        allowed_ids = REGION_IDS[::2] if side == 'L' else REGION_IDS[1::2]
        for local_id, (key, region_id) in enumerate(zip(range(88, 95), allowed_ids), 1):
            labels[keys == key] = region_id
            local_labels[keys == key] = local_id
            print(f'[表面] {side} {region_id}：{int((keys == key).sum())} 个顶点')

        # 对区域成员权重做很窄的显示过渡，原始 labels 和区域统计不变。
        blend = np.eye(8, dtype=float)[local_labels]
        edges = np.concatenate([
            faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]],
        ])
        edges = np.concatenate([edges, edges[:, ::-1]])
        adjacency = coo_matrix(
            (np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
            shape=(len(vertices), len(vertices)),
        ).tocsr()
        degree = np.maximum(np.asarray(adjacency.sum(axis=1)).ravel(), 1)
        transition = diags(1 / degree) @ adjacency
        for _ in range(DISPLAY_BLEND_ITERATIONS):
            blend = (
                (1 - DISPLAY_BLEND_WEIGHT) * blend
                + DISPLAY_BLEND_WEIGHT * (transition @ blend)
            )
        blend = blend ** DISPLAY_BLEND_POWER
        blend /= blend.sum(axis=1, keepdims=True)
        hemispheres[hemi] = (make_polydata(vertices, faces), allowed_ids, blend)
    return hemispheres


class BrainRenderer:
    def __init__(self, hemispheres, norm, cmap):
        self.hemispheres = hemispheres
        self.norm = norm
        self.cmap = cmap
        self.window = vtk.vtkRenderWindow()
        self.window.SetOffScreenRendering(1)
        self.window.SetSize(*RENDER_SIZE)
        self.window.SetMultiSamples(8)
        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(1, 1, 1)
        self.renderer.SetUseFXAA(True)
        self.renderer.AutomaticLightCreationOff()
        self.window.AddRenderer(self.renderer)
        for position, intensity in [((-.3, .5, 1), .85), ((.8, -.3, .8), .25)]:
            light = vtk.vtkLight()
            light.SetLightTypeToCameraLight()
            light.SetPosition(*position)
            light.SetFocalPoint(0, 0, 0)
            light.SetIntensity(intensity)
            self.renderer.AddLight(light)

    def render(self, values, hemi):
        source, region_ids, blend = self.hemispheres[hemi]
        poly = vtk.vtkPolyData()
        poly.DeepCopy(source)
        palette = np.full((8, 3), .94)
        palette[1:] = self.cmap(self.norm(values[region_ids - 175]))[:, :3]
        colors = blend @ palette
        scalars = numpy_to_vtk((np.clip(colors, 0, 1) * 255).astype(np.uint8), deep=True)
        scalars.SetName('AttributionColor')
        poly.GetPointData().SetScalars(scalars)
        refine = vtk.vtkLinearSubdivisionFilter()
        refine.SetInputData(poly)
        refine.SetNumberOfSubdivisions(SURFACE_SUBDIVISIONS)
        refine.Update()
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(refine.GetOutputPort())
        mapper.SetScalarModeToUsePointData()
        mapper.SetColorModeToDirectScalars()
        mapper.ScalarVisibilityOn()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetAmbient(.62)
        prop.SetDiffuse(.38)
        prop.SetSpecular(0)
        prop.SetInterpolationToPhong()
        self.renderer.RemoveAllViewProps()
        self.renderer.AddActor(actor)

        bounds = source.GetBounds()
        focal = np.array([
            (bounds[0] + bounds[1]) / 2,
            (bounds[2] + bounds[3]) / 2,
            (bounds[4] + bounds[5]) / 2,
        ])
        direction = 1 if hemi == 'left' else -1
        camera = self.renderer.GetActiveCamera()
        camera.SetFocalPoint(*focal)
        camera.SetPosition(*(focal + [direction * 500, 0, 0]))
        camera.SetViewUp(0, 0, 1)
        camera.ParallelProjectionOn()
        camera.SetParallelScale(83)
        self.renderer.ResetCameraClippingRange()
        self.window.Render()
        capture = vtk.vtkWindowToImageFilter()
        capture.SetInput(self.window)
        capture.SetInputBufferTypeToRGB()
        capture.ReadFrontBufferOff()
        capture.Update()
        image = capture.GetOutput()
        width, height, _ = image.GetDimensions()
        data = vtk_to_numpy(image.GetPointData().GetScalars()).reshape(height, width, 3)
        return np.flipud(data).copy()

    def close(self):
        self.window.Finalize()


def trim_horizontal(image):
    """只裁掉左右白边，保持两侧脑的物理比例和共同的上下范围。"""
    mask = np.any(image < 245, axis=2)
    columns = np.flatnonzero(mask.any(axis=0))
    if not len(columns):
        raise RuntimeError('脑表面渲染为空，请检查VTK/OpenGL环境')
    return image[:, max(0, int(columns[0]) - 22):min(image.shape[1], int(columns[-1]) + 23)]



def chord(data, INFO, path, dpi):
    """每幅图按贡献排序，内部线宽分图定标，外部共享固定平方根标尺。"""
    TOP_INTRA, TOP_INTER = 20, 30
    TITLES = [label for _,label in TASKS]
    TASKS_KEYS = [key for key,_ in TASKS]
    ENDPOINT_ERRORS = []
    LABEL_COUNT = 0
    MAXIMUM = .15  # 固定参考刻度，跨队列可比，不截断大于此值的连接
    GROUPS = {'Anterior': [177,178,179,180,187,188], 'Middle': [183,184,185,186], 'Posterior': [175,176,181,182]}
    GROUP_COLORS = {'Anterior':'#DB6B6A', 'Middle':'#88C5E7', 'Posterior':'#8B98AB'}
    GROUP_FOR = {n:g for g,ns in GROUPS.items() for n in ns}
    CG = set(GROUP_FOR)
    ROI_COLORS = {175:'#88C5E7',176:'#5797BF',177:'#FACAC6',178:'#D89C97',179:'#DB6B6A',180:'#C75354',181:'#CDECFA',182:'#9DC7DD',183:'#FFEEC0',184:'#D9BE7A',185:'#BDC4D1',186:'#8B98AB',187:'#E99596',188:'#A83F46'}
    EXTERNAL_COLOR = '#BDC4D1'
    LOBES = ['Frontal Lobe','Parietal Lobe','Temporal Lobe','Insular Lobe','Limbic Lobe','Occipital Lobe','Subcortical Nuclei']

    def color(n,net):
        if n not in CG:
            return EXTERNAL_COLOR
        return ROI_COLORS[n] if net == 'inter' else GROUP_COLORS[GROUP_FOR[n]]

    def external_width(w):
        return .12 + 5.2*np.sqrt(w/MAXIMUM)

    def layout(net):
        blocks = list(GROUPS.items())
        if net == 'inter':
            for lobe in LOBES:
                nodes = sorted(n for n in INFO if n not in CG and INFO[n][0] == lobe)
                if nodes:
                    blocks.append((lobe,nodes))
        gap = np.deg2rad(5 if net == 'intra' else 2)
        total = sum(4 if net == 'inter' and n in CG else 1 for _,nodes in blocks for n in nodes)
        unit = (2*np.pi-gap*len(blocks))/total
        current = np.pi/2
        angles,spans = {},{}
        for _,nodes in blocks:
            for n in nodes:
                span = unit*(4 if net == 'inter' and n in CG else 1)
                angles[n] = current-span/2
                spans[n] = span
                current -= span
            current -= gap
        assert len(angles) == (14 if net == 'intra' else 246)
        return angles,spans

    def edge(ax,u,v,w,net,panel_max,angles,spans):
        t = np.linspace(0,1,160)
        endpoint_radius = .973 if net == 'intra' else .948
        a = endpoint_radius*np.array([np.cos(angles[u]),np.sin(angles[u])])
        b = endpoint_radius*np.array([np.cos(angles[v]),np.sin(angles[v])])
        p = (1-t[:,None])**3*a + 3*(1-t[:,None])**2*t[:,None]*(.22*a) + 3*(1-t[:,None])*t[:,None]**2*(.22*b) + t[:,None]**3*b
        segments = np.stack([p[:-1],p[1:]],axis=1)
        mid = (t[:-1]+t[1:])/2
        mix = mid*mid*(3-2*mid)
        c0,c1 = np.array(to_rgb(color(u,net))),np.array(to_rgb(color(v,net)))
        rgb = np.repeat(c0[None,:],len(mid),axis=0) if net == 'inter' else (1-mix[:,None])*c0 + mix[:,None]*c1
        alpha = np.full(len(mid),.88) if net == 'inter' else 1-.22*np.sin(np.pi*mid)**2
        body_width = .7+4.8*w/panel_max if net == 'intra' else external_width(w)
        widths = np.full(len(mid),body_width)
        if net == 'inter':
            # Taper display ports to fit their actual individual ROI sectors.
            x0,x1 = ax.get_xlim()
            points_per_unit = ax.get_window_extent().width/ax.figure.dpi*72/(x1-x0)
            au,av = .945*spans[u]*points_per_unit,.945*spans[v]*points_per_unit
            pu,pv = min(body_width,.52*au),min(body_width,.52*av)
            begin,end = np.clip(1-mid/.14,0,1),np.clip((mid-.86)/.14,0,1)
            begin,end = begin*begin*(3-2*begin),end*end*(3-2*end)
            widths = body_width-(body_width-pu)*begin-(body_width-pv)*end
            assert pu <= au*.52+1e-10 and pv <= av*.52+1e-10
        for pnt,n in [(a,u),(b,v)]:
            error = abs(float(np.angle(np.exp(1j*(np.arctan2(pnt[1],pnt[0])-angles[n])))))
            ENDPOINT_ERRORS.append(error)
            assert error < 1e-10
        ax.add_collection(LineCollection(segments,colors=np.column_stack([rgb,alpha]),linewidths=widths,capstyle='round',antialiased=True,zorder=1))

    def spread_labels(desired,low=-1.16,high=1.16,min_gap=.087):
        desired = np.asarray(desired,dtype=float)
        if len(desired) < 2:
            return np.clip(desired,low,high)
        gap = min(min_gap,(high-low)/(len(desired)-1))
        ys = np.clip(desired.copy(),low,high)
        for i in range(1,len(ys)):
            ys[i] = max(ys[i],ys[i-1]+gap)
        if ys[-1] > high:
            ys -= ys[-1]-high
        for i in range(len(ys)-2,-1,-1):
            ys[i] = min(ys[i],ys[i+1]-gap)
        if ys[0] < low:
            ys += low-ys[0]
        assert np.all(np.diff(ys) >= gap-1e-9)
        return ys

    def external_labels(ax,active,angles):
        nonlocal LABEL_COUNT
        for side in [-1,1]:
            nodes = [n for n in active if (1 if np.cos(angles[n])>=0 else -1) == side]
            nodes.sort(key=lambda n:np.sin(angles[n]))
            ys = spread_labels([np.sin(angles[n])*1.08 for n in nodes])
            for n,y in zip(nodes,ys):
                unit = np.array([np.cos(angles[n]),np.sin(angles[n])])
                start,elbow = unit*1.005,unit*1.065
                end = np.array([side*1.22,y])
                ax.plot([start[0],elbow[0],end[0]],[start[1],elbow[1],end[1]],color='#98A2AC',lw=.38,zorder=3)
                ax.text(side*1.245,y,INFO[n][1],ha='left' if side>0 else 'right',va='center',fontsize=6.8,color='#30343A',zorder=4)
                LABEL_COUNT += 1

    def circle(ax,edges,net):
        angles,spans = layout(net)
        shown = edges[:TOP_INTRA if net == 'intra' else TOP_INTER]
        active = {u for u,v,w in shown}|{v for u,v,w in shown}
        ax.set_xlim(-1.79,1.79)
        ax.set_ylim(-1.32,1.32)
        ax.set_aspect('equal')
        ax.apply_aspect()
        for u,v,w in reversed(shown):
            edge(ax,u,v,w,net,shown[0][2],angles,spans)
        for n in angles:
            theta,half = np.degrees(angles[n]),np.degrees(spans[n])*.475
            ax.add_patch(Wedge((0,0),1,theta-half,theta+half,width=(.030 if net=='intra' else .055),facecolor=color(n,net),edgecolor='white',linewidth=.25 if net=='inter' else .55,zorder=3))
            if net == 'intra':
                a = angles[n]
                pos = np.array([np.cos(a),np.sin(a)])*1.045
                rotation = np.degrees(a)
                ha = 'left'
                if np.cos(a)<0:
                    rotation += 180
                    ha = 'right'
                ax.text(*pos,INFO[n][1],ha=ha,va='center',rotation=rotation,rotation_mode='anchor',fontsize=7.3,color='#333333',zorder=4)
        if net == 'inter':
            external_labels(ax,active,angles)
        ax.axis('off')

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    fig = plt.figure(figsize=(19.5,9.65),facecolor='white')
    fig.text(.01,.955,"A",fontsize=22,weight="bold")
    grid = fig.add_gridspec(2,3,left=.045,right=.996,top=.932,bottom=.022,wspace=.04,hspace=.16)
    for row,net in enumerate(['intra','inter']):
        for col,task in enumerate(TASKS_KEYS):
            ax = fig.add_subplot(grid[row,col])
            circle(ax,data[task,net],net)
            if row == 0:
                ax.set_title(TITLES[col],fontsize=19,weight='bold',pad=14)
    fig.text(.016,.725,f'Within cingulate (top {TOP_INTRA})',rotation=90,ha='center',va='center',fontsize=14,weight='bold')
    fig.text(.016,.235,f'Cingulate to other regions (top {TOP_INTER})',rotation=90,ha='center',va='center',fontsize=14,weight='bold')
    fig.legend(handles=[Patch(facecolor=GROUP_COLORS[g],label=g+' cingulate') for g in GROUPS],loc='center',bbox_to_anchor=(.53,.485),ncol=3,frameon=False,fontsize=11,columnspacing=2)
    assert len(ENDPOINT_ERRORS) == 2*sum(min(len(edges),20 if key[1]=='intra' else 30)
                                          for key,edges in data.items())
    fig.savefig(path,dpi=dpi,facecolor='white')
    plt.close(fig)


def beeswarm(x, phi, names, title, path, dpi, seed):
    """影像特征与年龄、性别共同排序，展示前10项。先取前十再画，避免将其他特征合并到第十行。"""
    top = np.argsort(-np.abs(phi).mean(axis=0),kind='stable')[:10]
    exp = shap.Explanation(values=phi[:,top],data=x[:,top],feature_names=[names[i] for i in top])
    cmap = LinearSegmentedColormap.from_list('blue_red',['#79BDE7','#B9DDF2','#FACAC6','#EB8687','#DD5559'])
    fig,ax = plt.subplots(figsize=(10.6,6.5),facecolor='white')
    fig.subplots_adjust(left=.238,right=.872,bottom=.12,top=.9)
    np.random.seed(seed)
    shap.plots.beeswarm(exp, order=np.arange(len(top)), max_display=len(top),color=cmap,
                        color_bar=False,group_remaining_features=False,show=False,
                        plot_size=None,s=13 if len(x)<200 else 8,ax=ax,alpha=.88)
    ax.set_title(title,fontsize=16,weight='bold',pad=12)
    ax.set_xlabel('SHAP value (final-model log-odds)',fontsize=11,labelpad=8)
    ax.tick_params(axis='both',labelsize=10,colors='black')
    cax = fig.add_axes([.914,.12,.0065,.78])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap=cmap), cax=cax)
    cb.set_ticks([0,1],labels=['Low','High'])
    cb.ax.tick_params(length=0,labelsize=10)
    cb.outline.set_visible(False)
    cb.set_label('Feature value',fontsize=11)
    fig.savefig(path,dpi=dpi,facecolor='white')
    plt.close(fig)
