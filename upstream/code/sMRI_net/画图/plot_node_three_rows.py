"""绘制AD−NC、MCI−NC三排节点差异脑图，保存PNG/PDF并调用plt.show()。

直接运行即可。三排依次为：不透明外侧皮层、不透明内侧皮层、
半透明皮层与深部解剖结构。三个指标横排，绘图不包括小脑。
读取已有节点统计结果，不重新检验、不修改原p/q值。

注意：这是表面显示，并非全部显著体素的完整可见图。
"""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to
from scipy.ndimage import gaussian_filter
import vtk
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
import matplotlib


# ====================== 可以修改的设置 ======================
BASE_DIR = Path(__file__).resolve().parent
STATISTICS_FILE = BASE_DIR / 'node_surface_assets' / 'node_statistics.npz'
SUPPORT_FILE = BASE_DIR / 'node_surface_assets' / 'common_node_support.nii.gz'
ASSET_DIR = BASE_DIR / 'node_three_row_assets'
OUTPUT_DIR = Path(r'example/project\result\e10\new_sub')

HIGHER_COLOR = '#A93B53'
LOWER_COLOR = '#134970'
FDR_THRESHOLD = 0.05
BLOCK_SIZE = 6
PNG_DPI = 230
SAVE_PDF = True
SHOW_PLOTS = True                 # 默认最后调用plt.show()，同时显示两张图
TRANSPARENT_OPACITY = 0.13
# ===========================================================

METRICS = ['Degree', 'Nodal clustering', 'Nodal efficiency']
CONTRASTS = ['AD - NC', 'MCI - NC']
ROW_NAMES = ['Lateral cortex', 'Medial cortex', 'Transparent + deep']
DEEP_REGIONS = [
    ('Amygdala', [211, 213], [212, 214]),
    ('Hippocampus', [215, 217], [216, 218]),
    ('Caudate', [219, 227], [220, 228]),
    ('Pallidum', [221], [222]),
    ('Accumbens', [223], [224]),
    ('Putamen', [225, 229], [226, 230]),
    ('Thalamus', list(range(231, 247, 2)), list(range(232, 247, 2))),
]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rgb(color):
    return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], np.uint8)


def normal_mesh(poly):
    filt = vtk.vtkPolyDataNormals()
    filt.SetInputData(poly)
    filt.SplittingOff()
    filt.ConsistencyOn()
    filt.AutoOrientNormalsOn()
    filt.ComputePointNormalsOn()
    filt.Update()
    result = vtk.vtkPolyData()
    result.DeepCopy(filt.GetOutput())
    return result


def read_cortical_mesh(path):
    arrays = nib.load(path).darrays
    vertices, faces = [a.data for a in arrays[:2]]
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(vertices, deep=True))
    connectivity = np.column_stack((np.full(len(faces), 3), faces)).astype(np.int64).ravel()
    cells = vtk.vtkCellArray()
    cells.ImportLegacyFormat(numpy_to_vtkIdTypeArray(connectivity, deep=True))
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)
    return normal_mesh(poly)


def make_anatomical_mesh(mask, affine):
    # 仅平滑解剖模板的形状；不平滑beta、p、q，不增加显著节点。
    volume = gaussian_filter(np.pad(mask.astype(np.float32), 2), sigma=.8)
    image = vtk.vtkImageData()
    image.SetDimensions(volume.shape)
    spacing = nib.affines.voxel_sizes(affine)
    image.SetSpacing(*spacing)
    image.SetOrigin(*(affine[:3, 3] - 2 * spacing))
    image.GetPointData().SetScalars(numpy_to_vtk(volume.ravel(order='F'), deep=True))
    contour = vtk.vtkFlyingEdges3D()
    contour.SetInputData(image)
    contour.SetValue(0, .5)
    smooth = vtk.vtkWindowedSincPolyDataFilter()
    smooth.SetInputConnection(contour.GetOutputPort())
    smooth.SetNumberOfIterations(35)
    smooth.SetPassBand(.06)
    smooth.NormalizeCoordinatesOn()
    smooth.BoundarySmoothingOff()
    smooth.FeatureEdgeSmoothingOff()
    smooth.Update()
    return normal_mesh(smooth.GetOutput())


class PlotData:
    def __init__(self, statistics, support_path, assets):
        self.statistics_path = statistics
        self.statistics_hash = sha256(statistics)
        with np.load(statistics, allow_pickle=False) as archive:
            self.xyz, self.beta, self.q = [archive[k].copy() for k in ('xyz', 'beta', 'q')]
        expected = (2, len(self.xyz), 3)
        if self.xyz.ndim != 2 or self.xyz.shape[1] != 3:
            raise ValueError('xyz必须为节点数×3的世界坐标数组。')
        if self.beta.shape != expected or self.q.shape != expected:
            raise ValueError('beta/q必须按AD−NC、MCI−NC排列，形状为(2, 节点数, 3)。')
        if not all(np.isfinite(a).all() for a in (self.xyz, self.beta, self.q)):
            raise ValueError('输入统计数组含非有限值。')
        if not np.all((self.q >= 0) & (self.q <= 1)):
            raise ValueError('q值必须在0到1之间。')
        self.reference = nib.load(support_path)
        self.support = np.asarray(self.reference.dataobj) > 0
        if self.support.ndim != 3:
            raise ValueError('支持图必须为三维图像。')
        self.inverse = np.linalg.inv(self.reference.affine)
        coordinates = nib.affines.apply_affine(self.inverse, self.xyz)
        ijk = np.rint(coordinates).astype(int)
        if not np.allclose(coordinates, ijk, atol=1e-6) or not np.all(ijk % BLOCK_SIZE == BLOCK_SIZE // 2):
            raise ValueError('节点坐标不符合原6mm空间块的中心规则。请核对统计文件和支持图。')
        if not np.all((ijk >= 0) & (ijk < np.array(self.reference.shape))):
            raise ValueError('节点坐标超出支持图。')
        grid = tuple((np.array(self.reference.shape) + BLOCK_SIZE - 1) // BLOCK_SIZE)
        block_ijk = ijk // BLOCK_SIZE
        flat = np.ravel_multi_index(block_ijk.T, grid)
        if len(np.unique(flat)) != len(self.xyz):
            raise ValueError('存在多个节点对应同一空间块的情况。')
        lookup = np.zeros(grid, np.int32)
        lookup[tuple(block_ijk.T)] = np.arange(1, len(self.xyz) + 1)
        index = np.indices(self.reference.shape, dtype=np.int16)
        self.node_volume = lookup[index[0] // BLOCK_SIZE, index[1] // BLOCK_SIZE, index[2] // BLOCK_SIZE]
        self.node_volume[~self.support] = 0
        atlas_image = nib.load(assets / 'BN274_anatomy.nii.gz')
        # 最近邻仅统一网格；没有估计额外配准，也没有重采样统计值。
        self.atlas = np.rint(resample_from_to(atlas_image, (self.reference.shape, self.reference.affine), order=0).get_fdata()).astype(np.int16)
        self.canonical = nib.as_closest_canonical(nib.Nifti1Image(self.atlas, self.reference.affine))
        rotation = self.canonical.affine[:3, :3]
        if not np.allclose(rotation, np.diag(np.diag(rotation))) or not np.all(np.diag(rotation) > 0):
            raise ValueError('体积绘图要求轴对齐的RAS参考网格。')
        self.atlas_ras = np.asarray(self.canonical.dataobj)
        self.cortex = {}
        self.deep = {'L': [], 'R': []}
        for hemi in ('L', 'R'):
            poly = read_cortical_mesh(assets / f'tpl-fsLR_den-32k_hemi-{hemi}_midthickness.surf.gii')
            ids = self.sample(poly)
            annotation = nib.load(assets / f'Fan_2016.32k.{hemi}.label.gii').darrays[0].data
            if len(ids) != len(annotation):
                raise ValueError('皮层表面与内侧壁标签的顶点数不匹配。')
            ids[annotation == 0] = 0  # 内侧非皮层壁保持浅灰，不贴统计值。
            self.cortex[hemi] = (poly, ids)
            print(f'[映射] {hemi}皮层：{len(np.unique(ids[ids > 0])):,}个原节点', flush=True)
        for name, left, right in DEEP_REGIONS:
            for hemi, labels in (('L', left), ('R', right)):
                if min(labels) < 211 or max(labels) > 246:
                    raise ValueError('深部模型标签越界。')
                poly = make_anatomical_mesh(np.isin(self.atlas_ras, labels), self.canonical.affine)
                ids = self.sample(poly, labels)
                self.deep[hemi].append((poly, ids))
                print(f'[映射] {hemi} {name}：{len(np.unique(ids[ids > 0])):,}个原节点', flush=True)

    def sample(self, poly, allowed=None):
        points = vtk_to_numpy(poly.GetPoints().GetData())
        normals = vtk_to_numpy(poly.GetPointData().GetNormals())
        ids = np.zeros(len(points), np.int32)
        depths = (0, .4, .8) if allowed is None else (.35, .85, 1.35, 1.85)
        # 选择第一个解剖有效采样点，选择过程不参考显著性或方向。
        for depth in depths:
            index = np.rint(nib.affines.apply_affine(self.inverse, points - depth * normals)).astype(int)
            inside = np.all((index >= 0) & (index < np.array(self.reference.shape)), axis=1)
            selected = np.flatnonzero(inside & (ids == 0))
            atlas_ids = self.atlas[tuple(index[selected].T)]
            node_ids = self.node_volume[tuple(index[selected].T)]
            valid = (node_ids > 0) & (atlas_ids < 247)  # 不显示小脑标签247—274。
            if allowed is not None:
                valid &= np.isin(atlas_ids, allowed)
            ids[selected[valid]] = node_ids[valid]
        return ids

    def actor(self, poly, ids, contrast, metric, cortex=False):
        mesh = vtk.vtkPolyData()
        mesh.DeepCopy(poly)
        colors = np.full((len(ids), 3), 233 if cortex else 222, np.uint8)
        valid = ids > 0
        significant = np.zeros(len(ids), bool)
        positive = np.zeros(len(ids), bool)
        significant[valid] = self.q[contrast, ids[valid] - 1, metric] < FDR_THRESHOLD
        positive[valid] = self.beta[contrast, ids[valid] - 1, metric] > 0
        colors[significant & positive] = rgb(HIGHER_COLOR)
        colors[significant & ~positive] = rgb(LOWER_COLOR)
        mesh.GetPointData().SetScalars(numpy_to_vtk(colors, deep=True))
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(mesh)
        mapper.SetScalarModeToUsePointData()
        mapper.SetColorModeToDirectScalars()
        mapper.ScalarVisibilityOn()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetAmbient(.4 if cortex else .23)
        prop.SetDiffuse(.6 if cortex else .7)
        prop.SetSpecular(.02 if cortex else .09)
        prop.SetSpecularPower(22)
        prop.SetInterpolationToPhong()
        return actor


class Renderer:
    def __init__(self):
        self.window = vtk.vtkRenderWindow()
        self.window.SetOffScreenRendering(1)
        self.window.SetSize(760, 650)
        self.window.SetMultiSamples(0)
        self.window.SetAlphaBitPlanes(1)
        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(1, 1, 1)
        self.renderer.SetUseDepthPeeling(True)
        self.renderer.SetMaximumNumberOfPeels(100)
        self.renderer.SetOcclusionRatio(0)
        self.renderer.SetUseFXAA(True)
        self.renderer.AutomaticLightCreationOff()
        for position, intensity in (((-.55, .75, 1), .92), ((.8, -.4, .6), .29), ((0, -.7, -.4), .1)):
            light = vtk.vtkLight()
            light.SetLightTypeToCameraLight()
            light.SetPosition(*position)
            light.SetFocalPoint(0, 0, 0)
            light.SetIntensity(intensity)
            self.renderer.AddLight(light)
        self.window.AddRenderer(self.renderer)

    def render(self, cortical, deep, hemi, row):
        self.renderer.RemoveAllViewProps()
        transparent = row == 2
        medial = row > 0
        cortical.GetProperty().SetOpacity(TRANSPARENT_OPACITY if transparent else 1)
        self.renderer.AddActor(cortical)
        if transparent:
            for actor in deep:
                self.renderer.AddActor(actor)
        focal = np.array([-29 if hemi == 'L' else 29, -17, 13])
        direction = np.array([(-1 if hemi == 'L' else 1) * (-1 if medial else 1), .2 if medial else -.08, .12 if medial else .04])
        direction /= np.linalg.norm(direction)
        camera = self.renderer.GetActiveCamera()
        camera.SetFocalPoint(*focal)
        camera.SetPosition(*(focal + 500 * direction))
        camera.SetViewUp(0, 0, 1)
        camera.ParallelProjectionOn()
        camera.SetParallelScale(86)
        self.renderer.ResetCameraClippingRange()
        self.window.Render()
        capture = vtk.vtkWindowToImageFilter()
        capture.SetInput(self.window)
        capture.SetInputBufferTypeToRGB()
        capture.ReadFrontBufferOff()
        capture.Update()
        image = capture.GetOutput()
        width, height, _ = image.GetDimensions()
        return np.flipud(vtk_to_numpy(image.GetPointData().GetScalars()).reshape(height, width, 3)).copy()

    def close(self):
        self.window.Finalize()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--statistics', type=Path, default=STATISTICS_FILE)
    parser.add_argument('--support', type=Path, default=SUPPORT_FILE)
    parser.add_argument('--assets', type=Path, default=ASSET_DIR)
    parser.add_argument('--output', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--no-show', action='store_true', help='仅保存，不打开Matplotlib窗口')
    parser.add_argument('--no-pdf', action='store_true', help='仅保存PNG')
    return parser.parse_args()


def main():
    args = parse_args()
    show = SHOW_PLOTS and not args.no_show
    # 默认保留交互后端；仅显式--no-show时使用Agg。
    if not show:
        matplotlib.use('Agg')
    elif matplotlib.get_backend().lower() in {'agg', 'pdf', 'ps', 'svg', 'cairo', 'template'}:
        matplotlib.use('TkAgg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    required = [args.statistics, args.support, args.assets / 'BN274_anatomy.nii.gz']
    for hemi in ('L', 'R'):
        required += [args.assets / f'tpl-fsLR_den-32k_hemi-{hemi}_midthickness.surf.gii',
                     args.assets / f'Fan_2016.32k.{hemi}.label.gii']
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f'缺少配套文件：{path}')
    if not 0 < FDR_THRESHOLD < 1:
        raise ValueError('FDR_THRESHOLD必须在0和1之间。')
    args.output.mkdir(parents=True, exist_ok=True)
    print(f'[绘图] 输出目录：{args.output}', flush=True)
    print(f'[绘图] plt.show：{show}；后端：{matplotlib.get_backend()}', flush=True)
    print('[说明] 本图是皮层与深部结构的表面展示，不保证全部显著体素都可见。', flush=True)
    data = PlotData(args.statistics, args.support, args.assets)
    renderer = Renderer()
    figures, outputs, coverage = [], [], []
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    try:
        for contrast, name in enumerate(CONTRASTS):
            fig = plt.figure(figsize=(15.6, 8.8), facecolor='white')
            figures.append(fig)
            outer = fig.add_gridspec(1, 3, left=.027, right=.99, bottom=.065, top=.895, wspace=.04)
            for metric, metric_name in enumerate(METRICS):
                cortical = {h: data.actor(*data.cortex[h], contrast, metric, cortex=True) for h in ('L', 'R')}
                deep = {h: [data.actor(poly, ids, contrast, metric) for poly, ids in data.deep[h]] for h in ('L', 'R')}
                inner = outer[metric].subgridspec(3, 2, wspace=-.075, hspace=-.06)
                for row in range(3):
                    for col, hemi in enumerate(('L', 'R')):
                        ax = fig.add_subplot(inner[row, col])
                        ax.imshow(renderer.render(cortical[hemi], deep[hemi], hemi, row))
                        ax.axis('off')
                        ax.text(.1 if col == 0 else .9, .93, hemi, ha='left' if col == 0 else 'right',
                                transform=ax.transAxes, fontweight='bold')
                bounds = outer[metric].get_position(fig)
                fig.text((bounds.x0 + bounds.x1) / 2, .926, metric_name, ha='center', fontsize=14, fontweight='bold')
                mapped = set()
                for hemi in ('L', 'R'):
                    for ids in [data.cortex[hemi][1]] + [ids for _, ids in data.deep[hemi]]:
                        ids = ids[ids > 0]
                        mapped.update(ids[data.q[contrast, ids - 1, metric] < FDR_THRESHOLD].tolist())
                record = dict(contrast=name, metric=metric_name,
                              all_input_significant_nodes=int(np.sum(data.q[contrast, :, metric] < FDR_THRESHOLD)),
                              significant_nodes_with_surface_samples=len(mapped))
                coverage.append(record)
                print(f'[绘图] {name} / {metric_name}：三排完成；{len(mapped):,}个显著原节点进入表面采样', flush=True)
            for label, y in zip(ROW_NAMES, (.76, .48, .20)):
                fig.text(.009, y, label, rotation=90, ha='center', va='center', fontsize=10, color='#555555')
            fig.text(.018, .99, name, va='top', fontsize=19, fontweight='bold')
            fig.legend(handles=[Patch(facecolor=HIGHER_COLOR, label='Higher than NC'),
                                Patch(facecolor=LOWER_COLOR, label='Lower than NC')],
                       loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(.5, .01), fontsize=11)
            stem = 'AD_vs_NC' if contrast == 0 else 'MCI_vs_NC'
            stem += '_three_rows_no_cerebellum'
            extensions = ['png', 'pdf'] if SAVE_PDF and not args.no_pdf else ['png']
            for extension in extensions:
                target = args.output / f'{stem}.{extension}'
                fig.savefig(target, dpi=PNG_DPI, facecolor='white')
                outputs.append(str(target))
                print(f'[保存] {target}  {target.stat().st_size / 1e6:.2f} MB', flush=True)
    finally:
        renderer.close()
    if sha256(args.statistics) != data.statistics_hash:
        raise RuntimeError('统计源文件发生变化，请核对。')
    settings = dict(statistics_file=str(args.statistics.resolve()), statistics_sha256=data.statistics_hash,
                    support_file=str(args.support.resolve()), asset_directory=str(args.assets.resolve()),
                    input_sha256={str(p.resolve()): sha256(p) for p in required},
                    statistics_recomputed=False, fdr_threshold=FDR_THRESHOLD, colors=dict(higher=HIGHER_COLOR, lower=LOWER_COLOR),
                    rows=ROW_NAMES, outputs=outputs, show_plots=show, surface_sample_counts=coverage,
                    mapping='6mm original block supports; first anatomically valid nearest-voxel sample; no p/q interpolation',
                    smoothing='Anatomical template geometry only; RGB display interpolated between mesh vertices',
                    cerebellum_exclusion='No cerebellar models; atlas labels >=247 excluded from sampling. Cross-boundary blocks can retain non-cerebellar portions.',
                    limitation='Partial surface visualization; includes neither every significant node nor guaranteed visibility of mapped nodes. Unmapped/unassigned nodes are not evidence of abnormal anatomy.')
    setting_path = args.output / 'node_three_rows_plot_settings.json'
    setting_path.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[保存] {setting_path}', flush=True)
    if show:
        print('[显示] 两张图已保存，现调用plt.show()；关闭两个窗口后程序结束。', flush=True)
        plt.show()
    for fig in figures:
        plt.close(fig)
    print('[完成] 原统计结果未改变。', flush=True)


if __name__ == '__main__':
    main()
