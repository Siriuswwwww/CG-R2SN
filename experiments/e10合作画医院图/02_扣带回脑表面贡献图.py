# -*- coding: utf-8 -*-
"""绘制原队列和 MCAD 的扣带回内侧面贡献图（两个 PNG）。

直接运行即可，默认保存到 example/project/result/e10/00_医院。
推荐环境：example/user/.conda/envs/nii_read/python.exe
依赖：numpy pandas matplotlib scipy nibabel vtk。

三列依次为 MCI vs NC、MCI vs AD、AD vs NC，每列为左/右内侧面。
采用本地 Brainnetome fsLR 32k 标签及配套表面，不联网下载图谱。
颜色为14个扣带回亚区内部归一化的贡献百分比，两套数据共用 viridis 色阶。
只对显示边界做轻微颜色过渡，不改动原始标签、贡献值或百分比。
MCI vs AD 使用 AD_vs_MCI 模型的绝对贡献，不改变模型标签。
不输出代码之外的分析表、NIfTI 或表面数据文件，不重新训练。

可选命令行参数：--output-dir 路径 --dpi 300
"""

from pathlib import Path
import argparse
import re

import numpy as np
import pandas as pd
import nibabel as nib
from scipy.sparse import coo_matrix, diags
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import vtk
from vtkmodules.util.numpy_support import (
    numpy_to_vtk,
    numpy_to_vtkIdTypeArray,
    vtk_to_numpy,
)


# ---------------------- 可修改的设置 ----------------------
PROJECT_ROOT = Path(r'example/project')
OUTPUT_DIR = PROJECT_ROOT / 'result/e10/00_医院'
SURFACE_DIR = PROJECT_ROOT / 'code/sMRI_net/画图/node_three_row_assets'
TASKS = [
    ('MCI_vs_NC', 'MCI vs NC'),
    ('AD_vs_MCI', 'MCI vs AD'),
    ('AD_vs_NC', 'AD vs NC'),
]
REGION_IDS = np.arange(175, 189)
COLOR_MAP = 'viridis'
DISPLAY_BLEND_ITERATIONS = 4
DISPLAY_BLEND_WEIGHT = 0.45
DISPLAY_BLEND_POWER = 3
SURFACE_SUBDIVISIONS = 1
RENDER_SIZE = (1400, 1050)
# ----------------------------------------------------------


def parse_region_id(region):
    match = re.fullmatch(r'R([1-7])_?([LR])', str(region))
    if match is None:
        raise ValueError(f'无法解析扣带回区域编码：{region}')
    return 175 + 2 * (int(match[1]) - 1) + (match[2] == 'R')


def load_contributions():
    """读取完整14区汇总，核对编号、百分比及其与原始贡献的关系。"""
    cohorts = []
    for external in [False, True]:
        cohort_name = 'MCAD' if external else '原队列'
        root = PROJECT_ROOT / (
            'result/e5/MCAD_external_result_4' if external else 'result/e5/result_4'
        )
        tables = []
        for task, _ in TASKS:
            filename = (
                'cingulate_14_region_contribution.csv'
                if external else 'cingulate_14_region_contribution_ranking.csv'
            )
            path = root / task / 'shap' / filename
            table = pd.read_csv(path)
            if 'BNA_ID' not in table.columns:
                table['BNA_ID'] = table['region'].map(parse_region_id)
            if table['BNA_ID'].duplicated().any():
                raise ValueError(f'脑区编号重复：{path}')
            if set(table['BNA_ID']) != set(REGION_IDS):
                raise ValueError(f'应完整包含175—188这14个脑区：{path}')
            table = table.set_index('BNA_ID').loc[REGION_IDS]
            percent = table['percent'].to_numpy(dtype=float)
            raw = table['contribution'].to_numpy(dtype=float)
            if not np.isfinite(percent).all() or (percent < 0).any():
                raise ValueError(f'贡献百分比含非法值：{path}')
            if not np.isfinite(raw).all() or (raw < 0).any() or raw.sum() <= 0:
                raise ValueError(f'原始贡献值无效：{path}')
            if not np.isclose(percent.sum(), 100, atol=1e-6):
                raise ValueError(f'14区贡献百分比之和不为100%：{path}')
            if not np.allclose(percent, 100 * raw / raw.sum(), atol=1e-6):
                raise ValueError(f'贡献百分比与原始贡献不一致：{path}')
            tables.append(percent)
            print(f'[数据] {cohort_name} | {task}：14个脑区，合计 {percent.sum():.2f}%')
        cohorts.append(np.array(tables))
    return cohorts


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--dpi', type=int, default=300)
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error('dpi 必须为正整数')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cohorts = load_contributions()
    all_values = np.concatenate(cohorts)
    vmin = float(np.floor(all_values.min() * 2) / 2)
    vmax = float(np.ceil(all_values.max() * 2) / 2)
    if vmax <= vmin:
        vmax = vmin + 1
    norm = Normalize(vmin, vmax)
    cmap = plt.get_cmap(COLOR_MAP)
    renderer = BrainRenderer(load_surfaces(), norm, cmap)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})
    try:
        for cohort_index, values in enumerate(cohorts):
            fig = plt.figure(figsize=(17.5, 4), facecolor='white')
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
            filename = (
                '03_原队列_扣带回脑表面贡献.png'
                if cohort_index == 0 else '04_MCAD_扣带回脑表面贡献.png'
            )
            path = args.output_dir / filename
            fig.savefig(path, dpi=args.dpi, facecolor='white')
            plt.close(fig)
            print(f'[已保存] {path}')
    finally:
        renderer.close()
    print(f'两套数据共用色阶：{vmin:g}%—{vmax:g}%；颜色表示14区内部贡献占比。')


if __name__ == '__main__':
    main()
