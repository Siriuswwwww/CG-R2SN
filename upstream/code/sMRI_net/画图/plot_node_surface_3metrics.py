"""重绘三个节点指标的皮层差异图。直接运行，或 python 本文件.py --output 输出目录。

读取随代码保存的已完成统计结果，不重新计算检验。
每项指标：上排左/右外侧，下排左/右内侧；三个指标横排。
中央非皮层内侧壁以浅灰色填充，不承载统计结果，也不代表小脑。
"""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import nibabel as nib
import vtk
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
import matplotlib

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# ====================== 可修改的设置 ======================
BASE_DIR = Path(__file__).resolve().parent
ASSET_DIR = BASE_DIR / "node_surface_assets"
STATISTICS_FILE = ASSET_DIR / "node_statistics.npz"
SUPPORT_FILE = ASSET_DIR / "common_node_support.nii.gz"
SURFACE_DIR = ASSET_DIR / "fsaverage5"
OUTPUT_DIR = Path(r"example/project\result\e10\new_sub\2node")

HIGHER_COLOR = "#A93B53"
LOWER_COLOR = "#134970"
FDR_THRESHOLD = 0.05
GRAY_LEVEL = 0.92
SULCAL_CONTRAST = 0.035
PNG_DPI = 230
SAVE_PDF = True
# ========================================================

METRICS = ["Degree", "Nodal clustering", "Nodal efficiency"]
CONTRASTS = ["AD - NC", "MCI - NC"]
VIEWS = [(0, 0, "left", "lateral", "L"),
         (0, 1, "right", "lateral", "R"),
         (1, 0, "left", "medial", "L"),
         (1, 1, "right", "medial", "R")]


def rgb(color):
    return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)]) / 255


def load_gifti(path):
    return nib.load(str(path)).darrays


def submesh(poly, keep):
    ids = vtk.vtkIdList()
    for i in np.flatnonzero(keep):
        ids.InsertNextId(int(i))
    extract = vtk.vtkExtractCells()
    extract.SetInputData(poly)
    extract.SetCellList(ids)
    geometry = vtk.vtkGeometryFilter()
    geometry.SetInputConnection(extract.GetOutputPort())
    geometry.Update()
    result = vtk.vtkPolyData()
    result.DeepCopy(geometry.GetOutput())
    return result


def prepare_data():
    if not 0 < FDR_THRESHOLD < 1:
        raise ValueError("FDR_THRESHOLD必须在0和1之间")
    for path in (STATISTICS_FILE, SUPPORT_FILE):
        if not path.is_file():
            raise FileNotFoundError(f"缺少配套数据：{path}。请保留node_surface_assets文件夹。")
    with np.load(STATISTICS_FILE, allow_pickle=False) as archive:
        data = {key: archive[key].copy() for key in ("xyz", "beta", "t", "p", "q")}
    xyz = data["xyz"]
    expected = (2, len(xyz), 3)
    for key in ("beta", "t", "p", "q"):
        if data[key].shape != expected or not np.isfinite(data[key]).all():
            raise ValueError(f"统计数组异常：{key}")
    if not np.all((data["q"] >= 0) & (data["q"] <= 1)):
        raise ValueError("q值必须在0—1之间")

    support_img = nib.load(SUPPORT_FILE)
    support = np.asarray(support_img.dataobj) > 0
    affine = support_img.affine
    ijk_float = nib.affines.apply_affine(np.linalg.inv(affine), xyz)
    ijk = np.rint(ijk_float).astype(int)
    if not np.allclose(ijk_float, ijk, atol=1e-6) or not np.all(ijk % 6 == 3):
        raise ValueError("节点坐标与原6mm块网格不一致")
    grid = tuple((np.array(support.shape) + 5) // 6)
    flat = np.ravel_multi_index((ijk // 6).T, grid)
    if len(np.unique(flat)) != len(xyz):
        raise ValueError("多个节点对应同一块")
    lookup = np.zeros(grid, dtype=np.int32)
    lookup[tuple((ijk // 6).T)] = np.arange(1, len(xyz) + 1)
    indices = np.indices(support.shape, dtype=np.int16)
    labels = lookup[indices[0] // 6, indices[1] // 6, indices[2] // 6]
    labels[~support] = 0

    hemispheres = {}
    for hemi, short in (("left", "lh"), ("right", "rh")):
        pial = load_gifti(SURFACE_DIR / f"pial_{hemi}.gii.gz")
        white = load_gifti(SURFACE_DIR / f"white_{hemi}.gii.gz")
        vertices, faces = pial[0].data, pial[1].data
        if not np.array_equal(faces, white[1].data):
            raise ValueError("白质面和软脑膜面的顶点顺序不匹配")
        thickness = load_gifti(SURFACE_DIR / f"thick_{hemi}.gii.gz")[0].data
        sulc = load_gifti(SURFACE_DIR / f"sulc_{hemi}.gii.gz")[0].data

        # 在皮层厚度50%处取一个离散样本，不平均/插值p值或q值。
        midpoint = (vertices + white[0].data) / 2
        sample_ijk = np.rint(nib.affines.apply_affine(np.linalg.inv(affine), midpoint)).astype(int)
        inside = np.all((sample_ijk >= 0) & (sample_ijk < np.array(support.shape)), axis=1)
        sampled = np.zeros(len(vertices), dtype=int)
        sampled[inside] = labels[tuple(sample_ijk[inside].T)]
        valid = inside & (sampled > 0) & (thickness > 0.1)
        valid &= midpoint[:, 0] < 0 if hemi == "left" else midpoint[:, 0] > 0
        ids = np.full(len(vertices), -1, dtype=int)
        ids[valid] = sampled[valid] - 1

        annotation, _, names = nib.freesurfer.read_annot(SURFACE_DIR / f"{short}.aparc.annot")
        if len(annotation) != len(vertices):
            raise ValueError("解剖标签与表面顶点数不匹配")
        excluded = [i for i, name in enumerate(names)
                    if name.decode().lower() in ("unknown", "corpuscallosum")]
        wall = np.isin(annotation, excluded) | (annotation < 0)
        wall_faces = np.sum(wall[faces], axis=1) >= 2
        gray = GRAY_LEVEL - SULCAL_CONTRAST * np.tanh(np.mean(sulc[faces], axis=1))

        points = vtk.vtkPoints()
        points.SetData(numpy_to_vtk(vertices, deep=True))
        cells = vtk.vtkCellArray()
        connectivity = np.column_stack((np.full(len(faces), 3), faces)).astype(np.int64).ravel()
        cells.ImportLegacyFormat(numpy_to_vtkIdTypeArray(connectivity, deep=True))
        poly = vtk.vtkPolyData()
        poly.SetPoints(points)
        poly.SetPolys(cells)
        normals = vtk.vtkPolyDataNormals()
        normals.SetInputData(poly)
        normals.SplittingOff()
        normals.ConsistencyOn()
        normals.AutoOrientNormalsOn()
        normals.Update()
        hemispheres[hemi] = dict(ids=ids, faces=faces, wall_faces=wall_faces,
            background=np.repeat(gray[:, None], 3, axis=1), poly=normals.GetOutput())
        print(f"[映射] {hemi}: {valid.sum():,}个表面顶点，对应{len(np.unique(ids[valid])):,}个原节点", flush=True)
    return data, hemispheres


class Renderer:
    def __init__(self, data, hemispheres):
        self.data, self.hemispheres = data, hemispheres
        self.window = vtk.vtkRenderWindow()
        self.window.SetOffScreenRendering(1)
        self.window.SetSize(760, 620)
        self.window.SetMultiSamples(0)
        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(1, 1, 1)
        self.renderer.SetUseFXAA(True)
        self.renderer.AutomaticLightCreationOff()
        for position, intensity in (((-.3, .5, 1), .85), ((.8, -.3, .8), .25)):
            light = vtk.vtkLight()
            light.SetLightTypeToCameraLight()
            light.SetPosition(*position)
            light.SetFocalPoint(0, 0, 0)
            light.SetIntensity(intensity)
            self.renderer.AddLight(light)
        self.window.AddRenderer(self.renderer)

    def render(self, contrast, metric, hemi, view):
        h = self.hemispheres[hemi]
        ids, faces = h["ids"], h["faces"]
        valid = ids >= 0
        significant = np.zeros(len(ids), dtype=bool)
        vertex_t = np.zeros(len(ids))
        significant[valid] = self.data["q"][contrast, ids[valid], metric] < FDR_THRESHOLD
        vertex_t[valid] = self.data["t"][contrast, ids[valid], metric]
        tri_t = vertex_t[faces]
        colored = np.all(significant[faces], axis=1)
        colored &= np.all(tri_t > 0, axis=1) | np.all(tri_t < 0, axis=1)
        colors = h["background"].copy()
        colors[colored & (tri_t.mean(axis=1) > 0)] = rgb(HIGHER_COLOR)
        colors[colored & (tri_t.mean(axis=1) < 0)] = rgb(LOWER_COLOR)
        scalars = numpy_to_vtk(np.clip(colors * 255, 0, 255).astype(np.uint8), deep=True)
        h["poly"].GetCellData().SetScalars(scalars)
        poly = submesh(h["poly"], ~h["wall_faces"]) if view == "medial" else h["poly"]
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        mapper.SetScalarModeToUseCellData()
        mapper.SetColorModeToDirectScalars()
        mapper.ScalarVisibilityOn()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetAmbient(.62)
        actor.GetProperty().SetDiffuse(.38)
        actor.GetProperty().SetSpecular(0)
        actor.GetProperty().SetInterpolationToPhong()
        self.renderer.RemoveAllViewProps()
        self.renderer.AddActor(actor)
        if view == "medial":
            wall_mapper = vtk.vtkPolyDataMapper()
            wall_mapper.SetInputData(submesh(h["poly"], h["wall_faces"]))
            wall_mapper.ScalarVisibilityOff()
            wall_actor = vtk.vtkActor()
            wall_actor.SetMapper(wall_mapper)
            wall_actor.GetProperty().SetColor(GRAY_LEVEL, GRAY_LEVEL, GRAY_LEVEL)
            wall_actor.GetProperty().SetAmbient(.62)
            wall_actor.GetProperty().SetDiffuse(.38)
            wall_actor.GetProperty().SetSpecular(0)
            wall_actor.GetProperty().SetInterpolationToPhong()
            self.renderer.AddActor(wall_actor)
        focal = np.array([-32 if hemi == "left" else 32, -18, 14])
        direction = (-1 if hemi == "left" else 1) * (1 if view == "lateral" else -1)
        camera = self.renderer.GetActiveCamera()
        camera.SetFocalPoint(*focal)
        camera.SetPosition(*(focal + [direction * 500, 0, 0]))
        camera.SetViewUp(0, 0, 1)
        camera.ParallelProjectionOn()
        camera.SetParallelScale(88)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR, help="图片输出目录")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data, hemispheres = prepare_data()
    renderer = Renderer(data, hemispheres)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    saved = []
    try:
        for c, contrast in enumerate(CONTRASTS):
            fig = plt.figure(figsize=(15.6, 6.0), facecolor="white")
            outer = fig.add_gridspec(1, 3, left=.012, right=.99, bottom=.085, top=.86, wspace=.045)
            for m, metric in enumerate(METRICS):
                inner = outer[m].subgridspec(2, 2, wspace=-.075, hspace=-.06)
                for row, col, hemi, view, label in VIEWS:
                    ax = fig.add_subplot(inner[row, col])
                    ax.imshow(renderer.render(c, m, hemi, view))
                    ax.axis("off")
                    ax.text(.10 if col == 0 else .90, .92, label, transform=ax.transAxes,
                        fontsize=10, fontweight="bold", ha="left" if col == 0 else "right")
                bounds = outer[m].get_position(fig)
                fig.text((bounds.x0 + bounds.x1) / 2, .903, metric, ha="center", va="center", fontsize=14, fontweight="bold")
                print(f"[绘图] {contrast}: {metric}", flush=True)
            fig.text(.018, .99, contrast, ha="left", va="top", fontsize=19, fontweight="bold")
            fig.legend(handles=[Patch(facecolor=HIGHER_COLOR, label="Higher than NC"),
                                Patch(facecolor=LOWER_COLOR, label="Lower than NC")],
                       loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, .018), fontsize=11)
            stem = "AD_vs_NC_three_metrics_2x2_filled" if c == 0 else "MCI_vs_NC_three_metrics_2x2_filled"
            for extension in (["png", "pdf"] if SAVE_PDF else ["png"]):
                path = args.output / f"{stem}.{extension}"
                fig.savefig(path, dpi=PNG_DPI, facecolor="white", bbox_inches="tight", pad_inches=.07)
                saved.append(str(path))
                print(f"[保存] {path}", flush=True)
            plt.show()
            plt.close(fig)
    finally:
        renderer.window.Finalize()
    settings = dict(statistics_file=str(STATISTICS_FILE), statistics_sha256=hashlib.sha256(STATISTICS_FILE.read_bytes()).hexdigest(),
        statistics_recomputed=False, fdr_threshold=FDR_THRESHOLD,
        colors=dict(higher=HIGHER_COLOR, lower=LOWER_COLOR), outputs=saved,
        layout="三个指标横排；每项上排左右外侧、下排左右内侧；中央浅灰填充",
        interpretation="原6mm块节点统计结果的标准皮层表面显示；颜色仅表示方向，不代表效应量；不展示皮层下或小脑统计结果；不是新的表面顶点检验。")
    (args.output / "plot_settings.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"完成：{args.output}", flush=True)


if __name__ == "__main__":
    main()
