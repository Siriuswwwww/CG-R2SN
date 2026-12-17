"""Exploratory brain2net cohort statistics; interactive input/output paths.

Dependencies: numpy scipy matplotlib. No input files are modified.
Full common-node strengths are exact under the existing R=ZZ.T model.
Heatmaps and edge statistics are explicitly sampled, not full network matrices.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def log(text):
    print(f"[stats] {text}", flush=True)


def csv_write(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def json_write(path, data):
    def convert(value):
        if isinstance(value, dict):
            return {k: convert(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [convert(v) for v in value]
        if isinstance(value, np.ndarray):
            return convert(value.tolist())
        if isinstance(value, (float, np.floating)):
            return float(value) if np.isfinite(value) else None
        if isinstance(value, np.integer):
            return int(value)
        return value
    path.write_text(json.dumps(convert(data), ensure_ascii=False, indent=2), encoding="utf-8")


def factors(features):
    # Reproduce brain2net.network.standardize and _row_norm (float32 order).
    x = np.asarray(features, dtype=np.float32).astype(np.float64)
    sd = x.std(axis=0, ddof=1)
    sd[sd == 0] = 1
    z = ((x - x.mean(axis=0)) / sd).astype(np.float32)
    z = z - z.mean(axis=1, keepdims=True)
    norm = np.sqrt((z * z).sum(axis=1, keepdims=True))
    norm[norm == 0] = 1
    return z / norm


def pearson(a, b):
    keep = np.isfinite(a) & np.isfinite(b)
    if keep.sum() < 3 or np.std(a[keep]) == 0 or np.std(b[keep]) == 0:
        return float("nan")
    return float(np.corrcoef(a[keep], b[keep])[0, 1])


def spearman(a, b):
    keep = np.isfinite(a) & np.isfinite(b)
    if keep.sum() < 3 or np.std(a[keep]) == 0 or np.std(b[keep]) == 0:
        return float("nan")
    # Deliberately discard p-values: edges are not independent observations.
    return float(spearmanr(a[keep], b[keep]).statistic)


def edges_from(z, ii, jj):
    return np.einsum("ij,ij->i", z[ii], z[jj], optimize=True).astype(np.float64)


def figure_save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(out / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def matrix_plot(a, out, name, title, labels=None, cmap="coolwarm", limits=None):
    fig, ax = plt.subplots(figsize=(8, 7))
    kwargs = {} if limits is None else dict(vmin=limits[0], vmax=limits[1])
    image = ax.imshow(a, cmap=cmap, **kwargs)
    ax.set_title(title)
    if labels is not None:
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
    else:
        ax.set_xlabel("Shared preview node index (not atlas regions)")
        ax.set_ylabel("Shared preview node index (not atlas regions)")
    fig.colorbar(image, ax=ax, shrink=.8)
    figure_save(fig, out, name)


def discover(root, output):
    records = []
    excluded = []
    for path in sorted(root.rglob("*feat39_3mm_nz.npz")):
        if output == path.parent or output in path.parents:
            continue
        suffix = "feat39_3mm_nz.npz"
        prefix = path.name[:-len(suffix)]
        matrix = path.parent / (prefix + "corr_3mm.npy")
        subject = str(path.parent.relative_to(root)) or path.parent.name
        if subject == ".":
            subject = root.name
        if not matrix.is_file():
            excluded.append(dict(subject=subject, reason="missing corr_3mm.npy", file=str(path)))
            continue
        try:
            with np.load(path, allow_pickle=False) as f:
                x = np.asarray(f["features"], dtype=np.float32)
                xyz = np.asarray(f["xyz"], dtype=np.float64)
            if x.ndim != 2 or x.shape[0] < 3 or x.shape[1] != 39:
                raise ValueError("expected at least 3 nodes and exactly 39 features")
            if xyz.shape != (len(x), 3) or not np.isfinite(xyz).all() or not np.isfinite(x).all():
                raise ValueError("invalid coordinates/features")
            keys = [tuple(v) for v in np.rint(xyz * 1000).astype(np.int64)]
            if len(set(keys)) != len(keys):
                raise ValueError("duplicate coordinates after 0.001mm rounding")
            r = np.load(matrix, mmap_mode="r", allow_pickle=False)
            if r.shape != (len(x), len(x)) or not np.issubdtype(r.dtype, np.floating):
                raise ValueError("matrix shape/type inconsistent with features")
            if matrix.stat().st_size != r.offset + r.nbytes:
                raise ValueError("matrix file length inconsistent with header")
            validation = path.parent / (prefix + "validate.json")
            state = path.parent / "batch_state.json"
            status = "not_certified"
            if state.is_file():
                completion = json.loads(state.read_text(encoding="utf-8"))
                if 3 not in completion.get("completed_steps", []):
                    raise ValueError("batch_state does not record successful step03")
                status = "step03_recorded"
            elif validation.is_file():
                vr = json.loads(validation.read_text(encoding="utf-8"))
                if "matrix_spectrum" in vr:
                    status = "matrix_validation_recorded"
            if status == "not_certified":
                log(f"WARNING {subject}: no successful step03/complete04 record; sampled checks only")
            # Inspect affine metadata without loading the large 1mm feature array.
            source_npz = path.parent / (prefix + "feat39_nz.npz")
            affine = None
            if source_npz.is_file():
                with np.load(source_npz, allow_pickle=False) as f:
                    if "affine" in f:
                        affine = np.asarray(f["affine"], dtype=float)
            records.append(dict(subject=subject, feature_path=path, matrix_path=matrix,
                                xyz=xyz, keys=keys, affine=affine, completion=status,
                                n_nodes=len(x), matrix_bytes=matrix.stat().st_size))
            del r, x
        except Exception as error:
            excluded.append(dict(subject=subject, reason=str(error), file=str(path)))
    return records, excluded


def main():
    ap = argparse.ArgumentParser(description="Exploratory statistics for aligned brain2net networks")
    ap.add_argument("--input", help="Root containing individual result folders")
    ap.add_argument("--output", help="New/empty statistics output directory")
    ap.add_argument("--preview-nodes", type=int, default=512)
    ap.add_argument("--sample-edges", type=int, default=50000)
    ap.add_argument("--split-repeats", type=int, default=1000)
    args = ap.parse_args()
    root = Path((args.input or input("输入网络根目录，例如 /data1/demo/sMRI/result/MCAD/New Folder：\n> ")).strip().strip('"').strip("'")).expanduser().resolve()
    out = Path((args.output or input("输入统计输出目录，例如 /data1/demo/sMRI/result/MCAD/net_tongji：\n> ")).strip().strip('"').strip("'")).expanduser().resolve()
    if not root.is_dir() or out == root or out in root.parents:
        raise ValueError("输入目录不存在，或输出目录是输入目录/输入的上级目录")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("统计输出目录非空，请使用新的或空目录，避免覆盖")
    if min(args.preview_nodes, args.sample_edges, args.split_repeats) < 1:
        raise ValueError("sampling parameters must be positive")
    out.mkdir(parents=True, exist_ok=True)
    records, excluded = discover(root, out)
    csv_write(out / "excluded_subjects.csv", excluded)
    if len(records) < 3:
        raise ValueError(f"只有{len(records)}例可用，至少需要3例；见excluded_subjects.csv")
    log(f"found {len(records)} candidate subjects; matching coordinates, not row indices")
    common = set(records[0]["keys"])
    for rec in records[1:]:
        common.intersection_update(rec["keys"])
    keys = sorted(common)
    if len(keys) < 3:
        raise ValueError("共同坐标不足3个；请统一空间/网格，不要将缺失节点填0")
    # Different voxel bases are not silently pooled despite overlap in coordinates.
    reference = records[0]["affine"]
    for rec in records:
        affine = rec["affine"]
        if reference is not None and affine is not None:
            if reference.shape != (4, 4) or affine.shape != (4, 4) or not np.allclose(reference, affine, atol=1e-4, rtol=0):
                raise ValueError("1mm源网格affine不同，请确认统一空间与块网格后再分析")
    xyz = np.asarray(keys, dtype=float) / 1000
    n = len(keys)
    rng = np.random.default_rng(42)
    preview = np.sort(rng.choice(n, min(n, args.preview_nodes), replace=False))
    if n * (n - 1) // 2 <= args.sample_edges:
        ii, jj = np.triu_indices(n, 1)
        sampling = "all_unique_upper_triangle_edges"
    else:
        # Uniform random unordered edges, sampled with replacement.
        ii = rng.integers(0, n, args.sample_edges)
        jj = rng.integers(0, n - 1, args.sample_edges)
        jj += jj >= ii
        ii, jj = np.minimum(ii, jj), np.maximum(ii, jj)
        sampling = "uniform_upper_triangle_edges_with_replacement"
    dist = np.linalg.norm(xyz[ii] - xyz[jj], axis=1)
    log(f"common nodes={n:,}; preview={len(preview)}; edge observations={len(ii):,}")
    strengths, edge_vectors, patch_vectors, desc_vectors = [], [], [], []
    # Compact representation of the COMPLETE common-node group mean:
    # mean_R = F @ F.T, F = concatenate(subject_Z / sqrt(subject_count)).
    mean_factors = np.lib.format.open_memmap(out/"group_mean_factors.npy", mode="w+",
                                             dtype=np.float32, shape=(n,len(records)*39))
    qc, distance_rows = [], []
    preview_mean = np.zeros((len(preview), len(preview)), dtype=np.float64)
    preview_m2 = np.zeros_like(preview_mean)
    bins = np.array([0, 3, 6, 12, 24, 48, 96, 192, np.inf])
    residual_vectors = []
    for index, rec in enumerate(records):
        log(f"subject {index+1}/{len(records)}: {rec['subject']}")
        with np.load(rec["feature_path"], allow_pickle=False) as f:
            features = np.asarray(f["features"], dtype=np.float32)
        lookup = {key: i for i, key in enumerate(rec["keys"])}
        mapping = np.asarray([lookup[key] for key in keys])
        # Standardize over original nodes, then align. Re-standardizing after
        # intersection would create a different network from the saved matrix.
        z = factors(features)[mapping]
        if not np.isfinite(z).all():
            raise ValueError(f"Nonfinite normalized features: {rec['subject']}")
        mean_factors[:, index*39:(index+1)*39] = z / np.sqrt(len(records))
        r = np.load(rec["matrix_path"], mmap_mode="r")
        # Contiguous row reads avoid many scattered memmap page faults.
        rows = np.sort(rng.choice(n, min(16, n), replace=False))
        cols = np.sort(rng.choice(n, min(128, n), replace=False))
        actual, transpose = [], []
        for row in mapping[rows]:
            whole_row = np.array(r[int(row)], dtype=np.float32, copy=True)
            actual.append(whole_row[mapping[cols]])
        for row in mapping[cols]:
            whole_row = np.array(r[int(row)], dtype=np.float32, copy=True)
            transpose.append(whole_row[mapping[rows]])
        actual, transpose = np.asarray(actual), np.asarray(transpose).T
        expected = z[rows] @ z[cols].T
        factor_error = float(np.max(np.abs(actual - expected)))
        symmetry_error = float(np.max(np.abs(actual - transpose)))
        if not np.isfinite(actual).all() or not np.isfinite(transpose).all() or factor_error > 1e-3 or symmetry_error > 1e-3:
            raise ValueError(f"Saved matrix failed sampled factor/symmetry check: {rec['subject']}; error={factor_error}, symmetry={symmetry_error}")
        diagonal = np.asarray(r[mapping[rows], mapping[rows]])
        del r
        e = edges_from(z, ii, jj)
        p = edges_from(factors(features[:, :27])[mapping], ii, jj)
        d = edges_from(factors(features[:, 27:])[mapping], ii, jj)
        intensity = features[mapping, 38].astype(np.float64)
        intensity_difference = np.abs(intensity[ii] - intensity[jj])
        design = np.column_stack([np.ones(len(e)), np.log1p(dist), intensity_difference])
        beta = np.linalg.lstsq(design, e, rcond=None)[0]
        residual_vectors.append(e - design @ beta)
        # Exact strength within the common-node induced graph, excluding self.
        zd = z.astype(np.float64)
        strength = (zd @ zd.sum(axis=0) - (zd * zd).sum(axis=1)) / (n - 1)
        strengths.append(strength)
        w = z[preview].astype(np.float64) @ z[preview].astype(np.float64).T
        delta = w - preview_mean
        preview_mean += delta / (index + 1)
        preview_m2 += delta * (w - preview_mean)
        gram = zd.T @ zd
        eigenvalues = np.maximum(np.linalg.eigvalsh(gram), 0)
        total = eigenvalues.sum()
        pr = total**2 / np.sum(eigenvalues**2) if np.any(eigenvalues) else 0
        qc.append(dict(subject=rec["subject"], original_nodes=rec["n_nodes"], common_nodes=n,
                       common_coverage=n/rec["n_nodes"], matrix_GB=rec["matrix_bytes"]/1e9,
                       completion_record=rec["completion"], sampled_factor_max_error=factor_error,
                       sampled_symmetry_max_error=symmetry_error,
                       sampled_diagonal_max_error=float(np.max(np.abs(diagonal-1))),
                       zero_feature_rows=int(np.sum(np.linalg.norm(z,axis=1)==0)),
                       sampled_edge_mean=float(e.mean()), sampled_edge_sd=float(e.std(ddof=1)),
                       sampled_edge_negative_fraction=float(np.mean(e<0)),
                       common_graph_participation_ratio=float(pr),
                       spearman_edge_vs_distance=spearman(e, dist),
                       spearman_edge_vs_intensity_difference=spearman(e,intensity_difference),
                       corr_full_vs_patch=pearson(e,p), corr_full_vs_descriptors=pearson(e,d)))
        for low, high in zip(bins[:-1],bins[1:]):
            hit=(dist>=low)&(dist<high)
            distance_rows.append(dict(subject=rec["subject"], lower_mm=low, upper_mm=high,
                                      sampled_pairs=int(hit.sum()),
                                      mean_similarity=float(e[hit].mean()) if hit.any() else float("nan")))
        edge_vectors.append(e); patch_vectors.append(p); desc_vectors.append(d)
        del features

    mean_factors.flush()
    del mean_factors
    np.save(out/"common_xyz.npy",xyz)
    edges = np.asarray(edge_vectors)
    subject_names = [r["subject"] for r in records]
    strengths = np.asarray(strengths)
    preview_sd = np.sqrt(preview_m2 / (len(records)-1))
    corr = np.array([[pearson(a,b) for b in edges] for a in edges])
    residual_corr = np.array([[pearson(a,b) for b in residual_vectors] for a in residual_vectors])
    loo = [dict(subject=subject_names[s], corr_to_other_subjects_mean=pearson(edges[s], np.delete(edges,s,axis=0).mean(axis=0))) for s in range(len(records))]
    log("calculating descriptive split-half stability (no inferential p-values)")
    splits=[]; seen=set()
    for repeat in range(args.split_repeats):
        a=np.sort(rng.choice(len(records),len(records)//2,replace=False))
        b=np.setdiff1d(np.arange(len(records)),a)
        key=tuple(a)
        if len(a)==len(b): key=min(key,tuple(b))
        seen.add(key)
        splits.append(dict(iteration=repeat+1, group_a=",".join(map(str,a)), group_b=",".join(map(str,b)),
                           pearson_r=pearson(edges[a].mean(axis=0),edges[b].mean(axis=0))))
    csv_write(out/"subject_qc.csv",qc)
    csv_write(out/"leave_one_out_consistency.csv",loo)
    csv_write(out/"distance_bins.csv",distance_rows)
    csv_write(out/"split_half.csv",splits)
    csv_write(out/"subject_similarity.csv",[dict(subject=name,**{f"subject_{j:03d}":corr[i,j] for j in range(len(records))}) for i,name in enumerate(subject_names)])
    csv_write(out/"subject_order.csv",[dict(index=i,subject=name) for i,name in enumerate(subject_names)])
    csv_write(out/"common_node_strength.csv",[dict(node=i,x_mm=xyz[i,0],y_mm=xyz[i,1],z_mm=xyz[i,2],
               mean_strength=strengths[:,i].mean(), sd_strength=strengths[:,i].std(ddof=1)) for i in range(n)])
    np.savez_compressed(out/"aligned_analysis_data.npz", common_xyz=xyz, preview_indices=preview,
                       preview_mean=preview_mean, preview_sd=preview_sd,
                       edge_i=ii,edge_j=jj,edge_weights=edges, common_node_strengths=strengths,
                       patch_edges=np.asarray(patch_vectors), descriptor_edges=np.asarray(desc_vectors))
    np.save(out/"preview_mean.npy",preview_mean.astype(np.float32))
    np.save(out/"preview_sd.npy",preview_sd.astype(np.float32))
    matrix_plot(preview_mean,out,"01_preview_mean","Mean weighted network: shared node SUBSET",limits=(-1,1))
    matrix_plot(preview_sd,out,"02_preview_sd","Between-subject SD: shared node SUBSET",cmap="viridis",limits=(0,float(preview_sd.max()) or 1))
    matrix_plot(corr,out,"03_subject_similarity","Subject similarity: shared sampled edges",labels=subject_names,limits=(-1,1))
    matrix_plot(residual_corr,out,"04_residual_similarity","Descriptive residual similarity: distance/intensity adjusted",labels=subject_names,limits=(-1,1))
    fig,ax=plt.subplots(figsize=(8,5))
    for name,e in zip(subject_names,edges):
        ax.hist(e,bins=np.linspace(-1,1,81),density=True,histtype="step",label=name)
    ax.set(xlabel="Weighted similarity",ylabel="Density",title="Shared sampled-edge distributions")
    if len(records)<=20: ax.legend(fontsize=6)
    figure_save(fig,out,"05_edge_distributions")
    fig,ax=plt.subplots(figsize=(7,5))
    sr=np.array([s["pearson_r"] for s in splits]); sr=sr[np.isfinite(sr)]
    if len(sr): ax.hist(sr,bins=30,color="steelblue")
    ax.set(xlabel="Split-half mean-network correlation",ylabel="Repeated splits",title=f"Exploratory split-half: {len(seen)} distinct partitions")
    figure_save(fig,out,"06_split_half")
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for ax,(u,v),labels in zip(axes,[(0,1),(0,2),(1,2)],[("x","y"),("x","z"),("y","z")]):
        sc=ax.scatter(xyz[:,u],xyz[:,v],c=strengths.mean(axis=0),s=2,cmap="coolwarm",rasterized=True)
        ax.set(xlabel=labels[0]+" (mm)",ylabel=labels[1]+" (mm)",title="Common-node strength projection")
        ax.set_aspect("equal"); fig.colorbar(sc,ax=ax)
    figure_save(fig,out,"07_strength_projections")
    fig,ax=plt.subplots(figsize=(8,5))
    for name in subject_names:
        subset=[r for r in distance_rows if r["subject"]==name]
        ax.plot(range(len(subset)),[r["mean_similarity"] for r in subset],".-",label=name)
    ax.set_xticks(range(len(bins)-1),[f"{a:g}-{b:g}" for a,b in zip(bins[:-1],bins[1:])],rotation=40)
    ax.set(xlabel="Distance bin (mm); uniform sampling may give few near pairs",ylabel="Mean similarity",title="Distance dependence: sampled edges")
    if len(records)<=20: ax.legend(fontsize=6)
    figure_save(fig,out,"08_distance_dependence")
    fig,ax=plt.subplots(figsize=(8,5))
    positions=np.arange(len(records))
    ax.plot(positions,[r["corr_full_vs_patch"] for r in qc],"o-",label="Full vs patch-only")
    ax.plot(positions,[r["corr_full_vs_descriptors"] for r in qc],"o-",label="Full vs descriptors-only")
    ax.set_xticks(positions,subject_names,rotation=90,fontsize=7)
    ax.set(ylabel="Sampled-edge Pearson r",title="Feature sensitivity (not a superiority test)"); ax.legend()
    figure_save(fig,out,"09_feature_sensitivity")
    summary=dict(input_root=str(root), subjects=len(records), excluded=len(excluded), common_nodes=n,
                 preview_nodes=len(preview), sampled_edge_observations=len(ii), edge_sampling=sampling,
                 unique_sampled_edges=len(set(zip(ii.tolist(),jj.tolist()))), seed=42,
                 coordinate_matching="rounded world xyz to 0.001mm; exact key intersection",
                 feature_normalization="over each subject's ORIGINAL nodes before intersection",
                 mean_definition="arithmetic mean of weighted r, not Fisher z; sample SD ddof=1",
                 full_group_mean="group_mean_factors.npy F gives complete common-node mean as F@F.T within floating-point tolerance; not materialized NxN",
                 split_repeats=args.split_repeats, unique_partitions=len(seen),
                 split_r_median=float(np.median(sr)) if len(sr) else None,
                 split_r_2p5_97p5=np.percentile(sr,[2.5,97.5]).tolist() if len(sr) else None,
                 interpretation="Split percentiles describe partitions, NOT a confidence interval for population reliability",
                 limitations=["Exploratory only; no group/clinical hypothesis tests or ICC without metadata/repeated scans",
                              "No topology or small-world claims; no thresholding or Otsu is applied",
                              "Common-node intersection changes analysis scope; inspect coverage and selection bias",
                              "World-coordinate agreement cannot certify anatomical registration or preprocessing consistency",
                              "Heatmaps are node subsets; edge distributions/correlations are sampled",
                              "Sampled file checks cannot certify every entry or detect every incomplete write",
                              "Residual model is descriptive, linear in log-distance and absolute gray-value difference; not a spatial null test",
                              "High similarity can reflect shared anatomy and feature redundancy; it is not biological validation"],
                 manifest=[dict(subject=r["subject"], features=str(r["feature_path"]), matrix=str(r["matrix_path"])) for r in records])
    json_write(out/"analysis_summary.json",summary)
    (out/"READ_ME.txt").write_text(
        "This is an exploratory analysis, not a proof of biological validity.\n"
        "PNG and SVG files contain identical plots. CSV is UTF-8 with BOM.\n"
        "preview_mean/sd are a fixed subset, not the full mean matrix.\n"
        "group_mean_factors.npy represents the COMPLETE common-node mean: mean_R=F@F.T.\n"
        "Rows of F use common_xyz.npy; never expand the full matrix unless you have enough RAM/disk.\n"
        "common_node_strength.csv is exact on the common-node induced graph under R=ZZ.T.\n"
        "Edges/ablation/residual correlations use one shared edge sample; diagonal is excluded.\n"
        "Do not interpret edge-level correlation p-values as independent evidence. None are reported.\n"
        "Split-half percentiles are not population confidence intervals. Repeated splits are not new subjects.\n"
        "Check subject_qc.csv, excluded_subjects.csv if present, and analysis_summary.json before interpretation.\n"
        "Affines alone do not establish anatomical correspondence; check CAT versions/templates and registration.\n",
        encoding="utf-8")
    log(f"DONE: {out}; subjects={len(records)}, common_nodes={n:,}; see analysis_summary.json")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("Interrupted; output may be incomplete")
        sys.exit(130)
    except Exception as error:
        log(f"ERROR: {error}")
        sys.exit(1)
