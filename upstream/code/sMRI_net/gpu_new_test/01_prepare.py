"""Discover completed 6mm networks and align ALL common world-coordinate nodes."""
from analysis_common import *


def discover(source, out):
    records, excluded = [], []
    log(f"[01扫描] 正在枚举输入目录：{source}")
    # Prefer group/subject copies over a duplicate single-case test at the root.
    candidates = sorted(source.rglob("*feat39_6mm_nz.npz"), key=lambda p: (-len(p.parts), str(p)))
    candidates = [p for p in candidates if out not in p.parents]
    log(f"[01扫描] 找到{len(candidates)}个候选特征表；开始逐例检查")
    seen_sources = set()
    for scan_index, features_path in enumerate(candidates,start=1):
        began=time.monotonic()
        if out in features_path.parents:
            continue
        folder = features_path.parent
        subject = folder.relative_to(source).as_posix()
        if subject == ".":
            subject = source.name
        log(f"[01扫描] 正在检查 {scan_index}/{len(candidates)}：{subject}")
        prefix = features_path.name[:-len("feat39_6mm_nz.npz")]
        paths = dict(features=features_path, matrix=folder/(prefix+"corr_6mm.npy"),
                     original=folder/(prefix+"feat39_nz.npz"), validation=folder/(prefix+"validate.json"))
        try:
            for path in paths.values():
                if not path.is_file():
                    raise ValueError(f"缺少01-04完整结果：{path.name}")
            validate = read_json(paths["validation"])
            if not all(k in validate for k in ("spectrum", "matrix_spectrum", "distance", "homotopy")):
                raise ValueError("validate.json未包含完整04检查记录")
            metadata_path = folder/(prefix+"feat39_meta.json")
            metadata = read_json(metadata_path) if metadata_path.is_file() else {}
            identity = metadata.get("t1")
            if identity and identity in seen_sources:
                raise ValueError("同一输入图像路径的重复结果；优先保留更深的组/病例目录")
            with np.load(features_path, allow_pickle=False) as data:
                x = np.asarray(data["features"], dtype=np.float32)
                xyz = np.asarray(data["xyz"], dtype=np.float64)
                ijk = np.asarray(data["ijk"])
                if int(data["block"]) != 6:
                    raise ValueError("本程序仅接收block=6的特征表")
            if x.ndim != 2 or x.shape[1] != 39 or len(x) < 3 or xyz.shape != (len(x), 3):
                raise ValueError("需要N×39特征和N×3节点坐标")
            if not np.isfinite(x).all() or not np.isfinite(xyz).all():
                raise ValueError("特征或坐标包含非有限值")
            with np.load(paths["original"], allow_pickle=False) as data:
                affine = np.asarray(data["affine"], dtype=float)
                shape = np.asarray(data["shape"], dtype=int)
            if affine.shape != (4,4) or shape.shape != (3,):
                raise ValueError("原始特征表缺少有效affine/shape")
            if not np.allclose(np.linalg.norm(affine[:3,:3], axis=0), 1, atol=1e-4, rtol=0):
                raise ValueError("block=6只有在1mm输入网格上才对应6mm")
            expected_xyz = ijk @ affine[:3,:3].T + affine[:3,3]
            if not np.allclose(expected_xyz, xyz, atol=.001, rtol=0):
                raise ValueError("池化坐标与原始affine不一致")
            keys = [tuple(row) for row in np.rint(xyz*1000).astype(np.int64)]
            if len(set(keys)) != len(keys):
                raise ValueError("0.001mm精度下存在重复节点坐标")
            matrix = np.load(paths["matrix"], mmap_mode="r", allow_pickle=False)
            if matrix.shape != (len(x), len(x)) or matrix.dtype.kind != "f":
                raise ValueError("网络矩阵尺寸/数据类型不符合特征表")
            if paths["matrix"].stat().st_size != matrix.offset + matrix.nbytes:
                raise ValueError("网络文件长度不符合头信息")
            del matrix
            record = dict(subject=subject, nodes=len(x), keys=keys, affine=affine,
                          shape=shape, source_image=identity, **paths)
            records.append(record)
            if identity:
                seen_sources.add(identity)
            log(f"[01扫描] 完成 {scan_index}/{len(candidates)} ({scan_index/max(len(candidates),1):.1%})；可用{len(records)}；排除{len(excluded)}；本例{time.monotonic()-began:.1f}秒")
        except Exception as error:
            excluded.append(dict(subject=subject, file=str(features_path), reason=str(error)))
            log(f"[01扫描] 完成 {scan_index}/{len(candidates)}；排除此例：{error}；可用{len(records)}；排除{len(excluded)}")
    records.sort(key=lambda r: r["subject"])
    return records, excluded


def main():
    args = parser(__doc__).parse_args()
    source, out = roots(args)
    records, excluded = discover(source, out)
    log(f"输入检查：可用 {len(records)} 例；排除条目 {len(excluded)}，详见excluded_subjects.csv")
    (out/STAGES["01"]).mkdir(exist_ok=True)
    csv_write(out/STAGES["01"]/"excluded_subjects.csv", excluded, ["subject", "file", "reason"])
    if len(records) < 1:
        raise ValueError("至少需要1例完整可用结果；查看01_prepare/excluded_subjects.csv")
    if len(records) < 3:
        log("当前为单例/少量病例流程测试；节点交集由当前输入决定，不视为群体稳定性验证")
    if len({r["subject"] for r in records}) != len(records):
        raise ValueError("同一病例目录存在多个网络，需先分开目录")
    keys = set(records[0]["keys"])
    log(f"[01交集] 开始计算共同节点：1/{len(records)}")
    last=0.
    for common_index,record in enumerate(records[1:],start=2):
        keys.intersection_update(record["keys"])
        last=report_progress('01节点交集',common_index,len(records),last)
    keys = sorted(keys)
    n = len(keys)
    log(f"[01交集] 完成，保留全部共同节点{n:,}个")
    if n < 3:
        raise ValueError("共同节点不足3；请核对MNI空间、配准和池化网格")
    if n < 21:
        log("提示：共同节点很少，仅适合流程测试，不是典型真实脑网络规模")
    config = dict(input_root=str(source), seed=args.seed, subjects=[dict(subject=r["subject"],
        **{key:fingerprint(r[key]) for key in ("features","matrix","original","validation")}) for r in records])
    dataset_id = digest(config)
    preliminary = dict(dataset_id=dataset_id)
    dest, done = stage(out, "01", preliminary, dict(seed=args.seed))
    if done:
        return
    xyz = np.asarray(keys, dtype=np.float64)/1000
    npy_write(dest/"common_xyz.npy", xyz)
    csv_write(dest/"common_nodes.csv", [dict(node=i,x=v[0],y=v[1],z=v[2]) for i,v in enumerate(xyz)])
    rng = np.random.default_rng(args.seed)
    subjects, qc = [], []
    for index, record in enumerate(records):
        case_started=time.monotonic()
        log(f"准备 {index+1}/{len(records)} {record['subject']}：全部共同节点 {n:,}")
        lookup = {key:i for i,key in enumerate(record["keys"])}
        mapping = np.asarray([lookup[key] for key in keys], dtype=np.int64)
        cache_dir = dest/f"subject_{index:04d}"
        cache_dir.mkdir(exist_ok=True)
        log(f"[01准备 {index+1}/{len(records)}] 读取特征")
        with np.load(record["features"], allow_pickle=False) as data:
            features = np.asarray(data["features"], dtype=np.float32)
            pooled_ijk = np.asarray(data["ijk"], dtype=np.int32)
        log(f"[01准备 {index+1}/{len(records)}] 原节点标准化、共同节点映射")
        standardized = standardize(features)  # ORIGINAL per-subject node set first.
        normalized = row_norm(standardized)[mapping]
        selected_rows = np.sort(rng.choice(n, size=min(n,16), replace=False))
        selected_cols = np.sort(rng.choice(n, size=min(n,128), replace=False))
        matrix = np.load(record["matrix"], mmap_mode="r")
        log(f"[01准备 {index+1}/{len(records)}] 检查原矩阵一致性及对角线")
        actual = np.stack([np.array(matrix[int(mapping[i])],copy=True)[mapping[selected_cols]] for i in selected_rows])
        transposed = np.stack([np.array(matrix[int(mapping[i])],copy=True)[mapping[selected_rows]] for i in selected_cols]).T
        factor_error = float(np.max(np.abs(actual-normalized[selected_rows]@normalized[selected_cols].T)))
        symmetry_error = float(np.max(np.abs(actual-transposed)))
        diagonal = np.asarray(matrix[mapping,mapping])
        expected_diagonal = np.square(normalized).sum(axis=1)
        if (not np.isfinite(actual).all() or not np.isfinite(transposed).all()
            or max(factor_error,symmetry_error)>1e-3
            or not np.allclose(diagonal,expected_diagonal,atol=1e-4,rtol=0)):
            raise ValueError(f"网络与原特征不一致/对称性检查失败：{record['subject']}")
        del matrix
        log(f"[01准备 {index+1}/{len(records)}] 写入本例准备缓存")
        npy_write(cache_dir/"mapping.npy",mapping)
        npy_write(cache_dir/"normalized.npy",normalized)
        npy_write(cache_dir/"standardized.npy",standardized[mapping])
        npy_write(cache_dir/"pooled_ijk.npy",pooled_ijk[mapping])
        row = dict(index=index,subject=record["subject"],original_nodes=len(features),common_nodes=n,
                   common_coverage=n/len(features),sampled_factor_error=factor_error,
                   sampled_symmetry_error=symmetry_error,zero_feature_rows=int((np.linalg.norm(normalized,axis=1)==0).sum()))
        qc.append(row)
        subjects.append(dict(**row,cache=cache_dir.name,source_image=record["source_image"],
            **{key:fingerprint(record[key]) for key in ("features","matrix","original","validation")}))
        log(f"[01准备] 已完成 {index+1}/{len(records)} ({(index+1)/len(records):.1%})：{record['subject']}；本例{time.monotonic()-case_started:.1f}秒")
    manifest = dict(version=VERSION, dataset_id=dataset_id, input_root=str(source),
        subjects=subjects, common_nodes=n, common_edges=n*(n-1)//2, seed=args.seed,
        reference_affine=records[0]["affine"].tolist(),reference_shape=records[0]["shape"].tolist(),
        normalization="column z-score over each subject ORIGINAL nodes; float32 row centering/L2; THEN common-node selection",
        alignment="all world-coordinate intersection, rounded to 0.001mm; no node sampling; this is not registration",
        input_checks="complete04 record, exact file length, all diagonal and sampled factor/symmetry checks; cannot certify every original matrix cell",
        scope="6mm gray-matter-block nodes, not atlas regions; no diagnostic labels required")
    json_write(dest/"manifest.json",manifest)
    csv_write(dest/"subject_qc.csv",qc)
    csv_write(dest/"subject_order.csv",[dict(index=r["index"],subject=r["subject"]) for r in subjects])
    finish(dest, subjects=len(subjects), common_nodes=n, common_edges=manifest["common_edges"])


if __name__ == "__main__":
    run(main)
