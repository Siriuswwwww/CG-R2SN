"""CPU-only wiring test with a synthetic case; DOES NOT certify CUDA kernels."""
from pathlib import Path
import importlib.util
import json
import sys
import tempfile
import numpy as np


def module(name):
    spec=importlib.util.spec_from_file_location('test_'+name,Path(__file__).with_name(name+'.py'))
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


def main():
    from node_extra_reference import reference,check_cpu
    from analysis_common import standardize,row_norm
    check_cpu()
    with tempfile.TemporaryDirectory(prefix='extra_pipeline_cpu_') as tmp:
        tmp=Path(tmp);source=tmp/'input';source.mkdir();out=tmp/'output'
        rng=np.random.default_rng(183);n=65
        features=rng.normal(size=(n,39)).astype(np.float32)
        ijk=np.array([[6*i+3,3,3] for i in range(n)],dtype=np.int32)
        np.savez_compressed(source/'feat39_6mm_nz.npz',features=features,ijk=ijk,xyz=ijk.astype(float),block=6)
        np.savez_compressed(source/'feat39_nz.npz',affine=np.eye(4),shape=[400,10,10])
        z=row_norm(standardize(features));np.save(source/'corr_6mm.npy',z@z.T)
        (source/'validate.json').write_text(json.dumps({k:{} for k in ['spectrum','matrix_spectrum','distance','homotopy']}))
        sys.argv=['test','--input',str(source),'--output',str(out),'--device','cpu','--random-graphs','2']
        module('01_prepare').main()
        import graph_analysis,cuda_node_extra
        old_enabled=graph_analysis.cuda_enabled;old_compute=cuda_node_extra.compute_extra
        # Only this wiring test substitutes the independent CPU oracle for the
        # new metrics. Production graph_case_extended rejects CPU explicitly.
        graph_analysis.cuda_enabled=lambda:True
        def cpu_extra(packed,n,*args,**kwargs):
            a=np.unpackbits(np.asarray(packed),axis=1,bitorder='big')[:,:n]
            return reference(a)
        cuda_node_extra.compute_extra=cpu_extra
        try:module('05_topology').main()
        finally:
            graph_analysis.cuda_enabled=old_enabled;cuda_node_extra.compute_extra=old_compute
        module('06_small_world').main()
        import csv
        with (out/'05_topology/node_metrics.csv').open(encoding='utf-8-sig') as stream:
            rows=list(csv.DictReader(stream))
        assert len(rows)==n
        required={'betweenness_raw','betweenness_normalized','average_neighbor_degree','local_efficiency'}
        assert required<=set(rows[0])
        with np.load(out/'graph_cache/density_0p100000/subject_0000/node_metrics_extended.npz') as stored:
            assert required<=set(stored.files)
        assert (out/'06_small_world/small_world_metrics.csv').is_file()
        from run_one import subset_prepared
        from analysis_common import prepared
        subset=tmp/'subset_output';subset.mkdir()
        subset_prepared(out,source.resolve(),subset,'input',42)
        _,manifest=prepared(source.resolve(),subset)
        assert len(manifest['subjects'])==1 and manifest['common_nodes']==n
        np.testing.assert_array_equal(np.load(out/'01_prepare/common_xyz.npy'),
                                      np.load(subset/'01_prepare/common_xyz.npy'))
        subset_prepared(out,source.resolve(),subset,'input',42)
        print('[PIPELINE CPU REFERENCE] 01/05/06 integration and added output fields passed; no actual CUDA tested')


if __name__=='__main__':main()
