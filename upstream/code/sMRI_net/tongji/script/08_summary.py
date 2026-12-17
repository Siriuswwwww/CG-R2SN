"""Inventory completed analysis tasks without rerunning or imputing missing stages."""
from stats_common import *


STAGES=['01_prepare','02_group_distribution','03_reproducibility','04_feature_robustness',
        '05_sparsify_density20','06_topology_metrics','07_distance_intensity']


def main():
    source,out=roots(parser('08: summarize available completed stages and outputs').parse_args())
    prep,m=prepared(source,out);dest=stage(out,'08_summary');inventory=[]
    for name in STAGES:
        path=out/name;done=path/'DONE.json'
        state='not_run'
        if path.exists():
            state='incomplete'
            if done.is_file():
                info=json.loads(done.read_text(encoding='utf-8'))
                state='complete' if info.get('dataset_id')==m['dataset_id'] else 'different_dataset'
        inventory.append(dict(stage=name,status=state,png=len(list(path.glob('*.png'))),
                              csv=len(list(path.glob('*.csv'))),path=str(path)))
    csv_write(dest/'stage_inventory.csv',inventory)
    json_write(dest/'analysis_summary.json',dict(dataset_id=m['dataset_id'],input_root=str(source),
        subjects=len(m['subjects']),common_nodes=m['common_nodes'],topology_scope='ALL common nodes',
        topology_density=.20,stages=inventory,edge_sampling=m['edge_sampling'],
        limitations=['Common-node intersection needs coverage review; coordinates do not prove registration',
        'Weighted heatmaps/edge stability use labeled samples; topology uses all common nodes',
        'No test-retest ICC, clinical group inference, random-null small-worldness or gene association is computed']))
    lines=['网络统计结果索引',f"被试数：{len(m['subjects'])}；全部共同节点数：{m['common_nodes']:,}",'']
    lines.extend(f"{r['stage']}: {r['status']} ({r['png']} PNG, {r['csv']} CSV)" for r in inventory)
    lines+=['','各阶段DONE.json存在且dataset_id一致才算成功。未完成阶段的文件可能不完整。',
        '01查看subject_qc.csv共同节点覆盖率；02查看加权均值/标准差；03查看分半与留一稳定性；',
        '04查看特征敏感性；05查看每人20%阈值和存储；06查看个体拓扑及均值/标准差；07查看距离/灰值依赖。',
        '相似性或稳定性高不等于已经证明生物学有效性。没有随机参照网络，不能报告小世界sigma。']
    (dest/'结果索引.txt').write_text('\n'.join(lines),encoding='utf-8')
    finish(dest,m)


if __name__=='__main__':run(main)
