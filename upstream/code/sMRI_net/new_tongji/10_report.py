"""Refresh a readable index of completed modules; no automatic biological-validity verdict."""
from analysis_common import *
import html


def main():
    args=parser(__doc__).parse_args()
    source,out=roots(args);prep,m=prepared(source,out)
    dest,_=stage(out,"10",m,{},refresh=True)
    stages=[]
    for key,name in STAGES.items():
        if key=="10":
            continue
        complete=(out/name/"DONE.json").is_file()
        stages.append(dict(module=key,name=name,complete=complete))
    summary=dict(subjects=len(m["subjects"]),common_nodes=m["common_nodes"],common_edges=m["common_edges"],modules=stages)
    for key,file in (("03","similarity_statistics.json"),("04","split_summary.json"),("06","random_reference_summary.json")):
        path=out/STAGES[key]/file
        if path.is_file():
            summary[STAGES[key]]=read_json(path)
    json_write(dest/"analysis_summary.json",summary)
    cards=[]
    for row in stages:
        folder=out/row["name"]
        links=[]
        if folder.is_dir():
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() in (".html",".png",".csv",".json") and path.name not in ("STATE.json","DONE.json"):
                    label=html.escape(path.name)
                    relative="../"+row["name"]+"/"+path.name
                    links.append(f'<li><a href="{html.escape(relative)}">{label}</a></li>')
        cards.append(f'<section><h2>{row["name"]} — {"已完成" if row["complete"] else "未完成/未运行"}</h2><ul>{"".join(links)}</ul></section>')
    text=f'''<!doctype html><meta charset="utf-8"><title>6mm网络群体统计</title>
<style>body{{font:16px sans-serif;line-height:1.6;max-width:1100px;margin:32px auto;padding:16px}}section{{border-top:1px solid #ccc}}a{{color:#12658c}}.note{{background:#eef4f7;padding:16px}}</style>
<h1>6mm灰质节点网络：群体分析结果索引</h1>
<p>被试：{len(m['subjects'])}；共同节点：{m['common_nodes']:,}；独立无向连接：{m['common_edges']:,}。</p>
<div class="note">完整节点热图使用NxN原生像素PNG和完整NPY，不抽取512节点。打开相应HTML可缩放并查节点坐标。
屏幕缩放无法同时让上万个单元格都清晰可见，请放大查看。PNG不写上万个重叠的文字标签；编号和坐标在common_nodes.csv及查看页面中。
群体密度曲线使用全部边的细分箱高斯核平滑；阴影是被试间四分位范围，不是置信区间。
被试间及拆分相关使用全部独立边的低秩矩恒等式，数值与已保存float32矩阵可能存在舍入级差异。</div>
<p>这些结果描述连接、拓扑和稳定性，不能自动证明临床效度或生物学机制。
不使用诊断标签；同一人不同扫描需要先核对，避免误当独立被试。相同空间坐标不替代配准质量检查。
固定密度使平均节点度基本固定；局部效率与节点到全网的效率不同。</p>
{''.join(cards)}
<h2>空间图说明</h2><p>节点NIfTI采用第一个被试的原始1mm网格，仅在该参考图原先纳入且属于共同节点的体素上填入6mm块指标。
请配合common_node_support.nii.gz叠加查看；坐标投影图包含全部节点，但不同深度可能重叠。</p>
<h2>随机与敏感性分析</h2><p>随机参照为同N同边数G(n,m)，不是保度或空间约束随机化。20次是探索默认值，应检查随机均值波动并按资源增加。
小世界参照只在主密度计算；多密度模块输出真实网络的精确拓扑曲线。特征子集比较不是优劣检验。
缺少重复扫描时不计算ICC；缺少临床信息时不进行疾病组间推断。</p>'''
    (dest/"report.html").write_text(text,encoding="utf-8")
    finish(dest,subjects=len(m["subjects"]),common_nodes=m["common_nodes"],completed_modules=[r["module"] for r in stages if r["complete"]])


if __name__=="__main__":
    run(main)
