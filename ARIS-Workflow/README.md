# ARIS 写作过程记录

本目录保留扣带回 MRI 分类论文的三份写作中间文件。以下索引和版本统计于 2026 年 12 月 18 日补整理。现有材料未包含逐次调用日志，无法还原所有提示词和执行顺序。

## 从模板到论文

1. [模板结构提取](style_profile.md) 记录了章节、篇幅和句长统计。输入包同时含主稿和回复模板，因此提取结果中出现了重复章节。
2. [缺口核查](GAP_REPORT.md) 说明哪些模板内容需要排除、哪些研究信息尚缺，以及如何区分 E5 和 E6 的预测结果。
3. [论文计划](PAPER_PLAN.md) 将研究问题落实到队列划分、特征构建、外部验证、海马对照、消融和 MMSE 分析。它保留了初期计划，最终稿有取舍。
4. [英文稿修订对照](REVISION.md) 根据两版稿件重新统计篇幅，展示第 3.3 节的扩写范围。

## 对照实验代码

- [分类与特征选择](../pipeline/e5_classifier.py)
- [扣带回与海马的配对比较](../pipeline/paired_auc.py)
- [分支消融](../pipeline/ablation.py)
- [特征归因](../pipeline/shap_analysis.py)
- [认知关联](../pipeline/mmse.py)

本目录只收录写作材料。实验代码链接指向同一仓库，离线查看代码需下载完整仓库。工具来源见 [ARIS 上游项目](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep)。
