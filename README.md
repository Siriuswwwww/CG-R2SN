# CG-R2SN

Cingulate radiomics, morphological similarity networks and interpretable classification of AD, MCI and normal cognition.

本仓库仅含研究代码，不提供临床资料、预训练模型或个体结果。请在仓库根目录使用 Python 3.12，按 pipeline/requirements.txt 配置环境。运行 python run.py test 可直接测试模拟数据。真实分析需将 CG_ROOT 与 CG_DATA 环境变量设为授权项目和数据的绝对路径。历史实验中的 example 路径及示例受试者代号需自行配置。原项目文档中的本机验证仅代表整理时的情况。

## 研究代码

从 run.py 启动。主流程采用 e10合作画医院图/CG_R2SN 的整合实现，保留 E5 的冻结模型、分组和特征筛选逻辑。experiments 存放各阶段实验，upstream 存放预处理、网络分析及绘图工具。文件清单见 MANIFEST.csv。

## 运行方法

```powershell
Set-Location -LiteralPath 'CG-R2SN'
$py = 'python'
& $py -B -X utf8 run.py check
& $py -B -X utf8 run.py test
& $py -B -X utf8 run.py paper --dry-run
```

去掉 --dry-run 会依次执行预测、人口学、影像组学差异、配对比较、消融、MMSE 和 SHAP。结果保存在仓库同级的 CG_results/primary，重跑会更新同名结果。可用 --output 指定独立目录。不要将输出加入源码包。pipeline/原项目说明.md 记载上游脚本用法，本整理版的启动路径和输出以本页为准。

## 论文分析入口

以下名称接在 run.py 后。任务为 AD/NC、MCI/NC、AD/MCI，以前一组为阳性。

|命令|内容|主要代码|
|---|---|---|
|predict|读取六个冻结模型，内部测试及 MCAD 外部预测|predict.py、mcad_features.py|
|train|沿用 E5 原划分重拟合并核对，写入 primary/reproduction|train.py、e5_classifier.py|
|demographics|队列基线及组间统计|demographics.py|
|heatmap|14 个亚区 × 47 个局部特征，双侧等方差 t 检验，每对诊断分别做 BH 校正|plot_radiomics_heatmap.py|
|paired_auc|扣带回与海马配对 AUC、重采样与多重比较|paired_auc.py、statistics_auc.py|
|ablation|R 局部特征、I 内部连接、E 跨脑区连接和协变量比较|ablation.py|
|mmse|模型评分与认知的关联及调整分析|mmse.py、mmse_secondary.py|
|shap|复用冻结归因，附加 --fresh-shap 可重新计算|shap_analysis.py、frozen_shap.py、shap_figures.py|
|all|原整合版全流程，含额外误分类与 verify|main.py|

图 2 对应 plot_roc、plot_confusion 和 ablation；图 3 对应 plot_hippocampus、plot_beeswarm；图 4 对应 plot_chord、plot_brain。手工拼图及不同版本预测的图不保证像素一致。原论文图 3 的外部 AUC 与表 2 存在差异，应核对预测版本。热图是内部全队列探索性比较，不能作为独立测试证据。E5 特征筛选在整个训练集进行，仅 SVM 拟合采用折外预测。

## E5、E6 与 E7

- experiments/e5 保留 new_day.py、new_day_shap_compare.py、hippocapus.py、MCAD.py、shap 子目录及旧实验。论文分析优先走 pipeline。旧脚本含原机绝对路径，直接执行可能写入原有结果目录。
- E7 为补充分析，独立于论文主流程。run.py e6 调用 experiments/e6/MCAD_误.py 生成三个任务的全部配对预测.csv。已有该结果时可跳过。
- run.py adjusted 调用 e7/new4.py 进行诊断和年龄校正。groups 对应误分类2.py，overlap 对应误分类重合.py，separate 对应误分类不重叠箱型图.py。各自输出到 CG_results 下同名目录。优先使用新生成的 e6 目录，其次使用原 result/e6/result2_误分类。可用 --paired 显式指定三任务的父目录。
- E2–E4 为早期分类、特征筛选及外部队列实验。E6 也保留梯度和其他分析。E8、E11 为灰质及网络处理。E10 其余脚本为原始作图程序。upstream/R2SN 含 ANTs 和 MATLAB 代码，upstream/code 含网络统计、GPU 实现和脑区绘图。不同历史程序独立使用，不能按编号全部串行运行。

## 环境和数据

主流程依赖见 pipeline/requirements.txt。历史分析、MATLAB、CUDA 与上游脚本按各子目录配置。当前环境的 SVC(probability=True) 已有弃用提示，复现时保持原 scikit-learn 版本。仅加载可信的本机 joblib 文件。

- CG_ROOT 默认 example/project，需 result/e5/result_4、MCAD_external_result_4、原始划分、模型、SHAP 缓存及 code/sMRI_net/画图 下的表面资源。
- CG_DATA 默认 example/data，需 data_clean/R2SN、data_clean/MCAD、data_nii 下的特征汇总.xlsx、MCAD_info_809_fmriprep_withTIV.xlsx 和相应海马特征。变量用于 run.py 主入口，历史脚本仍可能含固定路径。
- 源码包不附临床表、受试者清单、影像、模型、图谱、预测结果或运行缓存。原始程序保留本机路径，公开前应另做脱敏和许可审查。
- 整理时仅在副本中修复 E2 集成1.0.py 的 p ipe 拼写，给主流程及 E6/E7 入口增加路径配置和导入保护。未修改原实验文件。
- 已完成 Python 编译、16 项路径存在性检查和模拟数据测试。test_synthetic.py 检查三组 BH 校正、单分支 Elastic Net 与五折 SVM、AUC 和 SHAP 加和性质。未使用患者数据重跑全流程，未验证所有历史版本、MATLAB 和 CUDA。


## ARIS 论文工作流

[项目说明](ARIS/COURSE.md) · [197 个技能](ARIS/skills) · [辅助工具](ARIS/tools) · [论文计划](ARIS/PAPER_PLAN.md) · [下载 ARIS 压缩包](https://github.com/Siriuswwwww/CG-R2SN/raw/refs/heads/main/ARIS-CG-R2SN.zip)

此处保留课程使用的 [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep) 快照和论文规划记录。根目录 MANIFEST.csv 对应最初的实验代码版本，不包含后续添加的工作流。分类与统计测试可独立运行。
