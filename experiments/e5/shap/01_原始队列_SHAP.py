"""使用 nii_read 环境直接运行。复用并验证逐人 SHAP，按新口径汇总后出图。
命令行加 --recompute 可从冻结模型重算 SHAP。默认 30 轮，支持断点续算。
完整重算的结果和缓存写入本队列下的 recomputed_30，不覆盖原始 e5 文件。
"""
import sys
sys.dont_write_bytecode = True

if __name__ == '__main__':
    from shap_analysis import main
    main(external=False)
