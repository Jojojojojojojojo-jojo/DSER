# DSER 少标注工业缺陷分割

新产品上线时，往往只有少量精确标注的缺陷图。DSER 在两个分辨率下寻找可能的缺陷像素，再从每张标注中学习继续扩大掩码能覆盖多少真实缺陷。最终模型在记录中称为 Cap3。旧版 DSER33 使用不同的决策规则。

![网络结构](Fig2_Architecture.png)

## 读结果

主实验按产品使用 16 张正常参考图、8 张正常校准图和 1、2、4 或 8 张带掩码的缺陷图。测试查询与适配图片分开。主实验使用项目重新划分的子集，不能直接与官方全量测试成绩比较。4 张掩码下，四库等权 Dice 为 54.63%，比高分辨率分支高 6.12 个百分点。固定候选与决策规则后，区间学习相对直接求和提高 1.46 个百分点。

主实验 CSV 中 HC 为高分辨率分支，RawCap3 为直接求和。main、extension、ksdd2 分别对应主实验、17 个新增类别和单独的 KolektorSDD2 验证。MACRO 中的 Dice 为 0 到 1 的比例，配对表的 pp 表示百分点。

## 恢复实验

1. 下载并解压仓库，在含 README 的目录运行 `python verify.py --extract`。仅使用 Python 标准库。该命令检查文件完整性，恢复代码和权重，不会启动训练。
2. 将 restored 里的 dser_paper_v2 和 dser_transfer_v1 放进原 Linux 项目根目录，先保留旧目录备份。主实验代码已合并 HF2，保留实验时的 LOCK.json。历史说明中提到的原包内置 WRN 不适用于此备份。
3. 原项目需要 third_party/AnomalyDINO、third_party/dinov2、DINOv2 ViT-S/14、各数据集和划分记录。另从原始 dser_paper_v2.zip 恢复 dser_paper_v2/wrn.pth，校验值见 LOCK.json。第三方预训练权重和原始数据集没有上传。
4. 使用实验环境 Python 3.12、PyTorch 2.3.0、CUDA 12.1 和 FAISS 1.9.0。详细依赖与路径见两个目录中的 README_CN.md。在项目根目录运行预检。

```bash
bash dser_paper_v2/RUN_FOREGROUND.sh check
bash dser_transfer_v1/RUN_FOREGROUND.sh check
```

预检通过后，按需要运行主实验或外部验证。

```bash
bash dser_paper_v2/RUN_FOREGROUND.sh all
bash dser_transfer_v1/RUN_FOREGROUND.sh external
bash dser_transfer_v1/RUN_FOREGROUND.sh extension
```

## 权重范围

按数据集拆包的 312 个 .pt 文件为主实验包中保留的学习头。heads_history.zip 另存 192 个旧实验学习头。每组必须匹配同一产品、支持集、预算、种子的 HC 和 LC，不能直接跨产品使用。新训练的部分低预算任务、MPDD、扩展类别与 KSDD2 的服务器权重未随结果包返回。拟合记录不能替代神经网络参数。服务器仍需保留这些文件。
