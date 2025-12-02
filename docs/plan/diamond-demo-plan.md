# 钻石数据即席演示 Plan

## Overview

为钻石老板准备一份即席演示：用钻石 CSV 数据做 SQL 筛选，训练随机森林预测价格，用 SHAP 解释单颗钻石的价格驱动，并生成中文广告文案。

## Current Problem Analysis

- 仓库空白，无现成数据或脚本；需要下载或生成钻石数据集。
- 需用 SQL 完成条件筛选，再将特定特征送入 sklearn 随机森林做回归。
- 需要 SHAP 可解释性输出并生成图像文件。
- 需序列化模型为 pkl，以及自动生成不超过 20 字的广告文案（依赖 jieba + TF-IDF 关键词）。
- 需要在仓库中组织代码、数据与输出位置，并记录结果。

## Strategy and Approach

- 下载 Seaborn 的 diamonds CSV，本地保存，便于 SQL 与模型使用。
- 使用 duckdb 或 sqlite 在 CSV 上执行 SQL 筛选，确保条件正确（0.3–0.4ct，Ideal，颜色 D-F，净度 VS2 及以上）。
- 用 pandas 预处理，构造体积特征（x*y*z），特征包含 carat、volume、table、depth，训练 RandomForestRegressor。
- 计算 SHAP 值，对一颗样本生成 summary/force 风格图（使用 matplotlib 保存 PNG）。
- 用 jieba.analyse TF-IDF 从小型中文广告语料中提取关键词，拼接生成短广告，长度校验。
- 输出模型 pkl、SHAP 图、筛选结果示例和广告文本，写入脚本与 README 补充说明。

## Implementation Steps

- ✅ 准备数据：创建 data/，下载 diamonds CSV 并验证字段（53940 行）。
- ✅ SQL 筛选：用 sqlite SQL 过滤 0.3–0.4ct/Ideal/D-F/VS2+，得到 3014 行。
- ✅ 特征与建模：构造体积特征，训练随机森林回归模型，保存 outputs/model.pkl。
- ✅ 可解释性：计算 SHAP 值，生成 summary/bar 与单样本 waterfall PNG。
- ✅ 广告生成：基于语料 TF-IDF 关键词生成 ≤20 字广告，写入 outputs/ad.txt。
- ✅ 演示脚本与说明：编写 scripts/diamond_demo.py 串联流程，输出预览与日志。

## Timeline

- 数据准备与筛选：~0.5 小时
- 建模与 SHAP：~0.7 小时
- 广告生成与整理：~0.3 小时

## Risk Assessment

- 依赖包版本差异导致 SHAP/随机森林接口不一致 → 及时适配 API。
- 下载数据失败或字段缺失 → 提供备用模拟数据生成逻辑。
- 语料过少导致关键词质量差 → 准备冗余关键词列表保证可生成。

## Success Criteria

- 本地存在 diamonds CSV；SQL 筛选结果行数非零且条件正确。
- 训练完成并生成 model.pkl；代码可复现训练。
- 生成至少一张 SHAP PNG 图；广告文案长度 ≤ 20 字。
- README 或脚本内提供运行说明与输出文件位置。

## Progress Tracking

- 数据准备：✅
- SQL 筛选：✅
- 建模：✅
- SHAP 图：✅
- 广告文案：✅
- 代码与说明：✅

## Related Files

- data/diamonds.csv
- scripts/diamond_demo.py（拟新增）
- outputs/shap_summary.png（拟新增）
- outputs/model.pkl（拟新增）
- README.md（更新说明）
