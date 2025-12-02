# homework
即席钻石定价演示脚本。

## 快速运行
- 安装依赖（如缺失可 `pip install -r requirements.txt`，本仓库默认环境已包含）。
- 运行：`python scripts/diamond_demo.py`
  - 会下载 diamonds CSV 到 `data/diamonds.csv`
  - 用 SQL 筛选 0.3–0.4ct、Ideal、颜色 D-F、净度 VS2+ 样本
  - 构造体积等特征训练随机森林并保存模型 `outputs/model.pkl`
  - 生成 SHAP 可解释图：`outputs/shap_summary.png`、`outputs/shap_waterfall.png`
  - 生成广告文案 `outputs/ad.txt`，筛选预览 `outputs/filtered_preview.csv`

> 首次运行需下载数据和计算 SHAP，耗时约 2–3 分钟。
