"""
钻石数据即席演示：
1) 下载/读取 diamonds CSV
2) 用 SQL 筛选 0.3–0.4ct & Ideal & 颜色 D-F & 净度 VS2+
3) 特征（carat、体积、table、depth）训练随机森林回归
4) 用 SHAP 解释并输出图像
5) 使用 jieba TF-IDF 生成 20 字内广告文案
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from jieba import analyse  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402

DATA_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv"
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "diamonds.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_PATH = OUTPUT_DIR / "model.pkl"
FILTERED_PREVIEW_PATH = OUTPUT_DIR / "filtered_preview.csv"
SHAP_SUMMARY_PATH = OUTPUT_DIR / "shap_summary.png"
SHAP_WATERFALL_PATH = OUTPUT_DIR / "shap_waterfall.png"
AD_PATH = OUTPUT_DIR / "ad.txt"


def ensure_data(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Download diamonds CSV if missing and return dataframe."""
    data_path.parent.mkdir(parents=True, exist_ok=True)
    if data_path.exists():
        df = pd.read_csv(data_path)
    else:
        df = pd.read_csv(DATA_URL)
        df.to_csv(data_path, index=False)
    return df


def sql_filter_diamonds(df: pd.DataFrame) -> pd.DataFrame:
    """Use SQL to filter diamonds with given constraints."""
    conn = sqlite3.connect(":memory:")
    try:
        df.to_sql("diamonds", conn, index=False, if_exists="replace")
        query = """
        WITH clarity_rank AS (
            SELECT *,
            CASE clarity
                WHEN 'I1' THEN 1
                WHEN 'SI2' THEN 2
                WHEN 'SI1' THEN 3
                WHEN 'VS2' THEN 4
                WHEN 'VS1' THEN 5
                WHEN 'VVS2' THEN 6
                WHEN 'VVS1' THEN 7
                WHEN 'IF' THEN 8
            END AS clarity_score
            FROM diamonds
        )
        SELECT *
        FROM clarity_rank
        WHERE carat BETWEEN 0.3 AND 0.4
          AND cut = 'Ideal'
          AND color IN ('D','E','F')
          AND clarity_score >= 4
        """
        filtered = pd.read_sql_query(query, conn)
    finally:
        conn.close()
    # 体积为 0 的异常值去除
    filtered = filtered[filtered[["x", "y", "z"]].gt(0).all(axis=1)]
    return filtered


def build_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Create features and target."""
    df = df.copy()
    df["volume"] = df["x"] * df["y"] * df["z"]
    feature_cols = ["carat", "volume", "table", "depth"]
    X = df[feature_cols]
    y = df["price"]
    return X, y


def train_random_forest(X: pd.DataFrame, y: pd.Series) -> RandomForestRegressor:
    model = RandomForestRegressor(
        n_estimators=200, max_depth=None, random_state=42, n_jobs=-1, min_samples_leaf=1
    )
    model.fit(X, y)
    return model


def ensure_expected_value(expected_value):
    if isinstance(expected_value, (list, tuple, np.ndarray)):
        return float(np.array(expected_value).reshape(-1)[0])
    return float(expected_value)


def create_shap_plots(model: RandomForestRegressor, X: pd.DataFrame) -> Tuple[Path, Path, int]:
    """Generate SHAP summary and single-sample waterfall plots."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    # Summary bar plot
    plt.figure(figsize=(8, 5))
    shap.summary_plot(shap_values, X, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(SHAP_SUMMARY_PATH, dpi=300)
    plt.close()

    # Single sample waterfall
    sample = X.sample(1, random_state=123)
    sample_index = sample.index[0]
    sample_shap = explainer.shap_values(sample)
    base_value = ensure_expected_value(explainer.expected_value)
    exp = shap.Explanation(
        values=sample_shap[0],
        base_values=base_value,
        data=sample.to_numpy()[0],
        feature_names=list(sample.columns),
    )
    shap.plots.waterfall(exp, max_display=10, show=False)
    plt.tight_layout()
    plt.savefig(SHAP_WATERFALL_PATH, dpi=300)
    plt.close()
    return SHAP_SUMMARY_PATH, SHAP_WATERFALL_PATH, sample_index


def build_advertisement(corpus: Iterable[str], max_length: int = 20) -> Tuple[str, list[str]]:
    """Generate short Chinese ad sentence via TF-IDF keywords."""
    combined_text = "\n".join(corpus)
    keywords = analyse.extract_tags(combined_text, topK=6)
    if not keywords:
        keywords = ["闪耀", "火彩", "心动"]
    # 选择前两个关键词拼接
    main_terms = keywords[:2] if len(keywords) >= 2 else keywords + ["心动"]
    tagline = f"{''.join(main_terms)}钻石，一眼锁定心动！"
    if len(tagline) > max_length:
        tagline = f"{main_terms[0]}钻石，闪耀心动！"
    return tagline, keywords


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/6] 读取/下载数据...")
    df = ensure_data()
    print(f"原始样本量: {len(df)}")
    print("[2/6] SQL 筛选...")
    filtered = sql_filter_diamonds(df)
    if filtered.empty:
        raise RuntimeError("筛选结果为空，请检查过滤条件或数据源。")
    print(f"筛选后样本量: {len(filtered)}")
    print("[3/6] 特征工程并训练随机森林...")
    X, y = build_features(filtered)
    model = train_random_forest(X, y)
    joblib.dump(model, MODEL_PATH)
    print(f"模型已保存: {MODEL_PATH}")
    print("[4/6] 生成 SHAP 图像...")
    summary_path, waterfall_path, sample_idx = create_shap_plots(model, X)
    filtered.head(30).to_csv(FILTERED_PREVIEW_PATH, index=False)
    print("[5/6] 生成广告文案...")

    corpus = [
        "闪耀 璀璨 火彩 浪漫 求婚 告白 典藏 性价比",
        "钻石 光泽 耀眼 纯净 经典 稀缺 传承 高级感",
        "臻选工艺，收藏与佩戴兼具，礼遇挚爱，心动之选",
    ]
    ad_text, keywords = build_advertisement(corpus)
    AD_PATH.write_text(ad_text, encoding="utf-8")
    print("[6/6] 完成，输出汇总如下：")

    print("=== SQL 筛选结果 ===")
    print(filtered.describe(include="all"))
    print("\n样本量:", len(filtered))
    print("\n=== 训练完成 ===")
    print("模型已保存:", MODEL_PATH)
    print("\n=== SHAP 输出 ===")
    print("摘要图:", summary_path)
    print("单样本 waterfall 图:", waterfall_path, "样本行号:", sample_idx)
    print("\n=== 广告文案 ===")
    print("关键词:", keywords)
    print("广告:", ad_text, "（长度:", len(ad_text), "）")


if __name__ == "__main__":
    main()
