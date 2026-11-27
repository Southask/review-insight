"""EDA 可视化模块。

职责：
  - 数据集分布统计（标签比例、各 split 样本数）
  - 文本长度分布
  - 高频词词频统计（正面/负面分别）
  - 所有图表自动保存至 outputs/
"""

import logging
from collections import Counter
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # 非交互式后端，适配 Colab
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import OUTPUTS_DIR

logger = logging.getLogger(__name__)

# 中文字体配置（适配 Colab 环境）
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_style("whitegrid")


def plot_label_distribution(df: pd.DataFrame, save_name: str = "label_distribution.png") -> Path:
    """绘制各 split 的标签分布柱状图。

    Args:
        df: 包含 split 和 label 列的 DataFrame。
        save_name: 保存文件名。

    Returns:
        保存路径。
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    splits = ["train", "validation", "test"]
    for ax, split in zip(axes, splits):
        subset = df[df["split"] == split]
        counts = subset["label"].value_counts().sort_index()
        ax.bar(["负面(0)", "正面(1)"], counts.values, color=["#e74c3c", "#2ecc71"])
        ax.set_title(f"{split} (n={len(subset)})")
        ax.set_ylabel("样本数")
        for i, v in enumerate(counts.values):
            ax.text(i, v + 5, str(v), ha="center", va="bottom")

    plt.suptitle("ChnSentiCorp 标签分布", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = OUTPUTS_DIR / save_name
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("标签分布图已保存至 %s", path)
    return path


def plot_text_length_distribution(
    df: pd.DataFrame, save_name: str = "text_length_distribution.png"
) -> Path:
    """绘制文本长度分布（按标签分组）。

    Args:
        df: 包含 text 和 label 列的 DataFrame。
        save_name: 保存文件名。

    Returns:
        保存路径。
    """
    df = df.copy()
    df["text_length"] = df["text"].str.len()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 左图：整体长度分布
    ax = axes[0]
    for label, color, name in [(0, "#e74c3c", "负面"), (1, "#2ecc71", "正面")]:
        subset = df[df["label"] == label]
        ax.hist(subset["text_length"], bins=50, alpha=0.6, color=color, label=name)
    ax.set_xlabel("文本长度（字符数）")
    ax.set_ylabel("频数")
    ax.set_title("文本长度分布")
    ax.legend()

    # 右图：箱线图
    ax = axes[1]
    df["label_name"] = df["label"].map({0: "负面", 1: "正面"})
    sns.boxplot(data=df, x="label_name", y="text_length", ax=ax, palette=["#e74c3c", "#2ecc71"])
    ax.set_title("文本长度箱线图")
    ax.set_xlabel("情感标签")
    ax.set_ylabel("文本长度")

    plt.suptitle("ChnSentiCorp 文本长度分析", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = OUTPUTS_DIR / save_name
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("文本长度分布图已保存至 %s", path)
    return path


def plot_top_words(
    df: pd.DataFrame,
    top_n: int = 20,
    save_name: str = "top_words.png",
) -> Path:
    """绘制正面/负面评论的高频词对比。

    Args:
        df: 包含 processed_text 和 label 列的 DataFrame。
        top_n: 每类展示的高频词数量。
        save_name: 保存文件名。

    Returns:
        保存路径。
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for ax, label, color, name in [
        (axes[0], 1, "#2ecc71", "正面"),
        (axes[1], 0, "#e74c3c", "负面"),
    ]:
        subset = df[df["label"] == label]
        all_words = []
        for text in subset["processed_text"]:
            if isinstance(text, str) and len(text) > 0:
                all_words.extend(text.split())

        word_counts = Counter(all_words).most_common(top_n)
        words, counts = zip(*word_counts) if word_counts else ([], [])

        ax.barh(range(len(words)), counts, color=color)
        ax.set_yticks(range(len(words)))
        ax.set_yticklabels(words)
        ax.invert_yaxis()
        ax.set_xlabel("词频")
        ax.set_title(f"{name}评论 Top-{top_n} 高频词")

    plt.suptitle("ChnSentiCorp 高频词对比", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = OUTPUTS_DIR / save_name
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("高频词对比图已保存至 %s", path)
    return path


def generate_eda_report(df: pd.DataFrame) -> list[Path]:
    """生成完整 EDA 报告（所有图表）。

    Args:
        df: 包含 split, text, label, processed_text 列的 DataFrame。

    Returns:
        所有保存的图表路径列表。
    """
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    paths.append(plot_label_distribution(df))
    paths.append(plot_text_length_distribution(df))
    if "processed_text" in df.columns:
        paths.append(plot_top_words(df))
    logger.info("EDA 报告生成完成，共 %d 张图表", len(paths))
    return paths