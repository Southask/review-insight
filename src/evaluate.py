"""评估模块。

职责：
  - 多模型在验证集上的指标对比
  - 最优模型在测试集上的终评
  - 混淆矩阵可视化
  - 模型对比图（准确率/F1/训练耗时/推理延迟）
"""

import logging
import time
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import OUTPUTS_DIR, LABEL_MAP

logger = logging.getLogger(__name__)

plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_style("whitegrid")


def evaluate_single_model(
    model: object,
    X,
    y,
    dataset_name: str = "validation",
) -> Dict[str, float]:
    """评估单个模型在给定数据集上的表现。

    Args:
        model: 已训练的 sklearn 模型。
        X: 特征矩阵。
        y: 真实标签。
        dataset_name: 数据集名称（用于日志）。

    Returns:
        包含 accuracy, precision, recall, f1 的指标字典。
    """
    y_pred = model.predict(X)
    metrics = {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, average="binary", zero_division=0),
        "recall": recall_score(y, y_pred, average="binary", zero_division=0),
        "f1": f1_score(y, y_pred, average="binary", zero_division=0),
    }
    logger.info(
        "[%s] accuracy=%.4f, precision=%.4f, recall=%.4f, f1=%.4f",
        dataset_name,
        metrics["accuracy"],
        metrics["precision"],
        metrics["recall"],
        metrics["f1"],
    )
    return metrics


def compare_models_on_validation(
    models: Dict[str, Tuple[object, float]],
    X_val,
    y_val,
) -> pd.DataFrame:
    """在验证集上对比所有模型。

    Args:
        models: {模型名: (已训练模型, 训练耗时)} 字典。
        X_val: 验证集特征。
        y_val: 验证集标签。

    Returns:
        包含各模型指标的 DataFrame。
    """
    records = []
    for name, (model, train_time) in models.items():
        metrics = evaluate_single_model(model, X_val, y_val, f"val/{name}")
        # 推理延迟测试（单样本）
        start = time.time()
        model.predict(X_val[:1])
        inference_latency = (time.time() - start) * 1000  # 毫秒

        records.append({
            "模型": name,
            "准确率": metrics["accuracy"],
            "精确率": metrics["precision"],
            "召回率": metrics["recall"],
            "F1": metrics["f1"],
            "训练耗时(秒)": train_time,
            "推理延迟(ms)": inference_latency,
        })

    df = pd.DataFrame(records)
    logger.info("验证集模型对比:\n%s", df.to_string(index=False))
    return df


def final_evaluation(
    model: object,
    X_test,
    y_test,
    model_name: str = "best",
) -> Dict[str, object]:
    """在测试集上进行一次性终评。

    设计决策：验证集选型 → 测试集终评，防止数据泄露。
    测试集只在最终评估时使用一次。

    Args:
        model: 已训练的最优模型。
        X_test: 测试集特征。
        y_test: 测试集标签。
        model_name: 模型名称。

    Returns:
        包含 classification_report 字符串和指标字典的结果。
    """
    y_pred = model.predict(X_test)
    report = classification_report(
        y_test,
        y_pred,
        target_names=[LABEL_MAP[0], LABEL_MAP[1]],
        digits=4,
    )
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="binary", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="binary", zero_division=0),
        "f1": f1_score(y_test, y_pred, average="binary", zero_division=0),
    }
    logger.info("测试集终评 [%s]:\n%s", model_name, report)
    return {"report": report, "metrics": metrics, "y_pred": y_pred}


def plot_confusion_matrix(
    y_true,
    y_pred,
    model_name: str = "best",
    save_name: str = "confusion_matrix.png",
) -> Path:
    """绘制混淆矩阵热力图。

    Args:
        y_true: 真实标签。
        y_pred: 预测标签。
        model_name: 模型名称。
        save_name: 保存文件名。

    Returns:
        保存路径。
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[LABEL_MAP[0], LABEL_MAP[1]],
        yticklabels=[LABEL_MAP[0], LABEL_MAP[1]],
        ax=ax,
    )
    ax.set_xlabel("预测标签")
    ax.set_ylabel("真实标签")
    ax.set_title(f"混淆矩阵 - {model_name}")

    path = OUTPUTS_DIR / save_name
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("混淆矩阵已保存至 %s", path)
    return path


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    save_name: str = "model_comparison.png",
) -> Path:
    """绘制模型对比图（多指标雷达/柱状图）。

    Args:
        comparison_df: compare_models_on_validation 返回的 DataFrame。
        save_name: 保存文件名。

    Returns:
        保存路径。
    """
    metrics = ["准确率", "精确率", "召回率", "F1"]
    models = comparison_df["模型"].tolist()
    n_metrics = len(metrics)
    n_models = len(models)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 左图：指标柱状图
    ax = axes[0]
    x = np.arange(n_metrics)
    width = 0.25
    colors = ["#3498db", "#2ecc71", "#e74c3c"]
    for i, (_, row) in enumerate(comparison_df.iterrows()):
        bars = ax.bar(
            x + i * width,
            [row[m] for m in metrics],
            width,
            label=row["模型"],
            color=colors[i % len(colors)],
        )
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{bar.get_height():.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_xticks(x + width)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0.8, 1.0)
    ax.set_title("验证集指标对比")
    ax.legend()

    # 右图：训练耗时 + 推理延迟
    ax = axes[1]
    ax2 = ax.twinx()
    x = np.arange(n_models)
    bars1 = ax.bar(x - 0.15, comparison_df["训练耗时(秒)"], 0.3, label="训练耗时(秒)", color="#9b59b6")
    bars2 = ax2.bar(x + 0.15, comparison_df["推理延迟(ms)"], 0.3, label="推理延迟(ms)", color="#f39c12")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("训练耗时(秒)")
    ax2.set_ylabel("推理延迟(ms)")
    ax.set_title("训练成本与推理延迟对比")
    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")

    plt.suptitle("ChnSentiCorp 模型对比", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = OUTPUTS_DIR / save_name
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("模型对比图已保存至 %s", path)
    return path


def select_best_model(
    comparison_df: pd.DataFrame,
    metric: str = "F1",
) -> str:
    """根据指定指标选择最优模型。

    Args:
        comparison_df: 模型对比 DataFrame。
        metric: 选择指标（默认 F1）。

    Returns:
        最优模型名称。
    """
    best_idx = comparison_df[metric].idxmax()
    best_name = comparison_df.loc[best_idx, "模型"]
    best_score = comparison_df.loc[best_idx, metric]
    logger.info("最优模型: %s (%s=%.4f)", best_name, metric, best_score)
    return best_name