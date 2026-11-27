"""误差分析模块。

职责：
  - 导出 bad case（预测错误的样本）供人工归类
  - 按错误类型统计分布
  - 生成误差分析报告
"""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import OUTPUTS_DIR, LABEL_MAP

logger = logging.getLogger(__name__)

# 误差类型分类标签（供人工标注时参考）
ERROR_CATEGORIES = {
    "mixed_sentiment": "混合情感：评论中同时包含正面和负面表述",
    "sarcasm": "讽刺/反语：字面正面但实际负面，或反之",
    "label_noise": "标注噪声：原始标注可能有误",
    "short_text": "文本过短：信息量不足以判断情感",
    "domain_specific": "领域特定：电商特定表达（如'还行'的模糊性）",
    "negation_miss": "否定词处理失误：否定词被过滤或未正确捕获",
    "other": "其他",
}


def extract_bad_cases(
    df: pd.DataFrame,
    y_true,
    y_pred,
    text_col: str = "text",
) -> pd.DataFrame:
    """提取预测错误的样本。

    Args:
        df: 原始 DataFrame。
        y_true: 真实标签数组。
        y_pred: 预测标签数组。
        text_col: 原始文本列名。

    Returns:
        包含 bad case 的 DataFrame，列为
        [text, true_label, pred_label, true_name, pred_name, error_category]。
    """
    df = df.copy()
    df["true_label"] = y_true
    df["pred_label"] = y_pred
    df["true_name"] = df["true_label"].map(LABEL_MAP)
    df["pred_name"] = df["pred_label"].map(LABEL_MAP)
    df["error_category"] = ""  # 待人工标注

    bad_cases = df[df["true_label"] != df["pred_label"]].copy()
    logger.info("提取 bad case: %d / %d (%.1f%%)", len(bad_cases), len(df), len(bad_cases) / len(df) * 100)
    return bad_cases[[text_col, "true_label", "pred_label", "true_name", "pred_name", "error_category"]]


def auto_categorize_bad_cases(bad_cases: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """对 bad case 进行初步自动归类（基于规则启发式）。

    自动归类仅为辅助，最终需人工确认。

    Args:
        bad_cases: extract_bad_cases 返回的 DataFrame。
        text_col: 文本列名。

    Returns:
        填充了 error_category 列的 DataFrame。
    """
    bad_cases = bad_cases.copy()

    for idx, row in bad_cases.iterrows():
        text = str(row[text_col])

        # 规则1：文本过短（<10字符）
        if len(text) < 10:
            bad_cases.at[idx, "error_category"] = "short_text"
            continue

        # 规则2：包含否定词但预测错误（可能否定词处理失误）
        negation_marks = ["不", "没", "无", "非", "别"]
        has_negation = any(neg in text for neg in negation_marks)
        if has_negation:
            bad_cases.at[idx, "error_category"] = "negation_miss"
            continue

        # 规则3：同时包含正面和负面词汇（混合情感）
        positive_marks = ["好", "喜欢", "满意", "不错", "推荐", "棒"]
        negative_marks = ["差", "烂", "失望", "糟糕", "不好", "退货"]
        has_positive = any(p in text for p in positive_marks)
        has_negative = any(n in text for n in negative_marks)
        if has_positive and has_negative:
            bad_cases.at[idx, "error_category"] = "mixed_sentiment"
            continue

        # 规则4：模糊表达（领域特定）
        ambiguous_marks = ["还行", "一般", "凑合", "可以吧", "还好"]
        if any(a in text for a in ambiguous_marks):
            bad_cases.at[idx, "error_category"] = "domain_specific"
            continue

        # 默认
        bad_cases.at[idx, "error_category"] = "other"

    # 统计
    category_counts = bad_cases["error_category"].value_counts()
    logger.info("Bad case 自动归类统计:\n%s", category_counts.to_string())
    return bad_cases


def export_bad_cases(
    bad_cases: pd.DataFrame,
    filename: str = "bad_cases.csv",
) -> Path:
    """导出 bad case 至 CSV 文件。

    Args:
        bad_cases: bad case DataFrame。
        filename: 导出文件名。

    Returns:
        导出文件路径。
    """
    path = OUTPUTS_DIR / filename
    bad_cases.to_csv(path, index=False, encoding="utf-8-sig")
    logger.info("Bad case 已导出至 %s (%d 条)", path, len(bad_cases))
    return path


def generate_error_report(
    df: pd.DataFrame,
    y_true,
    y_pred,
    text_col: str = "text",
) -> dict:
    """生成完整误差分析报告。

    Args:
        df: 原始 DataFrame。
        y_true: 真实标签。
        y_pred: 预测标签。
        text_col: 文本列名。

    Returns:
        包含 bad_cases DataFrame、导出路径、分类统计的字典。
    """
    bad_cases = extract_bad_cases(df, y_true, y_pred, text_col)
    bad_cases = auto_categorize_bad_cases(bad_cases, text_col)
    export_path = export_bad_cases(bad_cases)

    category_stats = bad_cases["error_category"].value_counts().to_dict()
    total_errors = len(bad_cases)

    report = {
        "total_errors": total_errors,
        "error_rate": total_errors / len(df),
        "category_stats": category_stats,
        "bad_cases": bad_cases,
        "export_path": export_path,
    }
    logger.info(
        "误差分析报告: 总错误=%d, 错误率=%.2f%%",
        total_errors,
        report["error_rate"] * 100,
    )
    return report