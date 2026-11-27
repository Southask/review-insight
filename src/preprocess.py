"""数据加载与文本预处理模块。

职责：
  - 从 Hugging Face 加载 ChnSentiCorp 数据集
  - jieba 分词（保留否定词）
  - 停用词过滤（排除否定词白名单）
  - 文本清洗与长度截断
  - 输入校验与异常处理
"""

import logging
import re
from typing import Optional

import jieba
import pandas as pd
from datasets import load_dataset

from src.config import (
    DATASET_NAME,
    LABEL_MAP,
    MAX_TEXT_LENGTH,
    NEGATION_WORDS,
    RANDOM_STATE,
    STOPWORDS,
)

logger = logging.getLogger(__name__)

# jieba 初始化（仅一次）
_jieba_initialized = False


def _init_jieba() -> None:
    """初始化 jieba 分词器，确保只执行一次。"""
    global _jieba_initialized
    if not _jieba_initialized:
        jieba.initialize()
        _jieba_initialized = True
        logger.info("jieba 分词器初始化完成")


def validate_text(text: str) -> str:
    """校验并清洗输入文本。

    Args:
        text: 原始文本字符串。

    Returns:
        清洗后的文本。

    Raises:
        ValueError: 当输入为空或非字符串时。
    """
    if text is None:
        raise ValueError("输入文本不能为 None")
    if not isinstance(text, str):
        raise ValueError(f"输入文本必须为字符串，收到 {type(text).__name__}")
    if len(text.strip()) == 0:
        raise ValueError("输入文本不能为空字符串")

    # 去除 URL
    cleaned = re.sub(r"https?://\S+", "", text)
    # 去除多余空白
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # 截断超长文本
    if len(cleaned) > MAX_TEXT_LENGTH:
        logger.warning(
            "文本长度 %d 超过阈值 %d，已截断", len(cleaned), MAX_TEXT_LENGTH
        )
        cleaned = cleaned[:MAX_TEXT_LENGTH]

    return cleaned


def segment_text(text: str) -> str:
    """对文本进行 jieba 分词，保留否定词，过滤停用词。

    否定词白名单设计说明：
        在电商评论情感分析中，否定词（如"不"、"没"）对情感极性
        起决定性作用。"不错"与"错"情感相反，"没有问题"与"问题"
        也截然不同。因此分词后必须保留否定词，即使它们出现在
        通用停用词表中。

    Args:
        text: 已清洗的文本。

    Returns:
        分词后以空格连接的字符串。
    """
    _init_jieba()
    words = jieba.lcut(text)

    # 保留否定词 + 过滤停用词 + 过滤单字符标点
    filtered = []
    for w in words:
        w = w.strip()
        if len(w) == 0:
            continue
        if w in NEGATION_WORDS:
            filtered.append(w)
        elif w in STOPWORDS:
            continue
        elif re.match(r"^[\W_]+$", w):  # 纯标点/符号
            continue
        else:
            filtered.append(w)

    return " ".join(filtered)


def preprocess_text(text: str) -> str:
    """完整的预处理流水线：校验 → 清洗 → 分词。

    Args:
        text: 原始文本。

    Returns:
        预处理后的分词文本。
    """
    cleaned = validate_text(text)
    segmented = segment_text(cleaned)
    if len(segmented.strip()) == 0:
        logger.warning("预处理后文本为空，原始文本: %s", text[:100])
    return segmented


def load_chnsenticorp() -> pd.DataFrame:
    """从 Hugging Face 加载 ChnSentiCorp 数据集。

    Returns:
        包含 train/validation/test 三个 split 的 DataFrame，
        列为 [split, text, label]。

    Raises:
        RuntimeError: 当数据集加载失败时。
    """
    logger.info("开始加载 ChnSentiCorp 数据集: %s", DATASET_NAME)
    try:
        ds = load_dataset(DATASET_NAME)
    except Exception as e:
        raise RuntimeError(f"数据集加载失败: {e}") from e

    frames = []
    for split_name in ["train", "validation", "test"]:
        if split_name not in ds:
            logger.warning("数据集中不存在 split: %s", split_name)
            continue
        split_df = ds[split_name].to_pandas()
        split_df["split"] = split_name
        frames.append(split_df)
        logger.info(
            "split=%s, 样本数=%d, 正面=%d, 负面=%d",
            split_name,
            len(split_df),
            (split_df["label"] == 1).sum(),
            (split_df["label"] == 0).sum(),
        )

    df = pd.concat(frames, ignore_index=True)
    df["label_name"] = df["label"].map(LABEL_MAP)
    logger.info("数据集加载完成，总样本数=%d", len(df))
    return df


def preprocess_dataframe(
    df: pd.DataFrame, text_col: str = "text"
) -> pd.DataFrame:
    """对 DataFrame 中的文本列批量预处理。

    Args:
        df: 包含文本列的 DataFrame。
        text_col: 文本列名。

    Returns:
        新增 processed_text 列的 DataFrame。
    """
    logger.info("开始批量预处理，样本数=%d", len(df))
    processed = []
    empty_count = 0
    for idx, row in df.iterrows():
        try:
            result = preprocess_text(row[text_col])
            processed.append(result)
            if len(result.strip()) == 0:
                empty_count += 1
        except ValueError as e:
            logger.warning("行 %d 预处理失败: %s", idx, e)
            processed.append("")
            empty_count += 1

    df = df.copy()
    df["processed_text"] = processed
    logger.info("预处理完成，空文本数=%d", empty_count)
    return df