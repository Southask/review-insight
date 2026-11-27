"""特征工程模块：TF-IDF 向量化。

职责：
  - 在训练集上拟合 TF-IDF 向量化器
  - 对训练/验证/测试集进行变换
  - 持久化向量化器以保证线上推理一致性
"""

import logging
from typing import Tuple

import joblib
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import (
    MODELS_DIR,
    TFIDF_MAX_DF,
    TFIDF_MAX_FEATURES,
    TFIDF_MIN_DF,
    TFIDF_NGRAM_RANGE,
)

logger = logging.getLogger(__name__)


def fit_tfidf(
    train_texts: list[str],
) -> TfidfVectorizer:
    """在训练集文本上拟合 TF-IDF 向量化器。

    设计决策：只在训练集上 fit，避免数据泄露。
    验证集和测试集仅做 transform。

    Args:
        train_texts: 训练集预处理后的文本列表。

    Returns:
        已拟合的 TfidfVectorizer 对象。
    """
    logger.info(
        "拟合 TF-IDF: max_features=%d, min_df=%d, max_df=%.2f, ngram=%s",
        TFIDF_MAX_FEATURES,
        TFIDF_MIN_DF,
        TFIDF_MAX_DF,
        TFIDF_NGRAM_RANGE,
    )
    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        min_df=TFIDF_MIN_DF,
        max_df=TFIDF_MAX_DF,
        ngram_range=TFIDF_NGRAM_RANGE,
    )
    vectorizer.fit(train_texts)
    logger.info("TF-IDF 拟合完成，词表大小=%d", len(vectorizer.vocabulary_))
    return vectorizer


def transform_tfidf(
    vectorizer: TfidfVectorizer,
    texts: list[str],
) -> csr_matrix:
    """用已拟合的向量化器变换文本列表。

    Args:
        vectorizer: 已拟合的 TfidfVectorizer。
        texts: 待变换的文本列表。

    Returns:
        TF-IDF 稀疏矩阵。
    """
    return vectorizer.transform(texts)


def save_vectorizer(vectorizer: TfidfVectorizer, filename: str = "tfidf_vectorizer.joblib") -> None:
    """持久化向量化器。

    Args:
        vectorizer: 已拟合的向量化器。
        filename: 保存文件名。
    """
    path = MODELS_DIR / filename
    joblib.dump(vectorizer, path)
    logger.info("向量化器已保存至 %s", path)


def load_vectorizer(filename: str = "tfidf_vectorizer.joblib") -> TfidfVectorizer:
    """加载持久化的向量化器。

    Args:
        filename: 文件名。

    Returns:
        已拟合的 TfidfVectorizer。
    """
    path = MODELS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"向量化器文件不存在: {path}")
    vectorizer = joblib.load(path)
    logger.info("向量化器已从 %s 加载", path)
    return vectorizer


def prepare_features(
    train_texts: list[str],
    val_texts: list[str],
    test_texts: list[str],
) -> Tuple[TfidfVectorizer, csr_matrix, csr_matrix, csr_matrix]:
    """完整的特征准备流水线：拟合 → 变换 → 返回。

    Args:
        train_texts: 训练集预处理文本。
        val_texts: 验证集预处理文本。
        test_texts: 测试集预处理文本。

    Returns:
        (vectorizer, X_train, X_val, X_test) 四元组。
    """
    vectorizer = fit_tfidf(train_texts)
    X_train = transform_tfidf(vectorizer, train_texts)
    X_val = transform_tfidf(vectorizer, val_texts)
    X_test = transform_tfidf(vectorizer, test_texts)
    logger.info(
        "特征矩阵形状: train=%s, val=%s, test=%s",
        X_train.shape,
        X_val.shape,
        X_test.shape,
    )
    return vectorizer, X_train, X_val, X_test