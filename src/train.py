"""训练与模型选择模块。

职责：
  - 定义候选模型（朴素贝叶斯、逻辑回归、线性SVM）
  - 在验证集上对比选型
  - 选优后在测试集上一次性终评（防数据泄露）
  - 用 Pipeline 封装 vectorizer + classifier 并持久化
"""

import logging
import time
from typing import Dict, Tuple

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import (
    MODELS_DIR,
    NB_ALPHA,
    RANDOM_STATE,
    SVM_C,
    LR_C,
    LR_MAX_ITER,
)

logger = logging.getLogger(__name__)


def get_candidate_models() -> Dict[str, object]:
    """返回候选模型字典。

    Returns:
        {模型名: 模型实例} 字典。
    """
    return {
        "朴素贝叶斯": MultinomialNB(alpha=NB_ALPHA),
        "逻辑回归": LogisticRegression(
            C=LR_C,
            max_iter=LR_MAX_ITER,
            random_state=RANDOM_STATE,
            solver="liblinear",
        ),
        "线性SVM": LinearSVC(
            C=SVM_C,
            random_state=RANDOM_STATE,
            dual="auto",
        ),
    }


def train_single_model(
    model: object,
    X_train,
    y_train,
) -> Tuple[object, float]:
    """训练单个模型并返回训练耗时。

    Args:
        model: sklearn 模型实例。
        X_train: 训练特征矩阵。
        y_train: 训练标签。

    Returns:
        (已训练模型, 训练耗时秒数)
    """
    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start
    logger.info("模型 %s 训练完成，耗时 %.2f 秒", model.__class__.__name__, elapsed)
    return model, elapsed


def train_all_models(
    X_train,
    y_train,
) -> Dict[str, Tuple[object, float]]:
    """训练所有候选模型。

    Args:
        X_train: 训练特征矩阵。
        y_train: 训练标签。

    Returns:
        {模型名: (已训练模型, 训练耗时)} 字典。
    """
    candidates = get_candidate_models()
    results = {}
    for name, model in candidates.items():
        logger.info("开始训练: %s", name)
        trained, elapsed = train_single_model(model, X_train, y_train)
        results[name] = (trained, elapsed)
    return results


def build_pipeline(vectorizer, classifier) -> Pipeline:
    """构建 vectorizer + classifier 的 sklearn Pipeline。

    设计决策：用 Pipeline 封装确保线上推理时特征处理与训练完全一致。
    持久化时只需保存一个 Pipeline 对象，加载后直接 predict 即可。

    Args:
        vectorizer: 已拟合的 TfidfVectorizer。
        classifier: 已训练的分类器。

    Returns:
        sklearn Pipeline 对象。
    """
    pipeline = Pipeline([
        ("vectorizer", vectorizer),
        ("classifier", classifier),
    ])
    logger.info("Pipeline 构建完成: %s", pipeline)
    return pipeline


def save_pipeline(pipeline: Pipeline, filename: str = "best_pipeline.joblib") -> None:
    """持久化完整 Pipeline。

    Args:
        pipeline: sklearn Pipeline 对象。
        filename: 保存文件名。
    """
    path = MODELS_DIR / filename
    joblib.dump(pipeline, path)
    logger.info("Pipeline 已保存至 %s", path)


def load_pipeline(filename: str = "best_pipeline.joblib") -> Pipeline:
    """加载持久化的 Pipeline。

    Args:
        filename: 文件名。

    Returns:
        sklearn Pipeline 对象。

    Raises:
        FileNotFoundError: 当文件不存在时。
    """
    path = MODELS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Pipeline 文件不存在: {path}")
    pipeline = joblib.load(path)
    logger.info("Pipeline 已从 %s 加载", path)
    return pipeline