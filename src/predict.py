"""推理服务模块：Gradio Web Demo。

职责：
  - 加载持久化的 Pipeline
  - 提供单条评论推理接口
  - 返回情感标签 + 置信度
  - 用 Gradio 封装为 Web Demo
"""

import logging
from typing import Dict, Tuple

import numpy as np
from sklearn.pipeline import Pipeline

from src.config import (
    CONFIDENCE_THRESHOLD,
    GRADIO_SERVER_PORT,
    LABEL_MAP,
)
from src.preprocess import preprocess_text
from src.train import load_pipeline

logger = logging.getLogger(__name__)

_pipeline: Pipeline | None = None


def get_pipeline() -> Pipeline:
    """懒加载 Pipeline（首次调用时加载，后续复用）。

    Returns:
        已加载的 sklearn Pipeline。
    """
    global _pipeline
    if _pipeline is None:
        _pipeline = load_pipeline()
        logger.info("推理 Pipeline 已加载")
    return _pipeline


def predict_sentiment(text: str) -> Dict[str, object]:
    """对单条评论进行情感预测。

    Args:
        text: 原始评论文本。

    Returns:
        包含 label, label_name, confidence, is_uncertain 的字典。

    Raises:
        ValueError: 当输入为空时。
    """
    if text is None or not isinstance(text, str) or len(text.strip()) == 0:
        raise ValueError("输入文本不能为空")

    pipeline = get_pipeline()

    # TF-IDF 词表是在 jieba 分词后的文本上拟合的，推理必须走同一套预处理；
    # 直接喂原始文本会匹配不到任何词项，特征全零、置信度恒定
    segmented = preprocess_text(text) or text

    pred = pipeline.predict([segmented])[0]
    label_name = LABEL_MAP[int(pred)]

    # 置信度：尝试用 predict_proba，SVM 无此方法则用 decision_function
    confidence = _get_confidence(pipeline, segmented)

    is_uncertain = confidence < CONFIDENCE_THRESHOLD

    result = {
        "label": int(pred),
        "label_name": label_name,
        "confidence": float(confidence),
        "is_uncertain": bool(is_uncertain),
    }
    logger.info("推理结果: text=%s..., label=%s, confidence=%.4f", text[:50], label_name, confidence)
    return result


def _get_confidence(pipeline: Pipeline, text: str) -> float:
    """获取预测置信度。

    参数 text 须与送入分类器的文本一致（即预处理后的分词文本）。

    优先使用 predict_proba，若分类器不支持则用 decision_function，
    最后回退到固定值 1.0。

    Args:
        pipeline: sklearn Pipeline。
        text: 输入文本。

    Returns:
        置信度分数（0~1）。
    """
    classifier = pipeline.named_steps["classifier"]

    if hasattr(classifier, "predict_proba"):
        proba = pipeline.predict_proba([text])[0]
        return float(np.max(proba))
    elif hasattr(classifier, "decision_function"):
        decision = pipeline.decision_function([text])[0]
        # 用 sigmoid 将 decision score 映射到 0~1
        return float(1 / (1 + np.exp(-abs(decision))))
    else:
        return 1.0


def format_prediction(result: Dict[str, object]) -> str:
    """格式化预测结果为用户友好的字符串。

    Args:
        result: predict_sentiment 返回的字典。

    Returns:
        格式化的结果字符串。
    """
    emoji = "😊" if result["label"] == 1 else "😞"
    uncertain_mark = " ⚠️(置信度较低)" if result["is_uncertain"] else ""
    return (
        f"{emoji} 情感判定: {result['label_name']}\n"
        f"置信度: {result['confidence']:.2%}{uncertain_mark}"
    )


def launch_gradio_demo() -> None:
    """启动 Gradio Web Demo 服务。

    提供一个简单的 Web 界面：
    - 输入框：用户输入电商评论
    - 输出：情感标签 + 置信度
    - 示例：预置几条典型评论
    """
    import gradio as gr

    def gradio_predict(text: str) -> str:
        try:
            result = predict_sentiment(text)
            return format_prediction(result)
        except ValueError as e:
            return f"❌ 输入错误: {e}"
        except Exception as e:
            logger.error("推理异常: %s", e, exc_info=True)
            return f"❌ 系统异常: {e}"

    examples = [
        "这个商品质量很好，物流也很快，非常满意！",
        "太差了，用了两天就坏了，要求退货。",
        "还行吧，凑合能用，但性价比不高。",
        "包装破损严重，客服态度也很差，不推荐。",
        "第二次购买了，一如既往的好，五星好评！",
    ]

    demo = gr.Interface(
        fn=gradio_predict,
        inputs=gr.Textbox(
            label="请输入电商评论",
            placeholder="例如：这个商品质量很好...",
            lines=3,
        ),
        outputs=gr.Textbox(label="分析结果", lines=3),
        title="中文电商评论情感分析",
        description="输入一条电商评论，系统将判断其情感极性（正面/负面）并给出置信度。",
        examples=examples,
        theme=gr.themes.Soft(),
    )

    logger.info("启动 Gradio Demo，端口=%d", GRADIO_SERVER_PORT)
    demo.launch(server_port=GRADIO_SERVER_PORT, share=False)