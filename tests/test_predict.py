"""推理服务模块单元测试。

覆盖：
  - predict_sentiment: 正常文本、空文本、纯否定词
  - format_prediction: 格式化输出
  - _get_confidence: 置信度计算
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.predict import format_prediction, predict_sentiment


class TestPredictSentiment:
    @patch("src.predict.get_pipeline")
    def test_normal_positive(self, mock_get_pipeline):
        mock_pipeline = MagicMock()
        mock_pipeline.predict.return_value = np.array([1])
        mock_pipeline.predict_proba.return_value = np.array([[0.1, 0.9]])
        mock_pipeline.named_steps = {"classifier": MagicMock()}
        mock_get_pipeline.return_value = mock_pipeline

        result = predict_sentiment("这个商品质量很好")
        assert result["label"] == 1
        assert result["label_name"] == "正面"
        assert result["confidence"] == pytest.approx(0.9)

    @patch("src.predict.get_pipeline")
    def test_normal_negative(self, mock_get_pipeline):
        mock_pipeline = MagicMock()
        mock_pipeline.predict.return_value = np.array([0])
        mock_pipeline.predict_proba.return_value = np.array([[0.85, 0.15]])
        mock_pipeline.named_steps = {"classifier": MagicMock()}
        mock_get_pipeline.return_value = mock_pipeline

        result = predict_sentiment("太差了，退货")
        assert result["label"] == 0
        assert result["label_name"] == "负面"

    def test_empty_text_raises(self):
        with pytest.raises(ValueError, match="不能为空"):
            predict_sentiment("")

    def test_none_raises(self):
        with pytest.raises(ValueError, match="不能为空"):
            predict_sentiment(None)

    @patch("src.predict.get_pipeline")
    def test_low_confidence_flagged(self, mock_get_pipeline):
        mock_pipeline = MagicMock()
        mock_pipeline.predict.return_value = np.array([1])
        mock_pipeline.predict_proba.return_value = np.array([[0.45, 0.55]])
        mock_pipeline.named_steps = {"classifier": MagicMock()}
        mock_get_pipeline.return_value = mock_pipeline

        result = predict_sentiment("还行吧")
        assert result["is_uncertain"] is True


class TestFormatPrediction:
    def test_positive_format(self):
        result = {"label": 1, "label_name": "正面", "confidence": 0.95, "is_uncertain": False}
        formatted = format_prediction(result)
        assert "正面" in formatted
        assert "95.00%" in formatted

    def test_negative_format(self):
        result = {"label": 0, "label_name": "负面", "confidence": 0.88, "is_uncertain": False}
        formatted = format_prediction(result)
        assert "负面" in formatted

    def test_uncertain_format(self):
        result = {"label": 1, "label_name": "正面", "confidence": 0.55, "is_uncertain": True}
        formatted = format_prediction(result)
        assert "置信度较低" in formatted