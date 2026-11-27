"""预处理模块单元测试。

覆盖：
  - validate_text: 空字符串、None、超长文本、正常文本
  - segment_text: 否定词保留、停用词过滤、纯标点
  - preprocess_text: 完整流水线、纯表情输入、纯否定词
"""

import pytest

from src.preprocess import (
    preprocess_text,
    segment_text,
    validate_text,
)


class TestValidateText:
    def test_normal_text(self):
        assert validate_text("这个商品质量很好") == "这个商品质量很好"

    def test_empty_string_raises(self):
        with pytest.raises(ValueError, match="不能为空"):
            validate_text("")

    def test_none_raises(self):
        with pytest.raises(ValueError, match="不能为 None"):
            validate_text(None)

    def test_non_string_raises(self):
        with pytest.raises(ValueError, match="必须为字符串"):
            validate_text(12345)

    def test_long_text_truncated(self):
        long_text = "好" * 10000
        result = validate_text(long_text)
        assert len(result) == 5000

    def test_url_removed(self):
        text = "商品不错 https://example.com/p/123 推荐"
        result = validate_text(text)
        assert "https://example.com" not in result
        assert "商品不错" in result


class TestSegmentText:
    def test_negation_words_preserved(self):
        result = segment_text("这个商品不好用")
        assert "不" in result.split()

    def test_stopwords_filtered(self):
        result = segment_text("我觉得这个商品的质量非常好")
        words = result.split()
        assert "的" not in words
        assert "我觉得" not in words or "觉得" not in words

    def test_pure_punctuation_filtered(self):
        result = segment_text("！！！？？？")
        assert result.strip() == ""

    def test_double_negation(self):
        result = segment_text("不是不好用")
        words = result.split()
        assert "不" in words

    def test_mixed_negation_and_positive(self):
        result = segment_text("不错，质量很好")
        words = result.split()
        assert "不错" in words or "不" in words


class TestPreprocessText:
    def test_normal_pipeline(self):
        result = preprocess_text("这个商品质量很好，非常满意")
        assert len(result) > 0
        assert "好" in result

    def test_pure_emoji(self):
        result = preprocess_text("😊😊😊")
        # 纯表情经过分词后可能为空，但不应抛异常
        assert isinstance(result, str)

    def test_pure_negation(self):
        result = preprocess_text("不不不")
        assert "不" in result

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            preprocess_text("")