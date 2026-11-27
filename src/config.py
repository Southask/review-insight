"""项目全局配置与常量管理。

所有路径、随机种子、超参数集中在此模块，确保可复现性与可维护性。
"""

import os
from pathlib import Path

# ─── 路径配置 ───────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# ─── 随机种子 ───────────────────────────────────────────────
RANDOM_STATE = 42

# ─── 数据集配置 ─────────────────────────────────────────────
DATASET_NAME = "lansinuote/ChnSentiCorp"
LABEL_MAP = {0: "负面", 1: "正面"}
MAX_TEXT_LENGTH = 5000  # 超长文本截断阈值（字符数）

# ─── 预处理配置 ─────────────────────────────────────────────
# 否定词白名单：这些词在分词后必须保留，不可被停用词过滤
NEGATION_WORDS = {
    "不", "没", "没有", "无", "非", "别", "莫", "勿",
    "不太", "不怎么", "不是", "不能", "不会", "不要",
    "不错", "不赖", "没得说", "没什么", "没什么好",
    "不大", "不怎么样", "不太行", "不怎么好",
    "没什么问题", "没什么不好", "不差",
    "没什么可", "没什么特别", "没什么亮点",
}

# 通用中文停用词（已排除否定词和情感相关词）
# 注意：以下类型的词不应出现在停用词中：
#   1. 否定词（在 NEGATION_WORDS 中定义）
#   2. 情感词（好/差/喜欢/失望/满意/推荐 等）
#   3. 程度副词（非常/特别/比较/有点 等，对情感强度有放大作用）
STOPWORDS = {
    "的", "了", "在", "是", "我", "有", "和", "就", "人", "都",
    "一", "一个", "上", "也", "很", "到", "说", "要", "去", "你",
    "会", "着", "看", "自己", "这", "那", "它", "他",
    "她", "们", "把", "给", "让", "从", "被", "为", "对", "与", "及",
    "但", "或", "而", "且", "如", "如果", "因为", "所以", "虽然",
    "然后", "不过", "其实", "只是", "可能", "应该", "可以", "这个",
    "那个", "什么", "怎么", "为什么", "多少", "哪些", "一些", "一下",
    "一样", "一直", "还是", "已经", "正在", "将要", "曾经", "刚才",
    "现在", "以前", "以后", "今天", "昨天", "明天",
    "知道", "认为",
    "的话", "之类", "什么的", "等等", "之类的", "什么的",
    "啊", "哦", "嗯", "哈", "嘿", "呀", "嘛", "吧", "呢", "啦", "哎",
}

# ─── 特征工程配置 ───────────────────────────────────────────
TFIDF_MAX_FEATURES = 30000
TFIDF_MIN_DF = 2
TFIDF_MAX_DF = 0.95
TFIDF_NGRAM_RANGE = (1, 3)  # unigram + bigram + trigram

# ─── 模型超参数 ─────────────────────────────────────────────
NB_ALPHA = 1.0
LR_C = 1.0
LR_MAX_ITER = 1000
SVM_C = 0.5

# ─── BERT 配置（可选分支） ──────────────────────────────────
BERT_MODEL_NAME = "bert-base-chinese"
BERT_MAX_LENGTH = 64        # CPU 环境减小序列长度加速
BERT_BATCH_SIZE = 8         # CPU 环境减小 batch
BERT_EPOCHS = 2             # CPU 环境减少轮数
BERT_LEARNING_RATE = 2e-5
BERT_EARLY_STOP_PATIENCE = 1
BERT_CPU_MAX_SAMPLES = 3000  # CPU 环境下采样训练数据上限

# ─── 推理服务配置 ───────────────────────────────────────────
GRADIO_SERVER_PORT = 7860
CONFIDENCE_THRESHOLD = 0.6  # 低于此阈值标记为"不确定"

# ─── 日志配置 ───────────────────────────────────────────────
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
LOG_LEVEL = "INFO"


def setup_logging() -> None:
    """配置全局日志格式与级别。"""
    import logging
    logging.basicConfig(format=LOG_FORMAT, level=LOG_LEVEL)


def ensure_dirs() -> None:
    """确保所有输出目录存在。"""
    for d in [DATA_DIR, MODELS_DIR, OUTPUTS_DIR, NOTEBOOKS_DIR]:
        d.mkdir(parents=True, exist_ok=True)