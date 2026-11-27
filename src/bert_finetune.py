"""BERT 微调分支。

职责：
  - 使用 transformers Trainer API 微调 bert-base-chinese
  - 早停机制（EarlyStoppingCallback）
  - 训练完成后输出 classification_report 并与线上模型对比
  - GPU 环境全量训练，CPU 环境采样训练（自动适配）
"""

import logging
import random
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from src.config import (
    BERT_BATCH_SIZE,
    BERT_CPU_MAX_SAMPLES,
    BERT_EARLY_STOP_PATIENCE,
    BERT_EPOCHS,
    BERT_LEARNING_RATE,
    BERT_MAX_LENGTH,
    BERT_MODEL_NAME,
    LABEL_MAP,
    OUTPUTS_DIR,
    RANDOM_STATE,
)

logger = logging.getLogger(__name__)


def check_gpu_available() -> bool:
    """检查是否有可用的 GPU。"""
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _sample_data(texts, labels, max_samples):
    """CPU 环境下采样训练数据以加速。"""
    if len(texts) <= max_samples:
        return texts, labels
    rng = random.Random(RANDOM_STATE)
    indices = rng.sample(range(len(texts)), max_samples)
    sampled_texts = [texts[i] for i in indices]
    sampled_labels = [labels[i] for i in indices]
    logger.info("CPU 模式: 采样 %d / %d 条训练数据", max_samples, len(texts))
    return sampled_texts, sampled_labels


def prepare_bert_dataset(texts, labels, tokenizer, max_length=BERT_MAX_LENGTH):
    """将文本列表转换为 BERT 输入格式。"""
    from datasets import Dataset

    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )

    ds = Dataset.from_dict({"text": texts, "label": labels})
    ds = ds.map(tokenize_fn, batched=True)
    ds = ds.rename_column("label", "labels")
    ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    return ds


def compute_metrics(eval_pred) -> Dict[str, float]:
    """Trainer 评估指标回调函数。"""
    predictions, labels = eval_pred
    preds = np.argmax(predictions, axis=1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1": float(f1_score(labels, preds, average="binary")),
    }


def train_bert(train_texts, train_labels, val_texts, val_labels):
    """微调 bert-base-chinese（自动适配 GPU/CPU 环境）。

    Args:
        train_texts: 训练集文本。
        train_labels: 训练集标签。
        val_texts: 验证集文本。
        val_labels: 验证集标签。

    Returns:
        包含 trainer、tokenizer、model、eval_result 的字典。
    """
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
    )

    is_gpu = check_gpu_available()

    # CPU 环境下采样训练数据
    if not is_gpu:
        train_texts, train_labels = _sample_data(
            train_texts, train_labels, BERT_CPU_MAX_SAMPLES
        )

    logger.info("开始 BERT 微调: model=%s, device=%s", BERT_MODEL_NAME, "GPU" if is_gpu else "CPU")

    tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        BERT_MODEL_NAME,
        num_labels=2,
        id2label=LABEL_MAP,
        label2id={v: k for k, v in LABEL_MAP.items()},
    )

    train_ds = prepare_bert_dataset(train_texts, train_labels, tokenizer)
    val_ds = prepare_bert_dataset(val_texts, val_labels, tokenizer)

    training_args = TrainingArguments(
        output_dir=str(OUTPUTS_DIR / "bert_checkpoints"),
        num_train_epochs=BERT_EPOCHS,
        per_device_train_batch_size=BERT_BATCH_SIZE,
        per_device_eval_batch_size=BERT_BATCH_SIZE,
        learning_rate=BERT_LEARNING_RATE,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        seed=RANDOM_STATE,
        logging_steps=20,
        report_to="none",
        use_cpu=not is_gpu,
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=BERT_EARLY_STOP_PATIENCE)],
    )

    trainer.train()
    logger.info("BERT 微调训练完成")

    eval_result = trainer.evaluate()
    logger.info("BERT 验证集评估: %s", eval_result)

    return {
        "trainer": trainer,
        "tokenizer": tokenizer,
        "model": model,
        "eval_result": eval_result,
    }


def evaluate_bert_on_test(trainer, tokenizer, test_texts, test_labels):
    """在测试集上评估 BERT 模型。"""
    test_ds = prepare_bert_dataset(test_texts, test_labels, tokenizer)

    predictions = trainer.predict(test_ds)
    y_pred = np.argmax(predictions.predictions, axis=1)

    report = classification_report(
        test_labels,
        y_pred,
        target_names=[LABEL_MAP[0], LABEL_MAP[1]],
        digits=4,
    )

    metrics = {
        "accuracy": float(accuracy_score(test_labels, y_pred)),
        "f1": float(f1_score(test_labels, y_pred, average="binary")),
    }

    logger.info("BERT 测试集评估:\n%s", report)
    return {"report": report, "metrics": metrics, "y_pred": y_pred}


def compare_bert_vs_tfidf(tfidf_metrics, bert_metrics):
    """对比 BERT 与 TF-IDF 模型的性能。"""
    df = pd.DataFrame([
        {"模型": "TF-IDF + SVM", **tfidf_metrics},
        {"模型": "BERT-base-chinese", **bert_metrics},
    ])
    logger.info("BERT vs TF-IDF 对比:\n%s", df.to_string(index=False))
    return df


def run_bert_pipeline(
    train_texts, train_labels,
    val_texts, val_labels,
    test_texts, test_labels,
    tfidf_metrics=None,
):
    """运行完整 BERT 微调流水线。

    自动适配 GPU/CPU 环境：
    - GPU: 全量数据训练，batch=16, epochs=3
    - CPU: 采样 3000 条训练，batch=8, epochs=2, max_length=64

    Args:
        train_texts/labels: 训练集。
        val_texts/labels: 验证集。
        test_texts/labels: 测试集。
        tfidf_metrics: 主模型指标（用于对比）。

    Returns:
        BERT 评估结果字典。
    """
    is_gpu = check_gpu_available()
    if is_gpu:
        print("🚀 GPU 检测到，开始全量 BERT 微调...")
    else:
        print("⚙️ CPU 模式，开始采样 BERT 微调（预计 30-60 分钟）...")

    try:
        result = train_bert(train_texts, train_labels, val_texts, val_labels)
        test_result = evaluate_bert_on_test(
            result["trainer"],
            result["tokenizer"],
            test_texts,
            test_labels,
        )

        if tfidf_metrics is not None:
            comparison = compare_bert_vs_tfidf(tfidf_metrics, test_result["metrics"])
            comparison.to_csv(OUTPUTS_DIR / "bert_vs_tfidf_comparison.csv", index=False)

        # 保存 BERT 模型
        save_dir = OUTPUTS_DIR / "bert_model"
        result["trainer"].save_model(str(save_dir))
        result["tokenizer"].save_pretrained(str(save_dir))
        logger.info("BERT 模型已保存至 %s", save_dir)

        return test_result
    except Exception as e:
        logger.error("BERT 微调失败: %s", e, exc_info=True)
        print(f"⚠️ BERT 微调失败: {e}")
        return None