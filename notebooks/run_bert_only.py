"""独立 BERT 微调脚本：从已有 checkpoint 恢复或从头训练。

当完整流水线（run_pipeline --bert）因超时中断时，可用此脚本从 checkpoint 恢复。
也可用于单独运行 BERT 微调，跳过已完成的步骤 1-8。

使用方式：
  python -m notebooks.run_bert_only
"""

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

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
    setup_logging,
    ensure_dirs,
)
from src.preprocess import load_chnsenticorp, preprocess_dataframe

logger = logging.getLogger(__name__)


def main():
    setup_logging()
    ensure_dirs()

    print("📥 加载 ChnSentiCorp 数据集...")
    df = load_chnsenticorp()
    df = preprocess_dataframe(df)

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "validation"]
    test_df = df[df["split"] == "test"]

    y_train = train_df["label"].values
    y_val = val_df["label"].values
    y_test = test_df["label"].values

    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
    )
    from datasets import Dataset
    import numpy as np
    from sklearn.metrics import accuracy_score, classification_report, f1_score
    import random

    is_gpu = torch.cuda.is_available()
    print(f"Device: {'GPU' if is_gpu else 'CPU'}")

    train_texts = train_df["text"].tolist()
    train_labels = y_train.tolist()
    val_texts = val_df["text"].tolist()
    val_labels = y_val.tolist()
    test_texts = test_df["text"].tolist()
    test_labels = y_test.tolist()

    if not is_gpu:
        rng = random.Random(RANDOM_STATE)
        indices = rng.sample(range(len(train_texts)), BERT_CPU_MAX_SAMPLES)
        train_texts = [train_texts[i] for i in indices]
        train_labels = [train_labels[i] for i in indices]
        print(f"CPU 模式: 采样 {BERT_CPU_MAX_SAMPLES} / {len(train_df)} 条训练数据")

    tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)

    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=BERT_MAX_LENGTH,
        )

    train_ds = Dataset.from_dict({"text": train_texts, "label": train_labels})
    train_ds = train_ds.map(tokenize_fn, batched=True)
    train_ds = train_ds.rename_column("label", "labels")
    train_ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    val_ds = Dataset.from_dict({"text": val_texts, "label": val_labels})
    val_ds = val_ds.map(tokenize_fn, batched=True)
    val_ds = val_ds.rename_column("label", "labels")
    val_ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    test_ds = Dataset.from_dict({"text": test_texts, "label": test_labels})
    test_ds = test_ds.map(tokenize_fn, batched=True)
    test_ds = test_ds.rename_column("label", "labels")
    test_ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    checkpoint_dir = OUTPUTS_DIR / "bert_checkpoints" / "checkpoint-375"
    if checkpoint_dir.exists():
        print(f"📂 从 checkpoint 恢复: {checkpoint_dir}")
        model = AutoModelForSequenceClassification.from_pretrained(str(checkpoint_dir))
    else:
        print(f"🆕 从预训练模型初始化: {BERT_MODEL_NAME}")
        model = AutoModelForSequenceClassification.from_pretrained(
            BERT_MODEL_NAME,
            num_labels=2,
            id2label=LABEL_MAP,
            label2id={v: k for k, v in LABEL_MAP.items()},
        )

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        preds = np.argmax(predictions, axis=1)
        return {
            "accuracy": float(accuracy_score(labels, preds)),
            "f1": float(f1_score(labels, preds, average="binary")),
        }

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

    print("🏋️ 开始 BERT 微调...")
    trainer.train(resume_from_checkpoint=str(checkpoint_dir) if checkpoint_dir.exists() else None)
    print("✅ BERT 微调训练完成")

    eval_result = trainer.evaluate()
    print(f"BERT 验证集评估: {eval_result}")

    print("🎯 测试集评估...")
    predictions = trainer.predict(test_ds)
    y_pred = np.argmax(predictions.predictions, axis=1)

    report = classification_report(
        test_labels,
        y_pred,
        target_names=[LABEL_MAP[0], LABEL_MAP[1]],
        digits=4,
    )
    print("BERT 测试集评估:")
    print(report)

    test_metrics = {
        "accuracy": float(accuracy_score(test_labels, y_pred)),
        "f1": float(f1_score(test_labels, y_pred, average="binary")),
    }

    import pandas as pd
    tfidf_metrics = {"accuracy": 0.9158, "f1": 0.9162}
    comparison = pd.DataFrame([
        {"模型": "TF-IDF + SVM", **tfidf_metrics},
        {"模型": "BERT-base-chinese", **test_metrics},
    ])
    print("BERT vs TF-IDF 对比:")
    print(comparison.to_string(index=False))
    comparison.to_csv(OUTPUTS_DIR / "bert_vs_tfidf_comparison.csv", index=False)

    save_dir = OUTPUTS_DIR / "bert_model"
    trainer.save_model(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))
    print(f"BERT 模型已保存至 {save_dir}")

    print("\n" + "=" * 60)
    print("✅ BERT 微调完成！")
    print(f"   测试集 F1: {test_metrics['f1']:.4f}")
    print(f"   测试集准确率: {test_metrics['accuracy']:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()