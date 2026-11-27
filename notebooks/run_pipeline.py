"""完整运行入口：一键执行端到端流水线。

使用方式：
  python -m notebooks.run_pipeline          # 完整流水线（不含BERT）
  python -m notebooks.run_pipeline --bert   # 完整流水线（含BERT微调，需GPU）
  python -m notebooks.run_pipeline --test   # 仅运行单元测试
"""

import argparse
import logging
import sys
from pathlib import Path

# 确保项目根目录在 sys.path 中
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ensure_dirs, setup_logging, RANDOM_STATE
from src.preprocess import load_chnsenticorp, preprocess_dataframe
from src.features import prepare_features, save_vectorizer
from src.eda import generate_eda_report
from src.train import train_all_models, build_pipeline, save_pipeline
from src.evaluate import (
    compare_models_on_validation,
    final_evaluation,
    plot_confusion_matrix,
    plot_model_comparison,
    select_best_model,
)
from src.error_analysis import generate_error_report
from src.bert_finetune import run_bert_pipeline

logger = logging.getLogger(__name__)


def run_main_pipeline(include_bert: bool = False) -> None:
    """执行完整主流程。

    步骤：
      1. 加载数据
      2. 预处理
      3. EDA
      4. 特征工程
      5. 训练 + 验证集选型
      6. 测试集终评
      7. 误差分析
      8. 模型持久化
      9. (可选) BERT 微调
    """
    setup_logging()
    ensure_dirs()
    logger.info("=" * 60)
    logger.info("中文电商评论情感分析 - 端到端流水线启动")
    logger.info("RANDOM_STATE=%d", RANDOM_STATE)
    logger.info("=" * 60)

    # ─── Step 1: 加载数据 ──────────────────────────────────
    print("\n📥 [1/9] 加载 ChnSentiCorp 数据集...")
    df = load_chnsenticorp()

    # ─── Step 2: 预处理 ────────────────────────────────────
    print("🔧 [2/9] 文本预处理（jieba分词 + 停用词过滤）...")
    df = preprocess_dataframe(df)

    # ─── Step 3: EDA ───────────────────────────────────────
    print("📊 [3/9] 生成 EDA 可视化报告...")
    eda_paths = generate_eda_report(df)
    for p in eda_paths:
        print(f"   → {p}")

    # ─── Step 4: 特征工程 ──────────────────────────────────
    print("🔢 [4/9] TF-IDF 特征工程...")
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "validation"]
    test_df = df[df["split"] == "test"]

    vectorizer, X_train, X_val, X_test = prepare_features(
        train_df["processed_text"].tolist(),
        val_df["processed_text"].tolist(),
        test_df["processed_text"].tolist(),
    )
    y_train = train_df["label"].values
    y_val = val_df["label"].values
    y_test = test_df["label"].values

    # ─── Step 5: 训练 + 验证集选型 ─────────────────────────
    print("🏋️ [5/9] 训练候选模型（NB / LR / SVM）...")
    models = train_all_models(X_train, y_train)

    print("📋 验证集模型对比...")
    comparison_df = compare_models_on_validation(models, X_val, y_val)
    print(comparison_df.to_string(index=False))
    comparison_df.to_csv(PROJECT_ROOT / "outputs" / "model_comparison_val.csv", index=False)

    plot_model_comparison(comparison_df)

    best_name = select_best_model(comparison_df, metric="F1")
    print(f"   → 最优模型: {best_name}")

    # ─── Step 6: 测试集终评 ────────────────────────────────
    print(f"🎯 [6/9] 测试集终评（{best_name}）...")
    best_model = models[best_name][0]
    test_result = final_evaluation(best_model, X_test, y_test, best_name)
    print(test_result["report"])

    plot_confusion_matrix(y_test, test_result["y_pred"], best_name)

    # ─── Step 7: 误差分析 ──────────────────────────────────
    print("🔍 [7/9] 误差分析（导出 bad case）...")
    error_report = generate_error_report(test_df, y_test, test_result["y_pred"])
    print(f"   → 总错误: {error_report['total_errors']} 条")
    print(f"   → 错误率: {error_report['error_rate']:.2%}")
    print(f"   → 分类统计: {error_report['category_stats']}")

    # ─── Step 8: 模型持久化 ────────────────────────────────
    print("💾 [8/9] 模型持久化（Pipeline: vectorizer + classifier）...")
    pipeline = build_pipeline(vectorizer, best_model)
    save_pipeline(pipeline)
    save_vectorizer(vectorizer)
    print(f"   → Pipeline 已保存至 models/best_pipeline.joblib")

    # ─── Step 9: (可选) BERT 微调 ─────────────────────────
    if include_bert:
        print("🤖 [9/9] BERT 微调分支（需 GPU）...")
        bert_result = run_bert_pipeline(
            train_df["text"].tolist(),
            y_train.tolist(),
            val_df["text"].tolist(),
            y_val.tolist(),
            test_df["text"].tolist(),
            y_test.tolist(),
            tfidf_metrics=test_result["metrics"],
        )
        if bert_result:
            print("BERT 测试集评估:")
            print(bert_result["report"])
        else:
            print("   → BERT 分支已跳过（无 GPU 或运行失败）")
    else:
        print("⏭️ [9/9] BERT 微调分支已跳过（使用 --bert 启用）")

    # ─── 完成 ──────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("✅ 流水线执行完成！")
    print(f"   最优模型: {best_name}")
    print(f"   测试集 F1: {test_result['metrics']['f1']:.4f}")
    print(f"   测试集准确率: {test_result['metrics']['accuracy']:.4f}")
    print(f"   模型文件: models/best_pipeline.joblib")
    print(f"   Bad case: outputs/bad_cases.csv")
    print("=" * 60)
    print("\n🚀 启动推理服务: python -m src.predict")


def run_tests() -> None:
    """运行单元测试。"""
    setup_logging()
    import subprocess
    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(PROJECT_ROOT / "tests"), "-v"],
        cwd=str(PROJECT_ROOT),
    )
    sys.exit(result.returncode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="中文电商评论情感分析流水线")
    parser.add_argument("--bert", action="store_true", help="启用 BERT 微调分支（需 GPU）")
    parser.add_argument("--test", action="store_true", help="仅运行单元测试")
    args = parser.parse_args()

    if args.test:
        run_tests()
    else:
        run_main_pipeline(include_bert=args.bert)