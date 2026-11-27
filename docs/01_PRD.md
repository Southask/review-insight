# 一、需求分析文档（PRD精简版）

## 1.1 业务背景与痛点

电商平台每天产生海量用户评论，运营团队需要快速了解用户对商品的整体情感倾向，以辅助：
- **商品运营决策**：哪些商品口碑好需要加大推广，哪些差评集中需要紧急处理
- **客服优先级排序**：负面评论需要优先响应，避免差评发酵
- **品类趋势监控**：某品类整体情感变化趋势，辅助采购和选品

**痛点**：人工阅读分类评论效率极低，1万条评论人工分类需要约20小时，且主观判断不一致。

## 1.2 用户故事

| 编号 | 用户故事 |
|------|----------|
| US-1 | 作为运营人员，我希望输入一条评论就能快速知道它是正面还是负面，这样我就能快速筛选差评做优先处理 |
| US-2 | 作为运营人员，我希望系统给出置信度，这样当系统不确定时我可以人工复核而不是盲目信任 |
| US-3 | 作为数据分析师，我希望看到模型在各类商品评论上的表现对比，这样我能判断是否需要针对特定品类优化 |
| US-4 | 作为技术负责人，我希望模型推理延迟足够低，这样集成到现有评论管理系统后不会影响用户体验 |
| US-5 | 作为项目验收方，我希望看到完整的工程流程（不只是notebook），这样我能评估系统的工程质量 |

## 1.3 功能性需求

| 编号 | 需求描述 | 优先级 |
|------|----------|--------|
| FR-1 | 从 HuggingFace 加载 ChnSentiCorp 数据集（train/validation/test三split） | P0 |
| FR-2 | 对中文评论进行 jieba 分词预处理，保留否定词，过滤停用词 | P0 |
| FR-3 | 使用 TF-IDF 提取文本特征（unigram + bigram） | P0 |
| FR-4 | 训练朴素贝叶斯、逻辑回归、线性SVM 三个候选模型 | P0 |
| FR-5 | 在验证集上对比模型指标，选出最优模型 | P0 |
| FR-6 | 在测试集上进行一次性终评，输出 classification_report | P0 |
| FR-7 | 生成 EDA 可视化图表（标签分布、文本长度、高频词对比） | P1 |
| FR-8 | 生成混淆矩阵和模型对比图 | P1 |
| FR-9 | 导出 bad case 并自动归类，供人工分析 | P1 |
| FR-10 | 用 Gradio 封装 Web 推理服务，输入评论返回情感+置信度 | P0 |
| FR-11 | 可选：BERT-base-chinese 微调分支，与线上模型对比 | P2 |

## 1.4 非功能性需求

| 编号 | 需求描述 | 指标 |
|------|----------|------|
| NFR-1 | 可复现性 | 固定所有随机种子（RANDOM_STATE=42），一键复跑 |
| NFR-2 | 推理延迟 | 单条评论推理 < 50ms（TF-IDF + SVM） |
| NFR-3 | 可维护性 | 模块化代码，单一职责，类型注解，docstring |
| NFR-4 | 健壮性 | 输入校验（空文本/超长文本），异常捕获，日志记录 |
| NFR-5 | 模型一致性 | Pipeline 持久化保证线上推理与训练特征处理完全一致 |
| NFR-6 | 可测试性 | 核心函数有单元测试覆盖，含边界情况 |

## 1.5 验收标准

| 编号 | 验收标准 | 量化指标 |
|------|----------|----------|
| AC-1 | 测试集 F1 | ≥ 0.90 |
| AC-2 | 测试集准确率 | ≥ 0.88 |
| AC-3 | 推理延迟 | < 50ms（单条） |
| AC-4 | 单元测试通过率 | 100% |
| AC-5 | Pipeline 持久化 | 加载后预测结果与训练时一致 |
| AC-6 | Gradio Demo | 可正常启动，输入评论返回结果 |

## 1.6 需求追踪矩阵

| 需求编号 | 需求描述 | 对应代码模块 | 验证方式 |
|----------|----------|-------------|----------|
| FR-1 | 数据加载 | src/preprocess.py: load_chnsenticorp() | 运行流水线，检查 DataFrame 行数 |
| FR-2 | 预处理 | src/preprocess.py: segment_text() | tests/test_preprocess.py |
| FR-3 | TF-IDF特征 | src/features.py: fit_tfidf() | 检查词表大小和矩阵形状 |
| FR-4 | 多模型训练 | src/train.py: train_all_models() | 检查三个模型均训练完成 |
| FR-5 | 验证集选型 | src/evaluate.py: compare_models_on_validation() | 检查 comparison_df 输出 |
| FR-6 | 测试集终评 | src/evaluate.py: final_evaluation() | 检查 F1 ≥ 0.90 |
| FR-7 | EDA可视化 | src/eda.py: generate_eda_report() | 检查 outputs/ 下图表文件 |
| FR-8 | 混淆矩阵 | src/evaluate.py: plot_confusion_matrix() | 检查 outputs/ 下图片 |
| FR-9 | Bad case | src/error_analysis.py: generate_error_report() | 检查 outputs/bad_cases.csv |
| FR-10 | 推理服务 | src/predict.py: launch_gradio_demo() | 手动启动 Gradio 验证 |
| FR-11 | BERT分支 | src/bert_finetune.py: run_bert_pipeline() | GPU环境下运行验证 |
| NFR-1 | 可复现性 | src/config.py: RANDOM_STATE | 多次运行结果一致 |
| NFR-2 | 推理延迟 | src/evaluate.py: 推理延迟测量 | comparison_df 中延迟列 |
| NFR-5 | Pipeline一致性 | src/train.py: build_pipeline() | 加载后 predict 结果对比 |
| NFR-6 | 可测试性 | tests/ | pytest 全通过 |