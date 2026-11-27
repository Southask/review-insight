# 中文电商评论情感分析系统

输入一条商品评论，秒级判断情感倾向（正面 / 负面），给出置信度，并把模型"没把握"的评论标记出来交给人工复核。

## 功能

- 单条 / 批量情感预测（批量上限 100 条/次）
- 每条结果带置信度，低于 0.6 自动标记"待复核"
- 网页端支持粘贴评论、上传 CSV（自动识别评论列，忽略时间、星级、店铺等字段）
- 结果明细支持搜索、筛选、导出
- 模型对比与误差分析页（供运营/管理者查看）

## 技术栈

| 层 | 技术 |
|---|---|
| 训练与推理 | Python + scikit-learn（TF-IDF + 线性 SVM） |
| 分词与预处理 | jieba（否定词白名单保留） |
| 后端服务 | FastAPI + Uvicorn |
| 前端 | Next.js 16 + React 19 + Tailwind CSS |
| 模型持久化 | joblib Pipeline（单一文件，训练/推理同源） |

## 环境要求

- Python 3.10+
- Node.js 20+
- 无需 GPU

## 快速开始

### 1. 启动后端

```bash
pip install -r requirements.txt
python -m uvicorn src.api:app --host 0.0.0.0 --port 8000
```

启动后可访问 http://localhost:8000/docs 查看接口文档与在线调试。

### 2. 启动前端

```bash
cd fronted
npm install        # 或 pnpm install
cp .env.example .env.local
npm run dev
```

浏览器打开 http://localhost:3000 ，页面右上角显示"分析服务在线"即接入成功。

### 3. 可选：本地简易演示页

```bash
pip install gradio
python -m src.predict
```

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 健康检查 |
| POST | `/api/predict` | 单条评论预测，请求体 `{"text": "..."}` |
| POST | `/api/predict/batch` | 批量预测，请求体 `{"texts": ["...", "..."]}`，上限 100 条 |
| GET | `/api/model/info` | 当前模型信息与置信度阈值 |
| GET | `/api/model/comparison` | 多模型对比指标 |
| GET | `/api/badcases` | 误差分析 bad case 列表 |
| GET | `/api/badcases/summary` | 误差类型分布统计 |

单条预测返回示例：

```json
{
  "label": 1,
  "label_name": "正面",
  "confidence": 0.6672,
  "is_uncertain": false
}
```

## 目录结构

```
.
├── src/                     # 源码
│   ├── config.py            # 全局配置（路径、超参、阈值）
│   ├── preprocess.py        # 清洗 + jieba 分词 + 否定词白名单
│   ├── features.py          # TF-IDF 特征工程
│   ├── train.py             # 候选模型训练与选型
│   ├── evaluate.py          # 指标评估与可视化
│   ├── error_analysis.py    # bad case 导出与归类
│   ├── predict.py           # 推理入口 + Gradio 演示
│   ├── api.py               # FastAPI 服务
│   ├── eda.py               # 探索性数据分析
│   └── bert_finetune.py     # BERT 微调分支（可选）
├── models/                  # 已训练模型（best_pipeline.joblib）
├── data/                    # 公开语料（用于复现演示数据）
├── sample_data/             # 演示用店铺评论数据（100 条/文件）
├── docs/                    # 需求、设计、实验报告、API 文档
├── outputs/                 # 评估图表、模型对比、bad case
├── fronted/                 # 前端源码（Next.js）
├── notebooks/               # 一键流水线入口
└── tests/                   # 单元测试
```

## 数据说明

| 用途 | 数据 | 说明 |
|---|---|---|
| 训练 / 评估 | ChnSentiCorp | 公开中文评论情感语料，9600 / 1200 / 1200 条，人工标注正负面 |
| 演示 | sample_data/raw_data.csv | 32483 条评论 / 8 家店铺；**评论正文为真实电商评论**（来自公开语料 online_shopping_10_cats），**店铺、时间、星级为合成演示元数据** |

`data/online_shopping_10_cats.csv` 仅用于复现演示数据（`sample_data/build_taobao_dataset.py`），版权归原数据集作者，请勿用于商业用途。

## 模型指标

| 指标 | 数值 |
|---|---|
| 测试集准确率 | 0.9158 |
| 测试集 F1 | 0.9162 |
| 模型体积 | 约 1 MB |
| 单条推理（模型侧） | 约 0.2 ms |

## 复现训练流程

```bash
python -m notebooks.run_pipeline          # 完整流水线（TF-IDF + SVM 等）
python -m notebooks.run_pipeline --test   # 仅运行单元测试
```

训练流程固定随机种子，结果可复现。BERT 分支（可选，需要 torch/transformers）见 `requirements-full.txt`。

## 常见问题

**Q：上传 CSV 后提示没有识别到评论？**
A：系统会自动识别列名含 `comment`、`评论`、`评价` 的列，并忽略时间、星级、店铺等字段。请确认 CSV 中确实包含评论文本列。

**Q：为什么一次只能分析 100 条？**
A：这是批量接口的保护上限，避免单次请求过大；可分批导入，或直接调用批量接口自行分批。

**Q：结果为什么标"待复核"？**
A：置信度低于 0.6 的评论模型自己也没把握，标记出来交由人工确认，这是产品设计的一部分。

**Q：模型会判错吗？**
A：会。测试集 1200 条中错判 101 条（约 8.4%），错误集中在混合情感、反讽、极短评论，以及原始数据标注本身有误的样本。建议将结果用于初筛与预警，重要决策保留人工确认。
