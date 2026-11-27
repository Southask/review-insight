# 后端 API 框架文档

> 本文档供前端开发参考，描述所有后端 API 端点的请求/响应格式、业务逻辑及页面数据需求。

## 1. 技术栈

| 层 | 技术 | 说明 |
|---|---|---|
| Web 框架 | FastAPI | 异步 Python Web 框架 |
| ASGI 服务器 | uvicorn | 开发与生产均使用 |
| 数据校验 | Pydantic v2 | 请求/响应模型自动校验 |
| ML 推理 | scikit-learn Pipeline | TF-IDF + LinearSVC |
| 模型持久化 | joblib | `models/best_pipeline.joblib` |

## 2. 服务配置

```python
# 启动命令
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload

# 或直接运行
python -m src.api
```

- **Base URL**: `http://localhost:8000`
- **API 前缀**: 所有端点以 `/api` 开头
- **CORS**: 开发环境允许 `http://localhost:3000`（Next.js 默认端口）
- **内容类型**: `application/json`

## 3. API 端点总览

| 方法 | 路径 | 功能 | 对应前端页面 |
|---|---|---|---|
| GET | `/api/health` | 健康检查 | 全局（状态指示） |
| POST | `/api/predict` | 单条评论情感分析 | 首页 - 情感分析 |
| POST | `/api/predict/batch` | 批量评论情感分析 | 首页 - 批量输入 |
| GET | `/api/model/info` | 当前线上模型信息 | 首页 - 模型标识 |
| GET | `/api/model/comparison` | 多模型性能对比数据 | 模型对比页 |
| GET | `/api/badcases` | 误差分析数据 | 误差分析页 |
| GET | `/api/badcases/summary` | 误差类型分布统计 | 误差分析页 |

---

## 4. 端点详细说明

### 4.1 `GET /api/health`

健康检查端点，用于前端判断后端是否在线。

**请求**: 无参数

**响应**:
```json
{
  "status": "ok",
  "service": "sentiment-analysis"
}
```

**字段说明**:

| 字段 | 类型 | 说明 |
|---|---|---|
| `status` | `string` | 固定 `"ok"` 表示服务正常 |
| `service` | `string` | 服务名称标识 |

---

### 4.2 `POST /api/predict`

对单条电商评论进行情感分析，返回情感标签和置信度。

**请求体**:
```json
{
  "text": "这个商品质量很好，物流也很快，非常满意！"
}
```

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `text` | `string` | 是 | 待分析的评论文本，不能为空 |

**响应** (200):
```json
{
  "label": 1,
  "label_name": "正面",
  "confidence": 0.8732,
  "is_uncertain": false
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `label` | `int` | 情感标签：`0` = 负面，`1` = 正面 |
| `label_name` | `string` | 中文标签名：`"负面"` 或 `"正面"` |
| `confidence` | `float` | 置信度分数，范围 0~1 |
| `is_uncertain` | `bool` | 置信度低于 0.6 时为 `true`，提示人工复核 |

**错误响应**:

| 状态码 | 场景 | 响应体 |
|---|---|---|
| 400 | 输入文本为空 | `{"detail": "输入文本不能为空"}` |
| 500 | 推理内部错误 | `{"detail": "推理服务内部错误"}` |

**业务逻辑**:
1. 校验 `text` 非空
2. 加载持久化的 sklearn Pipeline（懒加载，首次调用时加载）
3. `pipeline.predict([text])` 获取预测标签
4. 置信度计算：优先 `predict_proba`，SVM 无此方法时用 `decision_function + sigmoid`
5. 置信度 < 0.6 标记为 `is_uncertain`

---

### 4.3 `POST /api/predict/batch`

批量分析多条评论，单次最多 100 条。

**请求体**:
```json
{
  "texts": [
    "这个商品质量很好",
    "太差了，用了两天就坏了",
    "还行吧，凑合能用"
  ]
}
```

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `texts` | `string[]` | 是 | 评论数组，最多 100 条 |

**响应** (200):
```json
{
  "results": [
    {
      "label": 1,
      "label_name": "正面",
      "confidence": 0.9123,
      "is_uncertain": false
    },
    {
      "label": 0,
      "label_name": "负面",
      "confidence": 0.8856,
      "is_uncertain": false
    },
    {
      "label": -1,
      "label_name": "输入错误",
      "confidence": 0.0,
      "is_uncertain": true
    }
  ]
}
```

**错误响应**:

| 状态码 | 场景 | 响应体 |
|---|---|---|
| 400 | 超过 100 条 | `{"detail": "单次最多处理100条"}` |

**业务逻辑**:
- 逐条调用 `predict_sentiment`，单条出错时返回 `label=-1` 占位，不中断整体
- `results` 数组顺序与 `texts` 输入顺序一一对应

---

### 4.4 `GET /api/model/info`

返回当前线上模型的基本信息。

**请求**: 无参数

**响应** (200):
```json
{
  "model_type": "LinearSVC",
  "vectorizer_type": "TfidfVectorizer",
  "label_map": {
    "0": "负面",
    "1": "正面"
  },
  "confidence_threshold": 0.6
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `model_type` | `string` | 分类器类名 |
| `vectorizer_type` | `string` | 向量化器类名 |
| `label_map` | `object` | 标签映射，key 为字符串形式的 int |
| `confidence_threshold` | `float` | 不确定判定阈值 |

---

### 4.5 `GET /api/model/comparison`

返回三个候选模型（朴素贝叶斯、逻辑回归、线性SVM）在验证集上的性能对比数据，供前端渲染表格和图表。

**请求**: 无参数

**响应** (200):
```json
{
  "models": [
    {
      "name": "朴素贝叶斯",
      "accuracy": 0.8612,
      "precision": 0.8498,
      "recall": 0.8810,
      "f1": 0.8651,
      "train_time_sec": 1.2,
      "inference_latency_ms": 2.1
    },
    {
      "name": "逻辑回归",
      "accuracy": 0.8923,
      "precision": 0.8812,
      "recall": 0.9078,
      "f1": 0.8943,
      "train_time_sec": 3.4,
      "inference_latency_ms": 3.0
    },
    {
      "name": "线性SVM",
      "accuracy": 0.9045,
      "precision": 0.8934,
      "recall": 0.9210,
      "f1": 0.9070,
      "train_time_sec": 2.1,
      "inference_latency_ms": 2.3
    }
  ],
  "best_model": "线性SVM",
  "selection_metric": "F1",
  "selection_reason": "F1 最高，推理延迟低，模型体积小，无 GPU 依赖"
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `models` | `object[]` | 各模型指标数组 |
| `models[].name` | `string` | 模型中文名 |
| `models[].accuracy` | `float` | 准确率 |
| `models[].precision` | `float` | 精确率 |
| `models[].recall` | `float` | 召回率 |
| `models[].f1` | `float` | F1 分数 |
| `models[].train_time_sec` | `float` | 训练耗时（秒） |
| `models[].inference_latency_ms` | `float` | 单条推理延迟（毫秒） |
| `best_model` | `string` | 最终选型结论 |
| `selection_metric` | `string` | 选型依据指标 |
| `selection_reason` | `string` | 选型理由文字说明 |

**前端渲染建议**:
- 表格：展示 `models` 数组的所有字段
- 雷达图：以 `accuracy/precision/recall/f1` 为四个维度
- 柱状图：双 Y 轴展示 `train_time_sec` 和 `inference_latency_ms`
- 结论卡片：高亮 `best_model` 和 `selection_reason`

---

### 4.6 `GET /api/badcases`

返回误差分析的典型 bad case 列表，供前端展示错误样本详情。

**请求**: 无参数

**响应** (200):
```json
{
  "total_errors": 218,
  "error_rate": 0.0908,
  "bad_cases": [
    {
      "text": "外观好看但质量一般，纠结要不要退货",
      "true_label": 0,
      "pred_label": 1,
      "true_name": "负面",
      "pred_name": "正面",
      "error_category": "mixed_sentiment"
    },
    {
      "text": "质量\"好\"得让人想哭，第一次见这么烂的",
      "true_label": 0,
      "pred_label": 1,
      "true_name": "负面",
      "pred_name": "正面",
      "error_category": "sarcasm"
    },
    {
      "text": "还行",
      "true_label": 1,
      "pred_label": 0,
      "true_name": "正面",
      "pred_name": "负面",
      "error_category": "short_text"
    }
  ]
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `total_errors` | `int` | 总错误样本数 |
| `error_rate` | `float` | 错误率（0~1） |
| `bad_cases` | `object[]` | bad case 数组 |
| `bad_cases[].text` | `string` | 原始评论文本 |
| `bad_cases[].true_label` | `int` | 真实标签 |
| `bad_cases[].pred_label` | `int` | 预测标签 |
| `bad_cases[].true_name` | `string` | 真实标签中文名 |
| `bad_cases[].pred_name` | `string` | 预测标签中文名 |
| `bad_cases[].error_category` | `string` | 错误类型编码 |

**错误类型编码对照**:

| 编码 | 中文名 | 说明 |
|---|---|---|
| `mixed_sentiment` | 混合情感 | 评论中同时包含正面和负面表述 |
| `sarcasm` | 讽刺/反语 | 字面正面但实际负面，或反之 |
| `label_noise` | 标注噪声 | 原始标注可能有误 |
| `short_text` | 文本过短 | 信息量不足以判断情感 |
| `domain_specific` | 领域特定 | 电商特定表达模糊性 |
| `negation_miss` | 否定词失误 | 否定词被过滤或未正确捕获 |
| `other` | 其他 | 长尾 case |

---

### 4.7 `GET /api/badcases/summary`

返回误差类型的分布统计，供前端渲染饼图。

**请求**: 无参数

**响应** (200):
```json
{
  "total_errors": 218,
  "categories": [
    {
      "code": "mixed_sentiment",
      "name": "混合情感",
      "count": 65,
      "percentage": 29.8,
      "description": "评论中同时包含正面和负面表述，模型难以判断整体倾向"
    },
    {
      "code": "sarcasm",
      "name": "讽刺/反语",
      "count": 32,
      "percentage": 14.7,
      "description": "字面正面但实际负面，或反之，需上下文理解能力"
    },
    {
      "code": "label_noise",
      "name": "标注噪声",
      "count": 28,
      "percentage": 12.8,
      "description": "原始数据标注可能有误，与人类判断不一致"
    },
    {
      "code": "domain_specific",
      "name": "领域特定",
      "count": 25,
      "percentage": 11.5,
      "description": "电商特定表达（如'还行'的模糊性）导致误判"
    },
    {
      "code": "short_text",
      "name": "文本过短",
      "count": 22,
      "percentage": 10.1,
      "description": "信息量不足以判断情感，如'还行'、'一般'"
    },
    {
      "code": "negation_miss",
      "name": "否定词失误",
      "count": 18,
      "percentage": 8.3,
      "description": "否定词被过滤或未正确捕获，导致极性反转"
    },
    {
      "code": "other",
      "name": "其他",
      "count": 28,
      "percentage": 12.8,
      "description": "各类长尾 case，需持续监控和迭代"
    }
  ]
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `total_errors` | `int` | 总错误样本数 |
| `categories` | `object[]` | 错误类型统计数组 |
| `categories[].code` | `string` | 错误类型编码 |
| `categories[].name` | `string` | 错误类型中文名 |
| `categories[].count` | `int` | 该类型样本数 |
| `categories[].percentage` | `float` | 占比百分比 |
| `categories[].description` | `string` | 类型说明文字 |

**前端渲染建议**:
- 饼图：用 `percentage` 作为扇区权重，`name` 作为标签
- 类型说明列表：展示 `name` + `description`
- 颜色映射建议：`mixed_sentiment`=#3498db, `sarcasm`=#9b59b6, `label_noise`=#e74c3c, `domain_specific`=#f39c12, `short_text`=#2ecc71, `negation_miss`=#1abc9c, `other`=#95a5a6

---

## 5. 前端页面与 API 映射

### 5.1 首页 - 情感分析 (`/`)

| UI 组件 | API 调用 | 触发时机 |
|---|---|---|
| 页面加载时显示模型标识 | `GET /api/model/info` | 页面挂载 |
| 输入框 + 分析按钮 | `POST /api/predict` | 点击"开始分析" |
| 示例评论点击 | `POST /api/predict` | 点击示例 |
| 批量输入（可选） | `POST /api/predict/batch` | 批量模式提交 |
| 后端状态指示器 | `GET /api/health` | 定时轮询（如每 30s） |

### 5.2 模型对比页 (`/models`)

| UI 组件 | API 调用 | 触发时机 |
|---|---|---|
| 性能对比表格 | `GET /api/model/comparison` | 页面挂载 |
| 指标雷达图 | `GET /api/model/comparison` | 页面挂载（同一次请求） |
| 训练成本柱状图 | `GET /api/model/comparison` | 页面挂载（同一次请求） |
| 选型结论卡片 | `GET /api/model/comparison` | 页面挂载（同一次请求） |

### 5.3 误差分析页 (`/badcases`)

| UI 组件 | API 调用 | 触发时机 |
|---|---|---|
| 错误类型饼图 | `GET /api/badcases/summary` | 页面挂载 |
| 错误类型说明列表 | `GET /api/badcases/summary` | 页面挂载（同一次请求） |
| Bad case 详情表格 | `GET /api/badcases` | 页面挂载 |
| 迭代路线图 | 无（前端静态内容） | - |

---

## 6. 数据模型（Pydantic Schema）

以下是后端已定义或待定义的 Pydantic 模型，前端可据此确认字段名和类型。

### 已实现

```python
class PredictRequest(BaseModel):
    text: str

class PredictResponse(BaseModel):
    label: int
    label_name: str
    confidence: float
    is_uncertain: bool

class BatchPredictRequest(BaseModel):
    texts: List[str]

class BatchPredictResponse(BaseModel):
    results: List[PredictResponse]

class ModelInfoResponse(BaseModel):
    model_type: str
    vectorizer_type: str
    label_map: dict
    confidence_threshold: float
```

### 待实现（前端需要的新端点）

```python
class ModelComparisonItem(BaseModel):
    name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    train_time_sec: float
    inference_latency_ms: float

class ModelComparisonResponse(BaseModel):
    models: List[ModelComparisonItem]
    best_model: str
    selection_metric: str
    selection_reason: str

class BadCaseItem(BaseModel):
    text: str
    true_label: int
    pred_label: int
    true_name: str
    pred_name: str
    error_category: str

class BadCasesResponse(BaseModel):
    total_errors: int
    error_rate: float
    bad_cases: List[BadCaseItem]

class ErrorCategorySummary(BaseModel):
    code: str
    name: str
    count: int
    percentage: float
    description: str

class BadCasesSummaryResponse(BaseModel):
    total_errors: int
    categories: List[ErrorCategorySummary]
```

---

## 7. CORS 配置

后端需配置 CORS 允许前端跨域访问。在 `src/api.py` 中添加：

```python
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # Next.js 开发服务器
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
```

如果前端部署在其他域名，需将对应域名加入 `allow_origins`。

---

## 8. 前端开发约定

### 8.1 请求封装

建议前端统一封装 API 请求模块，所有请求以 `/api` 为前缀：

```typescript
const API_BASE = process.env.NEXT_PUBLIC_API_BASE || 'http://localhost:8000';

async function fetchAPI<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers: { 'Content-Type': 'application/json', ...options?.headers },
  });
  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.detail || '请求失败');
  }
  return res.json();
}
```

### 8.2 TypeScript 类型定义

前端 TypeScript 接口应与后端 Pydantic 模型字段名保持一致（snake_case）：

```typescript
interface PredictResponse {
  label: number;
  label_name: string;
  confidence: number;
  is_uncertain: boolean;
}

interface ModelComparisonItem {
  name: string;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  train_time_sec: number;
  inference_latency_ms: number;
}
```

### 8.3 错误处理

- 所有 API 错误响应格式为 `{ "detail": "错误描述" }`
- 前端应统一捕获并展示 `detail` 字段
- `predict/batch` 中单条失败不会返回 HTTP 错误，而是 `label=-1` 占位

### 8.4 环境变量

| 变量名 | 默认值 | 说明 |
|---|---|---|
| `NEXT_PUBLIC_API_BASE` | `http://localhost:8000` | 后端 API 地址 |

---

## 9. 当前实现状态

| 端点 | 状态 | 备注 |
|---|---|---|
| `GET /api/health` | ✅ 已实现 | |
| `POST /api/predict` | ✅ 已实现 | |
| `POST /api/predict/batch` | ✅ 已实现 | |
| `GET /api/model/info` | ✅ 已实现 | |
| `GET /api/model/comparison` | ⬜ 待实现 | 数据源：`evaluate.py` 的 `compare_models_on_validation` 输出 |
| `GET /api/badcases` | ⬜ 待实现 | 数据源：`error_analysis.py` 的 `extract_bad_cases` 输出 |
| `GET /api/badcases/summary` | ⬜ 待实现 | 数据源：`error_analysis.py` 的 `auto_categorize_bad_cases` 统计 |
| CORS 配置 | ⬜ 待添加 | |

> 前端开发可先基于本文档的接口契约编写页面，后端待实现端点的数据格式以本文档为准。