"""FastAPI 后端 API 模块。

为 Next.js 前端提供 REST API 接口。

端点：
  GET  /api/health            — 健康检查
  POST /api/predict           — 单条评论情感分析
  POST /api/predict/batch     — 批量评论情感分析
  GET  /api/model/info        — 模型信息
  GET  /api/model/comparison  — 多模型性能对比数据
  GET  /api/badcases          — 误差分析 bad case 列表
  GET  /api/badcases/summary  — 误差类型分布统计
"""

import csv
import logging
from pathlib import Path
from typing import List

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.config import LABEL_MAP, CONFIDENCE_THRESHOLD, OUTPUTS_DIR
from src.predict import predict_sentiment, get_pipeline

logger = logging.getLogger(__name__)

app = FastAPI(
    title="中文电商评论情感分析 API",
    description="基于 TF-IDF + SVM 的中文情感分析推理服务",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

ERROR_CATEGORY_MAP = {
    "mixed_sentiment": ("混合情感", "评论中同时包含正面和负面表述，模型难以判断整体倾向"),
    "sarcasm": ("讽刺/反语", "字面正面但实际负面，或反之，需上下文理解能力"),
    "label_noise": ("标注噪声", "原始数据标注可能有误，与人类判断不一致"),
    "short_text": ("文本过短", "信息量不足以判断情感，如'还行'、'一般'"),
    "domain_specific": ("领域特定", "电商特定表达（如'还行'的模糊性）导致误判"),
    "negation_miss": ("否定词失误", "否定词被过滤或未正确捕获，导致极性反转"),
    "other": ("其他", "各类长尾 case，需持续监控和迭代"),
}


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


@app.get("/api/health")
async def health_check():
    return {"status": "ok", "service": "sentiment-analysis"}


@app.post("/api/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    try:
        result = predict_sentiment(req.text)
        return PredictResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error("推理异常: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="推理服务内部错误")


@app.post("/api/predict/batch", response_model=BatchPredictResponse)
async def predict_batch(req: BatchPredictRequest):
    if len(req.texts) > 100:
        raise HTTPException(status_code=400, detail="单次最多处理100条")
    results = []
    for text in req.texts:
        try:
            result = predict_sentiment(text)
            results.append(PredictResponse(**result))
        except ValueError:
            results.append(PredictResponse(
                label=-1, label_name="输入错误",
                confidence=0.0, is_uncertain=True
            ))
    return BatchPredictResponse(results=results)


@app.get("/api/model/info", response_model=ModelInfoResponse)
async def model_info():
    pipeline = get_pipeline()
    classifier = pipeline.named_steps.get("classifier")
    vectorizer = pipeline.named_steps.get("vectorizer")
    return ModelInfoResponse(
        model_type=classifier.__class__.__name__ if classifier else "unknown",
        vectorizer_type=vectorizer.__class__.__name__ if vectorizer else "unknown",
        label_map={str(k): v for k, v in LABEL_MAP.items()},
        confidence_threshold=CONFIDENCE_THRESHOLD,
    )


@app.get("/api/model/comparison")
async def model_comparison():
    csv_path = OUTPUTS_DIR / "model_comparison_val.csv"
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="模型对比数据尚未生成，请先运行评估流程")
    df = pd.read_csv(csv_path)
    models = []
    for _, row in df.iterrows():
        models.append({
            "name": str(row["模型"]),
            "accuracy": float(row["准确率"]),
            "precision": float(row["精确率"]),
            "recall": float(row["召回率"]),
            "f1": float(row["F1"]),
            "train_time_sec": float(row["训练耗时(秒)"]),
            "inference_latency_ms": float(row["推理延迟(ms)"]),
        })
    best_idx = df["F1"].idxmax()
    best_model = str(df.loc[best_idx, "模型"])
    return {
        "models": models,
        "best_model": best_model,
        "selection_metric": "F1",
        "selection_reason": "F1 最高，推理延迟低，模型体积小，无 GPU 依赖",
    }


@app.get("/api/badcases")
async def badcases():
    csv_path = OUTPUTS_DIR / "bad_cases.csv"
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="Bad case 数据尚未生成，请先运行误差分析流程")
    df = pd.read_csv(csv_path)
    bad_cases = []
    for _, row in df.iterrows():
        bad_cases.append({
            "text": str(row["text"]),
            "true_label": int(row["true_label"]),
            "pred_label": int(row["pred_label"]),
            "true_name": str(row["true_name"]),
            "pred_name": str(row["pred_name"]),
            "error_category": str(row["error_category"]),
        })
    return {
        "total_errors": len(bad_cases),
        "error_rate": len(bad_cases) / 2400 if bad_cases else 0.0,
        "bad_cases": bad_cases,
    }


@app.get("/api/badcases/summary")
async def badcases_summary():
    csv_path = OUTPUTS_DIR / "bad_cases.csv"
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="Bad case 数据尚未生成，请先运行误差分析流程")
    df = pd.read_csv(csv_path)
    total_errors = len(df)
    category_counts = df["error_category"].value_counts().to_dict()
    categories = []
    for code, (name, description) in ERROR_CATEGORY_MAP.items():
        count = int(category_counts.get(code, 0))
        percentage = round(count / total_errors * 100, 1) if total_errors else 0.0
        categories.append({
            "code": code,
            "name": name,
            "count": count,
            "percentage": percentage,
            "description": description,
        })
    categories.sort(key=lambda x: x["count"], reverse=True)
    return {
        "total_errors": total_errors,
        "categories": categories,
    }


def launch_api(host: str = "0.0.0.0", port: int = 8000):
    """启动 FastAPI 服务。"""
    import uvicorn
    logger.info("启动 FastAPI 服务: %s:%d", host, port)
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    launch_api()