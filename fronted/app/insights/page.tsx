'use client'

import { useState } from 'react'
import { AlertCircle, BarChart3, Clock3, Cpu, LoaderCircle, RefreshCw, ShieldCheck, Target, Zap } from 'lucide-react'
import { AppFrame } from '@/components/app-sidebar'

const API_BASE = process.env.NEXT_PUBLIC_API_BASE || 'http://localhost:8000'
type Comparison = { models: { name: string; accuracy: number; precision: number; recall: number; f1: number; train_time_sec: number; inference_latency_ms: number }[]; best_model: string; selection_metric: string; selection_reason: string }
type ModelInfo = { model_type: string; vectorizer_type: string; confidence_threshold: number }
type Summary = { total_errors: number; categories: { code: string; name: string; count: number; percentage: number; description: string }[] }
export default function InsightsPage() {
  const [model, setModel] = useState<ModelInfo | null>(null)
  const [comparison, setComparison] = useState<Comparison | null>(null)
  const [summary, setSummary] = useState<Summary | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  async function loadData() {
    setLoading(true); setError('')
    const get = async (path: string) => { const response = await fetch(`${API_BASE}${path}`); if (!response.ok) { let reason = `${path} 暂不可用`; try { const body = await response.json(); reason = body.detail || reason } catch {} throw new Error(reason) } return response.json() }
    const results = await Promise.allSettled([get('/api/model/info'), get('/api/model/comparison'), get('/api/badcases/summary')])
    if (results[0].status === 'fulfilled') setModel(results[0].value)
    if (results[1].status === 'fulfilled') setComparison(results[1].value)
    if (results[2].status === 'fulfilled') setSummary(results[2].value)
    const failed = results.filter((result) => result.status === 'rejected')
    if (failed.length) setError(failed.map((result) => result.status === 'rejected' ? result.reason.message : '').join('；'))
    setLoading(false)
  }
  return <AppFrame title="模型与洞察"><section className="page-heading"><div><div className="eyebrow"><span className="eyebrow-icon"><BarChart3 size={13} /></span>模型透明度</div><h1>模型与洞察</h1><p>查看线上情感模型信息、候选模型评估结果与误差类型分布。</p></div><button className="button button-primary" onClick={loadData} disabled={loading}>{loading ? <LoaderCircle className="spin" size={16} /> : <RefreshCw size={15} />}{loading ? '正在读取' : '从后端刷新数据'}</button></section>
    {error && <div className="error-banner"><AlertCircle size={17} /><span>{error}。部分模型对比与误差分析接口仍需后端实现。</span></div>}
    <section className="insight-model-grid"><article className="model-card current-model"><div className="model-card-head"><span className="stat-icon blue"><Cpu size={18} /></span><span className="online-tag"><span className="status-dot" />线上模型</span></div><p>当前情感分类器</p><h2>{model?.model_type || '等待连接后端'}</h2><div className="model-facts"><div><span>文本向量化</span><b>{model?.vectorizer_type || 'TF-IDF'}</b></div><div><span>人工复核阈值</span><b>{model ? `${Math.round(model.confidence_threshold * 100)}%` : '60%'}</b></div><div><span>推理方式</span><b>本地 sklearn Pipeline</b></div></div></article><article className="model-card best-model"><div className="model-card-head"><span className="stat-icon green"><Target size={18} /></span><span className="model-muted">模型选型</span></div><p>验证集综合表现最佳</p><h2>{comparison?.best_model || '尚无评估数据'}</h2><div className="model-explanation">{comparison?.selection_reason || '连接后端并实现 /api/model/comparison 后，可展示候选模型指标及选型理由。'}</div></article></section>
    <section className="insight-panels"><article className="insight-panel"><div className="panel-title"><div><h2>候选模型对比</h2><p>准确率、精确率、召回率与 F1</p></div><span className="panel-icon"><Zap size={17} /></span></div>{comparison?.models.length ? <div className="table-wrap"><table><thead><tr><th>模型</th><th>准确率</th><th>精确率</th><th>召回率</th><th>F1</th></tr></thead><tbody>{comparison.models.map((item) => <tr key={item.name}><td className="model-name-cell">{item.name}{item.name === comparison.best_model && <span className="best-tag">推荐</span>}</td><td>{(item.accuracy * 100).toFixed(1)}%</td><td>{(item.precision * 100).toFixed(1)}%</td><td>{(item.recall * 100).toFixed(1)}%</td><td>{(item.f1 * 100).toFixed(1)}%</td></tr>)}</tbody></table></div> : <div className="endpoint-empty"><Clock3 size={20} /><b>等待模型评估数据</b><p>点击“从后端刷新数据”尝试读取 API。</p><code>GET /api/model/comparison</code></div>}</article>
      <article className="insight-panel"><div className="panel-title"><div><h2>误差类型分布</h2><p>帮助定位模型容易误判的评论</p></div><span className="panel-icon"><ShieldCheck size={17} /></span></div>{summary?.categories.length ? <div className="category-list">{summary.categories.map((item) => <div className="category-row" key={item.code}><div className="category-meta"><b>{item.name}</b><span>{item.count} 条 · {item.percentage}%</span></div><div className="category-track"><span style={{ width: `${Math.min(item.percentage, 100)}%` }} /></div><p>{item.description}</p></div>)}</div> : <div className="endpoint-empty"><Clock3 size={20} /><b>等待误差分析数据</b><p>后端实现统计接口后，这里将展示分类占比与说明。</p><code>GET /api/badcases/summary</code></div>}</article></section>
    <section className="roadmap-card"><div className="roadmap-heading"><span className="stat-icon amber"><AlertCircle size={18} /></span><div><h2>持续优化建议</h2><p>基于模型误差分析的迭代方向</p></div></div><div className="roadmap-grid"><div><span>01</span><b>补充混合情绪样本</b><p>重点标注同时提及优点与缺点的评论，训练模型识别整体倾向。</p></div><div><span>02</span><b>关注短评和反语</b><p>建立人工复核队列，持续积累“还行”等模糊表达和讽刺语料。</p></div><div><span>03</span><b>跟踪线上置信度</b><p>低于置信度阈值的评论优先交由运营人员判断，避免误读。</p></div></div></section>
  </AppFrame>
}
