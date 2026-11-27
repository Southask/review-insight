'use client'

import { useEffect, useRef, useState } from 'react'
import { Activity, AlertCircle, ArrowDownToLine, BarChart3, Check, ChevronDown, CircleHelp, FileSpreadsheet, Filter, LoaderCircle, MessageSquareText, Search, ShieldCheck, ShoppingBag, Sparkles, ThumbsDown, ThumbsUp, Upload, X } from 'lucide-react'
import { AppSidebar } from '@/components/app-sidebar'
import { extractComments } from '@/lib/csv'
import { loadReviews, saveReviews, type Prediction, type Review } from '@/lib/reviews'

const API_BASE = process.env.NEXT_PUBLIC_API_BASE || 'http://localhost:8000'
const examples = ['宝贝收到了，包装很精致，质量超出预期，客服也特别耐心！', '用了三天就坏了，联系售后一直没人回复，太失望了。', '颜色挺好看的，就是比想象中稍微小一点，整体还可以。']

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, { ...options, headers: { 'Content-Type': 'application/json', ...options?.headers } })
  if (!response.ok) {
    let message = '请求失败，请检查后端服务'
    try { const body = await response.json(); message = body.detail || message } catch {}
    throw new Error(message)
  }
  return response.json()
}

export default function Page() {
  const [reviews, setReviews] = useState<Review[]>([])
  const [reviewsReady, setReviewsReady] = useState(false)
  const [draft, setDraft] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [status, setStatus] = useState<'checking' | 'online' | 'offline'>('checking')
  const [filter, setFilter] = useState<'全部' | '正面' | '负面' | '待复核'>('全部')
  const [query, setQuery] = useState('')
  const fileRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    const stored = loadReviews()
    if (stored.length) setReviews(stored)
    setReviewsReady(true)
  }, [])

  useEffect(() => {
    if (reviewsReady) saveReviews(reviews)
  }, [reviews, reviewsReady])

  useEffect(() => {
    let active = true
    const check = async () => {
      try { await request('/api/health'); if (active) setStatus('online') }
      catch { if (active) setStatus('offline') }
    }
    check()
    const timer = setInterval(check, 30000)
    return () => { active = false; clearInterval(timer) }
  }, [])

  const completed = reviews.filter((item) => item.result)
  const positive = completed.filter((item) => item.result?.label === 1).length
  const negative = completed.filter((item) => item.result?.label === 0).length
  const uncertain = completed.filter((item) => item.result?.is_uncertain || item.result?.label === -1).length
  const positiveRate = completed.length ? Math.round((positive / completed.length) * 100) : 0
  const visible = reviews.filter((item) => {
    const result = item.result
    const matchesFilter = filter === '全部' || (filter === '正面' && result?.label === 1) || (filter === '负面' && result?.label === 0) || (filter === '待复核' && (result?.is_uncertain || result?.label === -1))
    return matchesFilter && item.text.toLowerCase().includes(query.toLowerCase())
  })

  async function analyze(list = reviews) {
    const clean = list.filter((item) => item.text.trim())
    if (!clean.length) { setError('先粘贴评论或导入 CSV 文件，再开始分析。'); return }
    if (clean.length > 100) { setError('单次最多分析 100 条评论，请分批导入。'); return }
    setBusy(true); setError('')
    try {
      const response = await request<{ results: Prediction[] }>('/api/predict/batch', { method: 'POST', body: JSON.stringify({ texts: clean.map((item) => item.text) }) })
      setReviews(clean.map((item, index) => ({ ...item, result: response.results[index] })))
    } catch (err) { setError(err instanceof Error ? err.message : '分析失败，请稍后重试。') }
    finally { setBusy(false) }
  }

  function addDraft() {
    const lines = draft.split(/\n+/).map((text) => text.trim()).filter(Boolean)
    if (!lines.length) { setError('请先粘贴一条或多条评论。'); return }
    if (lines.length > 100) { setError('单次最多分析 100 条评论，请分批导入。'); return }
    const next = lines.map((text, index) => ({ id: Date.now() + index, text }))
    setReviews(next); setDraft(''); analyze(next)
  }

  async function importFile(file?: File) {
    if (!file) return
    try {
      const texts = extractComments(await file.text())
      if (!texts.length) { setError('没有识别到评论文本，时间、星级、店铺等字段已自动忽略。'); return }
      if (texts.length > 100) { setError('文件超过 100 条，请拆分成多个文件后导入。'); return }
      const next = texts.map((text, index) => ({ id: Date.now() + index, text }))
      setReviews(next); setDraft(''); analyze(next)
    } catch { setError('文件读取失败，请尝试 UTF-8 编码的 CSV。') }
    finally { if (fileRef.current) fileRef.current.value = '' }
  }

  function exportResults() {
    const rows = [['评论内容', '分析结果', '置信度', '是否待复核'], ...completed.map((item) => [item.text, item.result?.label_name || '', `${Math.round((item.result?.confidence || 0) * 100)}%`, item.result?.is_uncertain ? '是' : '否'])]
    const blob = new Blob(['\ufeff' + rows.map((row) => row.map((cell) => `"${cell.replaceAll('"', '""')}"`).join(',')).join('\n')], { type: 'text/csv;charset=utf-8' })
    const link = document.createElement('a'); link.href = URL.createObjectURL(blob); link.download = '店铺评论分析.csv'; link.click(); URL.revokeObjectURL(link.href)
  }

  return <div className="app-shell">
    <AppSidebar />
    <main className="main-content" id="overview">
      <header className="topbar"><div className="breadcrumb">工作台 <span>/</span> 评论分析</div><div className="top-actions"><div className={`status-pill ${status}`}><span className="status-dot" />{status === 'online' ? '分析服务在线' : status === 'offline' ? '分析服务未连接' : '正在连接'}</div><a className="icon-button" aria-label="帮助与支持" href="/settings#support"><CircleHelp size={19} /></a></div></header>
      <section className="page-heading"><div><div className="eyebrow"><span className="eyebrow-icon"><ShoppingBag size={13} /></span>店铺口碑工作台</div><h1>评论分析</h1><p>导入店铺评论，批量识别情感倾向，及时发现产品与服务问题。</p></div><button className="button button-secondary" onClick={exportResults} disabled={!completed.length}><ArrowDownToLine size={16} />导出报告</button></section>
      {error && <div className="error-banner" role="alert"><AlertCircle size={17} /><span>{error}</span><button onClick={() => setError('')} aria-label="关闭提示"><X size={16} /></button></div>}
      <section className="import-card" aria-labelledby="import-title"><div className="import-header"><div><h2 id="import-title">导入评论，开始分析</h2><p>支持粘贴多条评论，或上传店铺评论 CSV 文件</p></div><span className="limit-badge">单次最多 100 条</span></div><div className="import-grid"><div className="paste-panel"><label htmlFor="review-input">粘贴评论 <span>每行一条</span></label><textarea id="review-input" value={draft} onChange={(event) => setDraft(event.target.value)} placeholder={'把店铺评论粘贴在这里，每行一条…\n\n例如：物流很快，包装也很用心，已经回购好几次了！'} /><div className="paste-footer"><span>{draft.split(/\n+/).filter((line) => line.trim()).length} 条评论</span><button className="text-button" onClick={() => setDraft(examples.join('\n'))}>填入示例</button></div></div><div className="upload-panel"><div className="upload-icon"><FileSpreadsheet size={22} /></div><b>上传评论文件</b><p>支持 .csv 格式，自动识别评论列<br />时间、星级、店铺等其他字段会被忽略</p><button className="button button-secondary upload-button" onClick={() => fileRef.current?.click()}><Upload size={16} />选择 CSV 文件</button><input ref={fileRef} className="sr-only" type="file" accept=".csv,text/csv" aria-label="选择 CSV 评论文件" onChange={(event) => importFile(event.target.files?.[0])} /></div></div><div className="import-bottom"><span><ShieldCheck size={15} />评论仅用于本次情感分析</span><button className="button button-primary" onClick={() => addDraft()} disabled={busy || !draft.trim()}>{busy ? <LoaderCircle className="spin" size={17} /> : <Sparkles size={16} />}{busy ? '正在分析…' : '开始批量分析'}</button></div><div className="source-note"><CircleHelp size={14} /><span>目前后端支持评论文本批量分析；店铺授权、平台评论抓取需要后端新增采集接口，暂不支持输入店铺链接自动抓取。</span></div></section>
      <section className="stats-grid" aria-label="分析概览"><article className="stat-card"><div className="stat-top"><span>已分析评论</span><span className="stat-icon blue"><MessageSquareText size={17} /></span></div><div className="stat-value">{completed.length.toLocaleString()}<small>条</small></div><div className="stat-foot">当前批次分析结果</div></article><article className="stat-card"><div className="stat-top"><span>正面评价</span><span className="stat-icon green"><ThumbsUp size={17} /></span></div><div className="stat-value">{positiveRate}<small>%</small></div><div className="stat-foot">{positive} 条正面反馈</div></article><article className="stat-card"><div className="stat-top"><span>负面评价</span><span className="stat-icon red"><ThumbsDown size={17} /></span></div><div className="stat-value">{negative}<small>条</small></div><div className="stat-foot">建议关注负面反馈</div></article><article className="stat-card"><div className="stat-top"><span>需要人工复核</span><span className="stat-icon amber"><AlertCircle size={17} /></span></div><div className="stat-value">{uncertain}<small>条</small></div><div className="stat-foot">模型置信度低于 60%</div></article></section>
      <section className="results-section" id="reviews"><div className="results-heading"><div><h2>评论明细</h2><p>{completed.length ? `共 ${completed.length} 条分析结果` : '完成批量分析后，结果将在这里显示'}</p></div><div className="result-tools"><label className="search-box"><Search size={16} /><input aria-label="搜索评论" placeholder="搜索评论内容" value={query} onChange={(event) => setQuery(event.target.value)} /></label><label className="filter-box"><Filter size={15} /><select value={filter} onChange={(event) => setFilter(event.target.value as typeof filter)} aria-label="筛选评论"><option>全部</option><option>正面</option><option>负面</option><option>待复核</option></select><ChevronDown size={14} /></label></div></div><div className="table-wrap"><table><thead><tr><th>评论内容</th><th>情感判断</th><th>置信度</th><th>复核状态</th></tr></thead><tbody>{visible.length ? visible.map((item) => { const result = item.result; const isPositive = result?.label === 1; const isInvalid = result?.label === -1; return <tr key={item.id}><td className="review-text">{item.text}</td><td><span className={`sentiment ${isInvalid ? 'neutral' : isPositive ? 'positive' : result ? 'negative' : 'pending'}`}><span />{result?.label_name || '待分析'}</span></td><td className="confidence">{result ? `${Math.round(result.confidence * 100)}%` : '—'}{result?.is_uncertain && <span className="confidence-low">偏低</span>}</td><td>{result?.is_uncertain || isInvalid ? <span className="review-status needs-review"><AlertCircle size={13} />待复核</span> : result ? <span className="review-status reviewed"><Check size={13} />已完成</span> : <span className="review-status">待分析</span>}</td></tr> }) : <tr><td colSpan={4}><div className="empty-state"><div className="empty-icon"><MessageSquareText size={22} /></div><b>{completed.length ? '没有找到符合条件的评论' : '等待评论数据'}</b><p>{completed.length ? '尝试修改搜索关键词或筛选条件。' : '粘贴评论或上传 CSV，分析后即可查看结果。'}</p></div></td></tr>}</tbody></table></div><div className="table-footer"><span>展示 {visible.length} 条{completed.length ? ` · 共 ${completed.length} 条` : ''}</span><span className="model-label"><span className="model-dot" />LinearSVC · TF-IDF</span></div></section>
      <footer className="page-footer">评析 Insight <span>·</span> 由情感分析模型提供支持</footer>
    </main>
  </div>
}
