'use client'

import Link from 'next/link'
import { useEffect, useMemo, useState } from 'react'
import { ArrowDownToLine, ArrowLeft, Filter, MessageSquareText, Search, ShieldCheck } from 'lucide-react'
import { AppFrame } from '@/components/app-sidebar'
import { loadReviews, type Review } from '@/lib/reviews'

export default function ReviewsPage() {
  const [reviews, setReviews] = useState<Review[]>([])
  const [filter, setFilter] = useState('全部')
  const [query, setQuery] = useState('')
  useEffect(() => { setReviews(loadReviews()) }, [])
  const visible = useMemo(() => reviews.filter((item) => {
    const result = item.result
    const byFilter = filter === '全部' || (filter === '正面' && result?.label === 1) || (filter === '负面' && result?.label === 0) || (filter === '待复核' && (result?.is_uncertain || result?.label === -1))
    return byFilter && item.text.toLowerCase().includes(query.toLowerCase())
  }), [reviews, filter, query])
  function download() {
    const rows = [['评论内容', '分析结果', '置信度', '复核状态'], ...visible.map((item) => [item.text, item.result?.label_name || '待分析', `${Math.round((item.result?.confidence || 0) * 100)}%`, item.result?.is_uncertain ? '待复核' : '已完成'])]
    const file = new Blob(['\ufeff' + rows.map((row) => row.map((cell) => `"${cell.replaceAll('"', '""')}"`).join(',')).join('\n')], { type: 'text/csv;charset=utf-8' })
    const link = document.createElement('a'); link.href = URL.createObjectURL(file); link.download = '评论明细.csv'; link.click(); URL.revokeObjectURL(link.href)
  }
  const positive = reviews.filter((item) => item.result?.label === 1).length
  const negative = reviews.filter((item) => item.result?.label === 0).length
  const uncertain = reviews.filter((item) => item.result?.is_uncertain || item.result?.label === -1).length
  return <AppFrame title="评论明细"><section className="page-heading"><div><div className="eyebrow"><span className="eyebrow-icon"><MessageSquareText size={13} /></span>评论管理</div><h1>评论明细</h1><p>集中查看分析结果，快速筛选正负面反馈和待复核评论。</p></div><button className="button button-secondary" onClick={download} disabled={!reviews.length}><ArrowDownToLine size={16} />导出当前列表</button></section>
    <section className="review-summary-grid"><article className="review-summary"><span>当前批次</span><b>{reviews.length}<small> 条评论</small></b><p>本浏览器标签页内暂存</p></article><article className="review-summary"><span>正面评价</span><b className="text-green">{positive}<small> 条</small></b><p>模型识别为正面</p></article><article className="review-summary"><span>负面评价</span><b className="text-red">{negative}<small> 条</small></b><p>建议优先查看并跟进</p></article><article className="review-summary"><span>待人工复核</span><b className="text-amber">{uncertain}<small> 条</small></b><p>置信度较低或输入无效</p></article></section>
    <section className="results-section standalone-table"><div className="results-heading"><div><h2>全部评论</h2><p>筛选当前批次评论并查看模型置信度</p></div><div className="result-tools"><label className="search-box"><Search size={16} /><input aria-label="搜索评论" placeholder="搜索评论内容" value={query} onChange={(event) => setQuery(event.target.value)} /></label><label className="filter-box"><Filter size={15} /><select value={filter} onChange={(event) => setFilter(event.target.value)} aria-label="筛选评论"><option>全部</option><option>正面</option><option>负面</option><option>待复核</option></select></label></div></div><div className="table-wrap"><table><thead><tr><th>评论内容</th><th>情感判断</th><th>置信度</th><th>复核状态</th></tr></thead><tbody>{visible.map((item) => { const result = item.result; const label = result?.label === 1 ? 'positive' : result?.label === 0 ? 'negative' : 'neutral'; return <tr key={item.id}><td className="review-text">{item.text}</td><td><span className={`sentiment ${label}`}><span />{result?.label_name || '待分析'}</span></td><td className="confidence">{result ? `${Math.round(result.confidence * 100)}%` : '—'}</td><td><span className={`review-status ${result?.is_uncertain || result?.label === -1 ? 'needs-review' : 'reviewed'}`}>{result?.is_uncertain || result?.label === -1 ? '待复核' : '已完成'}</span></td></tr> })}{!visible.length && <tr><td colSpan={4}><div className="empty-state"><div className="empty-icon"><MessageSquareText size={22} /></div><b>{reviews.length ? '没有符合条件的评论' : '这里还没有评论'}</b><p>{reviews.length ? '调整关键词或筛选条件试试。' : '返回评论分析页，导入 CSV 或粘贴评论开始分析。'}</p>{!reviews.length && <Link className="button button-primary" href="/"><ArrowLeft size={15} />前往评论分析</Link>}</div></td></tr>}</tbody></table></div><div className="table-footer"><span>当前显示 {visible.length} / {reviews.length} 条</span><span className="model-label"><ShieldCheck size={14} />结果只保存在当前浏览器标签页</span></div></section>
  </AppFrame>
}
