'use client'

import { useState } from 'react'
import { Activity, AlertCircle, Check, CircleHelp, ExternalLink, LoaderCircle, RefreshCw, Save, Server, ShieldCheck, SlidersHorizontal } from 'lucide-react'
import { AppFrame } from '@/components/app-sidebar'

const API_BASE = process.env.NEXT_PUBLIC_API_BASE || 'http://localhost:8000'
export default function SettingsPage() {
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState<'ok' | 'error' | null>(null)
  const [message, setMessage] = useState('')
  const [threshold, setThreshold] = useState(60)
  const [compact, setCompact] = useState(false)
  const [notice, setNotice] = useState('')
  async function checkService() {
    setBusy(true); setResult(null); setMessage('')
    try { const response = await fetch(`${API_BASE}/api/health`); if (!response.ok) throw new Error('服务返回异常状态'); const data = await response.json(); setResult('ok'); setMessage(`${data.service || '情感分析服务'}运行正常`) }
    catch { setResult('error'); setMessage('无法连接后端。请确认服务已启动，并检查 NEXT_PUBLIC_API_BASE 与 CORS 配置。') }
    finally { setBusy(false) }
  }
  return <AppFrame title="设置"><section className="page-heading"><div><div className="eyebrow"><span className="eyebrow-icon"><SlidersHorizontal size={13} /></span>工作区偏好</div><h1>设置</h1><p>查看分析服务连接状态，调整评论复核工作台偏好。</p></div></section>
    <div className="settings-layout"><nav className="settings-nav" aria-label="设置分类"><a href="#service" className="settings-nav-item active"><Server size={16} />分析服务</a><a href="#analysis" className="settings-nav-item"><Activity size={16} />分析偏好</a><a href="#support" className="settings-nav-item"><CircleHelp size={16} />帮助与支持</a></nav>
    <div className="settings-content"><section className="settings-card" id="service"><div className="settings-card-head"><span className="settings-icon"><Server size={18} /></span><div><h2>后端服务</h2><p>配置说明与连接检查</p></div></div><div className="settings-row"><div><b>API 服务地址</b><p>由项目环境变量 NEXT_PUBLIC_API_BASE 提供</p></div><code className="api-address">{API_BASE}</code></div><div className="settings-row"><div><b>连接状态</b><p>{result ? message : '运行健康检查以验证 API 是否可用'}</p></div><span className={`connection-state ${result || ''}`}>{result === 'ok' ? <><Check size={14} />可用</> : result === 'error' ? <><AlertCircle size={14} />未连接</> : '未检查'}</span></div><div className="settings-card-footer"><span><ShieldCheck size={14} />检查仅调用健康端点，不会更改后端数据。</span><button className="button button-secondary" onClick={checkService} disabled={busy}>{busy ? <LoaderCircle className="spin" size={15} /> : <RefreshCw size={15} />}{busy ? '检查中…' : '检查连接'}</button></div></section>
    <section className="settings-card" id="analysis"><div className="settings-card-head"><span className="settings-icon lavender"><Activity size={18} /></span><div><h2>分析偏好</h2><p>调整本工作台的人工复核提示</p></div></div><div className="settings-row threshold-row"><div><b>低置信度复核提醒</b><p>低于阈值的预测将标记为“待复核”。后端当前默认阈值为 60%。</p></div><label className="threshold-control"><input aria-label="置信度阈值" type="number" min="1" max="99" value={threshold} onChange={(event) => setThreshold(Math.min(99, Math.max(1, Number(event.target.value))))} /><span>%</span></label></div><div className="settings-row"><div><b>紧凑评论列表</b><p>减少单行高度，在桌面上展示更多评论。</p></div><button className={`switch ${compact ? 'on' : ''}`} role="switch" aria-checked={compact} aria-label="紧凑评论列表" onClick={() => setCompact(!compact)}><span /></button></div><div className="settings-card-footer"><span>{notice || '偏好仅保存在当前页面会话中，不会更改后端模型参数。'}</span><button className="button button-primary" onClick={() => setNotice(`偏好已应用：复核提醒阈值 ${threshold}%，${compact ? '紧凑列表已开启' : '标准列表已开启'}。`)}><Save size={15} />应用偏好</button></div></section>
    <section className="settings-card support-card" id="support"><div className="settings-card-head"><span className="settings-icon mint"><CircleHelp size={18} /></span><div><h2>帮助与支持</h2><p>当前版本的功能边界和 API 说明</p></div></div><div className="support-links"><a href="/" className="support-link"><span><b>评论导入与分析</b><small>粘贴评论或上传 UTF-8 CSV，单批最多 100 条。</small></span><ExternalLink size={15} /></a><a href="/insights" className="support-link"><span><b>模型性能与误差洞察</b><small>需后端提供模型对比和 bad cases 接口。</small></span><ExternalLink size={15} /></a><div className="support-link static"><span><b>店铺评论抓取</b><small>当前 API 未提供平台授权或抓取端点，需后端扩展后方可启用。</small></span></div></div></section></div></div>
  </AppFrame>
}
