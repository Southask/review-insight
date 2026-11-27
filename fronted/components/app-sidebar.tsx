'use client'

import Link from 'next/link'
import { usePathname } from 'next/navigation'
import { useState } from 'react'
import { Activity, BarChart3, ChevronDown, CircleHelp, LayoutDashboard, LogOut, MessageSquareText, MoreHorizontal, Settings2, ShieldCheck, Store, UserRound } from 'lucide-react'

const navigation = [
  { href: '/', label: '评论分析', icon: LayoutDashboard },
  { href: '/reviews', label: '评论明细', icon: MessageSquareText },
  { href: '/insights', label: '模型与洞察', icon: BarChart3 },
]

export function AppSidebar() {
  const pathname = usePathname()
  const [shopOpen, setShopOpen] = useState(false)
  const [profileOpen, setProfileOpen] = useState(false)
  return <aside className="sidebar">
    <Link className="brand" href="/" aria-label="评析首页"><span className="brand-mark"><Activity size={20} /></span><span>评析<span className="brand-light"> · Insight</span></span></Link>
    <div className="sidebar-popover-wrap">
      <button className={`shop-switch ${shopOpen ? 'is-open' : ''}`} type="button" aria-expanded={shopOpen} onClick={() => setShopOpen(!shopOpen)}><span className="shop-avatar">知</span><span className="shop-meta"><b>知物生活旗舰店</b><small>淘宝店铺 · 当前店铺</small></span><ChevronDown className={shopOpen ? 'rotate-icon' : ''} size={16} /></button>
      {shopOpen && <div className="sidebar-popover shop-popover"><div className="popover-heading">切换店铺</div><button className="popover-option selected" onClick={() => setShopOpen(false)}><span className="shop-avatar small">知</span><span><b>知物生活旗舰店</b><small>淘宝 · 已连接</small></span><span className="selected-mark">✓</span></button><Link href="/settings#support" className="popover-option" onClick={() => setShopOpen(false)}><span className="shop-avatar small muted-shop">+</span><span><b>添加其他店铺</b><small>查看平台接入说明</small></span></Link><p className="popover-note">当前版本展示店铺工作台；平台授权接入后即可切换真实店铺。</p></div>}
    </div>
    <div className="nav-label">工作台</div>
    <nav className="nav-list" aria-label="主导航">{navigation.map(({ href, label, icon: Icon }) => <Link key={href} className={`nav-item ${pathname === href || (href !== '/' && pathname.startsWith(href)) ? 'active' : ''}`} href={href} aria-current={pathname === href ? 'page' : undefined}><Icon size={18} />{label}</Link>)}</nav>
    <div className="sidebar-bottom"><div className="tip-card"><Activity size={17} /><b>让每条评价都有价值</b><p>批量导入店铺评论，快速发现用户真实声音。</p></div><Link className={`nav-item ${pathname === '/settings' ? 'active' : ''}`} href="/settings" aria-current={pathname === '/settings' ? 'page' : undefined}><Settings2 size={18} />设置</Link>
      <div className="profile-wrap"><button className="user-row" type="button" aria-expanded={profileOpen} onClick={() => setProfileOpen(!profileOpen)}><span className="user-avatar">林</span><span className="shop-meta"><b>林小满</b><small>店铺管理员</small></span><MoreHorizontal size={19} /></button>{profileOpen && <div className="sidebar-popover profile-popover"><div className="profile-summary"><span className="user-avatar">林</span><span><b>林小满</b><small>店铺管理员</small></span></div><Link href="/settings" className="profile-link" onClick={() => setProfileOpen(false)}><UserRound size={15} />账户与偏好设置</Link><Link href="/settings#support" className="profile-link" onClick={() => setProfileOpen(false)}><CircleHelp size={15} />帮助与支持</Link><div className="profile-link disabled"><LogOut size={15} />退出登录<span>未接入</span></div></div>}</div>
    </div>
  </aside>
}

export function AppFrame({ children, title, eyebrow = '工作台' }: { children: React.ReactNode; title: string; eyebrow?: string }) {
  return <div className="app-shell"><AppSidebar /><main className="main-content"><header className="topbar"><div className="breadcrumb">{eyebrow}<span>/</span>{title}</div><div className="top-actions"><div className="status-pill"><span className="status-dot" />服务连接状态请查看设置</div><Link className="icon-button" href="/settings#support" aria-label="帮助中心"><CircleHelp size={19} /></Link></div></header>{children}<footer className="page-footer">评析 Insight <span>·</span> 让店铺评论成为经营决策</footer></main></div>
}
