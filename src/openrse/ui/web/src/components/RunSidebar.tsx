import { useEffect, useMemo, useState } from 'react'
import {
  Search,
  PanelLeftClose,
  PanelLeftOpen,
  Sparkles,
  ChevronDown,
  ChevronRight,
  FolderKanban,
  List,
} from 'lucide-react'
import type { RunSummary } from '../types'
import { formatDelta, formatMetric } from '../lib/constants'
import { STATUS_I18N, UI_TEXT, type Locale } from '../lib/i18n'
import { getStatusTone } from './StatusPill'

interface RunSidebarProps {
  runs: RunSummary[]
  selectedRunId: string
  onSelectRun: (runId: string) => void
  collapsed: boolean
  onToggleCollapse: () => void
  onNewExperiment: () => void
  locale: Locale
}

type FilterKey = 'all' | 'running' | 'completed' | 'issue'
type GroupMode = 'grouped' | 'flat'

export function RunSidebar({
  runs,
  selectedRunId,
  onSelectRun,
  collapsed,
  onToggleCollapse,
  onNewExperiment,
  locale,
}: RunSidebarProps) {
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState<FilterKey>('all')
  const [groupMode, setGroupMode] = useState<GroupMode>('grouped')
  const [collapsedGroups, setCollapsedGroups] = useState<Record<string, boolean>>({})
  const t = UI_TEXT[locale]

  const filteredRuns = useMemo(() => {
    const q = query.trim().toLowerCase()
    return runs.filter((r) => {
      if (filter === 'running' && !['running', 'queued'].includes(r.status)) return false
      if (filter === 'completed' && !['completed', 'success'].includes(r.status)) return false
      if (filter === 'issue' && !['failed', 'interrupted', 'stopped'].includes(r.status)) return false
      if (!q) return true
      return (
        r.id.toLowerCase().includes(q) ||
        r.task.toLowerCase().includes(q) ||
        (r.goal || '').toLowerCase().includes(q) ||
        (r.model || '').toLowerCase().includes(q)
      )
    })
  }, [runs, query, filter])

  // Group by task while preserving reverse-chronological order (most recent task & most recent run first)
  const taskGroups = useMemo(() => {
    const map = new Map<string, RunSummary[]>()
    for (const r of filteredRuns) {
      const key = r.task || 'other'
      const arr = map.get(key)
      if (arr) arr.push(r)
      else map.set(key, [r])
    }
    return Array.from(map.entries()).map(([task, items]) => ({
      task,
      items,
    }))
  }, [filteredRuns])

  // Ensure the group containing the currently selected run stays expanded
  useEffect(() => {
    const selected = runs.find((r) => r.id === selectedRunId)
    if (!selected) return
    setCollapsedGroups((prev) =>
      prev[selected.task] ? { ...prev, [selected.task]: false } : prev,
    )
  }, [selectedRunId, runs])

  const toggleGroup = (task: string) => {
    setCollapsedGroups((prev) => ({ ...prev, [task]: !prev[task] }))
  }

  const renderRunRow = (item: RunSummary, hideTaskTitle = false) => {
    const selected = item.id === selectedRunId
    const delta = formatDelta(item.champion, item.baseline, item.direction)
    const tone = getStatusTone(item.status)
    const statusText = STATUS_I18N[locale][item.status] || item.status
    const primaryLabel = hideTaskTitle ? item.id : item.task

    return (
      <button
        key={item.id}
        type="button"
        onClick={() => onSelectRun(item.id)}
        title={`${item.task} · ${item.id}\n${item.goal || ''}`}
        className={`w-full text-left px-2.5 py-2 rounded-xl border transition-all cursor-pointer ${
          selected ? '' : 'opacity-75 hover:opacity-100'
        }`}
        style={{
          backgroundColor: selected ? 'var(--bg-surface)' : 'transparent',
          borderColor: selected ? 'var(--border-strong)' : 'transparent',
          boxShadow: selected ? 'var(--shadow-card)' : 'none',
        }}
      >
        <div className="flex items-center justify-between gap-1.5 mb-1">
          <span
            className={`truncate ${hideTaskTitle ? 'text-[11.5px] font-mono-num' : 'text-[12px]'}`}
            style={{
              color: selected ? 'var(--ink-primary)' : 'var(--ink-secondary)',
              fontWeight: selected ? 600 : 500,
            }}
          >
            {primaryLabel}
          </span>
          <span
            className="text-[11px] font-mono-num shrink-0"
            style={{
              color: selected ? 'var(--ink-primary)' : 'var(--ink-secondary)',
              fontWeight: selected ? 600 : 500,
            }}
          >
            {formatMetric(item.champion, 4)}
          </span>
        </div>

        <div className="flex items-center justify-between gap-1.5">
          <span
            className="inline-flex items-center gap-1.5 text-[11px] min-w-0 truncate"
            style={{ color: 'var(--ink-muted)' }}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full shrink-0 ${tone.running ? 'dot-running' : ''}`}
              style={{ backgroundColor: tone.dot, opacity: selected ? 0.95 : 0.65 }}
            />
            <span className="truncate">{statusText}</span>
          </span>

          {delta && !delta.neutral ? (
            <span
              className="text-[10.5px] font-mono-num shrink-0"
              style={{
                color: delta.positive ? 'var(--accent)' : 'var(--ink-muted)',
                opacity: selected ? 0.95 : 0.72,
              }}
            >
              {delta.text.slice(0, 7)}
            </span>
          ) : !hideTaskTitle ? (
            <span
              className="text-[10px] font-mono-num truncate max-w-[82px]"
              style={{ color: 'var(--ink-muted)', opacity: 0.75 }}
            >
              {item.id}
            </span>
          ) : null}
        </div>
      </button>
    )
  }

  if (collapsed) {
    return (
      <aside
        className="glass-rail w-12 shrink-0 flex flex-col items-center py-3 gap-3 border-r select-none"
        style={{
          borderColor: 'var(--border-hairline)',
        }}
      >
        <button
          type="button"
          onClick={onToggleCollapse}
          title={t.expandSidebar}
          className="p-2 rounded-lg transition-colors cursor-pointer"
          style={{ color: 'var(--ink-secondary)' }}
        >
          <PanelLeftOpen className="w-4 h-4" />
        </button>
        <div
          className="text-[11px] font-mono-num font-semibold px-1.5 py-0.5 rounded"
          style={{ backgroundColor: 'var(--bg-hover)', color: 'var(--ink-secondary)' }}
        >
          {runs.length}
        </div>
      </aside>
    )
  }

  return (
    <aside
      className="glass-rail w-[224px] shrink-0 flex flex-col border-r h-full overflow-hidden"
      style={{
        borderColor: 'var(--border-hairline)',
      }}
    >
      {/* Sidebar header */}
      <div
        className="px-3 pt-3 pb-2.5 border-b flex flex-col gap-2 shrink-0"
        style={{ borderColor: 'var(--border-hairline)' }}
      >
        <div className="flex items-center justify-between gap-1">
          <div className="flex items-center gap-1.5 min-w-0">
            <span
              className="text-[11px] font-semibold uppercase tracking-[0.1em] truncate"
              style={{ color: 'var(--ink-secondary)' }}
            >
              {t.runsTitle}
            </span>
            <span
              className="text-[10.5px] font-mono-num px-1.5 py-0.2 rounded-md font-medium shrink-0"
              style={{
                backgroundColor: 'var(--bg-hover)',
                color: 'var(--ink-muted)',
              }}
            >
              {filteredRuns.length}
            </span>
          </div>

          <div className="flex items-center gap-0.5 shrink-0">
            <button
              type="button"
              onClick={() => setGroupMode((m) => (m === 'grouped' ? 'flat' : 'grouped'))}
              title={
                groupMode === 'grouped'
                  ? locale === 'en'
                    ? 'Switch to chronological list'
                    : '切换为时间倒序平铺'
                  : locale === 'en'
                    ? 'Group by task'
                    : '按任务分组折叠'
              }
              className="p-1 rounded-md transition-colors hover:bg-black/5 dark:hover:bg-white/5 cursor-pointer"
              style={{ color: groupMode === 'grouped' ? 'var(--accent)' : 'var(--ink-muted)' }}
            >
              {groupMode === 'grouped' ? (
                <FolderKanban className="w-3.5 h-3.5" />
              ) : (
                <List className="w-3.5 h-3.5" />
              )}
            </button>
            <button
              type="button"
              onClick={onToggleCollapse}
              title={t.collapseSidebar}
              className="p-1 rounded-md transition-colors hover:bg-black/5 dark:hover:bg-white/5 cursor-pointer"
              style={{ color: 'var(--ink-muted)' }}
            >
              <PanelLeftClose className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* Search input */}
        <div className="relative">
          <Search
            className="w-3.5 h-3.5 absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none"
            style={{ color: 'var(--ink-muted)' }}
          />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={t.searchPlaceholder}
            className="w-full pl-8 pr-2.5 py-1.5 text-[12px] rounded-lg border outline-none transition-colors"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-hairline)',
              color: 'var(--ink-primary)',
            }}
          />
        </div>

        {/* Filter pills */}
        <div className="flex items-center gap-1">
          {(
            [
              ['all', t.filterAll],
              ['running', t.filterRunning],
              ['completed', t.filterDone],
              ['issue', t.filterIssue],
            ] as [FilterKey, string][]
          ).map(([key, label]) => {
            const active = filter === key
            return (
              <button
                key={key}
                type="button"
                onClick={() => setFilter(key)}
                className="px-2 py-0.5 text-[11px] rounded-md transition-colors cursor-pointer"
                style={{
                  backgroundColor: active ? 'var(--accent-soft)' : 'transparent',
                  color: active ? 'var(--accent)' : 'var(--ink-muted)',
                  fontWeight: active ? 600 : 500,
                }}
              >
                {label}
              </button>
            )
          })}
        </div>
      </div>

      {/* Runs list (Grouped by Task OR Flat Reverse-Chronological) */}
      <div className="flex-1 min-h-0 overflow-y-auto p-2 space-y-1.5">
        {filteredRuns.length === 0 ? (
          <div className="py-10 px-3 text-center">
            <p className="text-[12px] mb-3" style={{ color: 'var(--ink-muted)' }}>
              {runs.length === 0 ? t.noRuns : t.noMatches}
            </p>
            {runs.length === 0 && (
              <button
                type="button"
                onClick={onNewExperiment}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-[12px] font-medium cursor-pointer"
                style={{
                  backgroundColor: 'var(--accent)',
                  color: 'var(--accent-fg)',
                }}
              >
                <Sparkles className="w-3.5 h-3.5" />
                {t.createFirstRun}
              </button>
            )}
          </div>
        ) : groupMode === 'flat' ? (
          filteredRuns.map((item) => renderRunRow(item, false))
        ) : (
          taskGroups.map(({ task, items }) => {
            const isCollapsed = !!collapsedGroups[task]
            return (
              <div key={task} className="space-y-1">
                <button
                  type="button"
                  onClick={() => toggleGroup(task)}
                  className="w-full px-2 py-1 flex items-center justify-between gap-1.5 rounded-lg text-left transition-colors hover:bg-black/[0.03] dark:hover:bg-white/[0.04] cursor-pointer"
                >
                  <div className="flex items-center gap-1 min-w-0">
                    {isCollapsed ? (
                      <ChevronRight className="w-3 h-3 shrink-0" style={{ color: 'var(--ink-muted)' }} />
                    ) : (
                      <ChevronDown className="w-3 h-3 shrink-0" style={{ color: 'var(--ink-muted)' }} />
                    )}
                    <span
                      className="text-[11.5px] font-semibold truncate"
                      style={{ color: 'var(--ink-secondary)' }}
                    >
                      {task}
                    </span>
                  </div>
                  <span
                    className="text-[10px] font-mono-num px-1.5 py-0.2 rounded shrink-0"
                    style={{
                      backgroundColor: 'var(--bg-hover)',
                      color: 'var(--ink-muted)',
                    }}
                  >
                    {items.length}
                  </span>
                </button>
                {!isCollapsed && (
                  <div className="pl-1.5 space-y-1">
                    {items.map((item) => renderRunRow(item, true))}
                  </div>
                )}
              </div>
            )
          })
        )}
      </div>

      {/* Clean non-clipping footer */}
      <div
        className="px-3 py-2.5 border-t text-[10.5px] flex items-center justify-between shrink-0"
        style={{
          borderColor: 'var(--border-hairline)',
          color: 'var(--ink-muted)',
        }}
      >
        <span>{t.sqliteLive}</span>
        <span className="font-mono-num">3s</span>
      </div>
    </aside>
  )
}
