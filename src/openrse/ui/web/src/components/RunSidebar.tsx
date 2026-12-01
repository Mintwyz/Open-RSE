import { useMemo, useState } from 'react'
import { Search, PanelLeftClose, PanelLeftOpen, Sparkles } from 'lucide-react'
import type { RunSummary } from '../types'
import { formatDelta, formatMetric } from '../lib/constants'
import { UI_TEXT, type Locale } from '../lib/i18n'
import { StatusPill } from './StatusPill'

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

  if (collapsed) {
    return (
      <aside
        className="w-12 shrink-0 flex flex-col items-center py-3 gap-3 border-r select-none"
        style={{
          backgroundColor: 'var(--bg-subtle)',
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
      className="w-[280px] shrink-0 flex flex-col border-r h-full overflow-hidden"
      style={{
        backgroundColor: 'var(--bg-subtle)',
        borderColor: 'var(--border-hairline)',
      }}
    >
      {/* Sidebar header */}
      <div
        className="px-3.5 pt-3.5 pb-2.5 border-b flex flex-col gap-2.5"
        style={{ borderColor: 'var(--border-hairline)' }}
      >
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <span
              className="text-[11.5px] font-semibold uppercase tracking-[0.1em]"
              style={{ color: 'var(--ink-secondary)' }}
            >
              {t.runsTitle}
            </span>
            <span
              className="text-[11px] font-mono-num px-1.5 py-0.5 rounded-md font-medium"
              style={{
                backgroundColor: 'var(--bg-hover)',
                color: 'var(--ink-secondary)',
              }}
            >
              {filteredRuns.length}/{runs.length}
            </span>
          </div>
          <button
            type="button"
            onClick={onToggleCollapse}
            title={t.collapseSidebar}
            className="p-1 rounded-md transition-colors hover:bg-black/5 dark:hover:bg-white/5 cursor-pointer"
            style={{ color: 'var(--ink-muted)' }}
          >
            <PanelLeftClose className="w-4 h-4" />
          </button>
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
            className="w-full pl-8 pr-2.5 py-1.5 text-[12.5px] rounded-lg border outline-none transition-colors"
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
                className="px-2 py-0.5 text-[11.5px] rounded-md transition-colors cursor-pointer"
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

      {/* Runs list */}
      <div className="flex-1 overflow-y-auto p-2.5 space-y-1.5">
        {filteredRuns.length === 0 ? (
          <div className="py-10 px-3 text-center">
            <p className="text-[12.5px] mb-3" style={{ color: 'var(--ink-muted)' }}>
              {runs.length === 0 ? t.noRuns : t.noMatches}
            </p>
            {runs.length === 0 && (
              <button
                type="button"
                onClick={onNewExperiment}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-[12.5px] font-medium cursor-pointer"
                style={{
                  backgroundColor: 'var(--accent)',
                  color: '#fff',
                }}
              >
                <Sparkles className="w-3.5 h-3.5" />
                {t.createFirstRun}
              </button>
            )}
          </div>
        ) : (
          filteredRuns.map((item) => {
            const selected = item.id === selectedRunId
            const delta = formatDelta(item.champion, item.baseline, item.direction)
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectRun(item.id)}
                className="w-full text-left p-2.5 rounded-xl border transition-all cursor-pointer"
                style={{
                  backgroundColor: selected ? 'var(--bg-surface)' : 'transparent',
                  borderColor: selected ? 'var(--accent-border)' : 'transparent',
                  boxShadow: selected ? 'var(--shadow-card)' : 'none',
                }}
              >
                <div className="mb-1.5">
                  <span
                    className="text-[13px] font-semibold leading-snug line-clamp-2"
                    style={{ color: selected ? 'var(--ink-primary)' : 'var(--ink-secondary)' }}
                  >
                    {item.goal || item.task}
                  </span>
                </div>

                <div className="flex items-center gap-1.5 mb-2">
                  <span
                    className="text-[11px] font-mono-num px-1.5 py-0.2 rounded border truncate max-w-[116px]"
                    style={{
                      backgroundColor: 'var(--bg-canvas)',
                      borderColor: 'var(--border-hairline)',
                      color: 'var(--ink-secondary)',
                    }}
                  >
                    {item.task}
                  </span>
                  <span
                    className="text-[11px] font-mono-num truncate"
                    style={{ color: 'var(--ink-muted)' }}
                    title={item.id}
                  >
                    {item.id}
                  </span>
                </div>

                <div className="flex items-center justify-between gap-1.5">
                  <StatusPill status={item.status} locale={locale} compact />
                  <div className="flex items-center gap-1.5 font-mono-num text-[11.5px]">
                    <span style={{ color: 'var(--ink-primary)', fontWeight: 600 }}>
                      {formatMetric(item.champion, 4)}
                    </span>
                    {delta && !delta.neutral && (
                      <span
                        className="text-[10.5px] px-1 py-0.2 rounded font-medium"
                        style={{
                          color: delta.positive
                            ? 'var(--status-success-fg)'
                            : 'var(--status-error-fg)',
                          backgroundColor: delta.positive
                            ? 'var(--status-success-bg)'
                            : 'var(--status-error-bg)',
                        }}
                      >
                        {delta.text.slice(0, 7)}
                      </span>
                    )}
                  </div>
                </div>
              </button>
            )
          })
        )}
      </div>

      {/* Footer note */}
      <div
        className="px-3.5 py-2 border-t text-[11px] flex items-center justify-between"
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
