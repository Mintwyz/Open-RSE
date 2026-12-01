import { useEffect, useState } from 'react'
import { X, GitCompareArrows, CheckCircle2, AlertTriangle } from 'lucide-react'
import type { CompareResponse, RunSummary } from '../types'
import { api } from '../lib/api'
import { formatDelta, formatMetric } from '../lib/constants'
import { UI_TEXT, formatProtocolShort, type Locale } from '../lib/i18n'
import { StatusPill } from './StatusPill'

interface CompareModalProps {
  open: boolean
  runs: RunSummary[]
  initialA: string
  onClose: () => void
  locale: Locale
}

export function CompareModal({ open, runs, initialA, onClose, locale }: CompareModalProps) {
  const [runA, setRunA] = useState(initialA)
  const [runB, setRunB] = useState('')
  const [result, setResult] = useState<CompareResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const t = UI_TEXT[locale]

  useEffect(() => {
    if (!open) return
    const first = initialA || runs[0]?.id || ''
    const second = runs.find((r) => r.id !== first)?.id || first
    setRunA(first)
    setRunB(second)
  }, [open, initialA, runs])

  useEffect(() => {
    if (!open || !runA || !runB) return
    let cancelled = false
    setLoading(true)
    setError(null)
    api
      .compare(runA, runB)
      .then((res) => {
        if (!cancelled) setResult(res)
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : String(err))
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [open, runA, runB])

  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, onClose])

  if (!open) return null

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/35 backdrop-blur-[2px]"
      onClick={onClose}
    >
      <div
        className="w-full max-w-3xl rounded-2xl border shadow-2xl overflow-hidden animate-fade-in"
        style={{
          backgroundColor: 'var(--bg-surface)',
          borderColor: 'var(--border-strong)',
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div
          className="px-5 py-4 border-b flex items-center justify-between"
          style={{
            backgroundColor: 'var(--bg-subtle)',
            borderColor: 'var(--border-hairline)',
          }}
        >
          <div className="flex items-center gap-2.5">
            <GitCompareArrows className="w-4 h-4" style={{ color: 'var(--accent)' }} />
            <div>
              <h2 className="font-display text-[16px] font-semibold" style={{ color: 'var(--ink-primary)' }}>
                {t.compareTitle}
              </h2>
              <p className="text-[12px]" style={{ color: 'var(--ink-muted)' }}>
                {t.compareSubtitle}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg border cursor-pointer"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-hairline)',
              color: 'var(--ink-secondary)',
            }}
            aria-label="Close comparison"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 space-y-4">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {[
              { label: t.studyA, value: runA, setter: setRunA },
              { label: t.studyB, value: runB, setter: setRunB },
            ].map(({ label, value, setter }) => (
              <label key={label} className="block">
                <span
                  className="block text-[11.5px] font-semibold uppercase tracking-wider mb-1.5"
                  style={{ color: 'var(--ink-muted)' }}
                >
                  {label}
                </span>
                <select
                  value={value}
                  onChange={(e) => setter(e.target.value)}
                  className="w-full px-3 py-2 rounded-xl border text-[12.5px] font-mono-num outline-none"
                  style={{
                    backgroundColor: 'var(--bg-subtle)',
                    borderColor: 'var(--border-hairline)',
                    color: 'var(--ink-primary)',
                  }}
                >
                  {runs.map((r) => (
                    <option key={r.id} value={r.id}>
                      {r.task} · {r.id}
                    </option>
                  ))}
                </select>
              </label>
            ))}
          </div>

          {loading ? (
            <div className="py-10 text-center text-[13px]" style={{ color: 'var(--ink-muted)' }}>
              {t.comparing}
            </div>
          ) : error ? (
            <div
              className="p-3.5 rounded-xl border text-[13px]"
              style={{
                backgroundColor: 'var(--status-error-bg)',
                borderColor: 'var(--status-error-border)',
                color: 'var(--status-error-fg)',
              }}
            >
              {error}
            </div>
          ) : result ? (
            <div className="space-y-3">
              <div
                className="px-3.5 py-2.5 rounded-xl border flex items-center gap-2 text-[13px] font-medium"
                style={{
                  backgroundColor: result.comparable
                    ? 'var(--status-success-bg)'
                    : 'var(--status-running-bg)',
                  borderColor: result.comparable
                    ? 'var(--status-success-border)'
                    : 'var(--status-running-border)',
                  color: result.comparable
                    ? 'var(--status-success-fg)'
                    : 'var(--status-running-fg)',
                }}
              >
                {result.comparable ? (
                  <CheckCircle2 className="w-4 h-4 shrink-0" />
                ) : (
                  <AlertTriangle className="w-4 h-4 shrink-0" />
                )}
                <span>{result.comparable ? t.comparableYes : t.comparableNo}</span>
              </div>

              <div
                className="rounded-xl border overflow-hidden"
                style={{ borderColor: 'var(--border-hairline)' }}
              >
                <table className="w-full text-left border-collapse text-[13px]">
                  <thead>
                    <tr
                      className="border-b text-[11px] uppercase tracking-wider"
                      style={{
                        backgroundColor: 'var(--bg-subtle)',
                        borderColor: 'var(--border-hairline)',
                        color: 'var(--ink-muted)',
                      }}
                    >
                      <th className="py-2.5 px-3.5 w-32">{t.dimCol}</th>
                      <th className="py-2.5 px-3.5 font-mono-num">{t.studyA}</th>
                      <th className="py-2.5 px-3.5 font-mono-num">{t.studyB}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(
                      [
                        [t.dimRunId, (r: RunSummary) => <span className="font-mono-num">{r.id}</span>],
                        [t.dimTaskStatus, (r: RunSummary) => (
                          <div className="flex items-center gap-2">
                            <span className="font-semibold">{r.task}</span>
                            <StatusPill status={r.status} locale={locale} compact />
                          </div>
                        )],
                        [t.dimProtocol, (r: RunSummary) => (
                          <span
                            className="font-mono-num text-[12px]"
                            title={r.protocol || ''}
                          >
                            {formatProtocolShort(r.protocol) || '—'}
                          </span>
                        )],
                        [t.dimModel, (r: RunSummary) => <span className="font-mono-num text-[12px]">{r.model}</span>],
                        [t.dimBaseline, (r: RunSummary) => <span className="font-mono-num">{formatMetric(r.baseline)}</span>],
                        [t.dimBest, (r: RunSummary) => {
                          const d = formatDelta(r.champion, r.baseline, r.direction)
                          return (
                            <div className="flex items-center gap-2 font-mono-num">
                              <span className="font-semibold" style={{ color: 'var(--accent)' }}>
                                {formatMetric(r.champion)}
                              </span>
                              {d && !d.neutral && (
                                <span
                                  className="text-[11px] px-1.5 py-0.2 rounded"
                                  style={{
                                    color: d.positive
                                      ? 'var(--status-success-fg)'
                                      : 'var(--status-error-fg)',
                                    backgroundColor: d.positive
                                      ? 'var(--status-success-bg)'
                                      : 'var(--status-error-bg)',
                                  }}
                                >
                                  {d.text}
                                </span>
                              )}
                            </div>
                          )
                        }],
                        [t.dimCalls, (r: RunSummary) => (
                          <span className="font-mono-num text-[12px]">
                            {r.budget?.calls || 0} · {(r.budget?.tokens || 0).toLocaleString()} tokens
                          </span>
                        )],
                      ] as [string, (r: RunSummary) => React.ReactNode][]
                    ).map(([label, renderCell]) => (
                      <tr
                        key={label}
                        className="border-b last:border-b-0"
                        style={{ borderColor: 'var(--border-hairline)' }}
                      >
                        <td
                          className="py-2.5 px-3.5 text-[12px] font-medium"
                          style={{ color: 'var(--ink-muted)', backgroundColor: 'var(--bg-subtle)' }}
                        >
                          {label}
                        </td>
                        <td className="py-2.5 px-3.5">{renderCell(result.runs[0])}</td>
                        <td className="py-2.5 px-3.5">{renderCell(result.runs[1])}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : null}
        </div>
      </div>
    </div>
  )
}
