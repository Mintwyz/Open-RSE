import { useEffect, useMemo, useState } from 'react'
import { X, GitCompareArrows, CheckCircle2, AlertTriangle } from 'lucide-react'
import type { CompareResponse, RunSummary, TrendPoint } from '../types'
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

function DualTrajectoryOverlay({
  trendsA,
  trendsB,
  metric,
  labelA,
  labelB,
}: {
  trendsA: TrendPoint[]
  trendsB: TrendPoint[]
  metric: string
  labelA: string
  labelB: string
}) {
  const ptsA = useMemo(
    () =>
      trendsA
        .filter((p) => p.kind !== 'probe' && typeof p.metrics?.[metric] === 'number')
        .sort((a, b) => a.round - b.round),
    [trendsA, metric],
  )
  const ptsB = useMemo(
    () =>
      trendsB
        .filter((p) => p.kind !== 'probe' && typeof p.metrics?.[metric] === 'number')
        .sort((a, b) => a.round - b.round),
    [trendsB, metric],
  )

  const chart = useMemo(() => {
    const W = 620
    const H = 156
    const padL = 58
    const padR = 24
    const padT = 22
    const padB = 28

    const allPts = [...ptsA, ...ptsB]
    if (allPts.length === 0) return null

    const vals = allPts.map((p) => p.metrics[metric] as number)
    const rounds = Array.from(new Set(allPts.map((p) => p.round))).sort((a, b) => a - b)
    const maxR = Math.max(...rounds, 1)

    const minV = Math.min(...vals)
    const maxV = Math.max(...vals)
    const rawSpan = maxV - minV
    const padV = rawSpan > 0 ? rawSpan * 0.2 : Math.abs(maxV) * 0.05 || 0.05
    const low = minV - padV
    const high = maxV + padV
    const span = high - low || 1

    const plotW = W - padL - padR
    const plotH = H - padT - padB
    const xForR = (r: number) => (maxR === 0 ? padL + plotW / 2 : padL + (r / maxR) * plotW)
    const yForV = (v: number) => padT + plotH - ((v - low) / span) * plotH

    const coordsA = ptsA.map((p) => ({
      x: xForR(p.round),
      y: yForV(p.metrics[metric] as number),
      val: p.metrics[metric] as number,
      round: p.round,
    }))
    const coordsB = ptsB.map((p) => ({
      x: xForR(p.round),
      y: yForV(p.metrics[metric] as number),
      val: p.metrics[metric] as number,
      round: p.round,
    }))

    const ticks = [0, 0.5, 1].map((t) => {
      const v = low + t * span
      return { y: yForV(v), label: v.toFixed(4) }
    })

    return { W, H, padL, padR, padT, padB, coordsA, coordsB, ticks, rounds, xForR }
  }, [ptsA, ptsB, metric])

  if (!chart) return null

  return (
    <div
      className="rounded-xl border p-3.5"
      style={{
        backgroundColor: 'var(--bg-subtle)',
        borderColor: 'var(--border-hairline)',
      }}
    >
      <div className="flex flex-wrap items-center justify-between gap-2 mb-2 text-[11.5px]">
        <span className="font-semibold" style={{ color: 'var(--ink-secondary)' }}>
          Trajectory Overlay · <code className="font-mono-num">{metric}</code>
        </span>
        <div className="flex items-center gap-4 font-mono-num">
          <span className="inline-flex items-center gap-1.5" style={{ color: 'var(--ink-primary)' }}>
            <span className="w-3 h-0.5 rounded-full" style={{ backgroundColor: 'var(--ink-primary)' }} />
            A: {labelA}
          </span>
          <span className="inline-flex items-center gap-1.5" style={{ color: '#e05231' }}>
            <span className="w-3 h-0.5 rounded-full bg-[#e05231]" />
            B: {labelB}
          </span>
        </div>
      </div>

      <svg viewBox={`0 0 ${chart.W} ${chart.H}`} className="w-full h-[148px] block select-none">
        {chart.ticks.map((tk, i) => (
          <g key={i}>
            <line
              x1={chart.padL}
              x2={chart.W - chart.padR}
              y1={tk.y}
              y2={tk.y}
              stroke="var(--border-hairline)"
              strokeWidth="1"
            />
            <text
              x={chart.padL - 8}
              y={tk.y + 3.5}
              textAnchor="end"
              fontSize="10"
              className="font-mono-num"
              fill="var(--ink-muted)"
            >
              {tk.label}
            </text>
          </g>
        ))}

        {chart.rounds.map((r) => (
          <text
            key={r}
            x={chart.xForR(r)}
            y={chart.H - 8}
            textAnchor="middle"
            fontSize="10"
            className="font-mono-num"
            fill="var(--ink-muted)"
          >
            {r === 0 ? 'Base' : `R${r}`}
          </text>
        ))}

        {chart.coordsA.length > 1 && (
          <polyline
            points={chart.coordsA.map((c) => `${c.x},${c.y}`).join(' ')}
            fill="none"
            stroke="var(--ink-primary)"
            strokeWidth="2.2"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        )}

        {chart.coordsB.length > 1 && (
          <polyline
            points={chart.coordsB.map((c) => `${c.x},${c.y}`).join(' ')}
            fill="none"
            stroke="#e05231"
            strokeWidth="2.2"
            strokeDasharray="5 3"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        )}

        {chart.coordsA.map((c) => (
          <g key={`a-${c.round}`}>
            <circle cx={c.x} cy={c.y} r="4" fill="var(--ink-primary)" />
            <title>{`A (${c.round === 0 ? 'Base' : `R${c.round}`}): ${c.val.toFixed(6)}`}</title>
          </g>
        ))}

        {chart.coordsB.map((c) => (
          <g key={`b-${c.round}`}>
            <circle
              cx={c.x}
              cy={c.y}
              r="4"
              fill="var(--bg-surface-solid)"
              stroke="#e05231"
              strokeWidth="2.2"
            />
            <title>{`B (${c.round === 0 ? 'Base' : `R${c.round}`}): ${c.val.toFixed(6)}`}</title>
          </g>
        ))}
      </svg>
    </div>
  )
}

export function CompareModal({ open, runs, initialA, onClose, locale }: CompareModalProps) {
  const [runA, setRunA] = useState(initialA)
  const [runB, setRunB] = useState('')
  const [result, setResult] = useState<CompareResponse | null>(null)
  const [trendsPair, setTrendsPair] = useState<{ a: TrendPoint[]; b: TrendPoint[] }>({
    a: [],
    b: [],
  })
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
    Promise.all([
      api.compare(runA, runB),
      api.workflow(runA, 'resolve_scope', null).catch(() => null),
      api.workflow(runB, 'resolve_scope', null).catch(() => null),
    ])
      .then(([res, wfA, wfB]) => {
        if (cancelled) return
        setResult(res)
        setTrendsPair({
          a: wfA?.trends || [],
          b: wfB?.trends || [],
        })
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
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/40 backdrop-blur-[3px]"
      onClick={onClose}
    >
      <div
        className="modal-surface w-full max-w-3xl max-h-[90vh] rounded-2xl flex flex-col overflow-hidden animate-fade-in"
        onClick={(e) => e.stopPropagation()}
      >
        <div
          className="px-5 py-4 border-b flex items-center justify-between shrink-0"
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
              backgroundColor: 'var(--bg-surface-solid)',
              borderColor: 'var(--border-hairline)',
              color: 'var(--ink-secondary)',
            }}
            aria-label="Close comparison"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-5 space-y-4">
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
            <div className="space-y-3.5">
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

              {/* Dual-Run Trajectory Overlay Chart */}
              {result.comparable && (
                <DualTrajectoryOverlay
                  trendsA={trendsPair.a}
                  trendsB={trendsPair.b}
                  metric={result.runs[0].metric}
                  labelA={result.runs[0].id}
                  labelB={result.runs[1].id}
                />
              )}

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
                        [t.dimModel, (r: RunSummary) => <span className="font-mono-num text-[12px]">{r.model.replace(/^[^/]+\//, '')}</span>],
                        [t.dimBaseline, (r: RunSummary) => <span className="font-mono-num">{formatMetric(r.baseline)}</span>],
                        [t.dimBest, (r: RunSummary) => {
                          const d = formatDelta(r.champion, r.baseline, r.direction)
                          return (
                            <div className="flex items-center gap-2 font-mono-num">
                              <span className="font-semibold" style={{ color: 'var(--ink-primary)' }}>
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
