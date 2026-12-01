import { useMemo, useState } from 'react'
import { Award, TrendingUp, TrendingDown } from 'lucide-react'
import type { TrendPoint } from '../types'
import { formatDelta, formatMetric } from '../lib/constants'
import { UI_TEXT, type Locale } from '../lib/i18n'
import { StatusPill } from './StatusPill'

interface MetricTrajectoryProps {
  trends: TrendPoint[]
  metric: string
  direction: string
  baseline?: number | null
  champion?: number | null
  locale: Locale
}

export function MetricTrajectory({
  trends,
  metric,
  direction,
  baseline,
  champion,
  locale,
}: MetricTrajectoryProps) {
  const [hoverIndex, setHoverIndex] = useState<number | null>(null)
  const t = UI_TEXT[locale]

  const points = useMemo(
    () => trends.filter((pt) => typeof pt.metrics?.[metric] === 'number' && Number.isFinite(pt.metrics[metric])),
    [trends, metric],
  )

  const chart = useMemo(() => {
    const W = 680
    const H = 206
    const padL = 64
    const padR = 28
    const padT = 26
    const padB = 34

    if (points.length === 0) {
      return { W, H, padL, padR, padT, padB, coords: [], ticks: [], baselineY: null as number | null }
    }

    const vals = points.map((p) => p.metrics[metric] as number)
    if (typeof baseline === 'number' && Number.isFinite(baseline)) vals.push(baseline)
    const minVal = Math.min(...vals)
    const maxVal = Math.max(...vals)
    const rawSpan = maxVal - minVal
    const padSpan = rawSpan > 0 ? rawSpan * 0.18 : Math.abs(maxVal) * 0.05 || 0.05
    const low = minVal - padSpan
    const high = maxVal + padSpan
    const span = high - low || 1

    const plotW = W - padL - padR
    const plotH = H - padT - padB

    const yFor = (v: number) => padT + plotH - ((v - low) / span) * plotH
    const xFor = (i: number) =>
      points.length === 1 ? padL + plotW / 2 : padL + (i / (points.length - 1)) * plotW

    const coords = points.map((p, i) => ({
      x: xFor(i),
      y: yFor(p.metrics[metric] as number),
      value: p.metrics[metric] as number,
      point: p,
    }))

    const ticks = [0, 0.5, 1].map((ratio) => {
      const val = low + ratio * span
      return { y: yFor(val), label: val.toFixed(4) }
    })

    const baselineY =
      typeof baseline === 'number' && Number.isFinite(baseline) ? yFor(baseline) : null

    return { W, H, padL, padR, padT, padB, coords, ticks, baselineY }
  }, [points, metric, baseline])

  const hovered = hoverIndex !== null ? chart.coords[hoverIndex] : null

  return (
    <section className="surface-card rounded-2xl overflow-hidden">
      {/* Header */}
      <div
        className="px-5 py-3.5 border-b flex items-center justify-between gap-3"
        style={{ borderColor: 'var(--border-hairline)' }}
      >
        <div className="flex items-center gap-2">
          {direction === 'min' ? (
            <TrendingDown className="w-4 h-4" style={{ color: 'var(--accent)' }} />
          ) : (
            <TrendingUp className="w-4 h-4" style={{ color: 'var(--accent)' }} />
          )}
          <h2
            className="font-display text-[15px] font-semibold"
            style={{ color: 'var(--ink-primary)' }}
          >
            {t.trajectoryTitle} · <span className="font-mono-num">{metric}</span>
          </h2>
        </div>
        <div className="flex items-center gap-2.5 text-[11.5px]" style={{ color: 'var(--ink-muted)' }}>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="inline-block w-3.5 h-0 border-t border-dashed"
              style={{ borderColor: 'var(--ink-muted)' }}
            />
            {t.baselineAnchor}
          </span>
          <span
            className="px-2 py-0.5 rounded-md border font-medium"
            style={{
              backgroundColor: 'var(--bg-subtle)',
              borderColor: 'var(--border-hairline)',
              color: 'var(--ink-secondary)',
            }}
          >
            {direction === 'min' ? t.lowerBetter : t.higherBetter}
          </span>
        </div>
      </div>

      {/* SVG Plot */}
      <div className="p-4 pb-2 relative">
        {points.length === 0 ? (
          <div
            className="h-[164px] rounded-xl border border-dashed flex flex-col items-center justify-center gap-1 paper-grid"
            style={{ borderColor: 'var(--border-hairline)', color: 'var(--ink-muted)' }}
          >
            <span className="text-[13px] font-medium">{t.waitingEval}</span>
            <span className="text-[12px]">{t.waitingEvalHint}</span>
          </div>
        ) : (
          <div className="relative">
            <svg
              viewBox={`0 0 ${chart.W} ${chart.H}`}
              className="w-full h-[202px] overflow-visible select-none"
              role="img"
              aria-label={t.trajectoryTitle}
              onMouseLeave={() => setHoverIndex(null)}
            >
              <defs>
                <linearGradient id="spruceArea" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="var(--accent)" stopOpacity="0.16" />
                  <stop offset="100%" stopColor="var(--accent)" stopOpacity="0.0" />
                </linearGradient>
              </defs>

              {chart.ticks.map((tick, i) => (
                <g key={i}>
                  <line
                    x1={chart.padL}
                    x2={chart.W - chart.padR}
                    y1={tick.y}
                    y2={tick.y}
                    stroke="var(--border-hairline)"
                    strokeWidth="1"
                  />
                  <text
                    x={chart.padL - 8}
                    y={tick.y + 3.5}
                    textAnchor="end"
                    className="font-mono-num"
                    fontSize="10.5"
                    fill="var(--ink-muted)"
                  >
                    {tick.label}
                  </text>
                </g>
              ))}

              {chart.baselineY !== null && (
                <g>
                  <line
                    x1={chart.padL}
                    x2={chart.W - chart.padR}
                    y1={chart.baselineY}
                    y2={chart.baselineY}
                    stroke="var(--ink-muted)"
                    strokeWidth="1"
                    strokeDasharray="4 4"
                    opacity="0.7"
                  />
                  <text
                    x={chart.W - chart.padR}
                    y={chart.baselineY - 6}
                    textAnchor="end"
                    fontSize="10"
                    className="font-mono-num"
                    fill="var(--ink-muted)"
                  >
                    Baseline {formatMetric(baseline, 4)}
                  </text>
                </g>
              )}

              {chart.coords.length > 1 && (
                <path
                  d={`M ${chart.coords[0].x} ${chart.H - chart.padB} L ${chart.coords
                    .map((c) => `${c.x} ${c.y}`)
                    .join(' L ')} L ${chart.coords[chart.coords.length - 1].x} ${chart.H - chart.padB} Z`}
                  fill="url(#spruceArea)"
                />
              )}

              {chart.coords.length > 1 && (
                <polyline
                  points={chart.coords.map((c) => `${c.x},${c.y}`).join(' ')}
                  fill="none"
                  stroke="var(--accent)"
                  strokeWidth="2.3"
                  strokeLinejoin="round"
                  strokeLinecap="round"
                />
              )}

              {hovered && (
                <line
                  x1={hovered.x}
                  x2={hovered.x}
                  y1={chart.padT}
                  y2={chart.H - chart.padB}
                  stroke="var(--accent)"
                  strokeWidth="1"
                  strokeDasharray="3 3"
                  opacity="0.5"
                />
              )}

              {chart.coords.map((c, idx) => {
                const isChampion =
                  typeof champion === 'number' && Math.abs(c.value - champion) < 1e-12
                const isHovered = hoverIndex === idx
                return (
                  <g
                    key={c.point.id}
                    className="cursor-pointer"
                    onMouseEnter={() => setHoverIndex(idx)}
                  >
                    <circle cx={c.x} cy={c.y} r="14" fill="transparent" />
                    {(isChampion || isHovered) && (
                      <circle
                        cx={c.x}
                        cy={c.y}
                        r={isHovered ? 8 : 6.5}
                        fill="var(--accent)"
                        opacity="0.18"
                      />
                    )}
                    <circle
                      cx={c.x}
                      cy={c.y}
                      r={isHovered ? 5 : 4}
                      fill={c.point.kind === 'probe' ? 'var(--bg-surface)' : 'var(--accent)'}
                      stroke="var(--accent)"
                      strokeWidth="2"
                    />
                    <text
                      x={c.x}
                      y={chart.H - 10}
                      textAnchor="middle"
                      fontSize="10.5"
                      className="font-mono-num"
                      fill={isHovered ? 'var(--accent)' : 'var(--ink-secondary)'}
                      fontWeight={isHovered ? 600 : 400}
                    >
                      {c.point.id}
                    </text>
                    <text
                      x={c.x}
                      y={c.y - 10}
                      textAnchor="middle"
                      fontSize="10.5"
                      className="font-mono-num"
                      fill={isHovered || isChampion ? 'var(--ink-primary)' : 'var(--ink-secondary)'}
                      fontWeight={isHovered || isChampion ? 600 : 500}
                    >
                      {c.value.toFixed(4)}
                    </text>
                  </g>
                )
              })}
            </svg>

            {hovered && (
              <div
                className="absolute top-1 left-16 pointer-events-none px-3 py-2 rounded-xl border text-[12px] shadow-sm animate-fade-in"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  borderColor: 'var(--border-strong)',
                }}
              >
                <div className="flex items-center gap-2 font-semibold mb-0.5">
                  <span className="font-mono-num">{hovered.point.id}</span>
                  <span
                    className="text-[10.5px] uppercase px-1.5 py-0.2 rounded"
                    style={{
                      backgroundColor: 'var(--bg-canvas)',
                      color: 'var(--ink-muted)',
                    }}
                  >
                    {hovered.point.kind}
                  </span>
                </div>
                <div className="font-mono-num text-[12.5px] font-semibold" style={{ color: 'var(--accent)' }}>
                  {metric}: {hovered.value.toFixed(6)}
                </div>
                {(() => {
                  const d = formatDelta(hovered.value, baseline, direction)
                  if (!d || d.neutral) return null
                  return (
                    <div
                      className="font-mono-num text-[11.5px]"
                      style={{
                        color: d.positive ? 'var(--status-success-fg)' : 'var(--status-error-fg)',
                      }}
                    >
                      Δ vs Baseline: {d.text}
                    </div>
                  )
                })()}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Candidate results table */}
      {trends.length > 0 && (
        <div className="border-t overflow-x-auto" style={{ borderColor: 'var(--border-hairline)' }}>
          <table className="w-full text-left border-collapse text-[12.5px]">
            <thead>
              <tr
                className="border-b text-[11px] uppercase tracking-wider"
                style={{
                  backgroundColor: 'var(--bg-subtle)',
                  borderColor: 'var(--border-hairline)',
                  color: 'var(--ink-muted)',
                }}
              >
                <th className="py-2.5 px-4 font-semibold">{t.colExperiment}</th>
                <th className="py-2.5 px-3 font-semibold">{t.colKind}</th>
                <th className="py-2.5 px-3 font-semibold">{t.colStatus}</th>
                <th className="py-2.5 px-3 font-semibold text-right font-mono-num">{metric}</th>
                <th className="py-2.5 px-4 font-semibold text-right">{t.colDelta}</th>
              </tr>
            </thead>
            <tbody>
              {trends.map((item) => {
                const val = item.metrics?.[metric]
                const isChamp =
                  typeof champion === 'number' &&
                  typeof val === 'number' &&
                  Math.abs(val - champion) < 1e-12 &&
                  item.kind !== 'baseline'
                const delta =
                  item.kind === 'baseline' ? null : formatDelta(val, baseline, direction)

                return (
                  <tr
                    key={item.id}
                    className="border-b last:border-b-0 transition-colors hover:bg-black/[0.015] dark:hover:bg-white/[0.02]"
                    style={{ borderColor: 'var(--border-hairline)' }}
                  >
                    <td className="py-2.5 px-4 font-mono-num font-medium">
                      <div className="flex items-center gap-2">
                        <span>{item.id}</span>
                        {isChamp && (
                          <span
                            className="inline-flex items-center gap-0.5 text-[10.5px] px-1.5 py-0.2 rounded-full font-sans font-semibold"
                            style={{
                              backgroundColor: 'var(--accent-soft)',
                              color: 'var(--accent)',
                            }}
                          >
                            <Award className="w-3 h-3" />
                            {t.bestBadge}
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="py-2.5 px-3">
                      <span
                        className="text-[11px] font-mono-num px-1.5 py-0.5 rounded border"
                        style={{
                          backgroundColor: 'var(--bg-canvas)',
                          borderColor: 'var(--border-hairline)',
                          color: 'var(--ink-secondary)',
                        }}
                      >
                        {item.kind}
                      </span>
                    </td>
                    <td className="py-2.5 px-3">
                      <StatusPill status={item.status} locale={locale} compact />
                    </td>
                    <td
                      className="py-2.5 px-3 text-right font-mono-num font-semibold"
                      style={{ color: isChamp ? 'var(--accent)' : 'var(--ink-primary)' }}
                    >
                      {formatMetric(val)}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono-num">
                      {delta ? (
                        <span
                          className="text-[11.5px] font-medium px-1.5 py-0.5 rounded"
                          style={{
                            color: delta.neutral
                              ? 'var(--ink-muted)'
                              : delta.positive
                                ? 'var(--status-success-fg)'
                                : 'var(--status-error-fg)',
                            backgroundColor: delta.neutral
                              ? 'transparent'
                              : delta.positive
                                ? 'var(--status-success-bg)'
                                : 'var(--status-error-bg)',
                          }}
                        >
                          {delta.text}
                        </span>
                      ) : (
                        <span style={{ color: 'var(--ink-muted)' }}>—</span>
                      )}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
