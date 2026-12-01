import { ChevronRight, Square, CheckCircle2, AlertCircle, Circle, Loader2, SkipForward } from 'lucide-react'
import type { PhaseSpec, RunStatus } from '../types'
import { DEFAULT_PHASES } from '../lib/constants'
import { PHASE_I18N, STATUS_I18N, STEP_I18N, UI_TEXT, type Locale } from '../lib/i18n'
import { getStatusTone } from './StatusPill'

interface PipelineStageProps {
  phases: PhaseSpec[]
  statuses: Record<string, RunStatus>
  selectedNode: string
  onSelectNode: (nodeId: string) => void
  rounds: number[]
  currentRound: number
  onSelectRound: (round: number) => void
  canStop: boolean
  onStop: () => void
  stopping: boolean
  locale: Locale
}

function StepIcon({ status }: { status: string }) {
  const tone = getStatusTone(status)
  if (status === 'running') {
    return <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" style={{ color: tone.dot }} />
  }
  if (status === 'success' || status === 'completed') {
    return <CheckCircle2 className="w-3.5 h-3.5 shrink-0" style={{ color: tone.dot }} />
  }
  if (status === 'failed' || status === 'interrupted') {
    return <AlertCircle className="w-3.5 h-3.5 shrink-0" style={{ color: tone.dot }} />
  }
  if (status === 'skipped') {
    return <SkipForward className="w-3.5 h-3.5 shrink-0" style={{ color: tone.dot }} />
  }
  return <Circle className="w-3 h-3 shrink-0" style={{ color: tone.dot }} />
}

export function PipelineStage({
  phases,
  statuses,
  selectedNode,
  onSelectNode,
  rounds,
  currentRound,
  onSelectRound,
  canStop,
  onStop,
  stopping,
  locale,
}: PipelineStageProps) {
  const phaseList = phases.length > 0 ? phases : DEFAULT_PHASES
  const t = UI_TEXT[locale]
  const phaseLabels = PHASE_I18N[locale]
  const stepLabels = STEP_I18N[locale]
  const statusLabels = STATUS_I18N[locale]
  let globalStepIndex = 0

  return (
    <section className="surface-card rounded-2xl p-4 sm:p-5">
      {/* Header row with round selector */}
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
        <div>
          <div className="flex items-center gap-2">
            <h2
              className="font-display text-[15.5px] font-semibold"
              style={{ color: 'var(--ink-primary)' }}
            >
              {t.pipelineTitle}
            </h2>
            <span
              className="text-[11px] font-mono-num uppercase tracking-wider px-2 py-0.5 rounded-md border"
              style={{
                backgroundColor: 'var(--bg-subtle)',
                borderColor: 'var(--border-hairline)',
                color: 'var(--ink-muted)',
              }}
            >
              13 STEPS
            </span>
          </div>
          <p className="text-[12.5px] mt-0.5" style={{ color: 'var(--ink-muted)' }}>
            {t.pipelineSubtitle}
          </p>
        </div>

        <div className="flex items-center gap-2">
          {/* Segmented round tabs */}
          <div
            className="inline-flex items-center p-0.5 rounded-lg border"
            style={{
              backgroundColor: 'var(--bg-canvas)',
              borderColor: 'var(--border-hairline)',
            }}
            role="tablist"
            aria-label="Select round"
          >
            {rounds.map((r) => {
              const active = r === currentRound
              return (
                <button
                  key={r}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  onClick={() => onSelectRound(r)}
                  className="px-2.5 py-1 text-[12px] font-mono-num rounded-md transition-all cursor-pointer"
                  style={{
                    backgroundColor: active ? 'var(--bg-surface)' : 'transparent',
                    color: active ? 'var(--accent)' : 'var(--ink-secondary)',
                    fontWeight: active ? 600 : 500,
                    boxShadow: active ? '0 1px 2px rgba(16, 35, 31, 0.08)' : 'none',
                  }}
                >
                  {r === 0 ? t.baseTab : `R${r}`}
                </button>
              )
            })}
          </div>

          {canStop && (
            <button
              type="button"
              onClick={onStop}
              disabled={stopping}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-[12px] font-medium transition-colors cursor-pointer disabled:opacity-50"
              style={{
                color: 'var(--status-error-fg)',
                backgroundColor: 'var(--status-error-bg)',
                borderColor: 'var(--status-error-border)',
              }}
            >
              <Square className="w-3 h-3 fill-current" />
              {stopping ? t.stopping : t.stopRun}
            </button>
          )}
        </div>
      </div>

      {/* 3-phase columns */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-3.5 relative">
        {phaseList.map((phase, phaseIdx) => {
          const doneCount = phase.nodes.filter(([id]) =>
            ['success', 'completed', 'skipped'].includes(statuses[id] || ''),
          ).length
          const hasRunning = phase.nodes.some(([id]) => statuses[id] === 'running')
          const progressPct = Math.round((doneCount / Math.max(phase.nodes.length, 1)) * 100)
          const localizedPhase = phaseLabels[phaseIdx]

          return (
            <div
              key={phase.label}
              className="rounded-xl border p-3 flex flex-col relative"
              style={{
                backgroundColor: 'var(--bg-subtle)',
                borderColor: hasRunning ? 'var(--status-running-border)' : 'var(--border-hairline)',
              }}
            >
              {/* Phase header */}
              <div className="flex items-center justify-between mb-2">
                <div className="flex items-center gap-2">
                  <span
                    className="text-[13px] font-semibold tracking-tight"
                    style={{ color: 'var(--ink-primary)' }}
                  >
                    {localizedPhase ? localizedPhase.label : phase.label}
                  </span>
                </div>
                <span
                  className="text-[11.5px] font-mono-num font-medium"
                  style={{ color: 'var(--ink-muted)' }}
                >
                  {doneCount}/{phase.nodes.length}
                </span>
              </div>

              {/* Micro progress bar */}
              <div
                className="h-1 w-full rounded-full overflow-hidden mb-2.5"
                style={{ backgroundColor: 'var(--border-hairline)' }}
              >
                <div
                  className="h-full rounded-full transition-all duration-300"
                  style={{
                    width: `${progressPct}%`,
                    backgroundColor: hasRunning ? 'var(--status-running-dot)' : 'var(--accent)',
                  }}
                />
              </div>

              {/* Step nodes */}
              <div className="space-y-1.5 flex-1">
                {phase.nodes.map(([id, fallbackName]) => {
                  globalStepIndex += 1
                  const stepNum = String(globalStepIndex).padStart(2, '0')
                  const state = statuses[id] || 'pending'
                  const selected = id === selectedNode
                  const tone = getStatusTone(state)
                  const displayName = stepLabels[id] || fallbackName

                  return (
                    <button
                      key={id}
                      type="button"
                      onClick={() => onSelectNode(id)}
                      title={displayName}
                      className="w-full flex items-center gap-1.5 px-2 py-2 rounded-lg border text-left transition-all cursor-pointer"
                      style={{
                        backgroundColor: selected ? 'var(--accent-soft)' : 'var(--bg-surface)',
                        borderColor: selected
                          ? 'var(--accent)'
                          : state === 'running'
                            ? 'var(--status-running-border)'
                            : 'var(--border-hairline)',
                        boxShadow: selected ? '0 0 0 2px var(--accent-ring)' : 'none',
                      }}
                    >
                      <span
                        className="text-[10.5px] font-mono-num w-4 shrink-0"
                        style={{ color: selected ? 'var(--accent)' : 'var(--ink-muted)' }}
                      >
                        {stepNum}
                      </span>
                      <StepIcon status={state} />
                      <span
                        className="text-[12.5px] font-medium truncate flex-1"
                        style={{
                          color: selected ? 'var(--accent)' : 'var(--ink-primary)',
                        }}
                      >
                        {displayName}
                      </span>
                      <span
                        className="text-[10.5px] font-medium shrink-0"
                        style={{ color: selected ? 'var(--accent)' : tone.fg }}
                      >
                        {statusLabels[state] || state}
                      </span>
                    </button>
                  )
                })}
              </div>

              {/* Inter-phase arrow on desktop */}
              {phaseIdx < phaseList.length - 1 && (
                <div
                  className="hidden lg:flex items-center justify-center w-5 h-5 rounded-full border absolute -right-3.5 top-1/2 -translate-y-1/2 z-10"
                  style={{
                    backgroundColor: 'var(--bg-surface)',
                    borderColor: 'var(--border-strong)',
                    color: 'var(--ink-muted)',
                  }}
                >
                  <ChevronRight className="w-3 h-3" />
                </div>
              )}
            </div>
          )
        })}
      </div>
    </section>
  )
}
