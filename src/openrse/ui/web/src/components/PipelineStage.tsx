import { useMemo, useState } from 'react'
import { Square, Zap } from 'lucide-react'
import type { PhaseSpec, RunStatus, TrendPoint } from '../types'
import { DEFAULT_PHASES, formatDelta } from '../lib/constants'
import { PHASE_I18N, STATUS_I18N, STEP_I18N, UI_TEXT, type Locale } from '../lib/i18n'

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
  darkMode: boolean
  trends: TrendPoint[]
  metric: string
  direction: string
  baseline?: number | null
  champion?: number | null
}

/**
 * Pure native SVG vector glyphs (24x24 centered at 0,0 via translate(-12,-12))
 * Ensures crisp vector rendering in all browsers & direct SVG export for LaTeX papers!
 */
function StepVectorGlyph({ stepId, color }: { stepId: string; color: string }) {
  const common = {
    fill: 'none',
    stroke: color,
    strokeWidth: 1.85,
    strokeLinecap: 'round' as const,
    strokeLinejoin: 'round' as const,
  }
  switch (stepId) {
    case 'resolve_scope':
      return (
        <g transform="translate(-9.5, -9.5) scale(0.79)" {...common}>
          <circle cx="12" cy="12" r="9.5" />
          <polygon points="15.8 8.2 13.5 13.5 8.2 15.8 10.5 10.5 15.8 8.2" />
        </g>
      )
    case 'retrieve_knowledge':
      return (
        <g transform="translate(-9.5, -9.5) scale(0.79)" {...common}>
          <path d="M2.5 5.5A3.5 3.5 0 0 1 6 2h5v18H6a3.5 3.5 0 0 0-3.5 2z" />
          <path d="M21.5 5.5A3.5 3.5 0 0 0 18 2h-5v18h5a3.5 3.5 0 0 1 3.5 2z" />
        </g>
      )
    case 'generate_proposals':
      return (
        <g transform="translate(-9.5, -9.5) scale(0.79)" {...common}>
          <path d="M9 18h6" />
          <path d="M10 21.5h4" />
          <path d="M15 14c.4-1.2 1-2 1.8-2.9A6 6 0 1 0 7.2 11c.8.9 1.4 1.7 1.8 3" />
        </g>
      )
    case 'select_proposal':
      return (
        <g transform="translate(-9.5, -9.5) scale(0.79)" {...common}>
          <circle cx="12" cy="12" r="9" />
          <circle cx="12" cy="12" r="3.2" />
          <line x1="12" y1="2" x2="12" y2="5.5" />
          <line x1="12" y1="18.5" x2="12" y2="22" />
          <line x1="2" y1="12" x2="5.5" y2="12" />
          <line x1="18.5" y1="12" x2="22" y2="12" />
        </g>
      )
    case 'build_plan':
      return (
        <g transform="translate(-9.5, -9.5) scale(0.79)" {...common}>
          <polygon points="3 6 9 3 15 6 21 3 21 18 15 21 9 18 3 21" />
          <line x1="9" y1="3" x2="9" y2="18" />
          <line x1="15" y1="6" x2="15" y2="21" />
        </g>
      )
    case 'analyze_repository':
      return (
        <g transform="translate(-9.5, -9.5) scale(0.79)" {...common}>
          <path d="M3 6.5a2 2 0 0 1 2-2h4l2 2.2h8a2 2 0 0 1 2 2V18a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z" />
          <circle cx="12.5" cy="13" r="2.6" />
          <line x1="14.5" y1="15" x2="16.8" y2="17.2" />
        </g>
      )
    case 'implement_and_check':
      return (
        <g transform="translate(-9.5, -9.5) scale(0.79)" {...common}>
          <polyline points="16.5 17.5 21.5 12 16.5 6.5" />
          <polyline points="7.5 6.5 2.5 12 7.5 17.5" />
          <line x1="13.8" y1="4.5" x2="10.2" y2="19.5" />
        </g>
      )
    case 'run_training':
      return (
        <g transform="translate(-9.5, -9.5) scale(0.79)" {...common}>
          <path d="M12 2.5c1.5 3.2 4.5 5.2 4.5 9.2a4.5 4.5 0 0 1-9 0c0-2.2 1.1-4 2.4-5.4.2 1.8 1.2 2.8 2.1 3.2-.3-2.4.1-4.8 0-7z" />
        </g>
      )
    case 'evaluate':
      return (
        <g transform="translate(-9.5, -9.5) scale(0.79)" {...common}>
          <path d="M4.2 17.5a9 9 0 1 1 15.6 0" />
          <line x1="12" y1="13" x2="15.8" y2="8.8" />
          <circle cx="12" cy="13.5" r="1.4" />
        </g>
      )
    case 'analyze_result':
      return (
        <g transform="translate(-9.5, -9.5) scale(0.79)" {...common}>
          <line x1="5" y1="20" x2="19" y2="20" />
          <path d="M9 16h6" />
          <path d="M10.5 4h3v7.5h-3z" />
          <path d="M13.5 8.5a4.5 4.5 0 0 1 2 8" />
        </g>
      )
    case 'select_evidence':
      return (
        <g transform="translate(-9.5, -9.5) scale(0.79)" {...common}>
          <line x1="12" y1="3" x2="12" y2="20" />
          <line x1="5" y1="6.5" x2="19" y2="6.5" />
          <path d="M5 6.5 2.5 13h5z" />
          <path d="M19 6.5 16.5 13h5z" />
          <line x1="8" y1="20" x2="16" y2="20" />
        </g>
      )
    case 'distill_experience':
      return (
        <g transform="translate(-9.5, -9.5) scale(0.79)" {...common}>
          <path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9L12 3z" />
          <path d="M18.5 16.5l.8 2.2 2.2.8-2.2.8-.8 2.2-.8-2.2-2.2-.8 2.2-.8z" />
        </g>
      )
    default:
      return (
        <g transform="translate(-9.5, -9.5) scale(0.79)" {...common}>
          <path d="M20 11a8 8 0 0 0-14.3-4.8L3.5 8.5" />
          <polyline points="3.5 4 3.5 8.5 8 8.5" />
          <path d="M4 13a8 8 0 0 0 14.3 4.8l2.2-2.3" />
          <polyline points="20.5 20 20.5 15.5 16 15.5" />
        </g>
      )
  }
}

/** Short 1-2 word visual labels under each circular node to keep canvas uncluttered */
const SHORT_NODE_LABELS: Record<Locale, Record<string, string>> = {
  en: {
    resolve_scope: 'Scope',
    retrieve_knowledge: 'Knowledge',
    generate_proposals: 'Proposals',
    select_proposal: 'Select',
    build_plan: 'Plan',
    analyze_repository: 'Repo',
    implement_and_check: 'Implement',
    run_training: 'Train',
    evaluate: 'Evaluate',
    analyze_result: 'Analyze',
    select_evidence: 'Evidence',
    distill_experience: 'Distill',
    apply_update: 'Update',
  },
  zh: {
    resolve_scope: '范围',
    retrieve_knowledge: '知识',
    generate_proposals: '提案',
    select_proposal: '筛选',
    build_plan: '计划',
    analyze_repository: '仓库',
    implement_and_check: '实现',
    run_training: '训练',
    evaluate: '评测',
    analyze_result: '分析',
    select_evidence: '反馈',
    distill_experience: '经验',
    apply_update: '更新',
  },
}

interface ThermalTheme {
  id: 'blazing' | 'warm' | 'neutral' | 'cool' | 'cold'
  primary: string
  secondary: string
  halo: string
  pillBg: string
  labelEn: string
  labelZh: string
  intensity: number
}

/**
 * Curated editorial thermal ramp harmonized with OpenRSE's Fox Vermilion (#D1582C)
 * and Botanical Spruce (#0F5C48), with distinct tuned values for Day (Light) and Night (Dark).
 */
function computeThermalTheme(
  trends: TrendPoint[],
  currentRound: number,
  metric: string,
  direction: string,
  baseline: number | null | undefined,
  champion: number | null | undefined,
  darkMode: boolean,
): { theme: ThermalTheme; deltaText: string | null } {
  const roundPoints = trends.filter(
    (t) => t.round === currentRound && typeof t.metrics?.[metric] === 'number',
  )
  const formalPoint = roundPoints.find((t) => t.kind === 'formal') || roundPoints[0]
  const scoreVal =
    (formalPoint?.metrics?.[metric] as number | undefined) ??
    (currentRound === 0 ? baseline : champion) ??
    null

  const deltaObj = currentRound === 0 ? null : formatDelta(scoreVal, baseline, direction)

  if (
    currentRound === 0 ||
    typeof scoreVal !== 'number' ||
    typeof baseline !== 'number' ||
    !Number.isFinite(scoreVal) ||
    !Number.isFinite(baseline)
  ) {
    return {
      theme: darkMode
        ? {
            id: 'neutral',
            primary: '#2ec498',
            secondary: '#189e78',
            halo: 'rgba(46, 196, 152, 0.28)',
            pillBg: 'rgba(46, 196, 152, 0.14)',
            labelEn: 'Baseline',
            labelZh: '基线',
            intensity: 0.6,
          }
        : {
            id: 'neutral',
            primary: '#0f6b54',
            secondary: '#1b8a6d',
            halo: 'rgba(15, 107, 84, 0.22)',
            pillBg: 'rgba(15, 107, 84, 0.1)',
            labelEn: 'Baseline',
            labelZh: '基线',
            intensity: 0.6,
          },
      deltaText: deltaObj?.text || null,
    }
  }

  const rawDiff = scoreVal - baseline
  const signedGain = direction === 'min' ? -rawDiff : rawDiff
  const relGain = Math.abs(baseline) > 1e-9 ? signedGain / Math.abs(baseline) : signedGain

  // Strong breakthrough gain -> OpenRSE Fox Vermilion / Coral-Red
  if (relGain >= 0.035 || signedGain >= 0.02) {
    return {
      theme: darkMode
        ? {
            id: 'blazing',
            primary: '#f96846',
            secondary: '#fb923c',
            halo: 'rgba(249, 104, 70, 0.38)',
            pillBg: 'rgba(249, 104, 70, 0.16)',
            labelEn: 'Strong Gain',
            labelZh: '显著提升',
            intensity: 1.0,
          }
        : {
            id: 'blazing',
            primary: '#d44726',
            secondary: '#ea7535',
            halo: 'rgba(212, 71, 38, 0.24)',
            pillBg: 'rgba(212, 71, 38, 0.11)',
            labelEn: 'Strong Gain',
            labelZh: '显著提升',
            intensity: 1.0,
          },
      deltaText: deltaObj?.text || null,
    }
  }

  // Moderate positive lift -> Warm Amber / Ochre
  if (signedGain > 1e-9) {
    return {
      theme: darkMode
        ? {
            id: 'warm',
            primary: '#f5a524',
            secondary: '#f97343',
            halo: 'rgba(245, 165, 36, 0.34)',
            pillBg: 'rgba(245, 165, 36, 0.15)',
            labelEn: 'Improved',
            labelZh: '正向提升',
            intensity: 0.82,
          }
        : {
            id: 'warm',
            primary: '#c9710c',
            secondary: '#e08b22',
            halo: 'rgba(201, 113, 12, 0.22)',
            pillBg: 'rgba(201, 113, 12, 0.1)',
            labelEn: 'Improved',
            labelZh: '正向提升',
            intensity: 0.82,
          },
      deltaText: deltaObj?.text || null,
    }
  }

  // Parity -> Spruce Jade
  if (Math.abs(signedGain) <= 1e-9) {
    return {
      theme: darkMode
        ? {
            id: 'neutral',
            primary: '#2ec498',
            secondary: '#189e78',
            halo: 'rgba(46, 196, 152, 0.28)',
            pillBg: 'rgba(46, 196, 152, 0.14)',
            labelEn: 'Parity',
            labelZh: '持平',
            intensity: 0.6,
          }
        : {
            id: 'neutral',
            primary: '#0f6b54',
            secondary: '#1b8a6d',
            halo: 'rgba(15, 107, 84, 0.2)',
            pillBg: 'rgba(15, 107, 84, 0.1)',
            labelEn: 'Parity',
            labelZh: '持平',
            intensity: 0.6,
          },
      deltaText: deltaObj?.text || null,
    }
  }

  // Slight drop -> Muted Cerulean
  if (relGain > -0.03) {
    return {
      theme: darkMode
        ? {
            id: 'cool',
            primary: '#4da8e8',
            secondary: '#6b93f2',
            halo: 'rgba(77, 168, 232, 0.3)',
            pillBg: 'rgba(77, 168, 232, 0.14)',
            labelEn: 'Slight Drop',
            labelZh: '小幅回落',
            intensity: 0.55,
          }
        : {
            id: 'cool',
            primary: '#2570ad',
            secondary: '#4489c4',
            halo: 'rgba(37, 112, 173, 0.2)',
            pillBg: 'rgba(37, 112, 173, 0.1)',
            labelEn: 'Slight Drop',
            labelZh: '小幅回落',
            intensity: 0.55,
          },
      deltaText: deltaObj?.text || null,
    }
  }

  // Larger drop -> Nordic Slate-Indigo
  return {
    theme: darkMode
      ? {
          id: 'cold',
          primary: '#6382f5',
          secondary: '#4da8e8',
          halo: 'rgba(99, 130, 245, 0.32)',
          pillBg: 'rgba(99, 130, 245, 0.15)',
          labelEn: 'Regression',
          labelZh: '效果下降',
          intensity: 0.5,
        }
      : {
          id: 'cold',
          primary: '#3555b8',
          secondary: '#4e6ed1',
          halo: 'rgba(53, 85, 184, 0.2)',
          pillBg: 'rgba(53, 85, 184, 0.1)',
          labelEn: 'Regression',
          labelZh: '效果下降',
          intensity: 0.5,
        },
    deltaText: deltaObj?.text || null,
  }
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
  darkMode,
  trends,
  metric,
  direction,
  baseline,
  champion,
}: PipelineStageProps) {
  const [hoveredNode, setHoveredNode] = useState<string | null>(null)
  const phaseList = phases.length > 0 ? phases : DEFAULT_PHASES
  const t = UI_TEXT[locale]
  const phaseLabels = PHASE_I18N[locale]
  const fullStepLabels = STEP_I18N[locale]
  const shortLabels = SHORT_NODE_LABELS[locale]
  const statusLabels = STATUS_I18N[locale]

  const { theme, deltaText } = useMemo(
    () =>
      computeThermalTheme(
        trends,
        currentRound,
        metric,
        direction,
        baseline,
        champion,
        darkMode,
      ),
    [trends, currentRound, metric, direction, baseline, champion, darkMode],
  )

  // Calm Botanical Spruce used for pre-evaluation steps (1-8)
  const spruce = darkMode
    ? {
        primary: '#2ec498',
        secondary: '#189e78',
        pillBg: 'rgba(46, 196, 152, 0.14)',
        particle: '#ffffff',
      }
    : {
        primary: '#0f6b54',
        secondary: '#1b8a6d',
        pillBg: 'rgba(15, 107, 84, 0.1)',
        particle: '#0f6b54',
      }

  // Translucent frosted surfaces aligned with Alabaster-Pearl (Day) & Velvet-Midnight (Night)
  const surface = darkMode
    ? {
        canvasBg: 'linear-gradient(180deg, rgba(25, 29, 38, 0.72) 0%, rgba(16, 19, 26, 0.76) 100%)',
        dotColor: 'rgba(241, 243, 248, 0.06)',
        chamberBg: 'rgba(255, 255, 255, 0.024)',
        chamberBgLit: 'rgba(255, 255, 255, 0.038)',
        chamberStroke: 'rgba(255, 255, 255, 0.09)',
        phaseTitle: '#f1f3f8',
        phaseTitleMuted: '#98a2b4',
        dormantWire: 'rgba(148, 163, 184, 0.24)',
        dormantNodeFill: 'rgba(20, 23, 30, 0.92)',
        dormantNodeStroke: 'rgba(148, 163, 184, 0.28)',
        dormantIcon: '#6d778a',
        litNodeFill: 'rgba(20, 23, 31, 0.96)',
        failedNodeFill: '#291518',
        failedColor: '#f87171',
        runningNodeFill: '#261e10',
        runningColor: '#fbbf49',
        nodeLabel: '#e8ecf4',
        nodeLabelMuted: '#788296',
        selectedRing: '#f1f3f8',
        badgeTextLit: '#0e1015',
        badgeBgDormant: '#252a35',
        badgeTextDormant: '#8c96a8',
        particleColor: '#ffffff',
        legendGrad:
          'linear-gradient(90deg, #6382f5 0%, #4da8e8 26%, #34d399 50%, #fbbf49 76%, #ff6542 100%)',
      }
    : {
        canvasBg: 'linear-gradient(180deg, rgba(255, 255, 255, 0.88) 0%, rgba(248, 250, 253, 0.84) 100%)',
        dotColor: 'rgba(17, 24, 39, 0.065)',
        chamberBg: 'rgba(243, 245, 249, 0.56)',
        chamberBgLit: 'rgba(255, 255, 255, 0.78)',
        chamberStroke: 'rgba(17, 24, 39, 0.085)',
        phaseTitle: '#111318',
        phaseTitleMuted: '#5b6373',
        dormantWire: '#cfd5e0',
        dormantNodeFill: 'rgba(244, 246, 250, 0.92)',
        dormantNodeStroke: '#c5ccd8',
        dormantIcon: '#8d96a8',
        litNodeFill: '#ffffff',
        failedNodeFill: '#fef2f2',
        failedColor: '#d93829',
        runningNodeFill: '#fffbeb',
        runningColor: '#d97706',
        nodeLabel: '#1a1f29',
        nodeLabelMuted: '#7a8394',
        selectedRing: '#111318',
        badgeTextLit: '#ffffff',
        badgeBgDormant: '#e7ebf2',
        badgeTextDormant: '#737c8e',
        particleColor: theme.primary,
        legendGrad:
          'linear-gradient(90deg, #3555b8 0%, #2570ad 26%, #0e7459 50%, #d97706 76%, #dc4826 100%)',
      }

  // Temporal ignition rule:
  // Before step 9 (evaluate) completes, passed steps 1-8 glow in neutral spruce;
  // Once evaluate completes (score known), the ENTIRE lit chain (1-13) ignites in the thermal outcome color!
  const evalCompleted =
    statuses['evaluate'] === 'success' || statuses['evaluate'] === 'completed'
  const activeChainPrimary = evalCompleted ? theme.primary : spruce.primary
  const activeChainPillBg = evalCompleted ? theme.pillBg : spruce.pillBg
  const activeChainIntensity = evalCompleted ? theme.intensity : 0.58
  const activeChainParticle = evalCompleted ? surface.particleColor : spruce.particle
  const activeChainGrad = evalCompleted ? 'url(#chainGrad)' : 'url(#spruceGrad)'

  // Spacious hero constellation geometry: 1060 x 330
  const layout = useMemo(() => {
    const flatNodes: {
      id: string
      fallbackName: string
      phaseIdx: number
      globalIdx: number
      x: number
      y: number
    }[] = []

    const chambers = [
      { x: 16, y: 20, w: 376, h: 274, phaseIdx: 0 },
      { x: 408, y: 20, w: 376, h: 274, phaseIdx: 1 },
      { x: 800, y: 20, w: 244, h: 274, phaseIdx: 2 },
    ]

    const waveY5 = [126, 206, 126, 206, 144]
    const waveY3 = [130, 206, 146]

    let idx = 0
    phaseList.forEach((phase, pIdx) => {
      const box = chambers[pIdx] || chambers[2]
      const count = phase.nodes.length
      const padX = 48
      const usableW = box.w - padX * 2
      phase.nodes.forEach(([id, name], localIdx) => {
        const x =
          count === 1
            ? box.x + box.w / 2
            : box.x + padX + (localIdx / (count - 1)) * usableW
        const y =
          pIdx < 2 ? waveY5[localIdx % waveY5.length] : waveY3[localIdx % waveY3.length]
        flatNodes.push({
          id,
          fallbackName: name,
          phaseIdx: pIdx,
          globalIdx: idx,
          x,
          y,
        })
        idx += 1
      })
    })

    return { flatNodes, chambers }
  }, [phaseList])

  const litCount = layout.flatNodes.filter((n) =>
    ['success', 'completed'].includes(statuses[n.id] || ''),
  ).length
  const allLit = litCount === layout.flatNodes.length && layout.flatNodes.length > 0

  return (
    <section
      className="surface-card surface-card-float rounded-2xl overflow-hidden relative select-none"
      style={{
        background: surface.canvasBg,
        borderColor: 'var(--border-hairline)',
      }}
    >
      {/* Clean Neutral Hero Header */}
      <div
        className="px-4 sm:px-5 py-3 border-b flex flex-wrap items-center justify-between gap-3"
        style={{ borderColor: 'var(--border-hairline)' }}
      >
        <div className="flex items-center gap-2.5">
          <Zap
            className="w-4 h-4"
            style={{
              color: 'var(--accent)',
            }}
          />
          <h2
            className="font-display text-[15.5px] font-semibold tracking-tight"
            style={{ color: 'var(--ink-primary)' }}
          >
            {t.pipelineTitle}
          </h2>

          <span
            className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11.5px] font-mono-num font-semibold border"
            style={{
              backgroundColor: 'var(--bg-subtle)',
              borderColor: 'var(--border-hairline)',
              color: 'var(--ink-secondary)',
            }}
          >
            {litCount}/{layout.flatNodes.length}
          </span>

          {deltaText && (
            <span
              className="hidden sm:inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[11.5px] font-mono-num font-medium border"
              style={{
                backgroundColor: 'var(--bg-subtle)',
                borderColor: 'var(--border-hairline)',
                color: 'var(--ink-secondary)',
              }}
            >
              <span
                className="w-2 h-2 rounded-full shrink-0"
                style={{ backgroundColor: theme.primary }}
              />
              <span>
                {deltaText} · {locale === 'en' ? theme.labelEn : theme.labelZh}
              </span>
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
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
                  className="px-2.5 py-1 text-[11.5px] font-mono-num rounded-md transition-all cursor-pointer"
                  style={{
                    backgroundColor: active ? 'var(--bg-surface)' : 'transparent',
                    color: active ? 'var(--accent)' : 'var(--ink-secondary)',
                    fontWeight: active ? 700 : 500,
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
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-[11.5px] font-medium transition-colors cursor-pointer disabled:opacity-50"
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

      {/* Hero 13-Node Constellation SVG */}
      <div className="relative px-2 sm:px-4 pt-2 pb-1 overflow-x-auto">
        <svg
          viewBox="0 0 1060 326"
          className="w-full min-w-[600px] h-auto block"
          role="group"
          aria-label="13-step research constellation"
        >
          <defs>
            <pattern id="constellationDots" width="24" height="24" patternUnits="userSpaceOnUse">
              <circle cx="1.5" cy="1.5" r="1" fill={surface.dotColor} />
            </pattern>

            <filter id="glowSoft" x="-50%" y="-50%" width="200%" height="200%">
              <feGaussianBlur stdDeviation={darkMode ? 4 : 2.5} result="blur" />
              <feMerge>
                <feMergeNode in="blur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>

            <linearGradient id="spruceGrad" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor={spruce.secondary} />
              <stop offset="50%" stopColor={spruce.primary} />
              <stop offset="100%" stopColor={spruce.secondary} />
            </linearGradient>

            <linearGradient id="evalTransitionGrad" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor={spruce.primary} />
              <stop offset="100%" stopColor={theme.primary} />
            </linearGradient>

            <linearGradient id="chainGrad" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor={theme.secondary} />
              <stop offset="50%" stopColor={theme.primary} />
              <stop offset="100%" stopColor={theme.secondary} />
            </linearGradient>

            <linearGradient id="runningGrad" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor={spruce.primary} />
              <stop offset="100%" stopColor={surface.runningColor} />
            </linearGradient>
          </defs>

          <rect x="0" y="0" width="1060" height="326" fill="url(#constellationDots)" />

          {/* 3 Neutral Architectural Phase Chambers (color reserved strictly for nodes & chain) */}
          {layout.chambers.map((box, pIdx) => {
            const pNodes = layout.flatNodes.filter((n) => n.phaseIdx === pIdx)
            const pLit = pNodes.filter((n) =>
              ['success', 'completed'].includes(statuses[n.id] || ''),
            ).length
            const pComplete = pLit === pNodes.length && pNodes.length > 0
            const pLabel = phaseLabels[pIdx]

            return (
              <g key={pIdx}>
                <rect
                  x={box.x}
                  y={box.y}
                  width={box.w}
                  height={box.h}
                  rx="16"
                  fill={pComplete ? surface.chamberBgLit : surface.chamberBg}
                  stroke={surface.chamberStroke}
                  strokeWidth="1"
                />

                <text
                  x={box.x + 18}
                  y={box.y + 30}
                  fontSize="13.5"
                  fontWeight="700"
                  letterSpacing="0.04em"
                  fill={pComplete ? surface.phaseTitle : surface.phaseTitleMuted}
                >
                  {pLabel ? pLabel.label.toUpperCase() : `0${pIdx + 1}`}
                </text>

                <text
                  x={box.x + box.w - 18}
                  y={box.y + 30}
                  textAnchor="end"
                  fontSize="12"
                  className="font-mono-num"
                  fontWeight="600"
                  fill={surface.nodeLabelMuted}
                >
                  {pLit}/{pNodes.length}
                </text>
              </g>
            )
          })}

          {/* Evolution Feedback Arc (Node 13 -> Node 1) */}
          {layout.flatNodes.length === 13 && (
            <path
              d={`M ${layout.flatNodes[12].x} ${layout.flatNodes[12].y + 26} C ${layout.flatNodes[12].x} 314, ${layout.flatNodes[0].x} 314, ${layout.flatNodes[0].x} ${layout.flatNodes[0].y + 26}`}
              fill="none"
              stroke={allLit ? theme.primary : surface.dormantWire}
              strokeWidth={allLit ? 1.6 : 1}
              strokeDasharray={allLit ? '6 5' : '3 6'}
              opacity={allLit ? (darkMode ? 0.6 : 0.55) : 0.55}
            />
          )}

          {/* 12 Energy Conduits */}
          {layout.flatNodes.slice(0, -1).map((from, i) => {
            const to = layout.flatNodes[i + 1]
            const fromSt = statuses[from.id] || 'pending'
            const toSt = statuses[to.id] || 'pending'
            const fromLit = fromSt === 'success' || fromSt === 'completed'
            const toLit = toSt === 'success' || toSt === 'completed'
            const toRunning = toSt === 'running'
            const broken =
              fromSt === 'failed' ||
              fromSt === 'interrupted' ||
              toSt === 'failed' ||
              toSt === 'interrupted'

            const midX = (from.x + to.x) / 2
            const pathD = `M ${from.x} ${from.y} C ${midX} ${from.y}, ${midX} ${to.y}, ${to.x} ${to.y}`

            if (broken) {
              const midY = (from.y + to.y) / 2
              return (
                <g key={`${from.id}-${to.id}`}>
                  <path
                    d={pathD}
                    fill="none"
                    stroke={surface.failedColor}
                    strokeWidth="2"
                    strokeDasharray="5 7"
                    opacity="0.75"
                  />
                  <circle
                    cx={midX}
                    cy={midY}
                    r="8"
                    fill={surface.failedNodeFill}
                    stroke={surface.failedColor}
                    strokeWidth="1.5"
                  />
                  <line x1={midX - 3} y1={midY - 3} x2={midX + 3} y2={midY + 3} stroke={surface.failedColor} strokeWidth="1.6" />
                  <line x1={midX + 3} y1={midY - 3} x2={midX - 3} y2={midY + 3} stroke={surface.failedColor} strokeWidth="1.6" />
                </g>
              )
            }

            if (fromLit && toLit) {
              return (
                <g key={`${from.id}-${to.id}`}>
                  <path
                    d={pathD}
                    fill="none"
                    stroke={activeChainPrimary}
                    strokeWidth={darkMode ? 4.5 + activeChainIntensity * 3 : 3.5 + activeChainIntensity * 2}
                    opacity={darkMode ? 0.2 + activeChainIntensity * 0.14 : 0.1 + activeChainIntensity * 0.1}
                    filter="url(#glowSoft)"
                  />
                  <path
                    d={pathD}
                    fill="none"
                    stroke={activeChainGrad}
                    strokeWidth="2.8"
                    strokeLinecap="round"
                    filter={darkMode ? 'url(#glowSoft)' : undefined}
                  />
                  <circle
                    r={darkMode ? 2.2 + activeChainIntensity : 2.3 + activeChainIntensity * 0.7}
                    fill={activeChainParticle}
                    filter={darkMode ? 'url(#glowSoft)' : undefined}
                  >
                    <animateMotion
                      dur={`${2.7 - activeChainIntensity * 0.75}s`}
                      begin={`${(i * 0.18).toFixed(2)}s`}
                      repeatCount="indefinite"
                      path={pathD}
                    />
                  </circle>
                </g>
              )
            }

            if (fromLit && toRunning) {
              return (
                <g key={`${from.id}-${to.id}`}>
                  <path
                    d={pathD}
                    fill="none"
                    stroke="url(#runningGrad)"
                    strokeWidth="2.4"
                    strokeDasharray="6 4"
                  />
                  <circle r="3" fill={surface.runningColor}>
                    <animateMotion dur="1.1s" repeatCount="indefinite" path={pathD} />
                  </circle>
                </g>
              )
            }

            return (
              <path
                key={`${from.id}-${to.id}`}
                d={pathD}
                fill="none"
                stroke={surface.dormantWire}
                strokeWidth="1.7"
                strokeDasharray="4 6"
              />
            )
          })}

          {/* 13 Tactile Circular Nodes */}
          {layout.flatNodes.map((n) => {
            const state = statuses[n.id] || 'pending'
            const isLit = state === 'success' || state === 'completed'
            const isRunning = state === 'running'
            const isFailed = state === 'failed' || state === 'interrupted'
            const isSelected = n.id === selectedNode
            const isHovered = n.id === hoveredNode
            const fullName = fullStepLabels[n.id] || n.fallbackName
            const shortName = shortLabels[n.id] || fullName

            const litPrimary = activeChainPrimary
            const litPillBg = activeChainPillBg

            const strokeColor = isFailed
              ? surface.failedColor
              : isRunning
                ? surface.runningColor
                : isLit
                  ? litPrimary
                  : surface.dormantNodeStroke

            const fillColor = isFailed
              ? surface.failedNodeFill
              : isRunning
                ? surface.runningNodeFill
                : isLit
                  ? surface.litNodeFill
                  : surface.dormantNodeFill

            const iconColor = isFailed
              ? surface.failedColor
              : isRunning
                ? surface.runningColor
                : isLit
                  ? litPrimary
                  : surface.dormantIcon

            return (
              <g
                key={n.id}
                transform={`translate(${n.x}, ${n.y})`}
                className="cursor-pointer"
                onClick={() => onSelectNode(n.id)}
                onMouseEnter={() => setHoveredNode(n.id)}
                onMouseLeave={() => setHoveredNode(null)}
              >
                <title>{`${String(n.globalIdx + 1).padStart(2, '0')} · ${fullName} (${statusLabels[state] || state})`}</title>

                {/* Inner zero-jitter centered hover scale group */}
                <g
                  style={{
                    transform: `scale(${isHovered ? 1.08 : isSelected ? 1.04 : 1})`,
                    transformOrigin: '0px 0px',
                    transition: 'transform 160ms cubic-bezier(0.22, 1, 0.36, 1)',
                  }}
                >
                  {/* Refined Same-Tone Halo & Selection Ring */}
                  {(isLit || isRunning || isSelected || isHovered) && (
                    <circle
                      r={isSelected ? 32 : isHovered ? 30 : 28}
                      fill={
                        isFailed
                          ? darkMode
                            ? 'rgba(240, 104, 104, 0.16)'
                            : 'rgba(201, 59, 43, 0.1)'
                          : isRunning
                            ? darkMode
                              ? 'rgba(245, 185, 81, 0.16)'
                              : 'rgba(201, 122, 16, 0.12)'
                            : isLit
                              ? litPillBg
                              : 'rgba(15, 107, 84, 0.08)'
                      }
                      stroke={strokeColor}
                      strokeWidth={isSelected ? 2 : 1}
                      strokeDasharray={isRunning ? '4 4' : isSelected ? '3 3' : undefined}
                      opacity={isSelected ? 0.95 : 0.68}
                    >
                      {isRunning && (
                        <animateTransform
                          attributeName="transform"
                          type="rotate"
                          from="0"
                          to="360"
                          dur="6s"
                          repeatCount="indefinite"
                        />
                      )}
                    </circle>
                  )}

                  {/* Main Circular Medallion */}
                  <circle
                    r="23"
                    fill={fillColor}
                    stroke={strokeColor}
                    strokeWidth={isSelected ? 2.8 : isLit || isRunning || isFailed ? 2.2 : 1.5}
                    filter={darkMode && (isLit || isRunning) ? 'url(#glowSoft)' : undefined}
                  />

                  {/* Pure Vector SVG Glyph */}
                  <StepVectorGlyph stepId={n.id} color={iconColor} />

                  {/* Step Index Badge */}
                  <circle
                    cx="17"
                    cy="-17"
                    r="8"
                    fill={isLit ? litPrimary : isFailed ? surface.failedColor : surface.badgeBgDormant}
                    stroke={fillColor}
                    strokeWidth="1.5"
                  />
                  <text
                    x="17"
                    y="-14"
                    textAnchor="middle"
                    fontSize="8.5"
                    fontWeight="700"
                    className="font-mono-num"
                    fill={isLit || isFailed ? surface.badgeTextLit : surface.badgeTextDormant}
                  >
                    {n.globalIdx + 1}
                  </text>
                </g>

                {/* Minimal 1-word label */}
                <text
                  y="40"
                  textAnchor="middle"
                  fontSize="11.5"
                  fontWeight={isSelected || isHovered ? 700 : isLit ? 600 : 500}
                  fill={
                    isSelected
                      ? surface.phaseTitle
                      : isLit
                        ? surface.nodeLabel
                        : isFailed
                          ? surface.failedColor
                          : surface.nodeLabelMuted
                  }
                >
                  {shortName}
                </text>
              </g>
            )
          })}
        </svg>
      </div>

      {/* Harmonized Day/Night Thermal Legend */}
      <div
        className="px-4 sm:px-5 py-2 border-t flex flex-wrap items-center justify-between gap-2 text-[11px]"
        style={{
          borderColor: 'var(--border-hairline)',
          color: 'var(--ink-muted)',
        }}
      >
        <div className="flex items-center gap-3.5">
          <span className="inline-flex items-center gap-1.5">
            <span
              className="w-2 h-2 rounded-full"
              style={{ backgroundColor: surface.dormantNodeStroke }}
            />
            {locale === 'en' ? 'Unlit' : '未点亮'}
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="w-2 h-2 rounded-full"
              style={{ backgroundColor: surface.failedColor }}
            />
            {locale === 'en' ? 'Broken' : '中断'}
          </span>
        </div>

        <div className="flex items-center gap-2">
          <span style={{ color: darkMode ? '#6382f5' : '#3555b8', fontWeight: 500 }}>
            {locale === 'en' ? 'Lower' : '偏弱'}
          </span>
          <div
            className="w-28 h-2 rounded-full"
            style={{ background: surface.legendGrad }}
          />
          <span style={{ color: darkMode ? '#f96846' : '#d44726', fontWeight: 600 }}>
            {locale === 'en' ? 'Higher Gain' : '提升更强'}
          </span>
        </div>
      </div>
    </section>
  )
}
