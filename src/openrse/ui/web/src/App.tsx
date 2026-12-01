import { useCallback, useEffect, useRef, useState } from 'react'
import {
  Plus,
  GitCompareArrows,
  Sun,
  Moon,
  Clock,
  Cpu,
  Gauge,
  FlaskConical,
  AlertTriangle,
  GripVertical,
  Languages,
  Check,
  Shield,
} from 'lucide-react'
import type { RunSummary, WorkflowSnapshot } from './types'
import { api } from './lib/api'
import {
  formatDelta,
  formatDuration,
  formatMetric,
} from './lib/constants'
import {
  STEP_I18N,
  UI_TEXT,
  formatProtocolShort,
  type Locale,
} from './lib/i18n'
import { StatusPill } from './components/StatusPill'
import { RunSidebar } from './components/RunSidebar'
import { PipelineStage } from './components/PipelineStage'
import { MetricTrajectory } from './components/MetricTrajectory'
import { StepInspector } from './components/StepInspector'
import { ExperimentBuilder } from './components/ExperimentBuilder'
import { CompareModal } from './components/CompareModal'
import { ArtifactModal } from './components/ArtifactModal'
import foxLogo from './assets/openrse_fox.svg'
import wordmarkDark from './assets/openrse_wordmark_dark.svg'
import wordmarkWhite from './assets/openrse_wordmark_white.svg'

type InspectorTab = 'output' | 'input' | 'events' | 'checkpoint' | 'artifacts'

const LOCAL_CLOCK = new Intl.DateTimeFormat('en-GB', {
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
  hourCycle: 'h23',
})

function readInitialQuery() {
  const params = new URLSearchParams(window.location.search)
  return {
    run: params.get('run') || '',
    round: params.has('round') ? Number(params.get('round')) : null,
    node: params.get('node') || 'resolve_scope',
  }
}

export default function App() {
  const init = readInitialQuery()
  const [selectedRun, setSelectedRun] = useState<string>(init.run)
  const [selectedRound, setSelectedRound] = useState<number | null>(init.round)
  const [selectedNode, setSelectedNode] = useState<string>(init.node)
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>('output')

  const [runs, setRuns] = useState<RunSummary[]>([])
  const [snapshot, setSnapshot] = useState<WorkflowSnapshot | null>(null)
  const [errorBanner, setErrorBanner] = useState<string>('')
  const [nowSec, setNowSec] = useState<number>(() => Date.now() / 1000)

  const [sidebarCollapsed, setSidebarCollapsed] = useState(false)
  const [inspectorWidth, setInspectorWidth] = useState(436)
  const [copiedProtocol, setCopiedProtocol] = useState(false)

  const [locale, setLocale] = useState<Locale>(() => {
    try {
      const saved = localStorage.getItem('openrse-locale')
      return saved === 'zh' ? 'zh' : 'en'
    } catch {
      return 'en'
    }
  })

  const [darkMode, setDarkMode] = useState<boolean>(() => {
    try {
      return localStorage.getItem('openrse-theme') === 'dark'
    } catch {
      return false
    }
  })

  const [builderOpen, setBuilderOpen] = useState(false)
  const [compareOpen, setCompareOpen] = useState(false)
  const [stopping, setStopping] = useState(false)

  const [artifactState, setArtifactState] = useState<{
    open: boolean
    filePath: string
    content: string
    partial: boolean
    loading: boolean
    error: string | null
  }>({
    open: false,
    filePath: '',
    content: '',
    partial: false,
    loading: false,
    error: null,
  })

  const busyRef = useRef(false)
  const dragRef = useRef<{ active: boolean; startX: number; startW: number }>({
    active: false,
    startX: 0,
    startW: 436,
  })

  const t = UI_TEXT[locale]
  const stepLabels = STEP_I18N[locale]

  useEffect(() => {
    let link = document.querySelector<HTMLLinkElement>("link[rel='icon']")
    if (!link) {
      link = document.createElement('link')
      link.rel = 'icon'
      link.type = 'image/svg+xml'
      document.head.appendChild(link)
    }
    link.href = foxLogo
  }, [])

  useEffect(() => {
    document.documentElement.classList.toggle('dark', darkMode)
    try {
      localStorage.setItem('openrse-theme', darkMode ? 'dark' : 'light')
    } catch {
      // ignore
    }
  }, [darkMode])

  useEffect(() => {
    document.documentElement.lang = locale === 'zh' ? 'zh-CN' : 'en'
    try {
      localStorage.setItem('openrse-locale', locale)
    } catch {
      // ignore
    }
  }, [locale])

  useEffect(() => {
    const p = new URLSearchParams()
    if (selectedRun) p.set('run', selectedRun)
    if (selectedRound !== null) p.set('round', String(selectedRound))
    if (selectedNode) p.set('node', selectedNode)
    const qs = p.toString()
    window.history.replaceState(null, '', qs ? `?${qs}` : window.location.pathname)
  }, [selectedRun, selectedRound, selectedNode])

  useEffect(() => {
    const id = window.setInterval(() => setNowSec(Date.now() / 1000), 1000)
    return () => window.clearInterval(id)
  }, [])

  useEffect(() => {
    const onMove = (e: MouseEvent) => {
      if (!dragRef.current.active) return
      const dx = dragRef.current.startX - e.clientX
      const next = Math.min(720, Math.max(320, dragRef.current.startW + dx))
      setInspectorWidth(next)
    }
    const onUp = () => {
      dragRef.current.active = false
      document.body.style.cursor = ''
      document.body.style.userSelect = ''
    }
    window.addEventListener('mousemove', onMove)
    window.addEventListener('mouseup', onUp)
    return () => {
      window.removeEventListener('mousemove', onMove)
      window.removeEventListener('mouseup', onUp)
    }
  }, [])

  const refresh = useCallback(async () => {
    if (busyRef.current) return
    busyRef.current = true
    try {
      const runList = await api.runs()
      setRuns(runList)
      const targetRun = selectedRun || runList[0]?.id || ''
      if (!selectedRun && targetRun) {
        setSelectedRun(targetRun)
      }
      if (targetRun) {
        const wf = await api.workflow(targetRun, selectedNode, selectedRound)
        setSnapshot(wf)
      } else {
        setSnapshot(null)
      }
      setErrorBanner('')
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err))
    } finally {
      busyRef.current = false
    }
  }, [selectedRun, selectedNode, selectedRound])

  useEffect(() => {
    refresh()
    const id = window.setInterval(refresh, 3000)
    return () => window.clearInterval(id)
  }, [refresh])

  const handleSelectRun = (runId: string) => {
    setSelectedRun(runId)
    setSelectedRound(null)
    setSelectedNode('resolve_scope')
  }

  const handleStop = async () => {
    if (!selectedRun || stopping) return
    setStopping(true)
    try {
      const res = await api.stop(selectedRun)
      setErrorBanner(res.message)
      await refresh()
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err))
    } finally {
      setStopping(false)
    }
  }

  const handlePreviewArtifact = async (filePath: string) => {
    if (!selectedRun) return
    setArtifactState({
      open: true,
      filePath,
      content: '',
      partial: false,
      loading: true,
      error: null,
    })
    try {
      const res = await api.artifact(selectedRun, filePath)
      setArtifactState({
        open: true,
        filePath: res.path,
        content: res.text,
        partial: res.partial,
        loading: false,
        error: null,
      })
    } catch (err) {
      setArtifactState((prev) => ({
        ...prev,
        loading: false,
        error: err instanceof Error ? err.message : String(err),
      }))
    }
  }

  const copyProtocol = async (proto: string) => {
    try {
      await navigator.clipboard.writeText(proto)
      setCopiedProtocol(true)
      setTimeout(() => setCopiedProtocol(false), 1600)
    } catch {
      // ignore
    }
  }

  const run = snapshot?.run
  const timing = snapshot?.timing
  const delta = run ? formatDelta(run.champion, run.baseline, run.direction) : null
  const shortProtocol = formatProtocolShort(run?.protocol)
  const evaluatedCount =
    run?.summary?.candidate_experiments?.evaluated ??
    snapshot?.trends.filter((tr) => tr.kind === 'formal' && tr.status === 'success').length ??
    0
  const plannedCount =
    run?.summary?.candidate_experiments?.planned ?? run?.planned_rounds ?? 0

  const elapsedEnd =
    timing?.ended_at ?? (run?.status === 'running' ? nowSec : null)
  const runElapsed =
    typeof timing?.started_at === 'number' && typeof elapsedEnd === 'number'
      ? formatDuration(elapsedEnd - timing.started_at)
      : '—'

  return (
    <div className="h-screen flex flex-col overflow-hidden">
      {/* Top Instrument Bar */}
      <header
        className="h-14 px-4 sm:px-5 border-b flex items-center justify-between gap-3 shrink-0"
        style={{
          backgroundColor: 'var(--bg-surface)',
          borderColor: 'var(--border-hairline)',
        }}
      >
        <div className="flex items-center gap-3 min-w-0">
          <div className="flex items-center gap-2 shrink-0 select-none">
            <img
              src={foxLogo}
              alt="OpenRSE Fox"
              className="h-9 w-9 object-contain shrink-0"
            />
            <img
              src={darkMode ? wordmarkWhite : wordmarkDark}
              alt="OpenRSE"
              className="h-[22px] w-auto object-contain translate-y-[1.5px] shrink-0"
            />
          </div>
          <span
            className="hidden sm:inline-block h-4 w-px shrink-0"
            style={{ backgroundColor: 'var(--border-strong)' }}
          />
          <span
            className="hidden sm:inline-block text-[10.5px] font-mono-num uppercase tracking-[0.14em] px-2 py-0.5 rounded-md border"
            style={{
              backgroundColor: 'var(--bg-subtle)',
              borderColor: 'var(--border-hairline)',
              color: 'var(--ink-muted)',
            }}
          >
            {t.workbenchTag}
          </span>
        </div>

        <div className="flex items-center gap-2">
          <span
            className="hidden lg:inline-flex items-center gap-1.5 text-[12px] px-2.5 py-1 rounded-full border"
            style={{
              backgroundColor: 'var(--bg-subtle)',
              borderColor: 'var(--border-hairline)',
              color: 'var(--ink-secondary)',
            }}
          >
            <span
              className="w-1.5 h-1.5 rounded-full"
              style={{ backgroundColor: 'var(--status-success-dot)' }}
            />
            {t.localBadge}
          </span>

          {/* Language Toggle */}
          <button
            type="button"
            onClick={() => setLocale((prev) => (prev === 'en' ? 'zh' : 'en'))}
            title={t.switchLang}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-[12px] font-medium transition-colors cursor-pointer"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-hairline)',
              color: 'var(--ink-secondary)',
            }}
          >
            <Languages className="w-3.5 h-3.5" style={{ color: 'var(--accent)' }} />
            <span>{locale === 'en' ? '中文' : 'EN'}</span>
          </button>

          {/* Theme Toggle */}
          <button
            type="button"
            onClick={() => setDarkMode((v) => !v)}
            title={darkMode ? t.switchToLight : t.switchToDark}
            className="p-2 rounded-lg border transition-colors cursor-pointer"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-hairline)',
              color: 'var(--ink-secondary)',
            }}
          >
            {darkMode ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
          </button>

          <button
            type="button"
            onClick={() => setCompareOpen(true)}
            disabled={runs.length < 2}
            className="hidden sm:inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-[13px] font-medium transition-colors cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-hairline)',
              color: 'var(--ink-primary)',
            }}
          >
            <GitCompareArrows className="w-3.5 h-3.5" style={{ color: 'var(--accent)' }} />
            {t.compare}
          </button>

          <button
            type="button"
            onClick={() => setBuilderOpen(true)}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-[13px] font-semibold transition-opacity hover:opacity-95 cursor-pointer"
            style={{
              backgroundColor: 'var(--accent)',
              color: '#ffffff',
            }}
          >
            <Plus className="w-3.5 h-3.5 stroke-[2.5]" />
            {t.newRun}
          </button>
        </div>
      </header>

      {/* Error / Notice Banner */}
      {errorBanner && (
        <div
          className="px-5 py-2 border-b flex items-center justify-between gap-3 text-[13px] shrink-0"
          style={{
            backgroundColor: 'var(--status-error-bg)',
            borderColor: 'var(--status-error-border)',
            color: 'var(--status-error-fg)',
          }}
          role="alert"
        >
          <div className="flex items-center gap-2 min-w-0">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span className="truncate">{errorBanner}</span>
          </div>
          <button
            type="button"
            onClick={() => setErrorBanner('')}
            className="text-[12px] underline shrink-0 cursor-pointer"
          >
            {t.dismiss}
          </button>
        </div>
      )}

      {/* 3-Pane Workspace */}
      <div className="flex-1 flex min-h-0 overflow-hidden">
        {/* Left Pane: Runs Registry */}
        <RunSidebar
          runs={runs}
          selectedRunId={selectedRun}
          onSelectRun={handleSelectRun}
          collapsed={sidebarCollapsed}
          onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
          onNewExperiment={() => setBuilderOpen(true)}
          locale={locale}
        />

        {/* Center Pane: Main Research Stage */}
        <main className="flex-1 min-w-0 overflow-y-auto p-5 lg:p-6 space-y-5">
          {!snapshot || !run ? (
            <div className="h-full flex flex-col items-center justify-center text-center py-20 px-6">
              <div
                className="w-12 h-12 rounded-2xl border flex items-center justify-center mb-4"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  borderColor: 'var(--border-hairline)',
                  color: 'var(--accent)',
                }}
              >
                <FlaskConical className="w-6 h-6" />
              </div>
              <h2
                className="font-display text-[18px] font-semibold mb-1.5"
                style={{ color: 'var(--ink-primary)' }}
              >
                {t.emptyTitle}
              </h2>
              <p className="text-[13.5px] max-w-md mb-5" style={{ color: 'var(--ink-muted)' }}>
                {t.emptyDesc}
              </p>
              <button
                type="button"
                onClick={() => setBuilderOpen(true)}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl text-[13.5px] font-semibold cursor-pointer"
                style={{ backgroundColor: 'var(--accent)', color: '#fff' }}
              >
                <Plus className="w-4 h-4" />
                {t.configureNew}
              </button>
            </div>
          ) : (
            <>
              {/* Editorial Run Overview Header */}
              <div className="space-y-3">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2 mb-1.5">
                      <span
                        className="text-[11px] font-mono-num uppercase tracking-[0.14em] font-medium"
                        style={{ color: 'var(--ink-muted)' }}
                      >
                        {t.runEyebrow}
                      </span>
                      <span
                        className="text-[11.5px] font-mono-num font-medium px-2 py-0.5 rounded-md border"
                        style={{
                          backgroundColor: 'var(--bg-surface)',
                          borderColor: 'var(--border-hairline)',
                          color: 'var(--ink-secondary)',
                        }}
                      >
                        {run.mode === 'baseline_only' ? t.baselineOnly : run.task}
                      </span>
                    </div>

                    <h2
                      className="font-display text-[22px] sm:text-[24px] font-semibold leading-snug break-words"
                      style={{ color: 'var(--ink-primary)' }}
                    >
                      {run.goal || run.task}
                    </h2>

                    {/* Compact, clean single-line metadata chips (no raw SHA-256 wall!) */}
                    <div className="flex flex-wrap items-center gap-2 mt-2">
                      <span
                        className="text-[12px] font-mono-num px-2 py-0.5 rounded-md border"
                        style={{
                          backgroundColor: 'var(--bg-surface)',
                          borderColor: 'var(--border-hairline)',
                          color: 'var(--ink-secondary)',
                        }}
                      >
                        {run.id}
                      </span>
                      <span
                        className="text-[12px] font-mono-num px-2 py-0.5 rounded-md border"
                        style={{
                          backgroundColor: 'var(--bg-surface)',
                          borderColor: 'var(--border-hairline)',
                          color: 'var(--ink-secondary)',
                        }}
                      >
                        {run.model}
                      </span>
                      {shortProtocol && run.protocol && (
                        <button
                          type="button"
                          onClick={() => copyProtocol(run.protocol!)}
                          title={`${run.protocol} (click to copy)`}
                          className="inline-flex items-center gap-1.5 text-[11.5px] font-mono-num px-2 py-0.5 rounded-md border transition-colors cursor-pointer hover:border-[var(--accent)]"
                          style={{
                            backgroundColor: 'var(--bg-subtle)',
                            borderColor: 'var(--border-hairline)',
                            color: 'var(--ink-muted)',
                          }}
                        >
                          {copiedProtocol ? (
                            <Check className="w-3 h-3" style={{ color: 'var(--accent)' }} />
                          ) : (
                            <Shield className="w-3 h-3" />
                          )}
                          <span>{copiedProtocol ? t.copiedProtocol : shortProtocol}</span>
                        </button>
                      )}
                    </div>
                  </div>
                  <StatusPill status={run.status} locale={locale} />
                </div>

                {/* Live Timing Instrument Strip */}
                <div
                  className="surface-card flex flex-wrap items-center gap-x-5 gap-y-1.5 px-4 py-2.5 rounded-xl text-[12.5px]"
                >
                  <div className="inline-flex items-center gap-1.5">
                    <Clock className="w-3.5 h-3.5" style={{ color: 'var(--ink-muted)' }} />
                    <span style={{ color: 'var(--ink-muted)' }}>{t.localTime}</span>
                    <span className="font-mono-num font-medium" style={{ color: 'var(--ink-primary)' }}>
                      {LOCAL_CLOCK.format(nowSec * 1000)}
                    </span>
                  </div>
                  <div className="inline-flex items-center gap-1.5">
                    <span style={{ color: 'var(--ink-muted)' }}>{t.elapsed}</span>
                    <span className="font-mono-num font-semibold" style={{ color: 'var(--ink-primary)' }}>
                      {runElapsed}
                    </span>
                  </div>
                  {timing?.step && (
                    <div className="inline-flex items-center gap-1.5">
                      <span
                        className="w-1.5 h-1.5 rounded-full dot-running"
                        style={{ backgroundColor: 'var(--status-running-dot)' }}
                      />
                      <span style={{ color: 'var(--status-running-fg)' }}>
                        {Number(timing.step.round_id) === 0
                          ? t.baselineRound
                          : locale === 'en'
                            ? `${t.roundPrefix} ${Number(timing.step.round_id)}`
                            : `${t.roundPrefix} ${Number(timing.step.round_id)} 轮`}{' '}
                        · {stepLabels[timing.step.name] || timing.step.name}
                      </span>
                      <span className="font-mono-num font-semibold" style={{ color: 'var(--status-running-fg)' }}>
                        {formatDuration(nowSec - timing.step.started_at)}
                      </span>
                    </div>
                  )}
                  {timing?.training && (
                    <div className="inline-flex items-center gap-1.5">
                      <span style={{ color: 'var(--ink-muted)' }}>{t.trainingLabel}</span>
                      <span className="font-mono-num font-medium" style={{ color: 'var(--accent)' }}>
                        {typeof timing.training.max_epochs === 'number'
                          ? `${timing.training.completed_epochs}/${timing.training.max_epochs} epoch`
                          : `${timing.training.completed_epochs} epochs`}
                        {typeof timing.training.eta_seconds === 'number'
                          ? ` · ETA ${formatDuration(timing.training.eta_seconds)}`
                          : ''}
                      </span>
                    </div>
                  )}
                </div>
              </div>

              {/* 3-Column KPI Strip */}
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3.5">
                {/* Best Metric Card */}
                <div className="surface-card rounded-2xl p-4">
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-[12px] font-medium" style={{ color: 'var(--ink-muted)' }}>
                      {t.bestMetric} · <span className="font-mono-num">{run.metric}</span>
                    </span>
                    <Gauge className="w-4 h-4" style={{ color: 'var(--accent)' }} />
                  </div>
                  <div className="flex items-baseline gap-2.5 flex-wrap">
                    <span
                      className="text-[24px] font-mono-num font-semibold tracking-tight"
                      style={{ color: 'var(--ink-primary)' }}
                    >
                      {formatMetric(run.champion)}
                    </span>
                    {delta && !delta.neutral && (
                      <span
                        className="text-[11.5px] font-mono-num font-semibold px-1.5 py-0.5 rounded-md"
                        style={{
                          color: delta.positive
                            ? 'var(--status-success-fg)'
                            : 'var(--status-error-fg)',
                          backgroundColor: delta.positive
                            ? 'var(--status-success-bg)'
                            : 'var(--status-error-bg)',
                        }}
                      >
                        {delta.text}
                      </span>
                    )}
                  </div>
                  <div className="text-[12px] font-mono-num mt-1.5" style={{ color: 'var(--ink-muted)' }}>
                    {t.baseline} {formatMetric(run.baseline)}
                  </div>
                </div>

                {/* Model Calls Card */}
                <div className="surface-card rounded-2xl p-4">
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-[12px] font-medium" style={{ color: 'var(--ink-muted)' }}>
                      {t.modelCalls}
                    </span>
                    <Cpu className="w-4 h-4" style={{ color: 'var(--ink-muted)' }} />
                  </div>
                  <div
                    className="text-[24px] font-mono-num font-semibold tracking-tight"
                    style={{ color: 'var(--ink-primary)' }}
                  >
                    {(run.budget?.calls || 0).toLocaleString()}
                  </div>
                  <div className="text-[12px] font-mono-num mt-1.5" style={{ color: 'var(--ink-muted)' }}>
                    {(run.budget?.tokens || 0).toLocaleString()} tokens
                  </div>
                </div>

                {/* Candidate Evaluations Card */}
                <div className="surface-card rounded-2xl p-4">
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-[12px] font-medium" style={{ color: 'var(--ink-muted)' }}>
                      {t.evaluatedCandidates}
                    </span>
                    <FlaskConical className="w-4 h-4" style={{ color: 'var(--ink-muted)' }} />
                  </div>
                  <div
                    className="text-[24px] font-mono-num font-semibold tracking-tight"
                    style={{ color: 'var(--ink-primary)' }}
                  >
                    {evaluatedCount}{' '}
                    <span className="text-[16px] font-normal" style={{ color: 'var(--ink-muted)' }}>
                      / {plannedCount}
                    </span>
                  </div>
                  <div className="text-[12px] font-mono-num mt-1.5" style={{ color: 'var(--ink-muted)' }}>
                    {run.budget?.unknown_cost_calls || 0} {t.unknownCostSuffix}
                  </div>
                </div>
              </div>

              {/* 3-Phase x 13-Step Research Pipeline */}
              <PipelineStage
                phases={snapshot.phases}
                statuses={snapshot.statuses}
                selectedNode={selectedNode}
                onSelectNode={(id) => setSelectedNode(id)}
                rounds={snapshot.rounds}
                currentRound={snapshot.number}
                onSelectRound={(r) => setSelectedRound(r)}
                canStop={['running', 'queued'].includes(run.status)}
                onStop={handleStop}
                stopping={stopping}
                locale={locale}
              />

              {/* Validation Metric Trajectory + Candidate Table */}
              <MetricTrajectory
                trends={snapshot.trends}
                metric={run.metric}
                direction={run.direction}
                baseline={run.baseline}
                champion={run.champion}
                locale={locale}
              />

              {/* Compact-screen Inspector fallback (< xl) */}
              <div
                className="xl:hidden rounded-2xl border overflow-hidden"
                style={{ borderColor: 'var(--border-hairline)' }}
              >
                <StepInspector
                  snapshot={snapshot}
                  activeTab={inspectorTab}
                  onTabChange={setInspectorTab}
                  onPreviewArtifact={handlePreviewArtifact}
                  locale={locale}
                />
              </div>
            </>
          )}
        </main>

        {/* Resizable Drag Handle + Right Pane: Step Inspector */}
        {snapshot && (
          <>
            <div
              className="hidden xl:flex w-1.5 items-center justify-center cursor-col-resize hover:bg-[var(--accent-soft)] transition-colors shrink-0 group"
              onMouseDown={(e) => {
                dragRef.current = {
                  active: true,
                  startX: e.clientX,
                  startW: inspectorWidth,
                }
                document.body.style.cursor = 'col-resize'
                document.body.style.userSelect = 'none'
              }}
              title={t.resizeHint}
            >
              <GripVertical
                className="w-3 h-3 opacity-0 group-hover:opacity-100 transition-opacity"
                style={{ color: 'var(--accent)' }}
              />
            </div>

            <div
              className="hidden xl:block h-full shrink-0"
              style={{ width: `${inspectorWidth}px` }}
            >
              <StepInspector
                snapshot={snapshot}
                activeTab={inspectorTab}
                onTabChange={setInspectorTab}
                onPreviewArtifact={handlePreviewArtifact}
                locale={locale}
              />
            </div>
          </>
        )}
      </div>

      {/* Drawers & Modals */}
      <ExperimentBuilder
        open={builderOpen}
        onClose={() => setBuilderOpen(false)}
        onStarted={(runId) => {
          setSelectedRun(runId)
          setSelectedRound(null)
          setSelectedNode('resolve_scope')
        }}
        locale={locale}
      />

      <CompareModal
        open={compareOpen}
        runs={runs}
        initialA={selectedRun}
        onClose={() => setCompareOpen(false)}
        locale={locale}
      />

      <ArtifactModal
        open={artifactState.open}
        filePath={artifactState.filePath}
        content={artifactState.content}
        partial={artifactState.partial}
        loading={artifactState.loading}
        error={artifactState.error}
        onClose={() => setArtifactState((prev) => ({ ...prev, open: false }))}
        locale={locale}
      />
    </div>
  )
}
