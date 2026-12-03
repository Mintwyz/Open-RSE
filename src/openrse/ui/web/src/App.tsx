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
  DEFAULT_PHASES,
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
  const [initialLoading, setInitialLoading] = useState(true)
  const [snapshot, setSnapshot] = useState<WorkflowSnapshot | null>(null)
  const [errorBanner, setErrorBanner] = useState<string>('')
  const [nowSec, setNowSec] = useState<number>(() => Date.now() / 1000)

  const [sidebarCollapsed, setSidebarCollapsed] = useState(false)
  const [inspectorCollapsed, setInspectorCollapsed] = useState(false)
  const [inspectorWidth, setInspectorWidth] = useState(344)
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

  const [isDraggingInspector, setIsDraggingInspector] = useState(false)
  const [fetchingWorkflow, setFetchingWorkflow] = useState(false)

  const runsBusyRef = useRef(false)
  const wfReqIdRef = useRef(0)
  const wfBusyRef = useRef(false)
  const wfAbortRef = useRef<AbortController | null>(null)
  const wfCacheRef = useRef<Map<string, WorkflowSnapshot>>(new Map())
  const dragRef = useRef<{ active: boolean; startX: number; startW: number }>({
    active: false,
    startX: 0,
    startW: 344,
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

  // Keyboard Left/Right arrow navigation across the 13 pipeline nodes
  useEffect(() => {
    const orderedNodes = (snapshot?.phases?.length ? snapshot.phases : DEFAULT_PHASES).flatMap(
      (p) => p.nodes.map(([id]) => id),
    )
    const onKeyDown = (e: KeyboardEvent) => {
      if (builderOpen || compareOpen || artifactState.open) return
      const tag = (e.target as HTMLElement | null)?.tagName
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return
      const idx = orderedNodes.indexOf(selectedNode)
      if (idx === -1) return
      const nextIdx =
        e.key === 'ArrowRight'
          ? (idx + 1) % orderedNodes.length
          : (idx - 1 + orderedNodes.length) % orderedNodes.length
      e.preventDefault()
      setSelectedNode(orderedNodes[nextIdx])
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [snapshot, selectedNode, builderOpen, compareOpen, artifactState.open])

  useEffect(() => {
    const onMove = (e: MouseEvent) => {
      if (!dragRef.current.active) return
      const dx = dragRef.current.startX - e.clientX
      const next = Math.min(720, Math.max(300, dragRef.current.startW + dx))
      setInspectorWidth(next)
    }
    const onUp = () => {
      if (dragRef.current.active) {
        dragRef.current.active = false
        setIsDraggingInspector(false)
        document.body.style.cursor = ''
        document.body.style.userSelect = ''
      }
    }
    window.addEventListener('mousemove', onMove)
    window.addEventListener('mouseup', onUp)
    return () => {
      window.removeEventListener('mousemove', onMove)
      window.removeEventListener('mouseup', onUp)
    }
  }, [])

  // Independent lightweight runs list polling (never blocks round/node switches!)
  const refreshRuns = useCallback(async () => {
    if (runsBusyRef.current) return
    runsBusyRef.current = true
    try {
      const runList = await api.runs()
      setRuns(runList)
      setSelectedRun((prev) => prev || runList[0]?.id || '')
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err))
    } finally {
      runsBusyRef.current = false
      setInitialLoading(false)
    }
  }, [])

  useEffect(() => {
    refreshRuns()
    const id = window.setInterval(refreshRuns, 5000)
    return () => window.clearInterval(id)
  }, [refreshRuns])

  // Fast, abortable, SWR-cached workflow fetcher for instant round & node switching
  const fetchWorkflow = useCallback(
    async (
      targetRun: string,
      targetNode: string,
      targetRound: number | null,
      options?: { silent?: boolean },
    ) => {
      if (!targetRun) {
        setSnapshot(null)
        return
      }
      // A live poll must not supersede an unfinished foreground or polling request.
      if (options?.silent && wfBusyRef.current) return
      const cacheKey = `${targetRun}|${targetRound ?? 'latest'}|${targetNode}`
      const cached = wfCacheRef.current.get(cacheKey)
      if (cached && !options?.silent) {
        setSnapshot(cached)
      }

      if (!options?.silent) {
        wfAbortRef.current?.abort()
        wfAbortRef.current = new AbortController()
      }
      const reqId = ++wfReqIdRef.current
      wfBusyRef.current = true
      if (!cached && !options?.silent) {
        setFetchingWorkflow(true)
      }

      try {
        const wf = await api.workflow(
          targetRun,
          targetNode,
          targetRound,
          options?.silent ? undefined : wfAbortRef.current?.signal,
        )
        // Store under both requested key and resolved round number key
        wfCacheRef.current.set(cacheKey, wf)
        wfCacheRef.current.set(`${targetRun}|${wf.number}|${targetNode}`, wf)
        if (wfCacheRef.current.size > 120) {
          const firstKey = wfCacheRef.current.keys().next().value
          if (firstKey) wfCacheRef.current.delete(firstKey)
        }
        if (reqId === wfReqIdRef.current) {
          setSnapshot(wf)
          setErrorBanner('')
        }
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return
        if (reqId === wfReqIdRef.current) {
          setErrorBanner(err instanceof Error ? err.message : String(err))
        }
      } finally {
        if (reqId === wfReqIdRef.current) {
          wfBusyRef.current = false
          setFetchingWorkflow(false)
        }
      }
    },
    [],
  )

  // Immediate fetch when run, round, or node changes
  useEffect(() => {
    fetchWorkflow(selectedRun, selectedNode, selectedRound)
  }, [selectedRun, selectedNode, selectedRound, fetchWorkflow])

  // Background live poll for the currently viewed workflow (every 3s, silent)
  useEffect(() => {
    if (!selectedRun) return
    const id = window.setInterval(() => {
      fetchWorkflow(selectedRun, selectedNode, selectedRound, { silent: true })
    }, 3000)
    return () => window.clearInterval(id)
  }, [selectedRun, selectedNode, selectedRound, fetchWorkflow])

  // Idle prefetch of sibling rounds for the active run so Base/R1/R2 switches are 0ms!
  useEffect(() => {
    if (!snapshot || !selectedRun) return
    const missingRounds = snapshot.rounds.filter(
      (r) => r !== snapshot.number && !wfCacheRef.current.has(`${selectedRun}|${r}|${selectedNode}`),
    )
    if (missingRounds.length === 0) return
    let cancelled = false
    const timer = window.setTimeout(async () => {
      for (const r of missingRounds) {
        if (cancelled) break
        try {
          const wf = await api.workflow(selectedRun, selectedNode, r)
          if (!cancelled) {
            wfCacheRef.current.set(`${selectedRun}|${r}|${selectedNode}`, wf)
          }
        } catch {
          // ignore background prefetch errors
        }
      }
    }, 120)
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [selectedRun, selectedNode, snapshot?.rounds?.join(','), snapshot?.number])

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
      await Promise.all([
        refreshRuns(),
        fetchWorkflow(selectedRun, selectedNode, selectedRound, { silent: true }),
      ])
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
      {/* Frosted Translucent Top Instrument Bar */}
      <header
        className="glass-bar h-14 px-4 sm:px-5 border-b flex items-center justify-between gap-3 shrink-0 z-20"
        style={{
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
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-[13px] font-semibold transition-opacity hover:opacity-90 cursor-pointer"
            style={{
              backgroundColor: 'var(--accent)',
              color: 'var(--accent-fg)',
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

        {/* Center Pane: Main Research Stage (centered architectural max-width prevents giant bloat when sidebars collapse) */}
        <main className="flex-1 min-w-0 overflow-y-auto p-5 lg:p-6 relative">
          {fetchingWorkflow && (
            <div
              className="fixed top-14 left-0 right-0 h-[2px] z-30 pointer-events-none animate-pulse"
              style={{ backgroundColor: 'var(--accent)', opacity: 0.45 }}
            />
          )}
          <div className="max-w-[1220px] mx-auto w-full space-y-5">
          {initialLoading && !snapshot ? (
            <div className="space-y-4 animate-pulse pt-2">
              <div className="h-7 w-2/3 rounded-lg" style={{ backgroundColor: 'var(--bg-hover)' }} />
              <div className="surface-card h-12 rounded-xl" />
              <div className="surface-card h-[340px] rounded-2xl" />
              <div className="surface-card h-[180px] rounded-2xl" />
            </div>
          ) : !snapshot || !run ? (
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
                style={{ backgroundColor: 'var(--accent)', color: 'var(--accent-fg)' }}
              >
                <Plus className="w-4 h-4" />
                {t.configureNew}
              </button>
            </div>
          ) : (
            <>
              {/* Minimal Run Header + Unified Instrument Strip */}
              <div className="space-y-2.5">
                <div className="flex items-start justify-between gap-3">
                  <div className="min-w-0 flex-1">
                    <h2
                      className="font-display text-[19px] sm:text-[20px] font-semibold leading-snug truncate"
                      style={{ color: 'var(--ink-primary)' }}
                      title={run.goal || run.task}
                    >
                      {run.goal || run.task}
                    </h2>

                    <div
                      className="flex flex-wrap items-center gap-x-2 gap-y-1 mt-1 text-[12px] font-mono-num"
                      style={{ color: 'var(--ink-muted)' }}
                    >
                      <span style={{ color: 'var(--accent)', fontWeight: 600 }}>
                        {run.mode === 'baseline_only' ? t.baselineOnly : run.task}
                      </span>
                      <span>·</span>
                      <span title={run.model}>{run.model.replace(/^[^/]+\//, '')}</span>
                      <span>·</span>
                      <span className="truncate max-w-[200px]" title={run.id}>
                        {run.id}
                      </span>
                      {run.protocol && (
                        <button
                          type="button"
                          onClick={() => copyProtocol(run.protocol!)}
                          title={`${shortProtocol || run.protocol} (click to copy full protocol)`}
                          className="inline-flex items-center gap-1 ml-0.5 text-[11px] hover:text-[var(--accent)] transition-colors cursor-pointer"
                          style={{ color: copiedProtocol ? 'var(--accent)' : 'var(--ink-muted)' }}
                        >
                          {copiedProtocol ? (
                            <Check className="w-3 h-3" />
                          ) : (
                            <Shield className="w-3 h-3" />
                          )}
                          {copiedProtocol && <span>{t.copied}</span>}
                        </button>
                      )}
                    </div>
                  </div>
                  <StatusPill status={run.status} locale={locale} />
                </div>

                {/* Single Unified Slim KPI + Timing Instrument Bar */}
                <div className="surface-card rounded-xl px-4 py-2.5 flex flex-wrap items-center justify-between gap-x-6 gap-y-2">
                  {/* Primary Metric */}
                  <div className="flex items-center gap-2.5">
                    <Gauge className="w-4 h-4 shrink-0" style={{ color: 'var(--accent)' }} />
                    <div className="flex items-baseline gap-2">
                      <span className="text-[11.5px]" style={{ color: 'var(--ink-muted)' }}>
                        {run.metric}
                      </span>
                      <span
                        className="text-[18px] font-mono-num font-bold tracking-tight"
                        style={{ color: 'var(--ink-primary)' }}
                      >
                        {formatMetric(run.champion)}
                      </span>
                      {delta && !delta.neutral && (
                        <span
                          className="text-[11px] font-mono-num font-semibold px-1.5 py-0.5 rounded-md"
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
                      <span className="text-[11.5px] font-mono-num" style={{ color: 'var(--ink-muted)' }}>
                        ({t.baseline} {formatMetric(run.baseline, 4)})
                      </span>
                    </div>
                  </div>

                  {/* Secondary compact telemetry */}
                  <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[12px] font-mono-num">
                    <span className="inline-flex items-center gap-1.5" title={`${(run.budget?.tokens || 0).toLocaleString()} tokens`}>
                      <Cpu className="w-3.5 h-3.5" style={{ color: 'var(--ink-muted)' }} />
                      <strong style={{ color: 'var(--ink-primary)' }}>{(run.budget?.calls || 0).toLocaleString()}</strong>
                      <span className="font-sans text-[11.5px]" style={{ color: 'var(--ink-muted)' }}>
                        {locale === 'en' ? 'calls' : '次调用'}
                      </span>
                    </span>

                    <span className="inline-flex items-center gap-1.5">
                      <FlaskConical className="w-3.5 h-3.5" style={{ color: 'var(--ink-muted)' }} />
                      <strong style={{ color: 'var(--ink-primary)' }}>{evaluatedCount}/{plannedCount}</strong>
                      <span className="font-sans text-[11.5px]" style={{ color: 'var(--ink-muted)' }}>
                        {locale === 'en' ? 'evals' : '评测'}
                      </span>
                    </span>

                    <span className="inline-flex items-center gap-1.5" title={`${t.localTime} ${LOCAL_CLOCK.format(nowSec * 1000)}`}>
                      <Clock className="w-3.5 h-3.5" style={{ color: 'var(--ink-muted)' }} />
                      <strong style={{ color: 'var(--ink-primary)' }}>{runElapsed}</strong>
                    </span>

                    {timing?.step && (
                      <span
                        className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[11px]"
                        style={{
                          backgroundColor: 'var(--status-running-bg)',
                          color: 'var(--status-running-fg)',
                        }}
                      >
                        <span
                          className="w-1.5 h-1.5 rounded-full dot-running"
                          style={{ backgroundColor: 'var(--status-running-dot)' }}
                        />
                        {stepLabels[timing.step.name] || timing.step.name} ·{' '}
                        {formatDuration(nowSec - timing.step.started_at)}
                      </span>
                    )}

                    {timing?.training && (
                      <span className="text-[11.5px]" style={{ color: 'var(--accent)' }}>
                        {typeof timing.training.max_epochs === 'number'
                          ? `${timing.training.completed_epochs}/${timing.training.max_epochs} ep`
                          : `${timing.training.completed_epochs} ep`}
                      </span>
                    )}
                  </div>
                </div>
              </div>

              {/* HERO: 3-Phase x 13-Step Luminous Constellation Chain */}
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
                darkMode={darkMode}
                trends={snapshot.trends}
                metric={run.metric}
                direction={run.direction}
                baseline={run.baseline}
                champion={run.champion}
              />

              {/* Validation Metric Trajectory + Candidate Table (click points to jump rounds!) */}
              <MetricTrajectory
                trends={snapshot.trends}
                metric={run.metric}
                direction={run.direction}
                baseline={run.baseline}
                champion={run.champion}
                currentRound={snapshot.number}
                onSelectRound={(r) => setSelectedRound(r)}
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
          </div>
        </main>

        {/* Resizable Drag Handle + Collapsible Right Pane: Step Inspector */}
        {snapshot && (
          <>
            {!inspectorCollapsed && (
              <div
                className="hidden xl:flex w-1.5 items-center justify-center cursor-col-resize hover:bg-[var(--accent-soft)] transition-colors shrink-0 group"
                style={{
                  backgroundColor: isDraggingInspector ? 'var(--accent-soft)' : undefined,
                }}
                onMouseDown={(e) => {
                  dragRef.current = {
                    active: true,
                    startX: e.clientX,
                    startW: inspectorWidth,
                  }
                  setIsDraggingInspector(true)
                  document.body.style.cursor = 'col-resize'
                  document.body.style.userSelect = 'none'
                }}
                onDoubleClick={() => setInspectorWidth(344)}
                title={`${t.resizeHint} · ${locale === 'en' ? 'Double-click to reset' : '双击恢复默认宽度'}`}
              >
                <GripVertical
                  className={`w-3 h-3 transition-opacity ${
                    isDraggingInspector ? 'opacity-100' : 'opacity-0 group-hover:opacity-100'
                  }`}
                  style={{ color: 'var(--accent)' }}
                />
              </div>
            )}

            <div
              className={`hidden xl:block h-full shrink-0 ${
                isDraggingInspector ? '' : 'transition-[width] duration-200'
              }`}
              style={{ width: inspectorCollapsed ? '48px' : `${inspectorWidth}px` }}
            >
              <StepInspector
                snapshot={snapshot}
                activeTab={inspectorTab}
                onTabChange={setInspectorTab}
                onPreviewArtifact={handlePreviewArtifact}
                locale={locale}
                collapsed={inspectorCollapsed}
                onToggleCollapse={() => setInspectorCollapsed((c) => !c)}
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
          refreshRuns()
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
