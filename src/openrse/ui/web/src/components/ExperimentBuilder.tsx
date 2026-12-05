import { useEffect, useMemo, useState } from 'react'
import {
  X,
  CheckCircle2,
  AlertCircle,
  Play,
  ShieldCheck,
  Sliders,
  Layers,
  Target,
  ChevronDown,
  ChevronRight,
} from 'lucide-react'
import type { MethodCatalogItem, PreflightResponse, TaskTemplate } from '../types'
import { api } from '../lib/api'
import { DEFAULT_PHASES } from '../lib/constants'
import {
  METHOD_I18N,
  PARAM_LABEL_I18N,
  PHASE_I18N,
  STEP_I18N,
  UI_TEXT,
  type Locale,
} from '../lib/i18n'
import {
  COMPOSABLE_STEPS,
  PARAMETER_FIELDS,
  buildSetupPayload,
  isMethodDisabled,
  selectedLeaves,
} from '../lib/formLogic'

interface ExperimentBuilderProps {
  open: boolean
  onClose: () => void
  onStarted: (runId: string) => void
  locale: Locale
}

type SetupTab = 'task' | 'methods' | 'budget'

function formatMethodName(m: MethodCatalogItem, locale: Locale): string {
  if (m.method_id === 'default') {
    if (locale === 'en') {
      const label =
        m.kind === 'composite'
          ? 'Default Composite'
          : m.step === 'analyze_repository' || m.step === 'implement_and_check'
            ? 'Default · mini_swe'
            : 'Default Method'
      return `${label} / default`
    }
    const zh =
      m.kind === 'composite'
        ? '默认组合'
        : m.step === 'analyze_repository' || m.step === 'implement_and_check'
          ? '默认 · mini 执行'
          : '默认方法'
    return `${zh} / default`
  }
  const map = METHOD_I18N[locale]
  return `${map[m.method_id] || m.method_id} / ${m.method_id}`
}

export function ExperimentBuilder({ open, onClose, onStarted, locale }: ExperimentBuilderProps) {
  const [loading, setLoading] = useState(false)
  const [tasks, setTasks] = useState<TaskTemplate[]>([])
  const [methodCatalog, setMethodCatalog] = useState<MethodCatalogItem[]>([])
  const [activeTab, setActiveTab] = useState<SetupTab>('task')

  const [config, setConfig] = useState('')
  const [goal, setGoal] = useState('')
  const [executor, setExecutor] = useState('local')
  const [definitionText, setDefinitionText] = useState('{}')
  const [researchInputsText, setResearchInputsText] = useState('{}')
  const [methodSelections, setMethodSelections] = useState<Record<string, string | string[]>>({})
  const [harnessOverrides, setHarnessOverrides] = useState<Record<string, string>>({})
  const [fieldValues, setFieldValues] = useState<Record<string, string>>({})
  const [showAdvanced, setShowAdvanced] = useState(false)

  const [preflightResult, setPreflightResult] = useState<PreflightResponse | null>(null)
  const [preflightBusy, setPreflightBusy] = useState(false)
  const [startBusy, setStartBusy] = useState(false)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)

  const t = UI_TEXT[locale]
  const phaseI18n = PHASE_I18N[locale]
  const stepI18n = STEP_I18N[locale]
  const methodI18n = METHOD_I18N[locale]
  const paramI18n = PARAM_LABEL_I18N[locale]

  const selectedTask = useMemo(
    () => tasks.find((tk) => tk.config === config),
    [tasks, config],
  )

  const disabledFields = useMemo(() => {
    const set = new Set<string>()
    if (selectedTask?.backend === 'fake') {
      set.add('model_name')
      set.add('temperature')
      set.add('model_timeout')
    }
    return set
  }, [selectedTask])

  const applyTemplateDefaults = (task: TaskTemplate) => {
    const d = task.defaults
    setConfig(task.config)
    setGoal(d.goal || '')
    setExecutor(d.executor || 'local')
    setDefinitionText(JSON.stringify(d.definition || {}, null, 2))
    setResearchInputsText(JSON.stringify(d.research_inputs || {}, null, 2))
    setMethodSelections(structuredClone(d.methods || {}))
    setHarnessOverrides({ ...(d.harnesses || {}) })
    setFieldValues({
      rounds: String(d.budget.max_rounds ?? ''),
      calls: String(d.budget.max_calls ?? ''),
      round_calls: String(d.budget.max_calls_per_round ?? ''),
      max_cost: d.budget.max_cost == null ? '' : String(d.budget.max_cost),
      wall_time_seconds: String(d.budget.wall_time_seconds ?? ''),
      proposal_count: String(d.proposal_count ?? ''),
      agent_step_limit: String(d.agent_step_limit ?? ''),
      agent_timeout: String(d.agent_timeout ?? ''),
      command_timeout: String(d.command_timeout ?? ''),
      model_name: d.model.model_name ?? '',
      max_tokens: String(d.model.max_tokens ?? ''),
      temperature: d.model.temperature == null ? '' : String(d.model.temperature),
      model_timeout: String(d.model.timeout_seconds ?? ''),
    })
    setPreflightResult(null)
    setErrorMsg(null)
  }

  useEffect(() => {
    if (!open) return
    let cancelled = false
    setLoading(true)
    setErrorMsg(null)
    setActiveTab('task')
    Promise.all([api.tasks(), api.methods()])
      .then(([taskList, catalog]) => {
        if (cancelled) return
        setTasks(taskList)
        setMethodCatalog(catalog)
        if (taskList.length === 0) {
          setErrorMsg('No loadable task templates found in configs/tasks/')
          return
        }
        const preferred = taskList.find((tk) => tk.adapter === 'tiger') || taskList[0]
        applyTemplateDefaults(preferred)
      })
      .catch((err) => {
        if (!cancelled) setErrorMsg(err instanceof Error ? err.message : String(err))
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [open])

  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, onClose])

  if (!open) return null

  const invalidate = () => {
    setPreflightResult(null)
    setErrorMsg(null)
  }

  const getPayload = () =>
    buildSetupPayload({
      config,
      goal,
      executor,
      definitionText,
      researchInputsText,
      methodSelections,
      harnessOverrides,
      methodCatalog,
      tasks,
      fieldValues,
      disabledFields,
    })

  const handlePreflight = async () => {
    setPreflightBusy(true)
    setErrorMsg(null)
    try {
      const checked = await api.preflight(getPayload())
      setPreflightResult(checked)
    } catch (err) {
      setPreflightResult(null)
      setErrorMsg(err instanceof Error ? err.message : String(err))
    } finally {
      setPreflightBusy(false)
    }
  }

  const handleStart = async (e: React.FormEvent) => {
    e.preventDefault()
    setStartBusy(true)
    setErrorMsg(null)
    try {
      const started = await api.start(getPayload())
      onStarted(started.run)
      onClose()
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err))
    } finally {
      setStartBusy(false)
    }
  }

  const tabs: { key: SetupTab; label: string; icon: React.ReactNode }[] = [
    { key: 'task', label: t.tabTask, icon: <Target className="w-3.5 h-3.5" /> },
    { key: 'methods', label: t.tabMethods, icon: <Layers className="w-3.5 h-3.5" /> },
    { key: 'budget', label: t.tabBudget, icon: <Sliders className="w-3.5 h-3.5" /> },
  ]

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-black/40 backdrop-blur-[3px]"
      onClick={onClose}
    >
      <form
        onSubmit={handleStart}
        onClick={(e) => e.stopPropagation()}
        className="modal-surface w-full max-w-[920px] h-full flex flex-col border-l animate-fade-in"
      >
        {/* Top Drawer Header */}
        <div
          className="px-6 py-4 border-b flex items-center justify-between gap-4 shrink-0"
          style={{
            backgroundColor: 'var(--bg-subtle)',
            borderColor: 'var(--border-hairline)',
          }}
        >
          <div>
            <span
              className="text-[11px] font-mono-num uppercase tracking-[0.14em]"
              style={{ color: 'var(--accent)' }}
            >
              {t.builderEyebrow}
            </span>
            <h2
              className="font-display text-[19px] font-semibold tracking-tight"
              style={{ color: 'var(--ink-primary)' }}
            >
              {t.builderTitle}
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-2 rounded-xl border cursor-pointer"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-hairline)',
              color: 'var(--ink-secondary)',
            }}
            aria-label="Close builder"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Step Navigation */}
        <div
          className="px-6 py-2.5 border-b flex items-center gap-2 shrink-0 overflow-x-auto"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderColor: 'var(--border-hairline)',
          }}
        >
          {tabs.map((tabItem) => {
            const active = activeTab === tabItem.key
            return (
              <button
                key={tabItem.key}
                type="button"
                onClick={() => setActiveTab(tabItem.key)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-[13px] font-medium transition-all cursor-pointer whitespace-nowrap border"
                style={{
                  backgroundColor: active ? 'var(--accent-soft)' : 'transparent',
                  borderColor: active ? 'var(--accent-border)' : 'transparent',
                  color: active ? 'var(--accent)' : 'var(--ink-secondary)',
                }}
              >
                {tabItem.icon}
                {tabItem.label}
              </button>
            )
          })}
        </div>

        {/* Scrollable Body */}
        <div className="flex-1 overflow-y-auto p-6 space-y-5">
          {loading ? (
            <div className="py-16 text-center text-[13.5px]" style={{ color: 'var(--ink-muted)' }}>
              {t.loadingCatalog}
            </div>
          ) : (
            <>
              {activeTab === 'task' && (
                <div className="space-y-5">
                  <div>
                    <label
                      className="block text-[12.5px] font-semibold mb-1.5"
                      style={{ color: 'var(--ink-primary)' }}
                    >
                      {t.selectTemplate}
                    </label>
                    <select
                      value={config}
                      onChange={(e) => {
                        const found = tasks.find((tk) => tk.config === e.target.value)
                        if (found) applyTemplateDefaults(found)
                      }}
                      className="w-full px-3.5 py-2.5 rounded-xl border text-[13.5px] outline-none"
                      style={{
                        backgroundColor: 'var(--bg-subtle)',
                        borderColor: 'var(--border-hairline)',
                        color: 'var(--ink-primary)',
                      }}
                    >
                      {tasks.map((tk) => (
                        <option key={tk.config} value={tk.config}>
                          {tk.label} · {tk.metric} ({tk.config})
                        </option>
                      ))}
                    </select>

                    {selectedTask && (
                      <div
                        className="mt-3 p-3.5 rounded-xl border flex flex-wrap items-center justify-between gap-2 text-[12.5px]"
                        style={{
                          backgroundColor: selectedTask.problem
                            ? 'var(--status-running-bg)'
                            : 'var(--accent-soft)',
                          borderColor: selectedTask.problem
                            ? 'var(--status-running-border)'
                            : 'var(--accent-border)',
                          color: selectedTask.problem
                            ? 'var(--status-running-fg)'
                            : 'var(--accent)',
                        }}
                      >
                        <div className="font-mono-num">
                          {selectedTask.label} · {selectedTask.backend} · {selectedTask.metric}
                        </div>
                        <div className="font-medium">
                          {selectedTask.problem ||
                            (selectedTask.prepare_on_run ? t.templateAutoPrepare : t.templateReady)}
                        </div>
                      </div>
                    )}
                  </div>

                  <div>
                    <label
                      className="block text-[12.5px] font-semibold mb-1.5"
                      style={{ color: 'var(--ink-primary)' }}
                    >
                      {t.goalLabel}
                    </label>
                    <textarea
                      value={goal}
                      maxLength={4000}
                      rows={4}
                      onChange={(e) => {
                        setGoal(e.target.value)
                        invalidate()
                      }}
                      placeholder={t.goalPlaceholder}
                      className="w-full px-3.5 py-2.5 rounded-xl border text-[13.5px] leading-relaxed outline-none resize-y"
                      style={{
                        backgroundColor: 'var(--bg-subtle)',
                        borderColor: 'var(--border-hairline)',
                        color: 'var(--ink-primary)',
                      }}
                    />
                  </div>

                  <div>
                    <label
                      className="block text-[12.5px] font-semibold mb-1.5"
                      style={{ color: 'var(--ink-primary)' }}
                    >
                      {t.executorLabel}
                    </label>
                    <div className="grid grid-cols-2 gap-3">
                      {[
                        { value: 'local', title: t.execLocalTitle, desc: t.execLocalDesc },
                        { value: 'docker', title: t.execDockerTitle, desc: t.execDockerDesc },
                      ].map((opt) => {
                        const active = executor === opt.value
                        return (
                          <button
                            key={opt.value}
                            type="button"
                            onClick={() => {
                              setExecutor(opt.value)
                              invalidate()
                            }}
                            className="p-3.5 rounded-xl border text-left transition-all cursor-pointer"
                            style={{
                              backgroundColor: active ? 'var(--accent-soft)' : 'var(--bg-subtle)',
                              borderColor: active ? 'var(--accent)' : 'var(--border-hairline)',
                            }}
                          >
                            <div
                              className="text-[13.5px] font-semibold"
                              style={{ color: active ? 'var(--accent)' : 'var(--ink-primary)' }}
                            >
                              {opt.title}
                            </div>
                            <div className="text-[12px] mt-0.5" style={{ color: 'var(--ink-muted)' }}>
                              {opt.desc}
                            </div>
                          </button>
                        )
                      })}
                    </div>
                  </div>

                  <div
                    className="rounded-xl border overflow-hidden"
                    style={{ borderColor: 'var(--border-hairline)' }}
                  >
                    <button
                      type="button"
                      onClick={() => setShowAdvanced((v) => !v)}
                      className="w-full px-4 py-2.5 flex items-center justify-between text-[13px] font-medium cursor-pointer"
                      style={{
                        backgroundColor: 'var(--bg-subtle)',
                        color: 'var(--ink-secondary)',
                      }}
                    >
                      <span>{t.advancedToggle}</span>
                      {showAdvanced ? (
                        <ChevronDown className="w-4 h-4" />
                      ) : (
                        <ChevronRight className="w-4 h-4" />
                      )}
                    </button>
                    {showAdvanced && (
                      <div
                        className="p-4 space-y-4 border-t"
                        style={{ borderColor: 'var(--border-hairline)' }}
                      >
                        <div>
                          <label className="block text-[12px] font-semibold mb-1" style={{ color: 'var(--ink-muted)' }}>
                            {t.definitionJson}
                          </label>
                          <textarea
                            value={definitionText}
                            rows={7}
                            spellCheck={false}
                            onChange={(e) => {
                              setDefinitionText(e.target.value)
                              invalidate()
                            }}
                            className="w-full px-3 py-2 rounded-xl border font-mono-num text-[12px] outline-none"
                            style={{
                              backgroundColor: 'var(--bg-canvas)',
                              borderColor: 'var(--border-hairline)',
                              color: 'var(--ink-primary)',
                            }}
                          />
                        </div>
                        <div>
                          <label className="block text-[12px] font-semibold mb-1" style={{ color: 'var(--ink-muted)' }}>
                            {t.researchInputsJson}
                          </label>
                          <textarea
                            value={researchInputsText}
                            rows={4}
                            spellCheck={false}
                            onChange={(e) => {
                              setResearchInputsText(e.target.value)
                              invalidate()
                            }}
                            className="w-full px-3 py-2 rounded-xl border font-mono-num text-[12px] outline-none"
                            style={{
                              backgroundColor: 'var(--bg-canvas)',
                              borderColor: 'var(--border-hairline)',
                              color: 'var(--ink-primary)',
                            }}
                          />
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              )}

              {activeTab === 'methods' && (
                <div className="space-y-5">
                  {/* Interactive Mini 13-Node Pipeline Map (unifies visual language with main stage!) */}
                  <div
                    className="rounded-xl border p-3.5 space-y-2.5"
                    style={{
                      backgroundColor: 'var(--bg-subtle)',
                      borderColor: 'var(--border-hairline)',
                    }}
                  >
                    <div className="flex items-center justify-between text-[11.5px]">
                      <span className="font-semibold" style={{ color: 'var(--ink-secondary)' }}>
                        {locale === 'en' ? '13-Step Pipeline Map (click to jump)' : '13 步流水线总览（点击直达配置）'}
                      </span>
                      <span style={{ color: 'var(--ink-muted)' }}>
                        {
                          Object.values(methodSelections).filter(
                            (v) => Array.isArray(v) || (v && v !== 'default'),
                          ).length
                        }{' '}
                        {locale === 'en' ? 'customized' : '项非默认实例'}
                      </span>
                    </div>

                    <div className="flex items-center gap-1 overflow-x-auto pb-0.5">
                      {DEFAULT_PHASES.flatMap((ph) => ph.nodes).map(([sId, fallback], idx) => {
                        const sel = methodSelections[sId]
                        const customized = Array.isArray(sel) || (Boolean(sel) && sel !== 'default')
                        return (
                          <div key={sId} className="flex items-center shrink-0">
                            <button
                              type="button"
                              onClick={() => {
                                document
                                  .getElementById(`builder-step-${sId}`)
                                  ?.scrollIntoView({ behavior: 'smooth', block: 'center' })
                              }}
                              title={`${idx + 1}. ${stepI18n[sId] || fallback}`}
                              className="w-7 h-7 rounded-full border flex items-center justify-center text-[11px] font-mono-num font-bold transition-transform hover:scale-110 cursor-pointer"
                              style={{
                                backgroundColor: customized
                                  ? 'var(--status-success-bg)'
                                  : 'var(--bg-surface-solid)',
                                borderColor: customized
                                  ? 'var(--status-success-border)'
                                  : 'var(--border-strong)',
                                color: customized
                                  ? 'var(--status-success-fg)'
                                  : 'var(--ink-secondary)',
                              }}
                            >
                              {idx + 1}
                            </button>
                            {idx < 12 && (
                              <span
                                className="w-2.5 h-[1.5px]"
                                style={{
                                  backgroundColor:
                                    idx === 4 || idx === 9
                                      ? 'var(--border-strong)'
                                      : 'var(--border-hairline)',
                                }}
                              />
                            )}
                          </div>
                        )
                      })}
                    </div>
                  </div>

                  <p className="text-[12.5px]" style={{ color: 'var(--ink-muted)' }}>
                    {t.methodsIntro}
                  </p>
                  {DEFAULT_PHASES.map((phase, idx) => (
                    <div
                      key={phase.label}
                      className="rounded-xl border overflow-hidden"
                      style={{ borderColor: 'var(--border-hairline)' }}
                    >
                      <div
                        className="px-4 py-2.5 border-b flex items-center justify-between"
                        style={{
                          backgroundColor: 'var(--bg-subtle)',
                          borderColor: 'var(--border-hairline)',
                        }}
                      >
                        <span className="text-[13.5px] font-semibold" style={{ color: 'var(--ink-primary)' }}>
                          {phaseI18n[idx]?.label || phase.label}
                        </span>
                        <span className="text-[11px] font-mono-num" style={{ color: 'var(--ink-muted)' }}>
                          {phase.nodes.length} steps
                        </span>
                      </div>

                      <div className="divide-y" style={{ borderColor: 'var(--border-hairline)' }}>
                        {phase.nodes.map(([stepId, fallbackName]) => {
                          const methods = methodCatalog.filter((m) => m.step === stepId)
                          const current = methodSelections[stepId]
                          const isCustom = Array.isArray(current)
                          const selectVal = isCustom ? '@custom' : current || 'default'
                          const chosenObj = methods.find((m) => m.method_id === selectVal)
                          const leaves = selectedLeaves(stepId, methodSelections, methodCatalog)

                          return (
                            <div
                              key={stepId}
                              id={`builder-step-${stepId}`}
                              className="p-3.5 grid grid-cols-1 md:grid-cols-[190px_1fr] gap-3 items-start scroll-mt-16"
                            >
                              <div>
                                <div className="text-[13.5px] font-semibold" style={{ color: 'var(--ink-primary)' }}>
                                  {stepI18n[stepId] || fallbackName}
                                </div>
                                <code className="text-[11px] font-mono-num" style={{ color: 'var(--ink-muted)' }}>
                                  {stepId}
                                </code>
                              </div>

                              <div className="space-y-2">
                                <select
                                  value={selectVal}
                                  onChange={(e) => {
                                    const val = e.target.value
                                    setMethodSelections((prev) => ({
                                      ...prev,
                                      [stepId]: val === '@custom' ? [] : val,
                                    }))
                                    invalidate()
                                  }}
                                  className="w-full px-3 py-2 rounded-lg border text-[13px] outline-none"
                                  style={{
                                    backgroundColor: 'var(--bg-subtle)',
                                    borderColor: 'var(--border-hairline)',
                                    color: 'var(--ink-primary)',
                                  }}
                                >
                                  {methods.map((m) => (
                                    <option
                                      key={m.method_id}
                                      value={m.method_id}
                                      disabled={isMethodDisabled(m, selectedTask?.adapter, definitionText)}
                                    >
                                      {formatMethodName(m, locale)}
                                      {m.status === 'planned' ? t.plannedSuffix : ''}
                                    </option>
                                  ))}
                                  {COMPOSABLE_STEPS.has(stepId) && (
                                    <option value="@custom">{t.customComposite}</option>
                                  )}
                                </select>

                                {isCustom ? (
                                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 pt-1">
                                    {methods
                                      .filter((m) => m.kind === 'atomic')
                                      .map((m) => {
                                        const disabled = isMethodDisabled(
                                          m,
                                          selectedTask?.adapter,
                                          definitionText,
                                        )
                                        const checked = current.includes(m.method_id)
                                        return (
                                          <label
                                            key={m.method_id}
                                            className={`flex items-start gap-2 p-2 rounded-lg border text-[12.5px] cursor-pointer ${
                                              disabled ? 'opacity-50 cursor-not-allowed' : ''
                                            }`}
                                            style={{
                                              backgroundColor: checked
                                                ? 'var(--accent-soft)'
                                                : 'var(--bg-canvas)',
                                              borderColor: checked
                                                ? 'var(--accent-border)'
                                                : 'var(--border-hairline)',
                                            }}
                                            title={m.description}
                                          >
                                            <input
                                              type="checkbox"
                                              checked={checked}
                                              disabled={disabled}
                                              onChange={(e) => {
                                                const nextChecked = e.target.checked
                                                setMethodSelections((prev) => {
                                                  const arr = Array.isArray(prev[stepId])
                                                    ? [...(prev[stepId] as string[])]
                                                    : []
                                                  const updated = nextChecked
                                                    ? [...arr, m.method_id]
                                                    : arr.filter((id) => id !== m.method_id)
                                                  return { ...prev, [stepId]: updated }
                                                })
                                                invalidate()
                                              }}
                                              className="mt-0.5"
                                            />
                                            <span className="leading-snug">
                                              {formatMethodName(m, locale)}
                                            </span>
                                          </label>
                                        )
                                      })}
                                  </div>
                                ) : (
                                  <p className="text-[12px]" style={{ color: 'var(--ink-muted)' }}>
                                    {chosenObj?.description || t.presetMethodHint}
                                    {chosenObj?.components?.length
                                      ? `${t.includesPrefix}${chosenObj.components
                                          .map((c) => methodI18n[c.method_id] || c.method_id)
                                          .join(locale === 'en' ? ', ' : '、')}`
                                      : ''}
                                  </p>
                                )}

                                {selectedTask?.backend === 'litellm' &&
                                  leaves.some((leaf) => (leaf.harnesses?.length || 0) >= 2) && (
                                    <div className="flex flex-wrap gap-2 pt-1">
                                      {leaves
                                        .filter((leaf) => (leaf.harnesses?.length || 0) >= 2)
                                        .map((leaf) => {
                                          const hKey = `${stepId}.${leaf.method_id}`
                                          const val =
                                            harnessOverrides[hKey] || leaf.default_harness || ''
                                          return (
                                            <label
                                              key={hKey}
                                              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-[12px]"
                                              style={{
                                                backgroundColor: 'var(--bg-canvas)',
                                                borderColor: 'var(--border-hairline)',
                                              }}
                                            >
                                              <span className="font-mono-num" style={{ color: 'var(--ink-muted)' }}>
                                                {leaf.method_id} Harness:
                                              </span>
                                              <select
                                                value={val}
                                                onChange={(e) => {
                                                  setHarnessOverrides((prev) => ({
                                                    ...prev,
                                                    [hKey]: e.target.value,
                                                  }))
                                                  invalidate()
                                                }}
                                                className="bg-transparent font-mono-num font-semibold outline-none"
                                                style={{ color: 'var(--accent)' }}
                                              >
                                                {(leaf.harnesses || []).map((h) => (
                                                  <option key={h} value={h}>
                                                    {h}
                                                  </option>
                                                ))}
                                              </select>
                                            </label>
                                          )
                                        })}
                                    </div>
                                  )}
                              </div>
                            </div>
                          )
                        })}
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {activeTab === 'budget' && (
                <div className="space-y-6">
                  {(
                    [
                      ['budget', t.groupBudget],
                      ['agent', t.groupAgent],
                      ['model', t.groupModel],
                    ] as const
                  ).map(([groupKey, groupTitle]) => (
                    <div
                      key={groupKey}
                      className="rounded-xl border p-4 space-y-3"
                      style={{
                        backgroundColor: 'var(--bg-subtle)',
                        borderColor: 'var(--border-hairline)',
                      }}
                    >
                      <h3 className="text-[13.5px] font-semibold" style={{ color: 'var(--ink-primary)' }}>
                        {groupTitle}
                      </h3>
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
                        {PARAMETER_FIELDS.filter((f) => f.group === groupKey).map((spec) => {
                          const disabled = disabledFields.has(spec.id)
                          return (
                            <label key={spec.id} className="block">
                              <span
                                className="block text-[12px] mb-1"
                                style={{ color: 'var(--ink-secondary)' }}
                              >
                                {paramI18n[spec.id] || spec.label}
                              </span>
                              <input
                                type={spec.type}
                                value={fieldValues[spec.id] ?? ''}
                                min={spec.min}
                                max={spec.max}
                                step={spec.step}
                                required={spec.required}
                                disabled={disabled}
                                placeholder={spec.placeholder}
                                onChange={(e) => {
                                  setFieldValues((prev) => ({
                                    ...prev,
                                    [spec.id]: e.target.value,
                                  }))
                                  invalidate()
                                }}
                                className="w-full px-3 py-2 rounded-lg border text-[13px] font-mono-num outline-none disabled:opacity-50"
                                style={{
                                  backgroundColor: 'var(--bg-surface)',
                                  borderColor: 'var(--border-hairline)',
                                  color: 'var(--ink-primary)',
                                }}
                              />
                            </label>
                          )
                        })}
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {preflightResult && (
                <div
                  className="p-4 rounded-xl border space-y-2 animate-fade-in"
                  style={{
                    backgroundColor: 'var(--status-success-bg)',
                    borderColor: 'var(--status-success-border)',
                  }}
                >
                  <div
                    className="flex items-center gap-2 text-[13px] font-semibold"
                    style={{ color: 'var(--status-success-fg)' }}
                  >
                    <CheckCircle2 className="w-4 h-4" />
                    <span>
                      {t.preflightPass} ·{' '}
                      {preflightResult.schedule.phases
                        .map((p) => `${p.label === 'main' ? t.mainPhase : p.label} ${p.rounds} ${t.roundsUnit}`)
                        .join(' · ')}
                      {preflightResult.schedule.assigned_methods.length > 0
                        ? ` · ${t.assignedPrefix} ${preflightResult.schedule.assigned_methods.length}`
                        : ''}
                    </span>
                  </div>
                  <details className="text-[12px]">
                    <summary className="cursor-pointer" style={{ color: 'var(--status-success-fg)' }}>
                      {t.viewPreflightJson}
                    </summary>
                    <pre
                      className="mt-2 p-3 rounded-lg border font-mono-num text-[11.5px] overflow-auto max-h-60"
                      style={{
                        backgroundColor: 'var(--bg-surface)',
                        borderColor: 'var(--border-hairline)',
                        color: 'var(--ink-secondary)',
                      }}
                    >
                      {JSON.stringify(
                        {
                          definition: preflightResult.definition,
                          schedule: preflightResult.schedule,
                          budget: preflightResult.budget,
                        },
                        null,
                        2,
                      )}
                    </pre>
                  </details>
                </div>
              )}

              {errorMsg && (
                <div
                  className="p-3.5 rounded-xl border flex items-start gap-2 text-[13px]"
                  style={{
                    backgroundColor: 'var(--status-error-bg)',
                    borderColor: 'var(--status-error-border)',
                    color: 'var(--status-error-fg)',
                  }}
                  role="alert"
                >
                  <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                  <span>{errorMsg}</span>
                </div>
              )}
            </>
          )}
        </div>

        {/* Sticky Footer */}
        <div
          className="px-6 py-3.5 border-t flex flex-wrap items-center justify-between gap-3 shrink-0"
          style={{
            backgroundColor: 'var(--bg-subtle)',
            borderColor: 'var(--border-hairline)',
          }}
        >
          <div className="text-[12px]" style={{ color: 'var(--ink-muted)' }}>
            {selectedTask ? (
              <span className="font-mono-num">
                {selectedTask.label} · {fieldValues.rounds || 0} {t.roundsUnit} · max {fieldValues.calls || 0} calls
              </span>
            ) : (
              t.credentialsNote
            )}
          </div>
          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={handlePreflight}
              disabled={preflightBusy || loading}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl border text-[13px] font-medium transition-colors cursor-pointer disabled:opacity-50"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-strong)',
                color: 'var(--ink-primary)',
              }}
            >
              <ShieldCheck className="w-4 h-4" style={{ color: 'var(--accent)' }} />
              {preflightBusy ? t.preflighting : t.preflightBtn}
            </button>
            <button
              type="submit"
              disabled={startBusy || loading}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl text-[13px] font-semibold transition-opacity hover:opacity-90 cursor-pointer disabled:opacity-50"
              style={{
                backgroundColor: 'var(--accent)',
                color: 'var(--accent-fg)',
              }}
            >
              <Play className="w-3.5 h-3.5 fill-current" />
              {startBusy ? t.launching : t.launchBtn}
            </button>
          </div>
        </div>
      </form>
    </div>
  )
}
