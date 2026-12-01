export const STATUS_LABELS: Record<string, string> = {
  running: '运行中',
  queued: '准备中',
  success: '成功',
  completed: '已完成',
  partial: '部分完成',
  failed: '失败',
  interrupted: '已中断',
  stopped: '已停止',
  pending: '等待',
  skipped: '已跳过',
}

export const STEP_LABELS: Record<string, string> = {
  resolve_scope: '确定范围',
  retrieve_knowledge: '获取知识',
  generate_proposals: '生成方案',
  select_proposal: '选择方案',
  build_plan: '制定计划',
  analyze_repository: '分析仓库',
  implement_and_check: '实现与检查',
  run_training: '训练 / 权重复用',
  evaluate: '固定评测',
  analyze_result: '分析结果',
  select_evidence: '选择反馈',
  distill_experience: '整理经验',
  apply_update: '应用更新',
}

export const METHOD_LABELS: Record<string, string> = {
  open: '开放探索',
  constrained: '显式约束',
  paper_retrieval: '论文资料',
  task_diagnostics: '任务诊断',
  historical_experience: '历史经验',
  evidence_reasoning: '证据推理',
  explicit_search: '显式搜索',
  learned_generation: '学习型生成',
  model_estimate: '模型预估',
  probe_screening: '小规模试验筛选',
  feature_plan: '特征改进',
  model_plan: '模型改进',
  training_plan: '训练改进',
  decoding_plan: '解码改进',
  fixed_protocol: '固定协议评测',
  effect_analysis: '效果分析',
  hypothesis_analysis: '假设关联',
  segment_diagnostics: '分群诊断',
  intent_verification: '研究意图验证',
  mechanism_verification: '运行机制验证',
  result_feedback: '推荐结果反馈',
  process_feedback: '研究过程反馈',
  facts_only: '事实状态',
  reflective_summary: '反思经验',
  reusable_methods: '可复用方法',
  context_memory: '上下文经验',
  selection_statistics: '策略统计更新',
  research_tools: '工具更新',
  research_model: '模型更新',
}

export const FIELD_NAMES: Record<string, string> = {
  summary: '结论',
  hypothesis: '研究假设',
  expected_impact: '预期效果',
  verification: '验证方法',
  change_object: '改动对象',
  rationale: '选择依据',
  proposal_id: '方案编号',
  proposals: '候选方案',
  implementation_task: '实现任务',
  changes: '具体改动',
  checks: '验收检查',
  constraints: '任务约束',
  metrics: '评测指标',
  parent_metrics: '父候选指标',
  metric_delta: '指标变化',
  feedback: '研究反馈',
  fact: '观测事实',
  interpretation: '解释',
  recommendation: '后续建议',
  conditions: '适用条件',
  memories: '经验记录',
  insights: '研究洞见',
  evidence: '证据',
  status: '状态',
  error: '错误',
  method: '所用方法',
  id: '实例',
  version: '版本',
  components: '组成实例',
  output: '输出',
  data: '详细内容',
  references: '参考来源',
  files: '源码文件',
  artifacts: '产物',
  before_version: '更新前版本',
  after_version: '更新后版本',
  hypothesis_verdict: '假设判定',
  result: '结果依据',
  process: '过程依据',
  knowledge: '研究依据',
  scope: '探索范围',
  plan: '实验计划',
  values: '观测值',
  details: '详情',
  kind: '类型',
  checks_passed: '执行与评测有效',
  intent_checks: '研究意图观察',
  mechanism_checks: '运行机制观察',
  observation_issues: '研究判据问题',
  probe_evidence: '短试验证据',
  passed: '观察是否通过',
  criterion: '冻结判据',
  candidate_execution: '候选执行参数',
  parent_execution: '父版本执行参数',
}

export const DEFAULT_PHASES: { label: string; short: string; nodes: [string, string][] }[] = [
  {
    label: '01 提议',
    short: 'PROPOSAL',
    nodes: [
      ['resolve_scope', '确定范围'],
      ['retrieve_knowledge', '获取知识'],
      ['generate_proposals', '生成方案'],
      ['select_proposal', '选择方案'],
      ['build_plan', '制定计划'],
    ],
  },
  {
    label: '02 执行',
    short: 'EXECUTION',
    nodes: [
      ['analyze_repository', '分析仓库'],
      ['implement_and_check', '实现与检查'],
      ['run_training', '训练 / 权重复用'],
      ['evaluate', '固定评测'],
      ['analyze_result', '分析结果'],
    ],
  },
  {
    label: '03 自进化',
    short: 'EVOLUTION',
    nodes: [
      ['select_evidence', '选择反馈'],
      ['distill_experience', '整理经验'],
      ['apply_update', '应用更新'],
    ],
  },
]

export function formatMetric(v: unknown, digits = 6): string {
  return typeof v === 'number' && Number.isFinite(v) ? v.toFixed(digits) : '—'
}

export function formatDelta(
  champion: number | null | undefined,
  baseline: number | null | undefined,
  direction: string = 'max',
): { text: string; positive: boolean; neutral: boolean } | null {
  if (
    typeof champion !== 'number' ||
    typeof baseline !== 'number' ||
    !Number.isFinite(champion) ||
    !Number.isFinite(baseline)
  ) {
    return null
  }
  const diff = champion - baseline
  const improved = direction === 'min' ? diff < 0 : diff > 0
  const neutral = Math.abs(diff) < 1e-12
  const sign = diff > 0 ? '+' : ''
  return {
    text: `${sign}${diff.toFixed(6)}`,
    positive: improved,
    neutral,
  }
}

export function formatDuration(seconds: number | null | undefined): string {
  if (typeof seconds !== 'number' || !Number.isFinite(seconds)) return '—'
  const total = Math.floor(Math.max(0, seconds))
  const h = Math.floor(total / 3600)
  const m = Math.floor((total % 3600) / 60)
  const s = total % 60
  return [h, m, s].map((v) => String(v).padStart(2, '0')).join(':')
}

export function formatHumanDuration(seconds: number | null | undefined): string {
  if (typeof seconds !== 'number' || !Number.isFinite(seconds)) return '—'
  const abs = Math.max(0, seconds)
  if (abs < 1) return `${Math.round(abs * 1000)}ms`
  if (abs < 60) return `${abs.toFixed(abs < 10 ? 2 : 1)}s`
  const total = Math.floor(abs)
  const h = Math.floor(total / 3600)
  const m = Math.floor((total % 3600) / 60)
  const s = total % 60
  if (h > 0) return `${h}h ${String(m).padStart(2, '0')}m ${String(s).padStart(2, '0')}s`
  return `${m}m ${String(s).padStart(2, '0')}s`
}

export function isTimestampField(key: string | undefined, value: number): boolean {
  if (!Number.isFinite(value)) return false
  // Epoch seconds roughly between 2017 and 2100, or epoch milliseconds
  const looksLikeEpochSec = value >= 1_500_000_000 && value <= 4_100_000_000
  const looksLikeEpochMs = value >= 1_500_000_000_000 && value <= 4_100_000_000_000
  if (!looksLikeEpochSec && !looksLikeEpochMs) return false
  if (!key) return true
  const k = key.toLowerCase()
  return (
    k === 'timestamp' ||
    k === 'ts' ||
    k === 'time' ||
    k.endsWith('_at') ||
    k.endsWith('_ts') ||
    k.endsWith('_timestamp') ||
    k.endsWith('_time')
  )
}

export function formatTimestamp(value: number): string {
  const ms = value > 1e12 ? value : value * 1000
  const d = new Date(ms)
  if (Number.isNaN(d.getTime())) return String(value)
  const pad = (n: number) => String(n).padStart(2, '0')
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`
}

export function isDurationField(key: string | undefined): boolean {
  if (!key) return false
  const k = key.toLowerCase()
  return (
    k === 'elapsed' ||
    k === 'duration' ||
    k === 'latency' ||
    k.endsWith('_seconds') ||
    k.endsWith('_sec') ||
    k.endsWith('_elapsed') ||
    k.endsWith('_duration') ||
    k === 'wall_time' ||
    k === 'timeout'
  )
}

export function isCostField(key: string | undefined): boolean {
  if (!key) return false
  const k = key.toLowerCase()
  return k === 'cost' || k === 'max_cost' || k.endsWith('_cost') || k.endsWith('_usd')
}

export function formatSmartNumber(value: number, fieldKey?: string): { text: string; title?: string } {
  if (!Number.isFinite(value)) return { text: '—' }
  if (isTimestampField(fieldKey, value)) {
    return { text: formatTimestamp(value), title: `Unix: ${value}` }
  }
  if (isDurationField(fieldKey)) {
    return { text: formatHumanDuration(value), title: `${value}s` }
  }
  if (isCostField(fieldKey)) {
    return { text: `$${value.toFixed(4)}`, title: `${value} USD` }
  }
  if (Number.isInteger(value)) {
    return { text: value.toLocaleString() }
  }
  return { text: formatMetric(value) }
}
