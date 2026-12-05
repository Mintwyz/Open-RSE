import { useMemo, useState } from 'react'
import {
  FileText,
  Code2,
  Copy,
  Check,
  CheckCircle2,
  XCircle,
  ChevronDown,
  ChevronRight,
  Activity,
  Clock,
  Search,
  Sparkles,
  PanelRightClose,
  PanelRightOpen,
  Award,
  ArrowRight,
} from 'lucide-react'
import type { WorkflowEvent, WorkflowSnapshot } from '../types'
import {
  formatHumanDuration,
  formatSmartNumber,
  formatTimestamp,
} from '../lib/constants'
import {
  FIELD_I18N,
  METHOD_I18N,
  STATUS_I18N,
  STEP_I18N,
  UI_TEXT,
  formatProtocolShort,
  type Locale,
} from '../lib/i18n'
import { StatusPill } from './StatusPill'

type InspectorTab = 'output' | 'input' | 'events' | 'checkpoint' | 'artifacts'
type ArtifactFilter = 'all' | 'logs' | 'code' | 'data'

interface StepInspectorProps {
  snapshot: WorkflowSnapshot
  activeTab: InspectorTab
  onTabChange: (tab: InspectorTab) => void
  onPreviewArtifact: (path: string) => void
  locale: Locale
  collapsed?: boolean
  onToggleCollapse?: () => void
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v)
}

function isEmptyValue(v: unknown): boolean {
  if (v === null || v === undefined || v === '') return true
  if (Array.isArray(v)) return v.length === 0
  if (isPlainObject(v)) return Object.values(v).every(isEmptyValue)
  return false
}

function humanizeKey(key: string, locale: Locale): string {
  const dict = FIELD_I18N[locale]
  if (dict[key]) return dict[key]
  return key
    .replace(/[_-]+/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase())
}

function humanizeToken(raw: string): string {
  return raw
    .replace(/[_-]+/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase())
}

function isHexOrProtocolString(value: string, fieldKey?: string): boolean {
  if (fieldKey && /protocol|sha256|digest|hash/i.test(fieldKey) && value.length > 40) {
    return true
  }
  return value.length > 72 && /[0-9a-f]{32,}/i.test(value)
}

function countItems(v: unknown): number | null {
  if (Array.isArray(v)) return v.length
  if (isPlainObject(v)) return Object.keys(v).filter((k) => !isEmptyValue(v[k])).length
  return null
}

/**
 * Editorial inline text block with clean truncation
 */
function ProseText({ text, limit = 300, locale }: { text: string; limit?: number; locale: Locale }) {
  const [expanded, setExpanded] = useState(false)
  const t = UI_TEXT[locale]
  if (text.length <= limit) {
    return (
      <p
        className="text-[13px] leading-[1.65] whitespace-pre-wrap break-words"
        style={{ color: 'var(--ink-primary)' }}
      >
        {text}
      </p>
    )
  }
  return (
    <div>
      <p
        className="text-[13px] leading-[1.65] whitespace-pre-wrap break-words"
        style={{ color: 'var(--ink-primary)' }}
      >
        {expanded ? text : `${text.slice(0, limit).trimEnd()}…`}
      </p>
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        className="mt-1 text-[11.5px] font-medium cursor-pointer hover:underline"
        style={{ color: 'var(--accent)' }}
      >
        {expanded ? t.collapseText : t.expandText(text.length)}
      </button>
    </div>
  )
}

/**
 * Compact disclosure drawer (no heavy outer box-inside-box borders)
 */
function InlineDisclosure({
  label,
  badge,
  defaultOpen = false,
  children,
}: {
  label: string
  badge?: string | number | null
  defaultOpen?: boolean
  children: React.ReactNode
}) {
  const [open, setOpen] = useState(defaultOpen)
  return (
    <div>
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="inline-flex items-center gap-1.5 text-[12px] font-medium py-1 px-2 -ml-2 rounded-md transition-colors cursor-pointer hover:bg-black/[0.04] dark:hover:bg-white/[0.05]"
        style={{ color: open ? 'var(--accent)' : 'var(--ink-secondary)' }}
      >
        {open ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
        <span>{label}</span>
        {badge !== undefined && badge !== null && (
          <span
            className="text-[10.5px] font-mono-num px-1.5 py-0.2 rounded-full"
            style={{
              backgroundColor: 'var(--bg-hover)',
              color: 'var(--ink-muted)',
            }}
          >
            {badge}
          </span>
        )}
      </button>
      {open && (
        <div
          className="mt-2 pl-3 border-l space-y-2.5 animate-fade-in"
          style={{ borderColor: 'var(--border-strong)' }}
        >
          {children}
        </div>
      )}
    </div>
  )
}

/**
 * Verification check list (Intent / Mechanism checks)
 */
function CheckMatrix({ items, locale }: { items: unknown[]; locale: Locale }) {
  const t = UI_TEXT[locale]
  return (
    <div className="divide-y" style={{ borderColor: 'var(--border-hairline)' }}>
      {items.map((item, idx) => {
        if (!isPlainObject(item)) {
          return (
            <div key={idx} className="py-2">
              <EditorialValue value={item} depth={2} locale={locale} />
            </div>
          )
        }
        const passed = item.passed === true || item.status === 'passed' || item.status === 'success'
        const failed = item.passed === false || item.status === 'failed'
        const title = String(
          item.name || item.check_id || item.id || item.criterion || `${t.checkPrefix} #${idx + 1}`,
        )
        const detail = item.summary || item.reason || item.details || item.message
        return (
          <div key={idx} className="py-2.5 first:pt-0 last:pb-0 flex items-start gap-2.5">
            {passed ? (
              <CheckCircle2
                className="w-4 h-4 shrink-0 mt-0.5"
                style={{ color: 'var(--status-success-fg)' }}
              />
            ) : failed ? (
              <XCircle
                className="w-4 h-4 shrink-0 mt-0.5"
                style={{ color: 'var(--status-error-fg)' }}
              />
            ) : (
              <Activity className="w-4 h-4 shrink-0 mt-0.5" style={{ color: 'var(--ink-muted)' }} />
            )}
            <div className="min-w-0 flex-1">
              <div className="text-[13px] font-medium" style={{ color: 'var(--ink-primary)' }}>
                {title}
              </div>
              {detail != null && (
                <div
                  className="text-[12.5px] mt-0.5 whitespace-pre-wrap break-words"
                  style={{ color: 'var(--ink-secondary)' }}
                >
                  {typeof detail === 'string' ? detail : JSON.stringify(detail, null, 2)}
                </div>
              )}
            </div>
          </div>
        )
      })}
    </div>
  )
}

/**
 * Smart Record Item: promotes kind/id as badge, leads with summary/hypothesis prose,
 * and tucks nested evidence/values into clean inline disclosures at the bottom.
 */
function SmartRecordItem({
  obj,
  index,
  depth,
  locale,
}: {
  obj: Record<string, unknown>
  index: number
  depth: number
  locale: Locale
}) {
  const t = UI_TEXT[locale]
  const primaryTitle =
    (typeof obj.proposal_id === 'string' && obj.proposal_id) ||
    (typeof obj.memory_id === 'string' && obj.memory_id) ||
    (typeof obj.title === 'string' && obj.title) ||
    (typeof obj.target === 'string' && humanizeToken(obj.target)) ||
    (typeof obj.kind === 'string' && humanizeToken(obj.kind)) ||
    (typeof obj.id === 'string' && obj.id) ||
    (typeof obj.name === 'string' && obj.name) ||
    `${t.recordPrefix} ${index + 1}`

  const secondaryTag =
    typeof obj.kind === 'string' && humanizeToken(obj.kind) !== primaryTitle
      ? humanizeToken(obj.kind)
      : typeof obj.change_object === 'string'
        ? obj.change_object
        : typeof obj.version === 'string' || typeof obj.version === 'number'
          ? `v${obj.version}`
          : null

  // Headline prose keys shown prominently first
  const proseKeys = [
    'summary',
    'hypothesis',
    'fact',
    'excerpt',
    'implementation_task',
    'rationale',
    'interpretation',
    'recommendation',
    'expected_impact',
  ]
  const skipInBody = new Set([
    'proposal_id',
    'memory_id',
    'title',
    'kind',
    'status',
    'id',
    'name',
    'target',
  ])

  const shownProse: [string, string][] = []
  for (const pk of proseKeys) {
    const val = obj[pk]
    if (typeof val === 'string' && val.trim().length > 0) {
      shownProse.push([pk, val.trim()])
      skipInBody.add(pk)
    }
  }

  const scalarExtras: [string, unknown][] = []
  const nestedExtras: [string, unknown][] = []

  for (const [k, v] of Object.entries(obj)) {
    if (skipInBody.has(k) || isEmptyValue(v)) continue
    if (typeof v === 'object' && v !== null) {
      nestedExtras.push([k, v])
    } else {
      scalarExtras.push([k, v])
    }
  }

  return (
    <div className="py-3 first:pt-0 last:pb-0 space-y-2">
      {/* Item Header */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <span
            className="text-[12px] font-semibold tracking-tight"
            style={{ color: 'var(--accent)' }}
          >
            {primaryTitle}
          </span>
          {secondaryTag && (
            <span
              className="text-[11px] font-mono-num px-1.5 py-0.2 rounded border truncate max-w-[180px]"
              style={{
                backgroundColor: 'var(--bg-subtle)',
                borderColor: 'var(--border-hairline)',
                color: 'var(--ink-muted)',
              }}
            >
              {secondaryTag}
            </span>
          )}
        </div>
        {typeof obj.status === 'string' && (
          <StatusPill status={obj.status} locale={locale} compact />
        )}
      </div>

      {/* Headline Prose */}
      {shownProse.map(([k, text], idx) => (
        <div key={k} className="space-y-0.5">
          {shownProse.length > 1 && idx > 0 && (
            <div
              className="text-[11px] font-semibold uppercase tracking-wider"
              style={{ color: 'var(--ink-muted)' }}
            >
              {humanizeKey(k, locale)}
            </div>
          )}
          <ProseText text={text} limit={260} locale={locale} />
        </div>
      ))}

      {/* Compact inline scalar key-values */}
      {scalarExtras.length > 0 && (
        <div className="grid grid-cols-1 gap-1 pt-0.5">
          {scalarExtras.map(([k, v]) => (
            <div key={k} className="flex items-baseline justify-between gap-3 text-[12px]">
              <span className="shrink-0" style={{ color: 'var(--ink-muted)' }}>
                {humanizeKey(k, locale)}
              </span>
              <span className="text-right min-w-0 break-words">
                <EditorialScalar value={v} fieldKey={k} locale={locale} />
              </span>
            </div>
          ))}
        </div>
      )}

      {/* Tucked nested disclosures (Evidence, Values, Details, etc.) */}
      {nestedExtras.length > 0 && (
        <div className="pt-0.5 space-y-1">
          {nestedExtras.map(([k, v]) => (
            <InlineDisclosure
              key={k}
              label={humanizeKey(k, locale)}
              badge={countItems(v)}
              defaultOpen={false}
            >
              <EditorialValue value={v} depth={depth + 1} fieldKey={k} locale={locale} />
            </InlineDisclosure>
          ))}
        </div>
      )}
    </div>
  )
}

function EditorialScalar({
  value,
  fieldKey,
  locale,
}: {
  value: unknown
  fieldKey?: string
  locale: Locale
}) {
  const t = UI_TEXT[locale]
  const statusLabels = STATUS_I18N[locale]

  if (typeof value === 'boolean') {
    return (
      <span
        className="inline-flex items-center text-[11.5px] font-medium px-1.5 py-0.2 rounded"
        style={{
          backgroundColor: value ? 'var(--status-success-bg)' : 'var(--status-error-bg)',
          color: value ? 'var(--status-success-fg)' : 'var(--status-error-fg)',
        }}
      >
        {value ? t.trueLabel : t.falseLabel}
      </span>
    )
  }

  if (typeof value === 'number') {
    const formatted = formatSmartNumber(value, fieldKey)
    return (
      <span
        className="font-mono-num text-[12.5px] font-semibold"
        style={{ color: 'var(--ink-primary)' }}
        title={formatted.title}
      >
        {formatted.text}
      </span>
    )
  }

  if (typeof value === 'string') {
    if (value in statusLabels) {
      return <StatusPill status={value} locale={locale} compact />
    }
    if (isHexOrProtocolString(value, fieldKey)) {
      const short = formatProtocolShort(value) || `${value.slice(0, 14)}…${value.slice(-8)}`
      return (
        <span
          className="font-mono-num text-[11.5px] px-1.5 py-0.2 rounded border"
          style={{
            backgroundColor: 'var(--bg-subtle)',
            borderColor: 'var(--border-hairline)',
            color: 'var(--ink-secondary)',
          }}
          title={value}
        >
          {short}
        </span>
      )
    }
    return (
      <span className="text-[12.5px]" style={{ color: 'var(--ink-primary)' }}>
        {value}
      </span>
    )
  }

  return <span className="text-[12.5px]">{String(value)}</span>
}

/**
 * Clean, flat editorial renderer (no nested card borders!)
 */
function EditorialValue({
  value,
  depth = 0,
  fieldKey,
  locale,
}: {
  value: unknown
  depth?: number
  fieldKey?: string
  locale: Locale
}) {
  const t = UI_TEXT[locale]

  if (isEmptyValue(value)) {
    return (
      <p className="text-[12.5px] italic py-1" style={{ color: 'var(--ink-muted)' }}>
        {depth === 0 ? t.emptyStepContent : t.noRecords}
      </p>
    )
  }

  if (typeof value === 'string') {
    if (value in STATUS_I18N[locale] || isHexOrProtocolString(value, fieldKey)) {
      return <EditorialScalar value={value} fieldKey={fieldKey} locale={locale} />
    }
    return <ProseText text={value} limit={340} locale={locale} />
  }

  if (typeof value !== 'object') {
    return <EditorialScalar value={value} fieldKey={fieldKey} locale={locale} />
  }

  if (Array.isArray(value)) {
    if (fieldKey === 'intent_checks' || fieldKey === 'mechanism_checks' || fieldKey === 'checks') {
      return <CheckMatrix items={value} locale={locale} />
    }

    // String pill list
    if (value.every((v) => typeof v === 'string' && v.length < 90)) {
      return (
        <div className="flex flex-wrap gap-1.5">
          {value.map((item, i) => (
            <span
              key={i}
              className="text-[11.5px] font-mono-num px-2 py-0.5 rounded-md border break-all"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-hairline)',
                color: 'var(--ink-secondary)',
              }}
            >
              {item as string}
            </span>
          ))}
        </div>
      )
    }

    return (
      <div className="divide-y" style={{ borderColor: 'var(--border-hairline)' }}>
        {value.map((item, idx) =>
          isPlainObject(item) ? (
            <SmartRecordItem
              key={idx}
              obj={item}
              index={idx}
              depth={depth + 1}
              locale={locale}
            />
          ) : (
            <div key={idx} className="py-2">
              <EditorialValue value={item} depth={depth + 1} locale={locale} />
            </div>
          ),
        )}
      </div>
    )
  }

  if (isPlainObject(value)) {
    const entries = Object.entries(value).filter(([, v]) => !isEmptyValue(v))
    if (entries.length === 0) {
      return (
        <p className="text-[12.5px] italic py-1" style={{ color: 'var(--ink-muted)' }}>
          {t.noRecords}
        </p>
      )
    }

    // Pure numeric dictionary -> sleek 2-col metric strip
    if (entries.every(([, v]) => typeof v === 'number')) {
      return (
        <div className="grid grid-cols-2 gap-2">
          {entries.map(([k, v]) => {
            const formatted = formatSmartNumber(v as number, k)
            return (
              <div
                key={k}
                className="rounded-lg border px-2.5 py-2"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  borderColor: 'var(--border-hairline)',
                }}
                title={formatted.title}
              >
                <div className="text-[11px] truncate" style={{ color: 'var(--ink-muted)' }}>
                  {humanizeKey(k, locale)}
                </div>
                <div
                  className="font-mono-num text-[13.5px] font-semibold mt-0.5"
                  style={{ color: 'var(--ink-primary)' }}
                >
                  {formatted.text}
                </div>
              </div>
            )
          })}
        </div>
      )
    }

    // Separate scalar key-values vs narrative strings vs nested sections
    const proseEntries: [string, string][] = []
    const scalarEntries: [string, unknown][] = []
    const nestedEntries: [string, unknown][] = []

    for (const [k, v] of entries) {
      if (typeof v === 'object' && v !== null) {
        nestedEntries.push([k, v])
      } else if (typeof v === 'string' && v.length > 64 && !isHexOrProtocolString(v, k)) {
        proseEntries.push([k, v])
      } else {
        scalarEntries.push([k, v])
      }
    }

    return (
      <div className="space-y-4">
        {/* Narrative summaries first */}
        {proseEntries.map(([k, text]) => (
          <div key={k} className="space-y-1">
            <div
              className="text-[11px] font-semibold uppercase tracking-wider"
              style={{ color: 'var(--ink-muted)' }}
            >
              {humanizeKey(k, locale)}
            </div>
            <ProseText text={text} limit={340} locale={locale} />
          </div>
        ))}

        {/* Compact key-value hairline table (softly muted inside recessed inspector) */}
        {scalarEntries.length > 0 && (
          <div
            className="divide-y rounded-xl border px-3"
            style={{
              backgroundColor: 'var(--bg-subtle)',
              borderColor: 'var(--border-hairline)',
            }}
          >
            {scalarEntries.map(([k, v]) => (
              <div key={k} className="py-2 flex items-baseline justify-between gap-2 text-[12px]">
                <span className="shrink-0" style={{ color: 'var(--ink-muted)' }}>
                  {humanizeKey(k, locale)}
                </span>
                <span className="text-right min-w-0 break-all" style={{ color: 'var(--ink-secondary)' }}>
                  <EditorialScalar value={v} fieldKey={k} locale={locale} />
                </span>
              </div>
            ))}
          </div>
        )}

        {/* Top-level nested sections with clean hairline headers */}
        {nestedEntries.map(([k, v]) => {
          const defaultOpen =
            depth < 1 && !['context', 'source', 'checkpoint', 'scenario', 'sources'].includes(k)
          const count = countItems(v)

          if (depth === 0) {
            return (
              <TopSection
                key={k}
                title={humanizeKey(k, locale)}
                count={count}
                defaultOpen={defaultOpen}
              >
                <EditorialValue value={v} depth={depth + 1} fieldKey={k} locale={locale} />
              </TopSection>
            )
          }

          return (
            <InlineDisclosure
              key={k}
              label={humanizeKey(k, locale)}
              badge={count}
              defaultOpen={defaultOpen}
            >
              <EditorialValue value={v} depth={depth + 1} fieldKey={k} locale={locale} />
            </InlineDisclosure>
          )
        })}
      </div>
    )
  }

  return <span className="text-[13px]">{String(value)}</span>
}

function TopSection({
  title,
  count,
  defaultOpen,
  children,
}: {
  title: string
  count: number | null
  defaultOpen: boolean
  children: React.ReactNode
}) {
  const [open, setOpen] = useState(defaultOpen)
  return (
    <section
      className="pt-3 border-t first:pt-0 first:border-t-0"
      style={{ borderColor: 'var(--border-hairline)' }}
    >
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="w-full flex items-center justify-between gap-2 pb-2 text-left cursor-pointer group"
      >
        <div className="flex items-center gap-2">
          <span
            className="text-[12px] font-semibold uppercase tracking-[0.08em]"
            style={{ color: 'var(--ink-secondary)' }}
          >
            {title}
          </span>
          {count !== null && (
            <span
              className="text-[11px] font-mono-num px-1.5 py-0.2 rounded-full"
              style={{
                backgroundColor: 'var(--bg-hover)',
                color: 'var(--ink-muted)',
              }}
            >
              {count}
            </span>
          )}
        </div>
        {open ? (
          <ChevronDown className="w-3.5 h-3.5" style={{ color: 'var(--ink-muted)' }} />
        ) : (
          <ChevronRight className="w-3.5 h-3.5" style={{ color: 'var(--ink-muted)' }} />
        )}
      </button>
      {open && <div className="animate-fade-in">{children}</div>}
    </section>
  )
}

function EventTimeline({ events, locale }: { events: WorkflowEvent[]; locale: Locale }) {
  const t = UI_TEXT[locale]
  const stepLabels = STEP_I18N[locale]

  if (!events || events.length === 0) {
    return (
      <p className="text-[13px] italic py-4 text-center" style={{ color: 'var(--ink-muted)' }}>
        {t.noRecords}
      </p>
    )
  }

  return (
    <div className="relative pl-4 space-y-3">
      <div
        className="absolute left-[7px] top-2 bottom-2 w-px"
        style={{ backgroundColor: 'var(--border-strong)' }}
      />

      {events.map((ev, idx) => {
        const seq = typeof ev.sequence === 'number' ? ev.sequence : idx + 1
        const ts = typeof ev.timestamp === 'number' ? ev.timestamp : null
        const prevTs =
          idx > 0 && typeof events[idx - 1].timestamp === 'number'
            ? (events[idx - 1].timestamp as number)
            : null
        const deltaSec = ts !== null && prevTs !== null && ts >= prevTs ? ts - prevTs : null

        const details = isPlainObject(ev.details) ? ev.details : {}
        const innerDetails = isPlainObject(details.details) ? details.details : null
        const status = typeof details.status === 'string' ? details.status : undefined
        const stepId = typeof details.step === 'string' ? details.step : undefined
        const roundId = typeof details.round_id === 'string' ? details.round_id : undefined
        const scopeId =
          innerDetails && typeof innerDetails.scope_id === 'string'
            ? innerDetails.scope_id
            : undefined

        const extraPayload: Record<string, unknown> = {}
        if (innerDetails) {
          for (const [k, v] of Object.entries(innerDetails)) {
            if (k === 'scope_id' || isEmptyValue(v)) continue
            extraPayload[k] = v
          }
        }
        const hasExtra = Object.keys(extraPayload).length > 0

        return (
          <div key={`${seq}-${idx}`} className="relative">
            <span
              className="absolute -left-[13px] top-3.5 w-2.5 h-2.5 rounded-full border-2"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor:
                  status === 'running'
                    ? 'var(--status-running-dot)'
                    : status === 'failed'
                      ? 'var(--status-error-dot)'
                      : 'var(--accent)',
              }}
            />

            <div
              className="rounded-xl border p-3 space-y-2"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-hairline)',
              }}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  {status ? (
                    <StatusPill status={status} locale={locale} compact />
                  ) : (
                    <span
                      className="text-[11px] font-mono-num uppercase px-1.5 py-0.5 rounded"
                      style={{
                        backgroundColor: 'var(--bg-subtle)',
                        color: 'var(--ink-secondary)',
                      }}
                    >
                      {ev.kind || 'event'}
                    </span>
                  )}
                  <span className="text-[11.5px] font-mono-num" style={{ color: 'var(--ink-muted)' }}>
                    #{seq}
                  </span>
                </div>

                <div className="flex items-center gap-2 text-[11.5px] font-mono-num">
                  {deltaSec !== null && deltaSec > 0 && (
                    <span
                      className="px-1.5 py-0.2 rounded"
                      style={{
                        backgroundColor: 'var(--accent-soft)',
                        color: 'var(--accent)',
                      }}
                    >
                      +{formatHumanDuration(deltaSec)}
                    </span>
                  )}
                  {ts !== null && (
                    <span
                      className="inline-flex items-center gap-1"
                      style={{ color: 'var(--ink-secondary)' }}
                      title={`Unix: ${ts}`}
                    >
                      <Clock className="w-3 h-3" style={{ color: 'var(--ink-muted)' }} />
                      {formatTimestamp(ts)}
                    </span>
                  )}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-1.5 text-[11.5px]">
                {stepId && (
                  <span
                    className="px-2 py-0.5 rounded-md border font-medium"
                    style={{
                      backgroundColor: 'var(--bg-subtle)',
                      borderColor: 'var(--border-hairline)',
                      color: 'var(--ink-primary)',
                    }}
                  >
                    {stepLabels[stepId] || stepId}
                  </span>
                )}
                {roundId && (
                  <span
                    className="px-1.5 py-0.5 rounded-md font-mono-num border"
                    style={{
                      backgroundColor: 'var(--bg-canvas)',
                      borderColor: 'var(--border-hairline)',
                      color: 'var(--ink-muted)',
                    }}
                  >
                    round {roundId}
                  </span>
                )}
                {scopeId && scopeId !== roundId && (
                  <span
                    className="px-1.5 py-0.5 rounded-md font-mono-num border"
                    style={{
                      backgroundColor: 'var(--bg-canvas)',
                      borderColor: 'var(--border-hairline)',
                      color: 'var(--ink-muted)',
                    }}
                  >
                    scope {scopeId}
                  </span>
                )}
              </div>

              {hasExtra && (
                <InlineDisclosure
                  label={locale === 'en' ? 'Metadata' : '事件元数据'}
                  defaultOpen={false}
                >
                  <EditorialValue value={extraPayload} depth={1} locale={locale} />
                </InlineDisclosure>
              )}
            </div>
          </div>
        )
      })}
    </div>
  )
}

/**
 * Tailored Spotlight Cards for high-value steps (Proposals, Selection, Result Analysis, Self-Evolution)
 */
function DomainSpotlight({
  node,
  output,
  input,
  metric,
  locale,
}: {
  node: string
  output: unknown
  input: unknown
  metric: string
  locale: Locale
}) {
  const out = isPlainObject(output) ? output : null
  const inp = isPlainObject(input) ? input : null
  if (!out) return null

  // 1) Select Proposal Spotlight: highlight winning proposal + sibling candidates
  if (node === 'select_proposal' && typeof out.proposal_id === 'string') {
    const selectedId = out.proposal_id
    const allProposals = Array.isArray(inp?.proposals)
      ? (inp!.proposals as unknown[]).filter(isPlainObject)
      : []
    const winner = allProposals.find((p) => p.proposal_id === selectedId)
    return (
      <div
        className="rounded-xl border p-3.5 space-y-2.5"
        style={{
          backgroundColor: 'var(--status-success-bg)',
          borderColor: 'var(--status-success-border)',
        }}
      >
        <div className="flex items-center justify-between gap-2">
          <span
            className="inline-flex items-center gap-1.5 text-[12px] font-semibold"
            style={{ color: 'var(--status-success-fg)' }}
          >
            <Award className="w-3.5 h-3.5" />
            {locale === 'en' ? 'Selected Proposal' : '入选方案'} ·{' '}
            <code className="font-mono-num">{selectedId}</code>
          </span>
          {winner && typeof winner.change_object === 'string' && (
            <span
              className="text-[10.5px] font-mono-num px-1.5 py-0.2 rounded border"
              style={{
                backgroundColor: 'var(--bg-surface-solid)',
                borderColor: 'var(--border-hairline)',
                color: 'var(--ink-secondary)',
              }}
            >
              {winner.change_object}
            </span>
          )}
        </div>
        {winner && typeof winner.hypothesis === 'string' && (
          <ProseText text={winner.hypothesis} limit={220} locale={locale} />
        )}
      </div>
    )
  }

  // 2) Analyze Result Spotlight: verdict + primary metric delta card
  if (node === 'analyze_result') {
    const verdict = typeof out.hypothesis_verdict === 'string' ? out.hypothesis_verdict : null
    const passed = typeof out.checks_passed === 'boolean' ? out.checks_passed : null
    const deltaObj = isPlainObject(out.metric_delta) ? out.metric_delta : null
    const mainDelta =
      deltaObj && typeof deltaObj[metric] === 'number' ? (deltaObj[metric] as number) : null

    if (!verdict && passed === null && mainDelta === null) return null

    const positive = mainDelta !== null && mainDelta > 0
    return (
      <div
        className="rounded-xl border p-3.5 space-y-2"
        style={{
          backgroundColor: 'var(--bg-surface)',
          borderColor: 'var(--border-strong)',
        }}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            {verdict && (
              <span
                className="text-[11.5px] font-semibold px-2 py-0.5 rounded-md"
                style={{
                  backgroundColor: 'var(--accent-soft)',
                  color: 'var(--ink-primary)',
                }}
              >
                {humanizeToken(verdict)}
              </span>
            )}
            {passed !== null && (
              <span
                className="inline-flex items-center gap-1 text-[11px] font-medium px-2 py-0.5 rounded-md"
                style={{
                  backgroundColor: passed ? 'var(--status-success-bg)' : 'var(--status-error-bg)',
                  color: passed ? 'var(--status-success-fg)' : 'var(--status-error-fg)',
                }}
              >
                {passed ? (
                  <CheckCircle2 className="w-3 h-3" />
                ) : (
                  <XCircle className="w-3 h-3" />
                )}
                {passed
                  ? locale === 'en'
                    ? 'Checks Valid'
                    : '验证有效'
                  : locale === 'en'
                    ? 'Checks Failed'
                    : '验证未通过'}
              </span>
            )}
          </div>

          {mainDelta !== null && (
            <span
              className="text-[12px] font-mono-num font-bold px-2 py-0.5 rounded-md"
              style={{
                backgroundColor: positive ? 'var(--status-success-bg)' : 'var(--status-error-bg)',
                color: positive ? 'var(--status-success-fg)' : 'var(--status-error-fg)',
              }}
            >
              {mainDelta > 0 ? '+' : ''}
              {mainDelta.toFixed(6)}
            </span>
          )}
        </div>
      </div>
    )
  }

  // 3) Apply Update Spotlight: version bump receipt
  if (
    node === 'apply_update' &&
    (out.before_version !== undefined || out.after_version !== undefined)
  ) {
    return (
      <div
        className="rounded-xl border px-3.5 py-2.5 flex items-center justify-between gap-2"
        style={{
          backgroundColor: 'var(--bg-surface)',
          borderColor: 'var(--border-strong)',
        }}
      >
        <span className="text-[12px] font-medium" style={{ color: 'var(--ink-secondary)' }}>
          {locale === 'en' ? 'Policy / Memory State' : '研究模型与记忆版本'}
        </span>
        <span
          className="inline-flex items-center gap-1.5 font-mono-num text-[12.5px] font-semibold"
          style={{ color: 'var(--ink-primary)' }}
        >
          <span>v{String(out.before_version ?? 0)}</span>
          <ArrowRight className="w-3.5 h-3.5" style={{ color: 'var(--ink-muted)' }} />
          <span
            className="px-1.5 py-0.2 rounded"
            style={{
              backgroundColor: 'var(--status-success-bg)',
              color: 'var(--status-success-fg)',
            }}
          >
            v{String(out.after_version ?? '—')}
          </span>
        </span>
      </div>
    )
  }

  return null
}

function ArtifactsBrowser({
  links,
  onPreviewArtifact,
  locale,
}: {
  links: string[]
  onPreviewArtifact: (path: string) => void
  locale: Locale
}) {
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState<ArtifactFilter>('all')
  const t = UI_TEXT[locale]

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    return links.filter((p) => {
      const lower = p.toLowerCase()
      if (filter === 'logs' && !lower.endsWith('.log') && !lower.endsWith('.txt')) return false
      if (
        filter === 'code' &&
        !lower.endsWith('.py') &&
        !lower.endsWith('.diff') &&
        !lower.endsWith('.patch')
      )
        return false
      if (
        filter === 'data' &&
        !lower.endsWith('.json') &&
        !lower.endsWith('.yaml') &&
        !lower.endsWith('.yml') &&
        !lower.endsWith('.md')
      )
        return false
      return !q || lower.includes(q)
    })
  }, [links, query, filter])

  return (
    <div className="space-y-3">
      <div className="relative">
        <Search
          className="w-3.5 h-3.5 absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none"
          style={{ color: 'var(--ink-muted)' }}
        />
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={locale === 'en' ? 'Filter artifacts by filename…' : '按文件名筛选产物…'}
          className="w-full pl-8 pr-2.5 py-1.5 text-[12px] rounded-lg border outline-none"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderColor: 'var(--border-hairline)',
            color: 'var(--ink-primary)',
          }}
        />
      </div>

      <div className="flex items-center gap-1">
        {(
          [
            ['all', locale === 'en' ? 'All' : '全部'],
            ['logs', locale === 'en' ? 'Logs' : '日志'],
            ['code', locale === 'en' ? 'Code & Diff' : '代码 / Diff'],
            ['data', locale === 'en' ? 'JSON / Docs' : '计划 / JSON'],
          ] as [ArtifactFilter, string][]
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

      {filtered.length === 0 ? (
        <p className="text-[12.5px] py-8 text-center" style={{ color: 'var(--ink-muted)' }}>
          {t.noArtifacts}
        </p>
      ) : (
        <div
          className="divide-y rounded-xl border overflow-hidden"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderColor: 'var(--border-hairline)',
          }}
        >
          {filtered.map((filePath) => (
            <button
              key={filePath}
              type="button"
              onClick={() => onPreviewArtifact(filePath)}
              className="w-full flex items-center gap-2.5 px-3 py-2 text-left transition-colors cursor-pointer hover:bg-black/[0.02] dark:hover:bg-white/[0.03]"
            >
              <FileText className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--accent)' }} />
              <span
                className="text-[12px] font-mono-num break-all flex-1"
                style={{ color: 'var(--ink-primary)' }}
              >
                {filePath}
              </span>
            </button>
          ))}
        </div>
      )}
    </div>
  )
}

export function StepInspector({
  snapshot,
  activeTab,
  onTabChange,
  onPreviewArtifact,
  locale,
  collapsed = false,
  onToggleCollapse,
}: StepInspectorProps) {
  const [showRawJson, setShowRawJson] = useState(false)
  const [copied, setCopied] = useState(false)
  const t = UI_TEXT[locale]

  const { detail, statuses, links } = snapshot
  const stepStatus = statuses[detail.node] || 'pending'
  const localizedStepTitle = STEP_I18N[locale][detail.node] || detail.label

  // Extract concise step quick-meta (method + duration) for the header strip
  const checkpointObj = isPlainObject(detail.checkpoint) ? detail.checkpoint : null
  const methodObj = checkpointObj && isPlainObject(checkpointObj.method) ? checkpointObj.method : null
  const methodId = methodObj && typeof methodObj.id === 'string' ? methodObj.id : null
  const methodDisplay = methodId ? METHOD_I18N[locale][methodId] || methodId : null

  const stepEvents = detail.events || []
  const stepDurationSec = useMemo(() => {
    const timestamps = stepEvents
      .map((e) => (typeof e.timestamp === 'number' ? e.timestamp : null))
      .filter((n): n is number => n !== null)
    if (timestamps.length < 2) return null
    const span = Math.max(...timestamps) - Math.min(...timestamps)
    return span >= 0 ? span : null
  }, [stepEvents])

  const tabData =
    activeTab === 'output'
      ? detail.output
      : activeTab === 'input'
        ? detail.input
        : activeTab === 'events'
          ? detail.events
          : detail.checkpoint

  const rawJsonText = JSON.stringify(tabData ?? null, null, 2)

  const copyJson = async () => {
    try {
      await navigator.clipboard.writeText(rawJsonText)
      setCopied(true)
      setTimeout(() => setCopied(false), 1600)
    } catch {
      // ignore
    }
  }

  const tabs: { key: InspectorTab; label: string; count?: number }[] = [
    { key: 'output', label: t.tabOutput },
    { key: 'input', label: t.tabInput },
    { key: 'events', label: t.tabEvents, count: stepEvents.length },
    { key: 'artifacts', label: locale === 'en' ? 'Files' : t.tabArtifacts, count: links.length },
  ]

  if (collapsed && onToggleCollapse) {
    return (
      <aside
        className="glass-rail w-12 shrink-0 flex flex-col items-center py-3 gap-2.5 border-l h-full select-none"
        style={{
          borderColor: 'var(--border-hairline)',
        }}
      >
        <button
          type="button"
          onClick={onToggleCollapse}
          title={locale === 'en' ? 'Expand step inspector' : '展开步骤详情栏'}
          className="p-2 rounded-lg transition-colors hover:bg-black/5 dark:hover:bg-white/5 cursor-pointer"
          style={{ color: 'var(--ink-secondary)' }}
        >
          <PanelRightOpen className="w-4 h-4" />
        </button>

        <div
          className="w-6 h-px"
          style={{ backgroundColor: 'var(--border-hairline)' }}
        />

        <div
          className="text-[10.5px] font-mono-num font-semibold px-1.5 py-0.5 rounded"
          style={{ backgroundColor: 'var(--bg-hover)', color: 'var(--ink-secondary)' }}
          title={localizedStepTitle}
        >
          {snapshot.number === 0 ? 'B' : `R${snapshot.number}`}
        </div>

        {/* Quick-jump icons that expand directly into Output / Events / Files */}
        <button
          type="button"
          onClick={() => {
            onTabChange('output')
            onToggleCollapse()
          }}
          title={`${t.tabOutput} · ${localizedStepTitle}`}
          className="p-2 rounded-lg transition-colors hover:bg-black/5 dark:hover:bg-white/5 cursor-pointer"
          style={{ color: activeTab === 'output' ? 'var(--ink-primary)' : 'var(--ink-muted)' }}
        >
          <Sparkles className="w-3.5 h-3.5" />
        </button>

        <button
          type="button"
          onClick={() => {
            onTabChange('events')
            onToggleCollapse()
          }}
          title={`${t.tabEvents} (${stepEvents.length})`}
          className="p-2 rounded-lg transition-colors hover:bg-black/5 dark:hover:bg-white/5 cursor-pointer"
          style={{ color: activeTab === 'events' ? 'var(--ink-primary)' : 'var(--ink-muted)' }}
        >
          <Activity className="w-3.5 h-3.5" />
        </button>

        <button
          type="button"
          onClick={() => {
            onTabChange('artifacts')
            onToggleCollapse()
          }}
          title={`${t.tabArtifacts} (${links.length})`}
          className="p-2 rounded-lg transition-colors hover:bg-black/5 dark:hover:bg-white/5 cursor-pointer"
          style={{ color: activeTab === 'artifacts' ? 'var(--ink-primary)' : 'var(--ink-muted)' }}
        >
          <FileText className="w-3.5 h-3.5" />
        </button>
      </aside>
    )
  }

  return (
    <aside
      className="glass-rail flex flex-col h-full border-l overflow-hidden"
      style={{
        borderColor: 'var(--border-hairline)',
      }}
    >
      {/* Quiet Frosted Inspector Header */}
      <div
        className="px-4 pt-3.5 pb-0 border-b shrink-0"
        style={{
          backgroundColor: 'var(--bg-subtle)',
          borderColor: 'var(--border-hairline)',
        }}
      >
        <div className="flex items-center justify-between gap-2 mb-1">
          <div className="flex items-center gap-1.5 min-w-0">
            {onToggleCollapse && (
              <button
                type="button"
                onClick={onToggleCollapse}
                title={locale === 'en' ? 'Collapse step inspector' : '收起步骤详情栏'}
                className="p-1 -ml-1 rounded-md transition-colors hover:bg-black/5 dark:hover:bg-white/5 cursor-pointer shrink-0"
                style={{ color: 'var(--ink-muted)' }}
              >
                <PanelRightClose className="w-3.5 h-3.5" />
              </button>
            )}
            <span
              className="text-[10px] font-mono-num uppercase tracking-[0.12em] truncate"
              style={{ color: 'var(--ink-muted)' }}
            >
              {t.inspectorEyebrow} · {snapshot.number === 0 ? 'BASELINE' : `R${snapshot.number}`}
            </span>
          </div>
          <StatusPill status={stepStatus} locale={locale} compact />
        </div>

        <h2
          className="font-display text-[15.5px] font-semibold tracking-tight"
          style={{ color: 'var(--ink-secondary)' }}
        >
          {localizedStepTitle}
        </h2>

        {/* One-line quick meta strip: node + clickable Method pill + duration */}
        <div className="flex flex-wrap items-center gap-1.5 mt-1 text-[11px]" style={{ color: 'var(--ink-muted)' }}>
          <code className="font-mono-num">{detail.node}</code>
          <span>·</span>
          <button
            type="button"
            onClick={() => onTabChange(activeTab === 'checkpoint' ? 'output' : 'checkpoint')}
            title={locale === 'en' ? 'Inspect method & checkpoint details' : '查看方法与检查点详情'}
            className="inline-flex items-center gap-1 px-1.5 py-0.2 rounded border transition-colors cursor-pointer hover:border-[var(--accent)]"
            style={{
              backgroundColor: activeTab === 'checkpoint' ? 'var(--accent-soft)' : 'transparent',
              borderColor: activeTab === 'checkpoint' ? 'var(--accent-border)' : 'var(--border-hairline)',
              color: activeTab === 'checkpoint' ? 'var(--accent)' : 'var(--ink-secondary)',
            }}
          >
            <Sparkles className="w-3 h-3" />
            <span>{methodDisplay || t.tabMethod}</span>
          </button>
          {stepDurationSec !== null && (
            <>
              <span>·</span>
              <span className="inline-flex items-center gap-1 font-mono-num">
                <Clock className="w-3 h-3 opacity-70" />
                {formatHumanDuration(stepDurationSec)}
              </span>
            </>
          )}
        </div>

        {/* 4 spacious unclipped underline tabs */}
        <div className="flex items-center gap-1 mt-2.5 -mb-px">
          {tabs.map((tabItem) => {
            const active = activeTab === tabItem.key
            return (
              <button
                key={tabItem.key}
                type="button"
                onClick={() => onTabChange(tabItem.key)}
                className="inline-flex items-center gap-1 px-2 py-1.5 text-[11.5px] border-b-2 transition-colors cursor-pointer whitespace-nowrap"
                style={{
                  borderColor: active ? 'var(--accent)' : 'transparent',
                  color: active ? 'var(--ink-primary)' : 'var(--ink-muted)',
                  fontWeight: active ? 600 : 500,
                }}
              >
                <span>{tabItem.label}</span>
                {typeof tabItem.count === 'number' && tabItem.count > 0 && (
                  <span
                    className="text-[10px] font-mono-num px-1 rounded"
                    style={{
                      backgroundColor: 'var(--bg-hover)',
                      color: 'var(--ink-muted)',
                    }}
                  >
                    {tabItem.count}
                  </span>
                )}
              </button>
            )
          })}
        </div>
      </div>

      {/* Scrollable Flat Editorial Body */}
      <div className="flex-1 overflow-y-auto px-4 py-4 space-y-4">
        {activeTab === 'artifacts' ? (
          <ArtifactsBrowser
            links={links}
            onPreviewArtifact={onPreviewArtifact}
            locale={locale}
          />
        ) : activeTab === 'events' ? (
          <EventTimeline events={stepEvents} locale={locale} />
        ) : (
          <>
            {activeTab === 'output' && (
              <DomainSpotlight
                node={detail.node}
                output={detail.output}
                input={detail.input}
                metric={snapshot.run.metric}
                locale={locale}
              />
            )}
            <EditorialValue value={tabData ?? null} locale={locale} />
          </>
        )}

        {/* Raw JSON utility footer (only on JSON-backed tabs) */}
        {activeTab !== 'artifacts' && (
          <div
            className="pt-3 border-t"
            style={{ borderColor: 'var(--border-hairline)' }}
          >
            <div className="flex items-center justify-between">
              <button
                type="button"
                onClick={() => setShowRawJson((v) => !v)}
                className="inline-flex items-center gap-1.5 text-[11.5px] font-medium cursor-pointer"
                style={{ color: 'var(--ink-muted)' }}
              >
                <Code2 className="w-3.5 h-3.5" />
                <span>{t.rawJson}</span>
                {showRawJson ? (
                  <ChevronDown className="w-3.5 h-3.5" />
                ) : (
                  <ChevronRight className="w-3.5 h-3.5" />
                )}
              </button>
              <button
                type="button"
                onClick={copyJson}
                className="inline-flex items-center gap-1 text-[11px] px-2 py-0.5 rounded-md border transition-colors cursor-pointer"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  borderColor: 'var(--border-hairline)',
                  color: 'var(--ink-secondary)',
                }}
              >
                {copied ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
                {copied ? t.copied : t.copy}
              </button>
            </div>
            {showRawJson && (
              <pre
                className="mt-2 p-3 rounded-xl border text-[11.5px] leading-relaxed font-mono-num overflow-auto max-h-[340px] m-0"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  borderColor: 'var(--border-hairline)',
                  color: 'var(--ink-secondary)',
                }}
              >
                {rawJsonText}
              </pre>
            )}
          </div>
        )}
      </div>

      {/* Subtle keyboard navigation footer */}
      <div
        className="px-4 py-2 border-t text-[10.5px] flex items-center justify-between shrink-0 select-none"
        style={{
          borderColor: 'var(--border-hairline)',
          color: 'var(--ink-muted)',
        }}
      >
        <span>{locale === 'en' ? 'Step navigation' : '快速巡检步骤'}</span>
        <span className="font-mono-num">← / →</span>
      </div>
    </aside>
  )
}
