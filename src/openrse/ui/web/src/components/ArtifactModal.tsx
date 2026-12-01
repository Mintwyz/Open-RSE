import { useEffect, useState } from 'react'
import { X, Copy, Check, FileCode2 } from 'lucide-react'
import { UI_TEXT, type Locale } from '../lib/i18n'

interface ArtifactModalProps {
  open: boolean
  filePath: string
  content: string
  partial: boolean
  loading: boolean
  error: string | null
  onClose: () => void
  locale: Locale
}

export function ArtifactModal({
  open,
  filePath,
  content,
  partial,
  loading,
  error,
  onClose,
  locale,
}: ArtifactModalProps) {
  const [copied, setCopied] = useState(false)
  const t = UI_TEXT[locale]

  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, onClose])

  if (!open) return null

  const isDiff = filePath.endsWith('.diff') || filePath.endsWith('.patch')

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(content)
      setCopied(true)
      setTimeout(() => setCopied(false), 1600)
    } catch {
      // ignore
    }
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 sm:p-6 bg-black/35 backdrop-blur-[2px]"
      onClick={onClose}
    >
      <div
        className="w-full max-w-5xl max-h-[88vh] rounded-2xl border shadow-2xl flex flex-col overflow-hidden animate-fade-in"
        style={{
          backgroundColor: 'var(--bg-surface)',
          borderColor: 'var(--border-strong)',
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div
          className="px-5 py-3.5 border-b flex items-center justify-between gap-3 shrink-0"
          style={{
            backgroundColor: 'var(--bg-subtle)',
            borderColor: 'var(--border-hairline)',
          }}
        >
          <div className="flex items-center gap-2.5 min-w-0">
            <FileCode2 className="w-4 h-4 shrink-0" style={{ color: 'var(--accent)' }} />
            <h3
              className="text-[13.5px] font-mono-num font-semibold truncate"
              style={{ color: 'var(--ink-primary)' }}
              title={filePath}
            >
              {filePath}
            </h3>
            {partial && (
              <span
                className="text-[11px] px-2 py-0.5 rounded-full border shrink-0"
                style={{
                  backgroundColor: 'var(--status-running-bg)',
                  color: 'var(--status-running-fg)',
                  borderColor: 'var(--status-running-border)',
                }}
              >
                {t.partialBadge}
              </span>
            )}
          </div>
          <div className="flex items-center gap-2">
            {!loading && !error && (
              <button
                type="button"
                onClick={handleCopy}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-[12px] cursor-pointer"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  borderColor: 'var(--border-hairline)',
                  color: 'var(--ink-secondary)',
                }}
              >
                {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                {copied ? t.copied : t.copy}
              </button>
            )}
            <button
              type="button"
              onClick={onClose}
              className="p-1.5 rounded-lg border cursor-pointer"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-hairline)',
                color: 'var(--ink-secondary)',
              }}
              aria-label="Close preview"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        <div className="flex-1 overflow-auto p-4" style={{ backgroundColor: 'var(--bg-canvas)' }}>
          {loading ? (
            <div className="py-16 text-center text-[13px]" style={{ color: 'var(--ink-muted)' }}>
              {t.loadingArtifact}
            </div>
          ) : error ? (
            <div
              className="p-4 rounded-xl border text-[13px]"
              style={{
                backgroundColor: 'var(--status-error-bg)',
                borderColor: 'var(--status-error-border)',
                color: 'var(--status-error-fg)',
              }}
            >
              {error}
            </div>
          ) : isDiff ? (
            <pre className="m-0 font-mono-num text-[12.5px] leading-relaxed">
              {content.split('\n').map((line, i) => {
                const isAdd = line.startsWith('+') && !line.startsWith('+++')
                const isDel = line.startsWith('-') && !line.startsWith('---')
                const isHunk = line.startsWith('@@')
                return (
                  <div
                    key={i}
                    className="px-2 whitespace-pre-wrap break-all"
                    style={{
                      backgroundColor: isAdd
                        ? 'var(--status-success-bg)'
                        : isDel
                          ? 'var(--status-error-bg)'
                          : 'transparent',
                      color: isAdd
                        ? 'var(--status-success-fg)'
                        : isDel
                          ? 'var(--status-error-fg)'
                          : isHunk
                            ? 'var(--accent)'
                            : 'var(--ink-primary)',
                    }}
                  >
                    {line || ' '}
                  </div>
                )
              })}
            </pre>
          ) : (
            <pre
              className="m-0 font-mono-num text-[12.5px] leading-relaxed whitespace-pre-wrap break-words"
              style={{ color: 'var(--ink-primary)' }}
            >
              {content}
            </pre>
          )}
        </div>
      </div>
    </div>
  )
}
