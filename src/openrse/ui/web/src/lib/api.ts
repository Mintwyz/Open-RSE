import type {
  ArtifactResponse,
  CompareResponse,
  MethodCatalogItem,
  PreflightResponse,
  RunSummary,
  TaskTemplate,
  WorkflowSnapshot,
} from '../types'

async function requestJson<T>(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const response = await fetch(
    path,
    body !== undefined
      ? {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
          signal,
        }
      : { signal },
  )
  const payload = await response.json()
  if (!response.ok) {
    throw new Error(payload?.error || response.statusText || '请求失败')
  }
  return payload as T
}

export const api = {
  runs: () => requestJson<RunSummary[]>('/api/runs'),
  tasks: () => requestJson<TaskTemplate[]>('/api/tasks'),
  methods: () => requestJson<MethodCatalogItem[]>('/api/methods'),
  workflow: (run: string, node: string, round: number | null, signal?: AbortSignal) => {
    const q = new URLSearchParams({ run, node })
    if (round !== null) q.set('round', String(round))
    return requestJson<WorkflowSnapshot>(`/api/workflow?${q.toString()}`, undefined, signal)
  },
  artifact: (run: string, file: string) => {
    const q = new URLSearchParams({ run, file })
    return requestJson<ArtifactResponse>(`/api/artifact?${q.toString()}`)
  },
  compare: (a: string, b: string) => {
    const q = new URLSearchParams({ a, b })
    return requestJson<CompareResponse>(`/api/compare?${q.toString()}`)
  },
  preflight: (payload: Record<string, unknown>) =>
    requestJson<PreflightResponse>('/api/preflight', payload),
  start: (payload: Record<string, unknown>) =>
    requestJson<{ run: string }>('/api/start', payload),
  stop: (run: string) => requestJson<{ message: string }>('/api/stop', { run }),
}
