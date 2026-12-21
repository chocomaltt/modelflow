import type {
  AppSettings,
  BuiltinDatasetItem,
  Catalog,
  DatasetInfo,
  DatasetPreview,
  ExportSpec,
  FixOp,
  FrameworkName,
  HealthResponse,
  JobDetails,
  JobEvent,
  JobSummary,
  MFGraph,
  NextLayerCandidate,
  Suggestion,
  TemplateMeta,
  ValidationResult,
} from './types'

const SETTINGS_KEY = 'modelflow_settings_v1'

export function loadSettings(): AppSettings {
  try {
    const raw = localStorage.getItem(SETTINGS_KEY)
    if (!raw) return { kaggleUsername: '', kaggleKey: '', geminiKey: '' }
    const p = JSON.parse(raw)
    return {
      kaggleUsername: String(p.kaggleUsername ?? ''),
      kaggleKey: String(p.kaggleKey ?? ''),
      geminiKey: String(p.geminiKey ?? ''),
    }
  } catch {
    return { kaggleUsername: '', kaggleKey: '', geminiKey: '' }
  }
}

export function saveSettings(s: AppSettings): void {
  localStorage.setItem(SETTINGS_KEY, JSON.stringify(s))
}

function kaggleHeaders(): Record<string, string> {
  const s = loadSettings()
  const h: Record<string, string> = {}
  if (s.kaggleUsername) h['X-Kaggle-Username'] = s.kaggleUsername
  if (s.kaggleKey) h['X-Kaggle-Key'] = s.kaggleKey
  return h
}

function geminiHeaders(): Record<string, string> {
  const s = loadSettings()
  return s.geminiKey ? { 'X-Gemini-Key': s.geminiKey } : {}
}

const MUTATING_METHODS = new Set(['POST', 'PUT', 'PATCH', 'DELETE'])

function formatErrorDetail(detail: unknown): string {
  if (typeof detail === 'string') return detail
  if (detail && typeof detail === 'object') {
    const d = detail as {
      global_errors?: unknown
      nodes?: Record<string, { errors?: unknown }>
    }
    const msgs: string[] = []
    if (Array.isArray(d.global_errors)) {
      for (const e of d.global_errors) {
        if (typeof e === 'string' && e) msgs.push(e)
      }
    }
    if (d.nodes && typeof d.nodes === 'object') {
      for (const [nodeId, nv] of Object.entries(d.nodes)) {
        if (nv && Array.isArray(nv.errors)) {
          for (const e of nv.errors) {
            if (typeof e === 'string' && e) msgs.push(`${nodeId}: ${e}`)
          }
        }
      }
    }
    if (msgs.length > 0) return msgs.join(' · ')
    return JSON.stringify(detail)
  }
  return ''
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const method = (init?.method ?? 'GET').toUpperCase()
  const headers: Record<string, string> = {
    ...((init?.headers as Record<string, string>) || {}),
  }
  if (MUTATING_METHODS.has(method)) {
    headers['X-ModelFlow-CSRF'] = '1'
  }
  if (init?.body && !(init.body instanceof FormData) && !headers['Content-Type']) {
    headers['Content-Type'] = 'application/json'
  }
  const resp = await fetch(path, { ...init, headers })
  if (!resp.ok) {
    let detail = `${resp.status} ${resp.statusText}`
    try {
      const data = await resp.json()
      const formatted = formatErrorDetail(data.detail)
      if (formatted) detail = formatted
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail)
  }
  return (await resp.json()) as T
}

export const api = {
  health: () => request<HealthResponse>('/api/health'),
  catalog: () => request<Catalog>('/api/catalog'),

  validateGraph: (graph: MFGraph) =>
    request<ValidationResult>('/api/graph/validate', {
      method: 'POST',
      body: JSON.stringify(graph),
    }),

  suggest: (graph: MFGraph) =>
    request<Suggestion[]>('/api/suggest', {
      method: 'POST',
      body: JSON.stringify(graph),
    }),

  suggestNext: (graph: MFGraph, nodeId: string) =>
    request<NextLayerCandidate[]>('/api/suggest/next', {
      method: 'POST',
      body: JSON.stringify({ graph, node_id: nodeId }),
    }),

  templates: () => request<TemplateMeta[]>('/api/templates'),

  applyTemplate: (name: string, datasetId: string, framework: FrameworkName) =>
    request<MFGraph>(`/api/templates/${encodeURIComponent(name)}`, {
      method: 'POST',
      body: JSON.stringify({ dataset_id: datasetId, framework }),
    }),

  applyFix: (graph: MFGraph, fix: FixOp) =>
    request<MFGraph>('/api/suggest/apply', {
      method: 'POST',
      body: JSON.stringify({ graph, fix }),
    }),

  suggestLlm: (graph: MFGraph) =>
    request<{ advice_markdown: string; fixes: FixOp[] }>('/api/suggest/llm', {
      method: 'POST',
      headers: geminiHeaders(),
      body: JSON.stringify(graph),
    }),

  listBuiltins: () => request<BuiltinDatasetItem[]>('/api/datasets/builtins'),
  listDatasets: () => request<DatasetInfo[]>('/api/datasets'),
  getDataset: (id: string, selectedCsv?: string) =>
    request<DatasetInfo>(
      `/api/datasets/${encodeURIComponent(id)}${selectedCsv ? `?selected_csv=${encodeURIComponent(selectedCsv)}` : ''}`,
    ),
  previewDataset: (id: string, selectedCsv?: string) =>
    request<DatasetPreview>(
      `/api/datasets/${encodeURIComponent(id)}/preview${selectedCsv ? `?selected_csv=${encodeURIComponent(selectedCsv)}` : ''}`,
    ),
  deleteDataset: (id: string) =>
    request<{ deleted: string }>(`/api/datasets/${encodeURIComponent(id)}`, { method: 'DELETE' }),

  loadBuiltin: (name: string) =>
    request<DatasetInfo>('/api/datasets/builtin', {
      method: 'POST',
      body: JSON.stringify({ name }),
    }),

  loadUrl: (url: string, name?: string) =>
    request<DatasetInfo>('/api/datasets/url', {
      method: 'POST',
      body: JSON.stringify({ url, name }),
    }),

  loadUpload: (file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return request<DatasetInfo>('/api/datasets/upload', {
      method: 'POST',
      body: fd,
    })
  },

  loadHf: (repo_id: string, config?: string, split?: string) =>
    request<DatasetInfo>('/api/datasets/hf', {
      method: 'POST',
      body: JSON.stringify({ repo_id, config: config || null, split: split || null }),
    }),

  loadKaggle: (slug: string) =>
    request<DatasetInfo>('/api/datasets/kaggle', {
      method: 'POST',
      headers: kaggleHeaders(),
      body: JSON.stringify({ slug }),
    }),

  loadGdrive: (url: string, name?: string) =>
    request<DatasetInfo>('/api/datasets/gdrive', {
      method: 'POST',
      body: JSON.stringify({ url, name }),
    }),

  prepareDataset: (id: string, config: Record<string, unknown>) =>
    request<DatasetInfo>(`/api/datasets/${encodeURIComponent(id)}/prepare`, {
      method: 'POST',
      body: JSON.stringify(config),
    }),

  createJob: (graph: MFGraph) =>
    request<{ job_id: string; status: string; framework: FrameworkName }>('/api/jobs', {
      method: 'POST',
      body: JSON.stringify(graph),
    }),

  listJobs: () => request<JobSummary[]>('/api/jobs'),
  getJob: (id: string) => request<JobDetails>(`/api/jobs/${encodeURIComponent(id)}`),
  stopJob: (id: string) =>
    request<{ id: string; status: string }>(`/api/jobs/${encodeURIComponent(id)}/stop`, {
      method: 'POST',
    }),
  exportJob: (id: string, spec: ExportSpec) =>
    request<{ status: string; job_id: string }>(`/api/jobs/${encodeURIComponent(id)}/export`, {
      method: 'POST',
      body: JSON.stringify(spec),
    }),
  jobFileUrl: (jobId: string, filename: string) =>
    `/api/jobs/${encodeURIComponent(jobId)}/files/${encodeURIComponent(filename)}`,
}

const NON_RETRYABLE_WS_CODES = new Set([4403, 4404])

export function subscribeJob(
  jobId: string,
  onEvent: (ev: JobEvent) => void,
  onClose?: (code?: number) => void,
): () => void {
  let closed = false
  let ws: WebSocket | null = null
  let timer: ReturnType<typeof setTimeout> | null = null
  let attempt = 0

  const connect = () => {
    if (closed) return
    const proto = window.location.protocol === 'https:' ? 'wss' : 'ws'
    const url = `${proto}://${window.location.host}/ws/jobs/${encodeURIComponent(jobId)}`
    ws = new WebSocket(url)
    ws.onopen = () => {
      attempt = 0
    }
    ws.onmessage = (msg) => {
      try {
        const ev = JSON.parse(String(msg.data)) as JobEvent
        if (ev.type !== 'ping') onEvent(ev)
      } catch {
        // ignore malformed event
      }
    }
    ws.onclose = (ev) => {
      if (closed || NON_RETRYABLE_WS_CODES.has(ev.code)) {
        closed = true
        onClose?.(ev.code)
        return
      }
      attempt += 1
      if (attempt <= 5) {
        timer = globalThis.setTimeout(connect, Math.min(4000, 400 * attempt))
      } else {
        onClose?.(ev.code)
      }
    }
    ws.onerror = () => {
      ws?.close()
    }
  }

  connect()
  return () => {
    closed = true
    if (timer !== null) globalThis.clearTimeout(timer)
    ws?.close()
  }
}
