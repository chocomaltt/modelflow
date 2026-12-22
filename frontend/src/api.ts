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
  PrepareConfig,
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
const FASTAPI_LOC_PREFIXES = new Set(['body', 'query', 'path', 'header', 'cookie'])

export const PREPARE_LIMITS = {
  minValSplit: 0.05,
  maxValSplit: 0.5,
  minImageSize: 1,
  maxImageSize: 1024,
  minMaxLen: 1,
  maxMaxLen: 10_000,
  minVocabSize: 2,
  maxVocabSize: 200_000,
} as const

export function clampInt(raw: string | number, fallback: number, min: number, max: number): number {
  const n = typeof raw === 'number' ? Math.trunc(raw) : parseInt(raw, 10)
  if (!Number.isFinite(n)) return fallback
  return Math.min(max, Math.max(min, n))
}

export interface BuildPrepareConfigInput {
  kind: 'tabular' | 'text' | 'image_folder' | 'hf_image'
  valSplit: number
  task: 'auto' | 'binary' | 'multiclass' | 'regression'
  selectedCsv?: string
  target?: string
  textColumn?: string
  imgH?: string | number
  imgW?: string | number
  grayscale?: boolean
  maxLen?: string | number
  vocabSize?: string | number
}

export function buildPrepareConfig(input: BuildPrepareConfigInput): PrepareConfig {
  const rawSplit = Number.isFinite(input.valSplit) ? input.valSplit : 0.2
  const val_split = Math.min(
    PREPARE_LIMITS.maxValSplit,
    Math.max(PREPARE_LIMITS.minValSplit, rawSplit),
  )
  const cfg: PrepareConfig = {
    val_split,
    task: input.task,
  }
  if (input.kind === 'image_folder' || input.kind === 'hf_image') {
    cfg.image_size = [
      clampInt(input.imgH ?? 64, 64, PREPARE_LIMITS.minImageSize, PREPARE_LIMITS.maxImageSize),
      clampInt(input.imgW ?? 64, 64, PREPARE_LIMITS.minImageSize, PREPARE_LIMITS.maxImageSize),
    ]
    cfg.grayscale = Boolean(input.grayscale)
  } else {
    const selectedCsv = input.selectedCsv?.trim()
    const target = input.target?.trim()
    if (selectedCsv) cfg.selected_csv = selectedCsv
    if (target) cfg.target = target
    if (input.kind === 'text') {
      const textColumn = input.textColumn?.trim()
      if (textColumn) cfg.text_column = textColumn
      cfg.max_len = clampInt(
        input.maxLen ?? 200,
        200,
        PREPARE_LIMITS.minMaxLen,
        PREPARE_LIMITS.maxMaxLen,
      )
      cfg.vocab_size = clampInt(
        input.vocabSize ?? 20000,
        20000,
        PREPARE_LIMITS.minVocabSize,
        PREPARE_LIMITS.maxVocabSize,
      )
    }
  }
  return cfg
}

export function formatErrorDetail(detail: unknown): string {
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) {
    const msgs: string[] = []
    for (const item of detail) {
      if (typeof item === 'string') {
        if (item.trim()) msgs.push(item.trim())
        continue
      }
      if (item && typeof item === 'object') {
        const rec = item as { loc?: unknown; msg?: unknown }
        const msg = typeof rec.msg === 'string' ? rec.msg.trim() : ''
        if (!msg) continue
        let locStr = ''
        if (Array.isArray(rec.loc)) {
          const rawParts = rec.loc.filter(
            (p): p is string | number => typeof p === 'string' || typeof p === 'number',
          )
          const parts =
            rawParts.length > 1 && FASTAPI_LOC_PREFIXES.has(String(rawParts[0]))
              ? rawParts.slice(1)
              : rawParts
          locStr = parts.map(String).join('.')
        }
        msgs.push(locStr ? `${locStr}: ${msg}` : msg)
      }
    }
    if (msgs.length > 0) return msgs.join(' · ')
    return JSON.stringify(detail)
  }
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

  validateGraph: (graph: MFGraph, signal?: AbortSignal) =>
    request<ValidationResult>('/api/graph/validate', {
      method: 'POST',
      body: JSON.stringify(graph),
      signal,
    }),

  suggest: (graph: MFGraph, signal?: AbortSignal) =>
    request<Suggestion[]>('/api/suggest', {
      method: 'POST',
      body: JSON.stringify(graph),
      signal,
    }),

  suggestNext: (graph: MFGraph, nodeId: string, signal?: AbortSignal) =>
    request<NextLayerCandidate[]>('/api/suggest/next', {
      method: 'POST',
      body: JSON.stringify({ graph, node_id: nodeId }),
      signal,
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

  prepareDataset: (id: string, config: PrepareConfig) =>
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

const NON_RETRYABLE_WS_CODES = new Set([1000, 4403, 4404])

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
      if (closed) return
      if (NON_RETRYABLE_WS_CODES.has(ev.code)) {
        closed = true
        onClose?.(ev.code)
        return
      }
      attempt += 1
      if (attempt <= 5) {
        timer = globalThis.setTimeout(connect, Math.min(4000, 400 * attempt))
      } else {
        closed = true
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
    if (ws) {
      ws.onopen = null
      ws.onmessage = null
      ws.onclose = null
      ws.onerror = null
      ws.close()
    }
  }
}
