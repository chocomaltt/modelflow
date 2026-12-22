import { create } from 'zustand'
import { api, loadSettings, saveSettings, subscribeJob } from './api'
import { defaultParamsFromCatalog, makeDefaultGraph, validateProjectGraph } from './graphAdapter'
import type {
  AppSettings,
  BuiltinDatasetItem,
  Catalog,
  ConfusionMatrix,
  DatasetInfo,
  EpochRecord,
  ExportResult,
  ExportSpec,
  FixOp,
  FrameworkCapability,
  FrameworkName,
  MFEdge,
  MFGraph,
  MFNode,
  NextLayerCandidate,
  Suggestion,
  TemplateMeta,
  ToastMessage,
  ValidationResult,
} from './types'

const PROJECT_KEY = 'modelflow_project_v1'
const MAX_HISTORY = 100

function loadInitialProject(): { name: string; graph: MFGraph } {
  try {
    const raw = localStorage.getItem(PROJECT_KEY)
    if (raw) {
      const p = JSON.parse(raw)
      if (p && typeof p.name === 'string') {
        const checked = validateProjectGraph(p.graph)
        if (checked.ok) {
          return { name: p.name, graph: checked.graph }
        }
      }
    }
  } catch {
    // ignore corrupt storage
  }
  return { name: 'Untitled Model', graph: makeDefaultGraph() }
}

function persistProject(name: string, graph: MFGraph): void {
  try {
    localStorage.setItem(PROJECT_KEY, JSON.stringify({ name, graph }))
  } catch {
    // ignore storage quota errors
  }
}

function cloneGraph(g: MFGraph): MFGraph {
  return structuredClone(g)
}

const TERMINAL_JOB_STATUSES = new Set(['done', 'failed', 'stopped', 'error'])

function resolveNextJobStatus(
  current: string | null,
  incoming: string | null | undefined,
): string | null {
  if (!incoming) return current
  if (
    current &&
    TERMINAL_JOB_STATUSES.has(current) &&
    !TERMINAL_JOB_STATUSES.has(incoming)
  ) {
    return current
  }
  return incoming
}

function isAbortError(err: unknown): boolean {
  return (
    typeof err === 'object' &&
    err !== null &&
    'name' in err &&
    (err as { name?: unknown }).name === 'AbortError'
  )
}

export function exportKey(format: string, quantization: string): string {
  return `${format}::${quantization}`
}

let validateTimer: ReturnType<typeof setTimeout> | null = null
let validateSeq = 0
let validateAbortController: AbortController | null = null
let unsubscribeWs: (() => void) | null = null
let subscribedJobId: string | null = null

function closeJobWs(): void {
  if (unsubscribeWs) {
    unsubscribeWs()
    unsubscribeWs = null
  }
  subscribedJobId = null
}

export interface ModelFlowState {
  projectName: string
  graph: MFGraph
  selectedNodeId: string | null
  past: MFGraph[]
  future: MFGraph[]

  catalog: Catalog | null
  capabilities: Record<string, FrameworkCapability>
  geminiConfigured: boolean
  datasets: DatasetInfo[]
  builtins: BuiltinDatasetItem[]
  templates: TemplateMeta[]

  validation: ValidationResult | null
  validating: boolean
  suggestions: Suggestion[]
  nextCandidates: NextLayerCandidate[]
  llmAdvice: { advice_markdown: string; fixes: FixOp[] } | null
  llmLoading: boolean

  drawerOpen: boolean
  drawerTab: 'charts' | 'matrix' | 'exports' | 'code' | 'logs'
  suggestionsOpen: boolean
  settingsOpen: boolean
  settings: AppSettings

  activeJobId: string | null
  jobStatus: string | null
  jobFramework: FrameworkName | null
  jobEpochs: EpochRecord[]
  jobLogs: string[]
  jobExports: ExportResult[]
  pendingExports: string[]
  jobConfusion: ConfusionMatrix | null
  jobMetrics: Record<string, number | null> | null
  jobCode: { train_py: string | null; model_def_py: string | null }
  jobError: string | null

  toasts: ToastMessage[]

  bootstrap: () => Promise<void>
  setProjectName: (name: string) => void
  newProject: () => void
  importProject: (name: string, graph: MFGraph) => void
  setGraph: (graph: MFGraph, pushUndo?: boolean) => void
  setGraphSilently: (nodes: MFNode[], edges: MFEdge[]) => void
  pushUndoSnapshot: (snapshot: MFGraph) => void
  undo: () => void
  redo: () => void
  selectNode: (id: string | null) => void
  addNode: (type: string, x: number, y: number) => void
  insertNodeOnEdge: (edgeId: string, layerType: string) => void
  updateNodeParams: (id: string, patch: Record<string, unknown>, pushUndo?: boolean) => void
  switchFramework: (fw: FrameworkName) => void
  removeNode: (id: string) => void

  refreshDatasets: () => Promise<void>
  scheduleValidate: () => void
  runValidateAndSuggest: () => Promise<void>
  applyTemplate: (name: string) => Promise<void>
  applyFix: (fix: FixOp) => Promise<void>
  insertNextLayer: (layerType: string, params: Record<string, unknown>) => Promise<void>
  askGemini: () => Promise<void>

  startTraining: () => Promise<void>
  stopTraining: () => Promise<void>
  requestAdditionalExport: (spec: ExportSpec) => Promise<void>

  setDrawerOpen: (open: boolean) => void
  setDrawerTab: (tab: ModelFlowState['drawerTab']) => void
  setSuggestionsOpen: (open: boolean) => void
  setSettingsOpen: (open: boolean) => void
  updateSettings: (s: AppSettings) => void
  pushToast: (kind: ToastMessage['kind'], text: string) => void
  dismissToast: (id: string) => void
}

const init = loadInitialProject()

export const useStore = create<ModelFlowState>((set, get) => ({
  projectName: init.name,
  graph: init.graph,
  selectedNodeId: null,
  past: [],
  future: [],

  catalog: null,
  capabilities: {},
  geminiConfigured: false,
  datasets: [],
  builtins: [],
  templates: [],

  validation: null,
  validating: false,
  suggestions: [],
  nextCandidates: [],
  llmAdvice: null,
  llmLoading: false,

  drawerOpen: false,
  drawerTab: 'charts',
  suggestionsOpen: false,
  settingsOpen: false,
  settings: loadSettings(),

  activeJobId: null,
  jobStatus: null,
  jobFramework: null,
  jobEpochs: [],
  jobLogs: [],
  jobExports: [],
  pendingExports: [],
  jobConfusion: null,
  jobMetrics: null,
  jobCode: { train_py: null, model_def_py: null },
  jobError: null,

  toasts: [],

  bootstrap: async () => {
    try {
      const [health, catalog, datasets, builtins, templates] = await Promise.all([
        api.health(),
        api.catalog(),
        api.listDatasets(),
        api.listBuiltins(),
        api.templates(),
      ])
      set({
        catalog,
        capabilities: health.capabilities || catalog.capabilities || {},
        geminiConfigured: health.gemini_configured,
        datasets,
        builtins,
        templates,
      })
      await get().runValidateAndSuggest()
    } catch (err) {
      get().pushToast('error', `Failed to load backend: ${err instanceof Error ? err.message : String(err)}`)
    }
  },

  setProjectName: (name) => {
    set({ projectName: name })
    persistProject(name, get().graph)
  },

  newProject: () => {
    const g = makeDefaultGraph()
    set({
      projectName: 'Untitled Model',
      graph: g,
      selectedNodeId: null,
      past: [],
      future: [],
      llmAdvice: null,
    })
    persistProject('Untitled Model', g)
    get().scheduleValidate()
  },

  importProject: (name, graph) => {
    set({
      projectName: name,
      graph,
      selectedNodeId: null,
      past: [],
      future: [],
      llmAdvice: null,
    })
    persistProject(name, graph)
    get().scheduleValidate()
    get().pushToast('success', `Imported "${name}"`)
  },

  setGraph: (graph, pushUndo = true) => {
    const prev = get().graph
    set((s) => ({
      graph,
      past: pushUndo ? [...s.past.slice(-(MAX_HISTORY - 1)), cloneGraph(prev)] : s.past,
      future: pushUndo ? [] : s.future,
    }))
    persistProject(get().projectName, graph)
    get().scheduleValidate()
  },

  setGraphSilently: (nodes, edges) => {
    const graph: MFGraph = { version: 1, nodes, edges }
    set({ graph })
    persistProject(get().projectName, graph)
  },

  pushUndoSnapshot: (snapshot) => {
    set((s) => ({
      past: [...s.past.slice(-(MAX_HISTORY - 1)), cloneGraph(snapshot)],
      future: [],
    }))
  },

  undo: () => {
    const { past, graph, future } = get()
    if (past.length === 0) return
    const prev = past[past.length - 1]
    set({
      graph: prev,
      past: past.slice(0, -1),
      future: [cloneGraph(graph), ...future.slice(0, MAX_HISTORY - 1)],
    })
    persistProject(get().projectName, prev)
    get().scheduleValidate()
  },

  redo: () => {
    const { past, graph, future } = get()
    if (future.length === 0) return
    const next = future[0]
    set({
      graph: next,
      past: [...past, cloneGraph(graph)],
      future: future.slice(1),
    })
    persistProject(get().projectName, next)
    get().scheduleValidate()
  },

  selectNode: (id) => {
    set({ selectedNodeId: id })
    if (id) {
      api
        .suggestNext(get().graph, id)
        .then((cands) => {
          if (get().selectedNodeId === id) set({ nextCandidates: cands })
        })
        .catch(() => {})
    } else {
      set({ nextCandidates: [] })
    }
  },

  addNode: (type, x, y) => {
    const { catalog, graph } = get()
    if (type === 'Dataset' || type === 'Output' || type === 'Trainer') {
      if (graph.nodes.some((n) => n.type === type)) {
        get().pushToast('warning', `Graph already has a ${type} node.`)
        return
      }
    }
    const spec = catalog?.layers.find((l) => l.type === type)
    const id = `n_${Math.random().toString(36).slice(2, 8)}`
    const newNode: MFNode = {
      id,
      type,
      position: { x, y },
      params: defaultParamsFromCatalog(spec),
    }
    get().setGraph({ ...graph, nodes: [...graph.nodes, newNode] }, true)
    get().selectNode(id)
  },

  insertNodeOnEdge: (edgeId, layerType) => {
    const { catalog, graph } = get()
    if (layerType === 'Dataset' || layerType === 'Output' || layerType === 'Trainer') {
      get().pushToast('warning', `Cannot insert ${layerType} between existing nodes.`)
      return
    }
    const edge = graph.edges.find((e) => e.id === edgeId)
    if (!edge) return
    const src = graph.nodes.find((n) => n.id === edge.source)
    const tgt = graph.nodes.find((n) => n.id === edge.target)
    if (!src || !tgt) return
    if (tgt.type === 'Trainer') {
      get().pushToast('warning', 'Cannot insert a layer between Output and Trainer; insert before Output instead.')
      return
    }

    const trainer = graph.nodes.find((n) => n.type === 'Trainer')
    const framework = (trainer?.params.framework as FrameworkName) ?? 'tensorflow'
    const spec = catalog?.layers.find((l) => l.type === layerType)
    if (spec && !spec.frameworks.includes(framework)) {
      get().pushToast('warning', `${layerType} is not supported in ${framework}.`)
      return
    }

    const newId = `n_${Math.random().toString(36).slice(2, 8)}`
    const gap = tgt.position.x - src.position.x
    const needShift = gap < 460
    const shiftX = needShift ? 260 : 0
    const newX = needShift ? src.position.x + 260 : (src.position.x + tgt.position.x) / 2
    const newY = (src.position.y + tgt.position.y) / 2

    // Shift downstream nodes right only when the gap is too tight to avoid overlap
    const downstream = new Set<string>()
    if (shiftX > 0) {
      const adj = new Map<string, string[]>()
      for (const e of graph.edges) {
        const arr = adj.get(e.source) ?? []
        arr.push(e.target)
        adj.set(e.source, arr)
      }
      const stack = [tgt.id]
      while (stack.length > 0) {
        const curr = stack.pop()!
        if (downstream.has(curr)) continue
        downstream.add(curr)
        for (const nxt of adj.get(curr) ?? []) stack.push(nxt)
      }
    }

    const shiftedNodes = graph.nodes.map((n) =>
      downstream.has(n.id)
        ? { ...n, position: { x: n.position.x + shiftX, y: n.position.y } }
        : n,
    )
    const newNode: MFNode = {
      id: newId,
      type: layerType,
      position: { x: newX, y: newY },
      params: defaultParamsFromCatalog(spec),
    }

    const e1 = { id: `e_${Math.random().toString(36).slice(2, 8)}`, source: edge.source, target: newId }
    const e2 = { id: `e_${Math.random().toString(36).slice(2, 8)}`, source: newId, target: edge.target }
    const nextEdges = graph.edges.flatMap((e) => (e.id === edgeId ? [e1, e2] : [e]))

    get().setGraph({ ...graph, nodes: [...shiftedNodes, newNode], edges: nextEdges }, true)
    get().selectNode(newId)
  },

  updateNodeParams: (id, patch, pushUndo = true) => {
    const { graph } = get()
    const nextNodes = graph.nodes.map((n) =>
      n.id === id ? { ...n, params: { ...n.params, ...patch } } : n,
    )
    get().setGraph({ ...graph, nodes: nextNodes }, pushUndo)
  },

  switchFramework: (fw) => {
    const { graph, catalog } = get()
    const trainer = graph.nodes.find((n) => n.type === 'Trainer')
    if (!trainer) return
    const curOpt = String(trainer.params.optimizer ?? 'adam')
    const curLoss = String(trainer.params.loss ?? 'auto')

    const optSpec = catalog?.optimizers.find((o) => o.id === curOpt)
    const lossSpec = catalog?.losses.find((l) => l.id === curLoss)

    const nextParams: Record<string, unknown> = {
      ...trainer.params,
      framework: fw,
      exports:
        fw === 'pytorch'
          ? [{ format: 'pt_state_dict', quantization: 'none', options: {} }]
          : [{ format: 'keras', quantization: 'none', options: {} }],
    }

    const notes: string[] = [`Switched framework to ${fw === 'pytorch' ? 'PyTorch' : 'TensorFlow/Keras'}.`]
    if (optSpec && !optSpec.frameworks.includes(fw)) {
      nextParams.optimizer = 'adam'
      nextParams.optimizer_params = { beta_1: 0.9, beta_2: 0.999, epsilon: 1e-7 }
      notes.push(`Reset unsupported optimizer '${curOpt}' to 'adam'.`)
    }
    if (lossSpec && !lossSpec.frameworks.includes(fw)) {
      nextParams.loss = 'auto'
      notes.push(`Reset unsupported loss '${curLoss}' to 'auto'.`)
    }

    get().updateNodeParams(trainer.id, nextParams, true)
    get().pushToast('info', notes.join(' '))
  },

  removeNode: (id) => {
    const { graph } = get()
    const node = graph.nodes.find((n) => n.id === id)
    if (!node) return
    if (node.type === 'Dataset' || node.type === 'Output' || node.type === 'Trainer') {
      get().pushToast('warning', `Cannot delete required ${node.type} node.`)
      return
    }
    const nextNodes = graph.nodes.filter((n) => n.id !== id)
    const nextEdges = graph.edges.filter((e) => e.source !== id && e.target !== id)
    get().setGraph({ ...graph, nodes: nextNodes, edges: nextEdges }, true)
    if (get().selectedNodeId === id) set({ selectedNodeId: null, nextCandidates: [] })
  },

  refreshDatasets: async () => {
    try {
      const datasets = await api.listDatasets()
      set({ datasets })
    } catch {
      // ignore transient error
    }
  },

  scheduleValidate: () => {
    validateSeq += 1
    if (validateAbortController) {
      validateAbortController.abort()
      validateAbortController = null
    }
    if (validateTimer !== null) globalThis.clearTimeout(validateTimer)
    validateTimer = globalThis.setTimeout(() => {
      validateTimer = null
      void get().runValidateAndSuggest()
    }, 300)
  },

  runValidateAndSuggest: async () => {
    if (validateTimer !== null) {
      globalThis.clearTimeout(validateTimer)
      validateTimer = null
    }
    if (validateAbortController) {
      validateAbortController.abort()
    }
    const controller = new AbortController()
    validateAbortController = controller
    const seq = ++validateSeq
    const { graph, selectedNodeId } = get()
    set({ validating: true })
    try {
      const [validation, suggestions] = await Promise.all([
        api.validateGraph(graph, controller.signal),
        api.suggest(graph, controller.signal),
      ])
      if (seq !== validateSeq) return
      if (validateAbortController === controller) validateAbortController = null
      set({ validation, suggestions, validating: false })
      if (selectedNodeId && graph.nodes.some((n) => n.id === selectedNodeId)) {
        api
          .suggestNext(graph, selectedNodeId, controller.signal)
          .then((nextCandidates) => {
            if (seq === validateSeq && get().selectedNodeId === selectedNodeId) {
              set({ nextCandidates })
            }
          })
          .catch(() => {})
      } else {
        set({ nextCandidates: [] })
      }
    } catch (err) {
      if (seq !== validateSeq) return
      if (validateAbortController === controller) validateAbortController = null
      if (controller.signal.aborted || isAbortError(err)) {
        set({ validating: false })
        return
      }
      set({
        validation: null,
        suggestions: [],
        nextCandidates: [],
        validating: false,
      })
      get().pushToast(
        'error',
        `Validation failed: ${err instanceof Error ? err.message : String(err)}`,
      )
    }
  },

  applyTemplate: async (name) => {
    const { graph } = get()
    const ds = graph.nodes.find((n) => n.type === 'Dataset')
    const tr = graph.nodes.find((n) => n.type === 'Trainer')
    const dsId = String(ds?.params.dataset_id ?? '')
    const fw = (tr?.params.framework as FrameworkName) ?? 'tensorflow'
    try {
      const next = await api.applyTemplate(name, dsId, fw)
      get().setGraph(next, true)
      get().pushToast('success', `Applied template: ${name}`)
    } catch (err) {
      get().pushToast('error', `Template error: ${err instanceof Error ? err.message : String(err)}`)
    }
  },

  applyFix: async (fix) => {
    try {
      const next = await api.applyFix(get().graph, fix)
      get().setGraph(next, true)
      get().pushToast('success', 'Applied suggested fix.')
    } catch (err) {
      get().pushToast('error', `Fix failed: ${err instanceof Error ? err.message : String(err)}`)
    }
  },

  insertNextLayer: async (layerType, params) => {
    const { selectedNodeId } = get()
    if (!selectedNodeId) return
    await get().applyFix({
      op: 'insert_after',
      node_id: selectedNodeId,
      layer_type: layerType,
      params,
    })
  },

  askGemini: async () => {
    set({ llmLoading: true, llmAdvice: null })
    try {
      const res = await api.suggestLlm(get().graph)
      set({ llmAdvice: res, llmLoading: false })
    } catch (err) {
      set({ llmLoading: false })
      get().pushToast('error', `Gemini error: ${err instanceof Error ? err.message : String(err)}`)
    }
  },

  startTraining: async () => {
    const { graph } = get()
    closeJobWs()
    set({
      drawerOpen: true,
      drawerTab: 'charts',
      activeJobId: null,
      jobEpochs: [],
      jobLogs: [],
      jobExports: [],
      pendingExports: [],
      jobConfusion: null,
      jobMetrics: null,
      jobCode: { train_py: null, model_def_py: null },
      jobError: null,
      jobStatus: 'submitting',
    })
    try {
      const { job_id, status, framework } = await api.createJob(graph)
      set({ activeJobId: job_id, jobStatus: status, jobFramework: framework })
      attachJobSubscription(job_id, get, set)
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      set({ jobStatus: 'error', jobError: msg })
      get().pushToast('error', `Cannot start training: ${msg}`)
    }
  },

  stopTraining: async () => {
    const id = get().activeJobId
    if (!id) return
    try {
      await api.stopJob(id)
      get().pushToast('info', 'Stop signal sent.')
    } catch (err) {
      get().pushToast('error', `Stop failed: ${err instanceof Error ? err.message : String(err)}`)
    }
  },

  requestAdditionalExport: async (spec) => {
    const id = get().activeJobId
    if (!id) return
    const key = exportKey(spec.format, spec.quantization)
    if (get().pendingExports.includes(key)) return
    set((s) => ({ pendingExports: [...s.pendingExports, key] }))
    if (subscribedJobId !== id) {
      attachJobSubscription(id, get, set)
    }
    try {
      await api.exportJob(id, spec)
      get().pushToast('info', `Queued export: ${spec.format} (${spec.quantization})`)
    } catch (err) {
      set((s) => ({ pendingExports: s.pendingExports.filter((k) => k !== key) }))
      get().pushToast('error', `Export failed: ${err instanceof Error ? err.message : String(err)}`)
      if (TERMINAL_JOB_STATUSES.has(get().jobStatus ?? '') && get().pendingExports.length === 0) {
        closeJobWs()
      }
    }
  },

  setDrawerOpen: (open) => set({ drawerOpen: open }),
  setDrawerTab: (tab) => set({ drawerTab: tab }),
  setSuggestionsOpen: (open) => set({ suggestionsOpen: open }),
  setSettingsOpen: (open) => set({ settingsOpen: open }),
  updateSettings: (s) => {
    saveSettings(s)
    set({ settings: s })
  },

  pushToast: (kind, text) => {
    const id = Math.random().toString(36).slice(2, 9)
    set((s) => ({ toasts: [...s.toasts.slice(-4), { id, kind, text }] }))
    if (kind !== 'error') {
      globalThis.setTimeout(() => {
        get().dismissToast(id)
      }, 5000)
    }
  },
  dismissToast: (id) => {
    set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) }))
  },
}))

type StoreGet = () => ModelFlowState
type StoreSet = (
  partial: Partial<ModelFlowState> | ((state: ModelFlowState) => Partial<ModelFlowState>),
) => void

export function handleJobEvent(
  jobId: string,
  ev: import('./types').JobEvent,
  get: StoreGet,
  set: StoreSet,
): void {
  if (get().activeJobId !== jobId) return

  if (ev.type === 'status') {
    const nextStatus = resolveNextJobStatus(get().jobStatus, ev.status)
    set((s) => ({
      jobStatus: resolveNextJobStatus(s.jobStatus, ev.status),
      jobError:
        (nextStatus === 'failed' || nextStatus === 'error') && ev.message
          ? ev.message
          : s.jobError,
      jobLogs: ev.message ? [...s.jobLogs.slice(-400), `[status] ${ev.message}`] : s.jobLogs,
    }))
    if (nextStatus && TERMINAL_JOB_STATUSES.has(nextStatus) && get().pendingExports.length === 0) {
      closeJobWs()
    }
  } else if (ev.type === 'log' && ev.message) {
    set((s) => ({ jobLogs: [...s.jobLogs.slice(-400), ev.message!] }))
  } else if (ev.type === 'epoch' && ev.epoch !== undefined && ev.logs) {
    set((s) => {
      const exists = s.jobEpochs.some((e) => e.epoch === ev.epoch)
      const next = exists
        ? s.jobEpochs.map((e) => (e.epoch === ev.epoch ? { epoch: ev.epoch!, logs: ev.logs! } : e))
        : [...s.jobEpochs, { epoch: ev.epoch!, logs: ev.logs! }]
      return { jobEpochs: next }
    })
  } else if (ev.type === 'export' && ev.result) {
    const key = exportKey(ev.result.format, ev.result.quantization)
    set((s) => {
      const filtered = s.jobExports.filter(
        (r) => !(r.format === ev.result!.format && r.quantization === ev.result!.quantization),
      )
      return {
        jobExports: [...filtered, ev.result!],
        pendingExports: s.pendingExports.filter((k) => k !== key),
      }
    })
    if (ev.result.error) {
      get().pushToast('error', `Export ${ev.result.format} (${ev.result.quantization}) failed: ${ev.result.error}`)
    }
    if (TERMINAL_JOB_STATUSES.has(get().jobStatus ?? '') && get().pendingExports.length === 0) {
      closeJobWs()
    }
  } else if (ev.type === 'error') {
    const message = ev.message ?? 'Training error'
    if (ev.scope === 'export') {
      set((s) => ({
        jobLogs: [...s.jobLogs.slice(-400), `[EXPORT ERROR] ${message}`],
      }))
      get().pushToast('error', `Export error: ${message}`)
    } else {
      set((s) => ({
        jobStatus: 'error',
        jobError: message,
        pendingExports: [],
        jobLogs: [...s.jobLogs.slice(-400), `[ERROR] ${message}`],
      }))
      get().pushToast('error', message)
      closeJobWs()
    }
  } else if (ev.type === 'done') {
    if (ev.scope !== 'export') {
      set((s) => ({
        jobStatus: resolveNextJobStatus(s.jobStatus, 'done'),
      }))
    }
    if (get().pendingExports.length === 0) {
      closeJobWs()
    }
    api
      .getJob(jobId)
      .then((det) => {
        if (get().activeJobId !== jobId) return
        const nextStatus = resolveNextJobStatus(get().jobStatus, det.status)
        set((s) => ({
          jobStatus: nextStatus,
          jobExports: det.exports || [],
          jobConfusion: det.eval?.confusion_matrix ?? null,
          jobMetrics: det.eval?.metrics ?? null,
          jobCode: det.code || { train_py: null, model_def_py: null },
          jobEpochs: det.history?.epochs?.length ? det.history.epochs : s.jobEpochs,
          jobError: det.error ?? s.jobError,
        }))
        if (
          nextStatus &&
          TERMINAL_JOB_STATUSES.has(nextStatus) &&
          get().pendingExports.length === 0
        ) {
          closeJobWs()
        }
      })
      .catch((err) => {
        if (get().activeJobId !== jobId) return
        get().pushToast(
          'error',
          `Failed to load job details: ${err instanceof Error ? err.message : String(err)}`,
        )
      })
  }
}

function attachJobSubscription(jobId: string, get: StoreGet, set: StoreSet): void {
  closeJobWs()
  subscribedJobId = jobId
  unsubscribeWs = subscribeJob(
    jobId,
    (ev) => handleJobEvent(jobId, ev, get, set),
    (code) => {
      if (subscribedJobId === jobId) {
        subscribedJobId = null
        unsubscribeWs = null
      }
      if (get().activeJobId !== jobId) return

      const prevPending = get().pendingExports
      const hadPendingExports = prevPending.length > 0
      const wasActiveRun = !TERMINAL_JOB_STATUSES.has(get().jobStatus ?? '')

      if (hadPendingExports) {
        set({ pendingExports: [] })
      }

      if (code === 4403) {
        get().pushToast('error', 'WebSocket rejected (4403): non-local Origin is not allowed.')
        return
      }
      if (code === 4404) {
        if (wasActiveRun) {
          set((s) => ({
            jobStatus: resolveNextJobStatus(s.jobStatus, 'error'),
            jobError: s.jobError ?? 'Job not found on server.',
          }))
        }
        get().pushToast('error', 'Job stream closed (4404): job not found.')
        return
      }

      api
        .getJob(jobId)
        .then((det) => {
          if (get().activeJobId !== jobId) return
          const nextStatus = resolveNextJobStatus(get().jobStatus, det.status)
          const reconciledExports = det.exports || []
          set((s) => ({
            jobStatus: nextStatus,
            jobExports: reconciledExports,
            jobConfusion: det.eval?.confusion_matrix ?? null,
            jobMetrics: det.eval?.metrics ?? null,
            jobCode: det.code || { train_py: null, model_def_py: null },
            jobEpochs: det.history?.epochs?.length ? det.history.epochs : s.jobEpochs,
            jobError: det.error ?? s.jobError,
          }))
          const reconciledKeys = new Set(
            reconciledExports.map((r) => exportKey(r.format, r.quantization)),
          )
          const missingExports = prevPending.filter((k) => !reconciledKeys.has(k))
          const stillActive = !TERMINAL_JOB_STATUSES.has(nextStatus ?? '')
          if (
            stillActive ||
            missingExports.length > 0 ||
            (code !== 1000 && (wasActiveRun || hadPendingExports))
          ) {
            get().pushToast(
              'warning',
              stillActive
                ? 'Live job stream disconnected while job is still running. Status synced from server.'
                : 'Live job stream disconnected unexpectedly; synced latest job status from server.',
            )
          }
        })
        .catch((err) => {
          if (get().activeJobId !== jobId) return
          const detail = err instanceof Error ? err.message : String(err)
          if (wasActiveRun) {
            set((s) => ({
              jobStatus: resolveNextJobStatus(s.jobStatus, 'error'),
              jobError: s.jobError ?? `Disconnected from job stream: ${detail}`,
            }))
          }
          get().pushToast(
            'error',
            `Job stream disconnected and failed to sync status: ${detail}`,
          )
        })
    },
  )
}
