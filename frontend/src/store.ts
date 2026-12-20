import { create } from 'zustand'
import { api, loadSettings, saveSettings, subscribeJob } from './api'
import { defaultParamsFromCatalog, makeDefaultGraph } from './graphAdapter'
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
      if (p && typeof p.name === 'string' && p.graph && Array.isArray(p.graph.nodes)) {
        return p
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

let validateTimer: number | null = null
let unsubscribeWs: (() => void) | null = null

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
  jobConfusion: ConfusionMatrix | null
  jobMetrics: Record<string, number> | null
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
    if (validateTimer !== null) window.clearTimeout(validateTimer)
    validateTimer = window.setTimeout(() => {
      get().runValidateAndSuggest()
    }, 300)
  },

  runValidateAndSuggest: async () => {
    const { graph, selectedNodeId } = get()
    set({ validating: true })
    try {
      const [validation, suggestions] = await Promise.all([
        api.validateGraph(graph),
        api.suggest(graph),
      ])
      set({ validation, suggestions, validating: false })
      if (selectedNodeId && graph.nodes.some((n) => n.id === selectedNodeId)) {
        api
          .suggestNext(graph, selectedNodeId)
          .then((nextCandidates) => {
            if (get().selectedNodeId === selectedNodeId) set({ nextCandidates })
          })
          .catch(() => {})
      }
    } catch {
      set({ validating: false })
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
    if (unsubscribeWs) {
      unsubscribeWs()
      unsubscribeWs = null
    }
    set({
      drawerOpen: true,
      drawerTab: 'charts',
      jobEpochs: [],
      jobLogs: [],
      jobExports: [],
      jobConfusion: null,
      jobMetrics: null,
      jobCode: { train_py: null, model_def_py: null },
      jobError: null,
      jobStatus: 'submitting',
    })
    try {
      const { job_id, status, framework } = await api.createJob(graph)
      set({ activeJobId: job_id, jobStatus: status, jobFramework: framework })

      unsubscribeWs = subscribeJob(job_id, (ev) => {
        if (ev.type === 'status') {
          set((s) => ({
            jobStatus: ev.status ?? s.jobStatus,
            jobLogs: ev.message ? [...s.jobLogs, `[status] ${ev.message}`] : s.jobLogs,
          }))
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
          set((s) => {
            const filtered = s.jobExports.filter(
              (r) => !(r.format === ev.result!.format && r.quantization === ev.result!.quantization),
            )
            return { jobExports: [...filtered, ev.result!] }
          })
        } else if (ev.type === 'error') {
          set((s) => ({
            jobStatus: 'error',
            jobError: ev.message ?? 'Training error',
            jobLogs: [...s.jobLogs, `[ERROR] ${ev.message ?? 'Training error'}`],
          }))
          get().pushToast('error', ev.message ?? 'Training failed')
        } else if (ev.type === 'done') {
          api
            .getJob(job_id)
            .then((det) => {
              set({
                jobStatus: det.status,
                jobExports: det.exports || [],
                jobConfusion: det.eval?.confusion_matrix ?? null,
                jobMetrics: det.eval?.metrics ?? null,
                jobCode: det.code || { train_py: null, model_def_py: null },
                jobEpochs: det.history?.epochs?.length ? det.history.epochs : get().jobEpochs,
              })
            })
            .catch(() => {})
        }
      })
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      set({ jobStatus: 'error', jobError: msg })
      get().pushToast('error', `Cannot start training: ${msg.slice(0, 180)}`)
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
    try {
      await api.exportJob(id, spec)
      get().pushToast('info', `Queued export: ${spec.format} (${spec.quantization})`)
    } catch (err) {
      get().pushToast('error', `Export failed: ${err instanceof Error ? err.message : String(err)}`)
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
    window.setTimeout(() => {
      get().dismissToast(id)
    }, 5000)
  },
  dismissToast: (id) => {
    set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) }))
  },
}))
