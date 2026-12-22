import type { Edge as RFEdge, Node as RFNode } from '@xyflow/react'
import type { Catalog, LayerSpec, MFEdge, MFGraph, MFNode } from './types'

export interface LayerNodeData extends Record<string, unknown> {
  mfType: string
  params: Record<string, unknown>
}

export type FlowNode = RFNode<LayerNodeData, 'layer'>
export type FlowEdge = RFEdge

export const SINGLETON_NODE_TYPES = new Set(['Dataset', 'Output', 'Trainer'])

export function isSingletonNodeType(type: string): boolean {
  return SINGLETON_NODE_TYPES.has(type)
}

export function toFlowNodes(graph: MFGraph): FlowNode[] {
  return graph.nodes.map((n) => ({
    id: n.id,
    type: 'layer',
    position: { x: n.position.x, y: n.position.y },
    deletable: !SINGLETON_NODE_TYPES.has(n.type),
    data: {
      mfType: n.type,
      params: n.params,
    },
  }))
}

export function filterDeletableElements(
  candidateNodes: FlowNode[],
  candidateEdges: FlowEdge[],
  allNodes: FlowNode[],
): {
  nodes: FlowNode[]
  edges: FlowEdge[]
  blockedSingletons: FlowNode[]
} {
  const blockedMap = new Map<string, FlowNode>()
  for (const n of candidateNodes) {
    if (SINGLETON_NODE_TYPES.has(n.data.mfType)) {
      blockedMap.set(n.id, n)
    }
  }
  for (const n of allNodes) {
    if (n.selected && SINGLETON_NODE_TYPES.has(n.data.mfType)) {
      blockedMap.set(n.id, n)
    }
  }
  const blockedSingletons = Array.from(blockedMap.values())
  const allowedNodes = candidateNodes.filter((n) => !SINGLETON_NODE_TYPES.has(n.data.mfType))
  const allowedNodeIds = new Set(allowedNodes.map((n) => n.id))

  const allowedEdges = candidateEdges.filter((e) => {
    const touchesBlocked = blockedMap.has(e.source) || blockedMap.has(e.target)
    if (!touchesBlocked) return true
    return allowedNodeIds.has(e.source) || allowedNodeIds.has(e.target)
  })

  return { nodes: allowedNodes, edges: allowedEdges, blockedSingletons }
}

export function toFlowEdges(graph: MFGraph): FlowEdge[] {
  return graph.edges.map((e) => ({
    id: e.id,
    source: e.source,
    target: e.target,
    type: 'insertable',
    animated: false,
    style: { stroke: '#64748b', strokeWidth: 2 },
  }))
}

export function findEdgeAtPoint(
  nodes: FlowNode[],
  edges: FlowEdge[],
  point: { x: number; y: number },
  threshold = 42,
): string | null {
  const byId = new Map(nodes.map((n) => [n.id, n]))
  let bestId: string | null = null
  let bestDist = threshold

  for (const e of edges) {
    const src = byId.get(e.source)
    const tgt = byId.get(e.target)
    if (!src || !tgt) continue
    if (tgt.data.mfType === 'Trainer') continue

    const sw = src.measured?.width ?? src.width ?? 196
    const sh = src.measured?.height ?? src.height ?? 72
    const th = tgt.measured?.height ?? tgt.height ?? 72

    const x0 = src.position.x + sw
    const y0 = src.position.y + sh / 2
    const x3 = tgt.position.x
    const y3 = tgt.position.y + th / 2
    const cx = Math.max(40, Math.abs(x3 - x0) * 0.5)
    const x1 = x0 + cx
    const y1 = y0
    const x2 = x3 - cx
    const y2 = y3

    for (let i = 0; i <= 12; i++) {
      const t = i / 12
      const mt = 1 - t
      const bx = mt * mt * mt * x0 + 3 * mt * mt * t * x1 + 3 * mt * t * t * x2 + t * t * t * x3
      const by = mt * mt * mt * y0 + 3 * mt * mt * t * y1 + 3 * mt * t * t * y2 + t * t * t * y3
      const dist = Math.hypot(point.x - bx, point.y - by)
      if (dist <= bestDist) {
        bestDist = dist
        bestId = e.id
      }
    }
  }
  return bestId
}

export function fromFlow(nodes: FlowNode[], edges: FlowEdge[]): MFGraph {
  const mfNodes: MFNode[] = nodes.map((n) => ({
    id: n.id,
    type: n.data.mfType,
    position: { x: n.position.x, y: n.position.y },
    params: n.data.params,
  }))
  const mfEdges: MFEdge[] = edges.map((e) => ({
    id: e.id,
    source: e.source,
    target: e.target,
  }))
  return { version: 1, nodes: mfNodes, edges: mfEdges }
}

export function validateProjectGraph(
  raw: unknown,
): { ok: true; graph: MFGraph } | { ok: false; error: string } {
  if (!raw || typeof raw !== 'object') {
    return { ok: false, error: 'Project graph must be a JSON object.' }
  }
  const g = raw as Record<string, unknown>
  if (!Array.isArray(g.nodes) || !Array.isArray(g.edges)) {
    return { ok: false, error: 'Project graph must contain "nodes" and "edges" arrays.' }
  }
  const nodeIds = new Set<string>()
  const nodes: MFNode[] = []
  for (let i = 0; i < g.nodes.length; i++) {
    const n = g.nodes[i] as Record<string, unknown> | null
    if (!n || typeof n !== 'object') {
      return { ok: false, error: `Node at index ${i} is not an object.` }
    }
    if (typeof n.id !== 'string' || !n.id.trim()) {
      return { ok: false, error: `Node at index ${i} is missing a valid string "id".` }
    }
    if (nodeIds.has(n.id)) {
      return { ok: false, error: `Duplicate node id "${n.id}".` }
    }
    if (typeof n.type !== 'string' || !n.type.trim()) {
      return { ok: false, error: `Node "${n.id}" is missing a valid string "type".` }
    }
    const pos = n.position as Record<string, unknown> | null
    if (
      !pos ||
      typeof pos !== 'object' ||
      typeof pos.x !== 'number' ||
      !Number.isFinite(pos.x) ||
      typeof pos.y !== 'number' ||
      !Number.isFinite(pos.y)
    ) {
      return { ok: false, error: `Node "${n.id}" has invalid position coordinates.` }
    }
    const params =
      n.params && typeof n.params === 'object' && !Array.isArray(n.params)
        ? (n.params as Record<string, unknown>)
        : {}
    nodeIds.add(n.id)
    nodes.push({
      id: n.id,
      type: n.type,
      position: { x: pos.x, y: pos.y },
      params,
    })
  }

  const edgeIds = new Set<string>()
  const edges: MFEdge[] = []
  for (let i = 0; i < g.edges.length; i++) {
    const e = g.edges[i] as Record<string, unknown> | null
    if (!e || typeof e !== 'object') {
      return { ok: false, error: `Edge at index ${i} is not an object.` }
    }
    if (typeof e.id !== 'string' || !e.id.trim()) {
      return { ok: false, error: `Edge at index ${i} is missing a valid string "id".` }
    }
    if (edgeIds.has(e.id)) {
      return { ok: false, error: `Duplicate edge id "${e.id}".` }
    }
    if (typeof e.source !== 'string' || !nodeIds.has(e.source)) {
      return { ok: false, error: `Edge "${e.id}" references unknown source node "${String(e.source)}".` }
    }
    if (typeof e.target !== 'string' || !nodeIds.has(e.target)) {
      return { ok: false, error: `Edge "${e.id}" references unknown target node "${String(e.target)}".` }
    }
    edgeIds.add(e.id)
    edges.push({ id: e.id, source: e.source, target: e.target })
  }

  return {
    ok: true,
    graph: {
      version: typeof g.version === 'number' && Number.isFinite(g.version) ? g.version : 1,
      nodes,
      edges,
    },
  }
}

export function defaultParamsFromCatalog(spec?: LayerSpec): Record<string, unknown> {
  if (!spec) return {}
  const out: Record<string, unknown> = {}
  for (const p of spec.params) {
    out[p.name] = structuredClone(p.default)
  }
  return out
}

export function wouldCreateCycle(edges: MFEdge[], source: string, target: string): boolean {
  if (source === target) return true
  const adj = new Map<string, string[]>()
  for (const e of edges) {
    const arr = adj.get(e.source) ?? []
    arr.push(e.target)
    adj.set(e.source, arr)
  }
  // DFS from target to see if we can reach source
  const stack = [target]
  const visited = new Set<string>()
  while (stack.length > 0) {
    const curr = stack.pop()!
    if (curr === source) return true
    if (visited.has(curr)) continue
    visited.add(curr)
    for (const nxt of adj.get(curr) ?? []) {
      stack.push(nxt)
    }
  }
  return false
}

export function isValidMFConnection(
  nodes: MFNode[],
  edges: MFEdge[],
  source: string | null,
  target: string | null,
  catalog: Catalog | null,
): boolean {
  if (!source || !target || source === target) return false
  const srcNode = nodes.find((n) => n.id === source)
  const tgtNode = nodes.find((n) => n.id === target)
  if (!srcNode || !tgtNode) return false
  if (tgtNode.type === 'Dataset') return false
  if (srcNode.type === 'Trainer') return false
  if (srcNode.type === 'Output' && tgtNode.type !== 'Trainer') return false
  if (tgtNode.type === 'Trainer' && srcNode.type !== 'Output') return false

  // Duplicate edge check
  if (edges.some((e) => e.source === source && e.target === target)) return false

  // Input cardinality check
  const tgtSpec = catalog?.layers.find((l) => l.type === tgtNode.type)
  const acceptsMany = tgtSpec ? tgtSpec.inputs === 'many' : tgtNode.type === 'Add' || tgtNode.type === 'Concatenate'
  if (!acceptsMany && edges.some((e) => e.target === target)) return false

  if (wouldCreateCycle(edges, source, target)) return false
  return true
}

export function formatShape(shape: (number | null)[] | null | undefined): string {
  if (!shape || shape.length === 0) return '—'
  return `(${shape.map((d) => (d === null ? '?' : String(d))).join(', ')})`
}

export function formatParams(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`
  return String(n)
}

export function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${bytes} B`
}

export function categoryColor(category: string): string {
  switch (category) {
    case 'Input/Output':
      return '#0ea5e9'
    case 'Core':
      return '#8b5cf6'
    case 'Convolution':
      return '#f97316'
    case 'Pooling':
      return '#eab308'
    case 'Reshape':
      return '#14b8a6'
    case 'Regularization':
      return '#ec4899'
    case 'Normalization':
      return '#06b6d4'
    case 'Sequence':
      return '#22c55e'
    case 'Merge':
      return '#6366f1'
    default:
      return '#64748b'
  }
}

export function layerSummary(type: string, params: Record<string, unknown>): string {
  switch (type) {
    case 'Dataset':
      return params.dataset_id ? String(params.dataset_id) : 'No dataset'
    case 'Dense':
      return `${params.units ?? 64} units · ${params.activation ?? 'relu'}`
    case 'Conv2D': {
      const k = Array.isArray(params.kernel_size) ? params.kernel_size.join('×') : '3×3'
      return `${params.filters ?? 32} @ ${k} · ${params.activation ?? 'relu'}`
    }
    case 'Conv1D':
      return `${params.filters ?? 32} @ ${params.kernel_size ?? 3} · ${params.activation ?? 'relu'}`
    case 'MaxPooling2D':
    case 'AveragePooling2D': {
      const ps = Array.isArray(params.pool_size) ? params.pool_size.join('×') : '2×2'
      return `pool ${ps} · ${params.padding ?? 'valid'}`
    }
    case 'MaxPooling1D':
      return `pool ${params.pool_size ?? 2} · ${params.padding ?? 'valid'}`
    case 'Dropout':
      return `rate ${params.rate ?? 0.3}`
    case 'LeakyReLU':
      return `alpha ${params.negative_slope ?? 0.2}`
    case 'Activation':
      return String(params.activation ?? 'relu')
    case 'Embedding':
      return `${params.input_dim ?? 'auto'} → ${params.output_dim ?? 64}`
    case 'LSTM':
    case 'GRU':
      return `${params.units ?? 64} units${params.return_sequences ? ' · seq' : ''}`
    case 'Bidirectional':
      return `${String(params.cell ?? 'lstm').toUpperCase()} ${params.units ?? 64}${params.return_sequences ? ' · seq' : ''}`
    case 'Reshape':
      return Array.isArray(params.target_shape) ? `→ (${params.target_shape.join(',')})` : 'reshape'
    case 'Output':
      return `${params.units ?? 'auto'} · ${params.activation ?? 'auto'}`
    case 'Trainer': {
      const fw = params.framework === 'pytorch' ? 'PyTorch' : 'TF/Keras'
      const exps = Array.isArray(params.exports) ? params.exports.length : 0
      return `${fw} · ${params.optimizer ?? 'adam'} · ${params.epochs ?? 10}ep · ${exps} exp`
    }
    default:
      return ''
  }
}

export function makeDefaultGraph(): MFGraph {
  return {
    version: 1,
    nodes: [
      { id: 'n1', type: 'Dataset', position: { x: 0, y: 0 }, params: { dataset_id: '' } },
      {
        id: 'n2',
        type: 'Dense',
        position: { x: 260, y: 0 },
        params: {
          units: 64,
          activation: 'relu',
          use_bias: true,
          kernel_initializer: 'glorot_uniform',
          l1: 0,
          l2: 0,
        },
      },
      {
        id: 'n3',
        type: 'Output',
        position: { x: 520, y: 0 },
        params: {
          units: 'auto',
          activation: 'auto',
          use_bias: true,
          kernel_initializer: 'glorot_uniform',
          l1: 0,
          l2: 0,
        },
      },
      {
        id: 'n4',
        type: 'Trainer',
        position: { x: 780, y: 0 },
        params: {
          framework: 'tensorflow',
          optimizer: 'adam',
          optimizer_params: { beta_1: 0.9, beta_2: 0.999, epsilon: 1e-7 },
          learning_rate: 0.001,
          loss: 'auto',
          metrics: ['auto'],
          epochs: 10,
          batch_size: 32,
          early_stopping_patience: 0,
          mixed_precision: false,
          seed: 42,
          exports: [{ format: 'keras', quantization: 'none', options: {} }],
        },
      },
    ],
    edges: [
      { id: 'e1', source: 'n1', target: 'n2' },
      { id: 'e2', source: 'n2', target: 'n3' },
      { id: 'e3', source: 'n3', target: 'n4' },
    ],
  }
}
