import type { Edge as RFEdge, Node as RFNode } from '@xyflow/react'
import type { Catalog, LayerSpec, MFEdge, MFGraph, MFNode } from './types'

export interface LayerNodeData extends Record<string, unknown> {
  mfType: string
  params: Record<string, unknown>
}

export type FlowNode = RFNode<LayerNodeData, 'layer'>
export type FlowEdge = RFEdge

export function toFlowNodes(graph: MFGraph): FlowNode[] {
  return graph.nodes.map((n) => ({
    id: n.id,
    type: 'layer',
    position: { x: n.position.x, y: n.position.y },
    data: {
      mfType: n.type,
      params: n.params,
    },
  }))
}

export function toFlowEdges(graph: MFGraph): FlowEdge[] {
  return graph.edges.map((e) => ({
    id: e.id,
    source: e.source,
    target: e.target,
    animated: false,
    style: { stroke: '#64748b', strokeWidth: 2 },
  }))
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
