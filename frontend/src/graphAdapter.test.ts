import { describe, expect, it } from 'vitest'
import {
  findEdgeAtPoint,
  fromFlow,
  isValidMFConnection,
  layerSummary,
  makeDefaultGraph,
  toFlowEdges,
  toFlowNodes,
  wouldCreateCycle,
} from './graphAdapter'
import { useStore } from './store'

describe('graphAdapter', () => {
  it('round-trips MFGraph to React Flow nodes/edges and back', () => {
    const g = makeDefaultGraph()
    const nodes = toFlowNodes(g)
    const edges = toFlowEdges(g)
    const back = fromFlow(nodes, edges)
    expect(back.nodes.map((n) => n.id)).toEqual(g.nodes.map((n) => n.id))
    expect(back.nodes.map((n) => n.type)).toEqual(g.nodes.map((n) => n.type))
    expect(back.edges).toEqual(g.edges)
  })

  it('detects cycles correctly', () => {
    const g = makeDefaultGraph()
    expect(wouldCreateCycle(g.edges, 'n3', 'n1')).toBe(true)
    expect(wouldCreateCycle(g.edges, 'n2', 'n2')).toBe(true)
    expect(wouldCreateCycle(g.edges, 'n1', 'n3')).toBe(false)
  })

  it('enforces connection rules (no cycle, no edge into Dataset, no edge out of Trainer)', () => {
    const g = makeDefaultGraph()
    expect(isValidMFConnection(g.nodes, g.edges, 'n2', 'n1', null)).toBe(false)
    expect(isValidMFConnection(g.nodes, g.edges, 'n4', 'n2', null)).toBe(false)
    expect(isValidMFConnection(g.nodes, g.edges, 'n1', 'n2', null)).toBe(false) // duplicate / already has input
    expect(isValidMFConnection(g.nodes, g.edges, 'n2', 'n4', null)).toBe(false) // only Output -> Trainer

    // Allow Add node to accept multiple inputs
    const withAdd = {
      ...g,
      nodes: [...g.nodes, { id: 'n_add', type: 'Add', position: { x: 0, y: 100 }, params: {} }],
      edges: [...g.edges, { id: 'ea1', source: 'n1', target: 'n_add' }],
    }
    expect(isValidMFConnection(withAdd.nodes, withAdd.edges, 'n2', 'n_add', null)).toBe(true)
  })

  it('formats layer summaries cleanly', () => {
    expect(layerSummary('Conv2D', { filters: 32, kernel_size: [3, 3], activation: 'relu' })).toBe(
      '32 @ 3×3 · relu',
    )
    expect(layerSummary('Dense', { units: 128, activation: 'swish' })).toBe('128 units · swish')
  })
})

describe('store undo/redo and framework switching', () => {
  it('pushes undo/redo snapshots and swaps default exports on framework change', () => {
    useStore.getState().newProject()
    const g0 = useStore.getState().graph
    expect(g0.nodes.find((n) => n.type === 'Trainer')?.params.framework).toBe('tensorflow')

    useStore.getState().switchFramework('pytorch')
    const g1 = useStore.getState().graph
    const tr1 = g1.nodes.find((n) => n.type === 'Trainer')!
    expect(tr1.params.framework).toBe('pytorch')
    expect(tr1.params.exports).toEqual([{ format: 'pt_state_dict', quantization: 'none', options: {} }])

    useStore.getState().undo()
    expect(useStore.getState().graph.nodes.find((n) => n.type === 'Trainer')?.params.framework).toBe(
      'tensorflow',
    )

    useStore.getState().redo()
    expect(useStore.getState().graph.nodes.find((n) => n.type === 'Trainer')?.params.framework).toBe(
      'pytorch',
    )
  })

  it('inserts a node between connected nodes, shifts downstream, supports undo, and blocks Output->Trainer', () => {
    useStore.getState().newProject()
    const g0 = useStore.getState().graph
    expect(g0.nodes).toHaveLength(4)
    expect(g0.edges).toHaveLength(3)

    // e2 connects n2 (Dense, x=260) -> n3 (Output, x=520)
    useStore.getState().insertNodeOnEdge('e2', 'Dropout')
    const g1 = useStore.getState().graph
    expect(g1.nodes).toHaveLength(5)
    expect(g1.edges).toHaveLength(4)
    const inserted = g1.nodes.find((n) => n.type === 'Dropout')!
    expect(inserted).toBeTruthy()
    expect(inserted.position.x).toBe(520)
    expect(g1.nodes.find((n) => n.id === 'n3')!.position.x).toBe(780)
    expect(g1.edges.some((e) => e.source === 'n2' && e.target === inserted.id)).toBe(true)
    expect(g1.edges.some((e) => e.source === inserted.id && e.target === 'n3')).toBe(true)

    // Undo restores original graph
    useStore.getState().undo()
    expect(useStore.getState().graph.nodes).toHaveLength(4)
    expect(useStore.getState().graph.edges).toHaveLength(3)

    // Cannot insert between Output -> Trainer (e3)
    useStore.getState().insertNodeOnEdge('e3', 'Dropout')
    expect(useStore.getState().graph.nodes).toHaveLength(4)

    // findEdgeAtPoint finds e1 midpoint and ignores Output->Trainer
    const fnodes = toFlowNodes(useStore.getState().graph)
    const fedges = toFlowEdges(useStore.getState().graph)
    expect(findEdgeAtPoint(fnodes, fedges, { x: 228, y: 36 })).toBe('e1')
    expect(findEdgeAtPoint(fnodes, fedges, { x: 748, y: 36 })).toBeNull()
  })
})
