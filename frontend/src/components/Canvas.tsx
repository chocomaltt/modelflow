import { useCallback, useEffect, useState } from 'react'
import {
  Background,
  BackgroundVariant,
  Controls,
  MiniMap,
  ReactFlow,
  ReactFlowProvider,
  useReactFlow,
  type Connection,
  type EdgeChangeset,
  type IsValidConnection,
  type NodeChangeset,
  type NodeTypes,
} from '@xyflow/react'
import {
  fromFlow,
  isValidMFConnection,
  toFlowEdges,
  toFlowNodes,
  type FlowEdge,
  type FlowNode,
} from '../graphAdapter'
import { useStore } from '../store'
import { LayerNode } from './LayerNode'

const nodeTypes: NodeTypes = {
  layer: LayerNode as unknown as NodeTypes[string],
}

function CanvasInner() {
  const { screenToFlowPosition, fitView } = useReactFlow<FlowNode, FlowEdge>()
  const graph = useStore((s) => s.graph)
  const selectedNodeId = useStore((s) => s.selectedNodeId)
  const catalog = useStore((s) => s.catalog)
  const setGraph = useStore((s) => s.setGraph)
  const setGraphSilently = useStore((s) => s.setGraphSilently)
  const pushUndoSnapshot = useStore((s) => s.pushUndoSnapshot)
  const selectNode = useStore((s) => s.selectNode)
  const addNode = useStore((s) => s.addNode)
  const scheduleValidate = useStore((s) => s.scheduleValidate)
  const drawerOpen = useStore((s) => s.drawerOpen)
  const undo = useStore((s) => s.undo)
  const redo = useStore((s) => s.redo)

  const [rfNodes, setRfNodes] = useState<FlowNode[]>(() =>
    toFlowNodes(graph).map((n) => ({ ...n, selected: n.id === selectedNodeId })),
  )
  const [rfEdges, setRfEdges] = useState<FlowEdge[]>(() => toFlowEdges(graph))

  // Sync store graph -> React Flow state while preserving React Flow's `measured` dimensions
  useEffect(() => {
    setRfNodes((prev) => {
      const prevById = new Map(prev.map((n) => [n.id, n]))
      return toFlowNodes(graph).map((n) => {
        const existing = prevById.get(n.id)
        return existing
          ? {
              ...n,
              selected: n.id === selectedNodeId,
              measured: existing.measured,
              width: existing.width,
              height: existing.height,
            }
          : { ...n, selected: n.id === selectedNodeId }
      })
    })
    setRfEdges(toFlowEdges(graph))
  }, [graph, selectedNodeId])

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      const inInput =
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable)
      if (inInput) return
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault()
        if (e.shiftKey) redo()
        else undo()
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [undo, redo])

  const onNodesChange = useCallback(
    (changes: NodeChangeset<FlowNode>) => {
      const list = changes.toArray()
      for (const ch of list) {
        if (ch.type === 'select' && ch.selected) {
          selectNode(ch.id)
        }
      }

      const hasRemove = list.some((c) => c.type === 'remove')
      const hasDragEnd = list.some((c) => c.type === 'position' && c.dragging === false)

      setRfNodes((prev) => {
        let next = changes.applyTo(prev)
        if (hasRemove) {
          // Restore any accidentally removed required singleton nodes
          const missingSingletons = prev.filter(
            (p) =>
              (p.data.mfType === 'Dataset' ||
                p.data.mfType === 'Output' ||
                p.data.mfType === 'Trainer') &&
              !next.some((n) => n.id === p.id),
          )
          if (missingSingletons.length > 0) {
            next = [...next, ...missingSingletons]
          }
        }
        if (hasRemove) {
          const liveIds = new Set(next.map((n) => n.id))
          const mf = fromFlow(next, rfEdges)
          const cleanEdges = mf.edges.filter((e) => liveIds.has(e.source) && liveIds.has(e.target))
          queueMicrotask(() => setGraph({ ...mf, edges: cleanEdges }, true))
        } else if (hasDragEnd) {
          const mf = fromFlow(next, rfEdges)
          queueMicrotask(() => setGraphSilently(mf.nodes, mf.edges))
        }
        return next
      })
    },
    [rfEdges, selectNode, setGraph, setGraphSilently],
  )

  const onEdgesChange = useCallback(
    (changes: EdgeChangeset<FlowEdge>) => {
      const list = changes.toArray()
      const hasRemove = list.some((c) => c.type === 'remove')
      setRfEdges((prev) => {
        const next = changes.applyTo(prev)
        if (hasRemove) {
          const mf = fromFlow(rfNodes, next)
          queueMicrotask(() => setGraph(mf, true))
        }
        return next
      })
    },
    [rfNodes, setGraph],
  )

  const isValidConnection = useCallback<IsValidConnection<FlowEdge>>(
    (conn) => isValidMFConnection(graph.nodes, graph.edges, conn.source, conn.target, catalog),
    [graph.nodes, graph.edges, catalog],
  )

  const onConnect = useCallback(
    (conn: Connection) => {
      if (!isValidMFConnection(graph.nodes, graph.edges, conn.source, conn.target, catalog)) return
      const id = `e_${Math.random().toString(36).slice(2, 8)}`
      const nextEdges = [
        ...graph.edges,
        { id, source: conn.source!, target: conn.target! },
      ]
      setGraph({ ...graph, edges: nextEdges }, true)
      scheduleValidate()
    },
    [graph, catalog, setGraph, scheduleValidate],
  )

  const onNodeDragStart = useCallback(() => {
    pushUndoSnapshot(graph)
  }, [graph, pushUndoSnapshot])

  const onDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    e.dataTransfer.dropEffect = 'move'
  }, [])

  const onDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault()
      const layerType = e.dataTransfer.getData('application/modelflow')
      if (!layerType) return
      const pos = screenToFlowPosition({ x: e.clientX, y: e.clientY })
      addNode(layerType, pos.x - 95, pos.y - 30)
    },
    [screenToFlowPosition, addNode],
  )

  // Fit view smoothly when node count or drawer layout changes
  useEffect(() => {
    const t = window.setTimeout(() => fitView({ padding: 0.22, duration: 220 }), 120)
    return () => window.clearTimeout(t)
  }, [graph.nodes.length, drawerOpen, fitView])

  return (
    <div className="relative h-full flex-1 bg-[#090b10]" onDragOver={onDragOver} onDrop={onDrop}>
      <ReactFlow
        nodes={rfNodes}
        edges={rfEdges}
        nodeTypes={nodeTypes}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        onConnect={onConnect}
        onNodeDragStart={onNodeDragStart}
        isValidConnection={isValidConnection}
        onPaneClick={() => selectNode(null)}
        fitView
        fitViewOptions={{ padding: 0.22 }}
        deleteKeyCode={['Backspace', 'Delete']}
        proOptions={{ hideAttribution: true }}
      >
        <Background variant={BackgroundVariant.Dots} gap={20} size={1.2} color="#1e293b" />
        <Controls position="bottom-left" />
        <MiniMap
          position="top-right"
          pannable
          zoomable
          style={{ width: 140, height: 86 }}
          nodeColor="#334155"
          maskColor="rgba(9, 11, 16, 0.7)"
        />
      </ReactFlow>
    </div>
  )
}

export function Canvas() {
  return (
    <ReactFlowProvider>
      <CanvasInner />
    </ReactFlowProvider>
  )
}
