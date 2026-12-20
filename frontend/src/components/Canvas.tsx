import { useCallback, useEffect, useMemo } from 'react'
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
  const undo = useStore((s) => s.undo)
  const redo = useStore((s) => s.redo)

  const rfNodes = useMemo<FlowNode[]>(
    () =>
      toFlowNodes(graph).map((n) => ({
        ...n,
        selected: n.id === selectedNodeId,
      })),
    [graph, selectedNodeId],
  )
  const rfEdges = useMemo<FlowEdge[]>(() => toFlowEdges(graph), [graph])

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
      // Handle selection updates cleanly
      for (const ch of list) {
        if (ch.type === 'select' && ch.selected) {
          selectNode(ch.id)
        }
      }
      // Prevent deleting required singleton nodes
      const hasRemove = list.some((c) => c.type === 'remove')
      const filtered = hasRemove
        ? list.filter((c) => {
            if (c.type !== 'remove') return true
            const n = graph.nodes.find((gn) => gn.id === c.id)
            return n && n.type !== 'Dataset' && n.type !== 'Output' && n.type !== 'Trainer'
          })
        : list
      if (filtered.length === 0) return

      const nextRfNodes =
        filtered.length === list.length
          ? changes.applyTo(rfNodes)
          : rfNodes.filter(
              (n) => !filtered.some((c) => c.type === 'remove' && c.id === n.id),
            )
      const next = fromFlow(nextRfNodes, rfEdges)
      // Remove orphan edges if nodes were removed
      const liveIds = new Set(next.nodes.map((n) => n.id))
      const cleanEdges = next.edges.filter((e) => liveIds.has(e.source) && liveIds.has(e.target))

      if (hasRemove) {
        setGraph({ ...next, edges: cleanEdges }, true)
      } else {
        setGraphSilently(next.nodes, cleanEdges)
      }
    },
    [rfNodes, rfEdges, graph.nodes, selectNode, setGraph, setGraphSilently],
  )

  const onEdgesChange = useCallback(
    (changes: EdgeChangeset<FlowEdge>) => {
      const list = changes.toArray()
      const hasRemove = list.some((c) => c.type === 'remove')
      const nextRfEdges = changes.applyTo(rfEdges)
      const next = fromFlow(rfNodes, nextRfEdges)
      if (hasRemove) {
        setGraph(next, true)
      } else {
        setGraphSilently(next.nodes, next.edges)
      }
    },
    [rfNodes, rfEdges, setGraph, setGraphSilently],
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

  // Fit view when node count jumps from template apply
  useEffect(() => {
    if (graph.nodes.length > 0 && graph.nodes.every((n) => n.position.x % 260 === 0)) {
      const t = window.setTimeout(() => fitView({ padding: 0.25, duration: 200 }), 40)
      return () => window.clearTimeout(t)
    }
  }, [graph.nodes.length, fitView])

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
        fitViewOptions={{ padding: 0.25 }}
        deleteKeyCode={['Backspace', 'Delete']}
        proOptions={{ hideAttribution: true }}
      >
        <Background variant={BackgroundVariant.Dots} gap={20} size={1.2} color="#1e293b" />
        <Controls position="bottom-left" />
        <MiniMap
          position="bottom-right"
          pannable
          zoomable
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
