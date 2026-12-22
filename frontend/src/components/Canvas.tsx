import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Background,
  BackgroundVariant,
  Controls,
  MiniMap,
  ReactFlow,
  ReactFlowProvider,
  SelectionMode,
  useReactFlow,
  type Connection,
  type EdgeChangeset,
  type EdgeTypes,
  type IsValidConnection,
  type NodeChangeset,
  type NodeTypes,
  type OnBeforeDelete,
} from '@xyflow/react'
import {
  SINGLETON_NODE_TYPES,
  filterDeletableElements,
  findEdgeAtPoint,
  fromFlow,
  isValidMFConnection,
  toFlowEdges,
  toFlowNodes,
  type FlowEdge,
  type FlowNode,
} from '../graphAdapter'
import { useStore } from '../store'
import { InsertableEdge } from './InsertableEdge'
import { LayerNode } from './LayerNode'

const nodeTypes: NodeTypes = {
  layer: LayerNode as unknown as NodeTypes[string],
}

const edgeTypes: EdgeTypes = {
  insertable: InsertableEdge as unknown as EdgeTypes[string],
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
  const insertNodeOnEdge = useStore((s) => s.insertNodeOnEdge)
  const scheduleValidate = useStore((s) => s.scheduleValidate)
  const pushToast = useStore((s) => s.pushToast)
  const drawerOpen = useStore((s) => s.drawerOpen)
  const undo = useStore((s) => s.undo)
  const redo = useStore((s) => s.redo)

  const [rfNodes, setRfNodes] = useState<FlowNode[]>(() =>
    toFlowNodes(graph).map((n) => ({ ...n, selected: n.id === selectedNodeId })),
  )
  const [rfEdges, setRfEdges] = useState<FlowEdge[]>(() => toFlowEdges(graph))
  const [dropEdgeId, setDropEdgeId] = useState<string | null>(null)

  const rfNodesRef = useRef<FlowNode[]>(rfNodes)
  const rfEdgesRef = useRef<FlowEdge[]>(rfEdges)
  const graphRef = useRef(graph)
  const lastInternalSelectionRef = useRef<string | null>(selectedNodeId)

  useEffect(() => {
    rfNodesRef.current = rfNodes
  }, [rfNodes])

  useEffect(() => {
    rfEdgesRef.current = rfEdges
  }, [rfEdges])

  // Sync store graph -> React Flow state while preserving `measured` dimensions and multi-selection
  useEffect(() => {
    graphRef.current = graph
    const nextNodes = toFlowNodes(graph)
    const prevById = new Map(rfNodesRef.current.map((n) => [n.id, n]))
    const mergedNodes = nextNodes.map((n) => {
      const existing = prevById.get(n.id)
      return existing
        ? {
            ...n,
            selected: existing.selected,
            measured: existing.measured,
            width: existing.width,
            height: existing.height,
          }
        : n
    })
    rfNodesRef.current = mergedNodes
    setRfNodes(mergedNodes)

    const prevEdgeSelected = new Map(rfEdgesRef.current.map((e) => [e.id, Boolean(e.selected)]))
    const mergedEdges = toFlowEdges(graph).map((e) => ({
      ...e,
      selected: prevEdgeSelected.get(e.id) ?? false,
    }))
    rfEdgesRef.current = mergedEdges
    setRfEdges(mergedEdges)
  }, [graph])

  // Mirror external selection changes (e.g. clicking a suggestion or adding a node)
  // without collapsing multi-selection created by box-select or Shift/Ctrl+click.
  useEffect(() => {
    if (selectedNodeId === lastInternalSelectionRef.current) return
    lastInternalSelectionRef.current = selectedNodeId
    const updated = rfNodesRef.current.map((n) => {
      const shouldSelect = n.id === selectedNodeId
      return Boolean(n.selected) === shouldSelect ? n : { ...n, selected: shouldSelect }
    })
    rfNodesRef.current = updated
    setRfNodes(updated)
  }, [selectedNodeId])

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
      const key = e.key.toLowerCase()
      if ((e.ctrlKey || e.metaKey) && key === 'z') {
        e.preventDefault()
        if (e.shiftKey) redo()
        else undo()
      } else if ((e.ctrlKey || e.metaKey) && key === 'y') {
        e.preventDefault()
        redo()
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [undo, redo])

  const onNodesChange = useCallback(
    (changes: NodeChangeset<FlowNode>) => {
      const list = changes.toArray()
      const hasSelect = list.some((c) => c.type === 'select')
      const prevNodes = rfNodesRef.current
      const prevEdges = rfEdgesRef.current
      const hasRemove = list.some((c) => c.type === 'remove')
      const hasDragEnd = list.some((c) => c.type === 'position' && c.dragging === false)

      let nextNodes = changes.applyTo(prevNodes)
      if (hasSelect) {
        const selectedIds = nextNodes.filter((n) => n.selected).map((n) => n.id)
        const nextInspectorId = selectedIds.length === 1 ? selectedIds[0] : null
        if (nextInspectorId !== lastInternalSelectionRef.current) {
          lastInternalSelectionRef.current = nextInspectorId
          selectNode(nextInspectorId)
        }
      }
      if (hasRemove) {
        const blockedSingletons = prevNodes.filter(
          (p) =>
            SINGLETON_NODE_TYPES.has(p.data.mfType) && !nextNodes.some((n) => n.id === p.id),
        )
        if (blockedSingletons.length > 0) {
          nextNodes = [...nextNodes, ...blockedSingletons]
          const names = blockedSingletons.map((n) => n.data.mfType).join(', ')
          pushToast('warning', `Cannot delete required ${names} node${blockedSingletons.length > 1 ? 's' : ''}.`)
        }
        const liveIds = new Set(nextNodes.map((n) => n.id))
        const nextEdges = prevEdges.filter((e) => liveIds.has(e.source) && liveIds.has(e.target))
        const changed =
          nextNodes.length !== prevNodes.length || nextEdges.length !== prevEdges.length

        rfNodesRef.current = nextNodes
        rfEdgesRef.current = nextEdges
        setRfNodes(nextNodes)
        if (nextEdges.length !== prevEdges.length) {
          setRfEdges(nextEdges)
        }
        if (changed) {
          const mf = fromFlow(nextNodes, nextEdges)
          setGraph(mf, true)
        }
        return
      }

      rfNodesRef.current = nextNodes
      setRfNodes(nextNodes)
      if (hasDragEnd) {
        const mf = fromFlow(nextNodes, prevEdges)
        setGraphSilently(mf.nodes, mf.edges)
      }
    },
    [selectNode, setGraph, setGraphSilently, pushToast],
  )

  const onBeforeDelete = useCallback<OnBeforeDelete<FlowNode, FlowEdge>>(
    async ({ nodes, edges }) => {
      const {
        nodes: allowedNodes,
        edges: allowedEdges,
        blockedSingletons,
      } = filterDeletableElements(nodes, edges, rfNodesRef.current)
      if (blockedSingletons.length > 0) {
        const names = blockedSingletons.map((n) => n.data.mfType).join(', ')
        pushToast(
          'warning',
          `Cannot delete required ${names} node${blockedSingletons.length > 1 ? 's' : ''}.`,
        )
      }
      return { nodes: allowedNodes, edges: allowedEdges }
    },
    [pushToast],
  )

  const onEdgesChange = useCallback(
    (changes: EdgeChangeset<FlowEdge>) => {
      const list = changes.toArray()
      const hasRemove = list.some((c) => c.type === 'remove')
      const prevEdges = rfEdgesRef.current
      const nextEdges = changes.applyTo(prevEdges)
      rfEdgesRef.current = nextEdges
      setRfEdges(nextEdges)
      if (hasRemove && nextEdges.length !== prevEdges.length) {
        const mf = fromFlow(rfNodesRef.current, nextEdges)
        setGraph(mf, true)
      }
    },
    [setGraph],
  )

  const isValidConnection = useCallback<IsValidConnection<FlowEdge>>(
    (conn) => isValidMFConnection(graph.nodes, graph.edges, conn.source, conn.target, catalog),
    [graph.nodes, graph.edges, catalog],
  )

  const onConnect = useCallback(
    (conn: Connection) => {
      const curr = graphRef.current
      if (!isValidMFConnection(curr.nodes, curr.edges, conn.source, conn.target, catalog)) return
      const id = `e_${Math.random().toString(36).slice(2, 8)}`
      const nextEdges = [
        ...curr.edges,
        { id, source: conn.source!, target: conn.target! },
      ]
      setGraph({ ...curr, edges: nextEdges }, true)
      scheduleValidate()
    },
    [catalog, setGraph, scheduleValidate],
  )

  const onNodeDragStart = useCallback(() => {
    pushUndoSnapshot(graphRef.current)
  }, [pushUndoSnapshot])

  const renderedEdges = useMemo(
    () =>
      rfEdges.map((e) =>
        e.id === dropEdgeId
          ? { ...e, data: { ...(e.data ?? {}), isDropTarget: true } }
          : (e.data as { isDropTarget?: boolean } | undefined)?.isDropTarget
            ? { ...e, data: { ...(e.data ?? {}), isDropTarget: false } }
            : e,
      ),
    [rfEdges, dropEdgeId],
  )

  const onDragOver = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault()
      e.dataTransfer.dropEffect = 'move'
      if (!Array.from(e.dataTransfer.types).includes('application/modelflow')) {
        if (dropEdgeId !== null) setDropEdgeId(null)
        return
      }
      const pos = screenToFlowPosition({ x: e.clientX, y: e.clientY })
      const hit = findEdgeAtPoint(rfNodesRef.current, rfEdgesRef.current, pos, 44)
      if (hit !== dropEdgeId) setDropEdgeId(hit)
    },
    [screenToFlowPosition, dropEdgeId],
  )

  const onDragLeave = useCallback((e: React.DragEvent) => {
    if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
      setDropEdgeId(null)
    }
  }, [])

  const onDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault()
      const layerType = e.dataTransfer.getData('application/modelflow')
      const targetEdge = dropEdgeId
      setDropEdgeId(null)
      if (!layerType) return
      if (targetEdge && !SINGLETON_NODE_TYPES.has(layerType)) {
        insertNodeOnEdge(targetEdge, layerType)
        return
      }
      const pos = screenToFlowPosition({ x: e.clientX, y: e.clientY })
      const hit = findEdgeAtPoint(rfNodesRef.current, rfEdgesRef.current, pos, 44)
      if (hit && !SINGLETON_NODE_TYPES.has(layerType)) {
        insertNodeOnEdge(hit, layerType)
        return
      }
      addNode(layerType, pos.x - 95, pos.y - 30)
    },
    [screenToFlowPosition, addNode, insertNodeOnEdge, dropEdgeId],
  )

  // Fit view smoothly when node count or drawer layout changes
  useEffect(() => {
    const t = window.setTimeout(() => fitView({ padding: 0.22, duration: 220 }), 120)
    return () => window.clearTimeout(t)
  }, [graph.nodes.length, drawerOpen, fitView])

  return (
    <div
      className="relative h-full flex-1 bg-[#090b10]"
      onDragOver={onDragOver}
      onDragLeave={onDragLeave}
      onDrop={onDrop}
    >
      <ReactFlow
        nodes={rfNodes}
        edges={renderedEdges}
        nodeTypes={nodeTypes}
        edgeTypes={edgeTypes}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        onBeforeDelete={onBeforeDelete}
        onConnect={onConnect}
        onNodeDragStart={onNodeDragStart}
        onSelectionDragStart={onNodeDragStart}
        isValidConnection={isValidConnection}
        onPaneClick={() => {
          lastInternalSelectionRef.current = null
          selectNode(null)
        }}
        selectionOnDrag
        selectionMode={SelectionMode.Partial}
        panOnScroll
        zoomOnScroll={false}
        zoomOnPinch
        panOnDrag={[1, 2]}
        multiSelectionKeyCode={['Shift', 'Control', 'Meta']}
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
