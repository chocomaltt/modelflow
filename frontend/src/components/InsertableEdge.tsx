import { useEffect, useMemo, useRef, useState } from 'react'
import {
  BaseEdge,
  EdgeLabelRenderer,
  getBezierPath,
  type EdgeProps,
} from '@xyflow/react'
import { Plus, Search } from 'lucide-react'
import { categoryColor, type FlowEdge } from '../graphAdapter'
import { useStore } from '../store'
import type { FrameworkName } from '../types'

const SINGLETON_TYPES = new Set(['Dataset', 'Output', 'Trainer'])

export function InsertableEdge({
  id,
  source,
  target,
  sourceX,
  sourceY,
  targetX,
  targetY,
  sourcePosition,
  targetPosition,
  selected,
  style,
  data,
}: EdgeProps<FlowEdge>) {
  const catalog = useStore((s) => s.catalog)
  const graph = useStore((s) => s.graph)
  const insertNodeOnEdge = useStore((s) => s.insertNodeOnEdge)

  const [hovered, setHovered] = useState(false)
  const [menuOpen, setMenuOpen] = useState(false)
  const [query, setQuery] = useState('')
  const menuRef = useRef<HTMLDivElement>(null)
  const searchRef = useRef<HTMLInputElement>(null)

  const targetNode = graph.nodes.find((n) => n.id === target)
  const sourceNode = graph.nodes.find((n) => n.id === source)
  const canInsert =
    Boolean(sourceNode && targetNode) && targetNode?.type !== 'Trainer'

  const trainer = graph.nodes.find((n) => n.type === 'Trainer')
  const framework = (trainer?.params.framework as FrameworkName) ?? 'tensorflow'
  const isDropTarget = Boolean((data as { isDropTarget?: boolean } | undefined)?.isDropTarget)

  const [edgePath, labelX, labelY] = getBezierPath({
    sourceX,
    sourceY,
    sourcePosition,
    targetX,
    targetY,
    targetPosition,
  })

  const filteredLayers = useMemo(() => {
    if (!catalog) return []
    const q = query.trim().toLowerCase()
    return catalog.layers.filter(
      (l) =>
        !SINGLETON_TYPES.has(l.type) &&
        l.frameworks.includes(framework) &&
        (!q ||
          l.label.toLowerCase().includes(q) ||
          l.type.toLowerCase().includes(q) ||
          l.category.toLowerCase().includes(q)),
    )
  }, [catalog, framework, query])

  useEffect(() => {
    if (!menuOpen) return
    const timer = window.setTimeout(() => searchRef.current?.focus(), 0)
    const onPointerDown = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false)
      }
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMenuOpen(false)
    }
    window.addEventListener('mousedown', onPointerDown)
    window.addEventListener('keydown', onKeyDown)
    return () => {
      window.clearTimeout(timer)
      window.removeEventListener('mousedown', onPointerDown)
      window.removeEventListener('keydown', onKeyDown)
    }
  }, [menuOpen])

  const edgeStyle = {
    ...style,
    stroke: isDropTarget ? '#38bdf8' : selected ? '#7dd3fc' : '#64748b',
    strokeWidth: isDropTarget ? 3.5 : selected ? 2.5 : 2,
    filter: isDropTarget ? 'drop-shadow(0 0 6px rgba(56, 189, 248, 0.8))' : undefined,
  }

  const showButton = canInsert && (hovered || selected || menuOpen || isDropTarget)

  const handlePick = (layerType: string) => {
    setMenuOpen(false)
    setQuery('')
    insertNodeOnEdge(id, layerType)
  }

  return (
    <g
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
    >
      <BaseEdge
        id={id}
        path={edgePath}
        style={edgeStyle}
        interactionWidth={24}
      />
      {canInsert && (
        <EdgeLabelRenderer>
          <div
            ref={menuRef}
            className="nodrag nopan nowheel"
            style={{
              position: 'absolute',
              transform: `translate(-50%, -50%) translate(${labelX}px, ${labelY}px)`,
              pointerEvents: 'all',
              zIndex: menuOpen ? 60 : 10,
            }}
            onMouseEnter={() => setHovered(true)}
            onMouseLeave={() => setHovered(false)}
          >
            <button
              type="button"
              data-testid={`edge-insert-${id}`}
              title="Insert layer between connected nodes"
              aria-label={`Insert layer on edge ${id}`}
              onClick={(e) => {
                e.stopPropagation()
                setMenuOpen((v) => !v)
                setQuery('')
              }}
              className={`flex h-5 w-5 items-center justify-center rounded-full border transition-all ${
                isDropTarget
                  ? 'scale-125 border-sky-300 bg-sky-500 text-white shadow-lg shadow-sky-500/40 opacity-100'
                  : menuOpen || selected
                    ? 'scale-110 border-sky-400 bg-sky-600 text-white opacity-100 shadow-md'
                    : showButton
                      ? 'border-sky-400/80 bg-slate-900 text-sky-300 opacity-100 hover:bg-sky-600 hover:text-white'
                      : 'border-slate-600/80 bg-slate-900/90 text-slate-400 opacity-40 hover:opacity-100'
              }`}
            >
              <Plus className="h-3 w-3" />
            </button>

            {menuOpen && (
              <div
                className="nowheel absolute left-1/2 top-7 w-52 -translate-x-1/2 rounded-xl border border-slate-700 bg-slate-900/98 p-1.5 shadow-2xl backdrop-blur"
                onClick={(e) => e.stopPropagation()}
                onWheel={(e) => e.stopPropagation()}
              >
                <div className="relative mb-1.5">
                  <Search className="pointer-events-none absolute left-2 top-1.5 h-3 w-3 text-slate-500" />
                  <input
                    ref={searchRef}
                    type="text"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' && filteredLayers.length > 0) {
                        e.preventDefault()
                        handlePick(filteredLayers[0].type)
                      }
                    }}
                    placeholder="Insert layer..."
                    className="w-full rounded-md border border-slate-700 bg-slate-950 py-1 pl-7 pr-2 text-[11px] text-slate-100 placeholder-slate-500 outline-none focus:border-sky-500"
                  />
                </div>
                <div
                  className="nowheel max-h-52 overflow-y-auto overscroll-contain space-y-0.5 pr-0.5"
                  onWheel={(e) => e.stopPropagation()}
                >
                  {filteredLayers.length === 0 ? (
                    <div className="px-2 py-2 text-center text-[10px] text-slate-500">
                      No matching layers
                    </div>
                  ) : (
                    filteredLayers.map((layer) => (
                      <button
                        key={layer.type}
                        type="button"
                        onClick={() => handlePick(layer.type)}
                        className="flex w-full items-center gap-2 rounded-md px-2 py-1 text-left text-[11px] text-slate-200 transition hover:bg-slate-800 hover:text-white"
                      >
                        <span
                          className="h-2 w-2 shrink-0 rounded-full"
                          style={{ backgroundColor: categoryColor(layer.category) }}
                        />
                        <span className="truncate font-medium">{layer.label}</span>
                      </button>
                    ))
                  )}
                </div>
              </div>
            )}
          </div>
        </EdgeLabelRenderer>
      )}
    </g>
  )
}
