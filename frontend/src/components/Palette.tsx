import { useMemo, useState } from 'react'
import { Search } from 'lucide-react'
import { categoryColor } from '../graphAdapter'
import { useStore } from '../store'
import type { FrameworkName, LayerSpec } from '../types'

const CATEGORY_ORDER = [
  'Core',
  'Convolution',
  'Pooling',
  'Reshape',
  'Normalization',
  'Regularization',
  'Sequence',
  'Merge',
  'Input/Output',
]

export function Palette() {
  const catalog = useStore((s) => s.catalog)
  const graph = useStore((s) => s.graph)
  const addNode = useStore((s) => s.addNode)
  const [query, setQuery] = useState('')

  const trainer = graph.nodes.find((n) => n.type === 'Trainer')
  const framework = (trainer?.params.framework as FrameworkName) ?? 'tensorflow'

  const grouped = useMemo(() => {
    if (!catalog) return []
    const q = query.trim().toLowerCase()
    const map = new Map<string, LayerSpec[]>()
    for (const layer of catalog.layers) {
      if (
        q &&
        !layer.label.toLowerCase().includes(q) &&
        !layer.type.toLowerCase().includes(q) &&
        !layer.category.toLowerCase().includes(q)
      ) {
        continue
      }
      const arr = map.get(layer.category) ?? []
      arr.push(layer)
      map.set(layer.category, arr)
    }
    return CATEGORY_ORDER.filter((c) => map.has(c)).map((c) => ({
      category: c,
      items: map.get(c)!,
    }))
  }, [catalog, query])

  const onDragStart = (e: React.DragEvent, type: string) => {
    e.dataTransfer.setData('application/modelflow', type)
    e.dataTransfer.effectAllowed = 'move'
  }

  const onClickAdd = (type: string) => {
    const count = graph.nodes.length
    addNode(type, 160 + (count % 4) * 50, 120 + (count % 5) * 45)
  }

  return (
    <aside className="flex w-60 shrink-0 flex-col border-r border-slate-800 bg-slate-950">
      <div className="border-b border-slate-800 p-3">
        <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          Layers
        </div>
        <div className="relative">
          <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-500" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search layers..."
            className="w-full rounded-lg border border-slate-800 bg-slate-900 py-1.5 pl-8 pr-2.5 text-xs text-slate-100 placeholder-slate-500 outline-none focus:border-sky-500"
          />
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-2.5 space-y-3">
        {!catalog && (
          <div className="p-2 text-xs text-slate-500">Loading catalog...</div>
        )}
        {grouped.map(({ category, items }) => {
          const color = categoryColor(category)
          return (
            <div key={category}>
              <div className="mb-1.5 px-1 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                {category}
              </div>
              <div className="space-y-1">
                {items.map((layer) => {
                  const supported = layer.frameworks.includes(framework)
                  const isSingleton =
                    layer.type === 'Dataset' ||
                    layer.type === 'Output' ||
                    layer.type === 'Trainer'
                  const exists = isSingleton && graph.nodes.some((n) => n.type === layer.type)
                  const disabled = !supported || exists
                  return (
                    <button
                      key={layer.type}
                      type="button"
                      disabled={disabled}
                      draggable={!disabled}
                      onDragStart={(e) => onDragStart(e, layer.type)}
                      onClick={() => onClickAdd(layer.type)}
                      title={
                        !supported
                          ? `Not supported in ${framework}`
                          : exists
                            ? `Already on canvas`
                            : `${layer.description} (drag or click to add)`
                      }
                      className={`flex w-full items-center gap-2 rounded-lg border px-2.5 py-1.5 text-left text-xs transition ${
                        disabled
                          ? 'cursor-not-allowed border-slate-800/50 bg-slate-900/30 text-slate-500 opacity-50'
                          : 'cursor-grab border-slate-800 bg-slate-900/80 text-slate-200 hover:border-slate-600 hover:bg-slate-800/80 active:cursor-grabbing'
                      }`}
                    >
                      <span
                        className="h-2 w-2 shrink-0 rounded-full"
                        style={{ backgroundColor: color }}
                      />
                      <span className="truncate font-medium">{layer.label}</span>
                    </button>
                  )
                })}
              </div>
            </div>
          )
        })}
      </div>
    </aside>
  )
}
