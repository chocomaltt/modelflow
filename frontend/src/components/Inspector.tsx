import { AlertCircle, AlertTriangle, Trash2 } from 'lucide-react'
import { formatParams, formatShape } from '../graphAdapter'
import { useStore } from '../store'
import type { FrameworkName } from '../types'
import { DatasetPanel } from './DatasetPanel'
import { ParamField } from './ParamField'
import { TrainerPanel } from './TrainerPanel'

export function Inspector() {
  const graph = useStore((s) => s.graph)
  const selectedNodeId = useStore((s) => s.selectedNodeId)
  const catalog = useStore((s) => s.catalog)
  const validation = useStore((s) => s.validation)
  const updateNodeParams = useStore((s) => s.updateNodeParams)
  const removeNode = useStore((s) => s.removeNode)

  const node = graph.nodes.find((n) => n.id === selectedNodeId)
  const trainer = graph.nodes.find((n) => n.type === 'Trainer')
  const framework = (trainer?.params.framework as FrameworkName) ?? 'tensorflow'

  if (!node) {
    return (
      <aside className="flex w-80 shrink-0 flex-col border-l border-slate-800 bg-slate-950 p-4">
        <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          Inspector
        </div>
        <div className="mt-6 rounded-xl border border-dashed border-slate-800 p-4 text-xs text-slate-400 space-y-2">
          <p>Select a node on the canvas to configure its parameters.</p>
          {validation && (
            <div className="border-t border-slate-800 pt-2 text-[11px] space-y-1">
              <div>
                Status:{' '}
                <span className={validation.valid ? 'text-emerald-400 font-semibold' : 'text-amber-400 font-semibold'}>
                  {validation.valid ? 'Valid DAG' : 'Needs attention'}
                </span>
              </div>
              <div>
                Total params: <span className="font-mono text-slate-200">{formatParams(validation.total_params)}</span>
              </div>
              {validation.global_errors.map((e, i) => (
                <div key={i} className="text-rose-400">• {e}</div>
              ))}
            </div>
          )}
        </div>
      </aside>
    )
  }

  const spec = catalog?.layers.find((l) => l.type === node.type)
  const nodeVal = validation?.nodes[node.id]
  const isSingleton = node.type === 'Dataset' || node.type === 'Output' || node.type === 'Trainer'

  return (
    <aside className="flex w-80 shrink-0 flex-col border-l border-slate-800 bg-slate-950">
      <div className="flex items-center justify-between border-b border-slate-800 px-3.5 py-2.5">
        <div className="min-w-0">
          <div className="truncate text-sm font-semibold text-slate-100">
            {spec?.label ?? node.type}
          </div>
          <div className="flex items-center gap-2 text-[10px] font-mono text-slate-400">
            <span>id: {node.id}</span>
            {nodeVal?.output_shape && <span>out: {formatShape(nodeVal.output_shape)}</span>}
            {(nodeVal?.params ?? 0) > 0 && <span>{formatParams(nodeVal!.params)}p</span>}
          </div>
        </div>
        {!isSingleton && (
          <button
            type="button"
            aria-label="Delete node"
            onClick={() => removeNode(node.id)}
            title="Delete node"
            className="rounded-lg p-1.5 text-slate-400 hover:bg-rose-500/10 hover:text-rose-400"
          >
            <Trash2 className="h-4 w-4" />
          </button>
        )}
      </div>

      <div className="flex-1 overflow-y-auto p-3.5 space-y-4">
        {spec?.description && (
          <p className="text-[11px] leading-relaxed text-slate-400">{spec.description}</p>
        )}

        {(nodeVal?.errors.length ?? 0) > 0 && (
          <div className="space-y-1 rounded-lg border border-rose-500/40 bg-rose-950/30 p-2.5 text-[11px] text-rose-300">
            {nodeVal!.errors.map((e, i) => (
              <div key={i} className="flex items-start gap-1.5">
                <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                <span>{e}</span>
              </div>
            ))}
          </div>
        )}

        {(nodeVal?.warnings.length ?? 0) > 0 && (
          <div className="space-y-1 rounded-lg border border-amber-500/40 bg-amber-950/20 p-2.5 text-[11px] text-amber-200">
            {nodeVal!.warnings.map((w, i) => (
              <div key={i} className="flex items-start gap-1.5">
                <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                <span>{w}</span>
              </div>
            ))}
          </div>
        )}

        {node.type === 'Dataset' ? (
          <DatasetPanel nodeId={node.id} datasetId={String(node.params.dataset_id ?? '')} />
        ) : node.type === 'Trainer' ? (
          <TrainerPanel nodeId={node.id} params={node.params} />
        ) : (
          <div className="space-y-3">
            {(spec?.params ?? []).length === 0 && (
              <div className="text-xs text-slate-500">No configurable parameters for this layer.</div>
            )}
            {(spec?.params ?? []).map((ps) => (
              <ParamField
                key={ps.name}
                schema={ps}
                value={node.params[ps.name]}
                catalog={catalog}
                framework={framework}
                onChange={(val) => updateNodeParams(node.id, { [ps.name]: val }, true)}
              />
            ))}
          </div>
        )}
      </div>
    </aside>
  )
}
