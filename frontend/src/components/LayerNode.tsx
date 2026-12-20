import { Handle, Position, type NodeProps } from '@xyflow/react'
import { AlertCircle, AlertTriangle } from 'lucide-react'
import { categoryColor, formatParams, formatShape, layerSummary, type FlowNode } from '../graphAdapter'
import { useStore } from '../store'

export function LayerNode({ id, data, selected }: NodeProps<FlowNode>) {
  const catalog = useStore((s) => s.catalog)
  const nodeVal = useStore((s) => s.validation?.nodes[id])

  const spec = catalog?.layers.find((l) => l.type === data.mfType)
  const color = categoryColor(spec?.category ?? 'Core')
  const summary = layerSummary(data.mfType, data.params)
  const hasErr = (nodeVal?.errors.length ?? 0) > 0
  const hasWarn = (nodeVal?.warnings.length ?? 0) > 0
  const tooltip = [
    ...(nodeVal?.errors ?? []).map((e) => `Error: ${e}`),
    ...(nodeVal?.warnings ?? []).map((w) => `Warning: ${w}`),
  ].join('\n')

  const isDataset = data.mfType === 'Dataset'
  const isTrainer = data.mfType === 'Trainer'

  return (
    <div
      data-testid={`node-${id}`}
      data-node-type={data.mfType}
      title={tooltip || undefined}
      className={`min-w-[196px] rounded-xl border bg-slate-900/95 shadow-lg transition-all ${
        selected
          ? 'border-sky-400 ring-2 ring-sky-400/30'
          : hasErr
            ? 'border-rose-500/80'
            : hasWarn
              ? 'border-amber-500/70'
              : 'border-slate-700/80 hover:border-slate-500'
      }`}
    >
      {!isDataset && (
        <Handle
          type="target"
          position={Position.Left}
          className="!h-3 !w-3 !border-2 !border-slate-950 !bg-slate-400 hover:!bg-sky-400"
        />
      )}

      <div
        className="flex items-center justify-between gap-2 rounded-t-[11px] px-3 py-1.5"
        style={{ backgroundColor: `${color}22`, borderBottom: `1px solid ${color}44` }}
      >
        <div className="flex items-center gap-2 min-w-0">
          <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ backgroundColor: color }} />
          <span className="truncate text-xs font-semibold tracking-wide text-slate-100">
            {spec?.label ?? data.mfType}
          </span>
        </div>
        <div className="flex items-center gap-1 shrink-0">
          {hasErr && (
            <span className="text-rose-400" title={nodeVal?.errors.join('\n')}>
              <AlertCircle className="h-3.5 w-3.5" />
            </span>
          )}
          {!hasErr && hasWarn && (
            <span className="text-amber-400" title={nodeVal?.warnings.join('\n')}>
              <AlertTriangle className="h-3.5 w-3.5" />
            </span>
          )}
        </div>
      </div>

      <div className="space-y-1.5 px-3 py-2 text-[11px]">
        {summary && <div className="truncate text-slate-300 font-medium">{summary}</div>}
        <div className="flex items-center justify-between gap-2 text-[10px] font-mono text-slate-400">
          <span className="rounded bg-slate-800/80 px-1.5 py-0.5">
            {nodeVal?.output_shape ? formatShape(nodeVal.output_shape) : '—'}
          </span>
          {(nodeVal?.params ?? 0) > 0 && (
            <span className="text-slate-400">{formatParams(nodeVal!.params)} params</span>
          )}
        </div>
      </div>

      {!isTrainer && (
        <Handle
          type="source"
          position={Position.Right}
          className="!h-3 !w-3 !border-2 !border-slate-950 !bg-slate-400 hover:!bg-sky-400"
        />
      )}
    </div>
  )
}
