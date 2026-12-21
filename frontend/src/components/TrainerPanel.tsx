import { Plus, Trash2 } from 'lucide-react'
import { useStore } from '../store'
import type { ExportSpec, FrameworkName } from '../types'
import { ParamField } from './ParamField'

interface TrainerPanelProps {
  nodeId: string
  params: Record<string, unknown>
}

export function TrainerPanel({ nodeId, params }: TrainerPanelProps) {
  const catalog = useStore((s) => s.catalog)
  const capabilities = useStore((s) => s.capabilities)
  const updateNodeParams = useStore((s) => s.updateNodeParams)
  const switchFramework = useStore((s) => s.switchFramework)

  const framework = (params.framework as FrameworkName) ?? 'tensorflow'
  const optimizerId = String(params.optimizer ?? 'adam')
  const optParams = (params.optimizer_params as Record<string, unknown>) ?? {}
  const exportsList = (Array.isArray(params.exports) ? params.exports : []) as ExportSpec[]

  const optSpec = catalog?.optimizers.find((o) => o.id === optimizerId)
  const fwExportMatrix = catalog?.exports?.[framework] ?? {}
  const fwCapFormats = capabilities?.[framework]?.formats ?? {}

  const availableFormats = Object.keys(fwExportMatrix).filter((fmt) => {
    if (Object.keys(fwCapFormats).length > 0) {
      return fmt in fwCapFormats
    }
    return true
  })

  const availableQuantsFor = (fmt: string): string[] => {
    const matrixQuants = fwExportMatrix[fmt]?.quantizations ?? ['none']
    const capQuants = fwCapFormats[fmt]
    if (capQuants && capQuants.length > 0) {
      return matrixQuants.filter((q) => capQuants.includes(q))
    }
    return matrixQuants
  }

  const updateExport = (idx: number, patch: Partial<ExportSpec>) => {
    const next = exportsList.map((row, i) => {
      if (i !== idx) return row
      const merged = { ...row, ...patch }
      if (patch.format) {
        const qs = availableQuantsFor(patch.format)
        if (!qs.includes(merged.quantization)) {
          merged.quantization = qs[0] ?? 'none'
        }
        merged.options = {}
      }
      return merged
    })
    updateNodeParams(nodeId, { exports: next }, true)
  }

  const addExport = () => {
    const defaultFmt = availableFormats[0] ?? (framework === 'pytorch' ? 'pt_state_dict' : 'keras')
    const defaultQ = availableQuantsFor(defaultFmt)[0] ?? 'none'
    updateNodeParams(
      nodeId,
      { exports: [...exportsList, { format: defaultFmt, quantization: defaultQ, options: {} }] },
      true,
    )
  }

  const removeExport = (idx: number) => {
    updateNodeParams(
      nodeId,
      { exports: exportsList.filter((_, i) => i !== idx) },
      true,
    )
  }

  const trainerSpec = catalog?.layers.find((l) => l.type === 'Trainer')
  const coreParamNames = ['optimizer', 'learning_rate', 'loss', 'metrics', 'epochs', 'batch_size', 'early_stopping_patience', 'mixed_precision', 'seed']

  return (
    <div className="space-y-4">
      {/* Framework Toggle */}
      <div className="space-y-1.5">
        <label className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          Framework (GPU)
        </label>
        <div className="grid grid-cols-2 gap-1.5">
          {(['tensorflow', 'pytorch'] as FrameworkName[]).map((fw) => {
            const cap = capabilities[fw]
            const disabled = cap ? !cap.available : false
            const active = framework === fw
            return (
              <button
                key={fw}
                type="button"
                disabled={disabled}
                onClick={() => {
                  if (!active) switchFramework(fw)
                }}
                title={disabled ? cap?.error ?? `${fw} unavailable` : cap?.version ?? fw}
                className={`rounded-lg border px-2 py-2 text-xs font-semibold transition ${
                  active
                    ? fw === 'pytorch'
                      ? 'border-orange-500 bg-orange-500/20 text-orange-200'
                      : 'border-sky-500 bg-sky-500/20 text-sky-200'
                    : 'border-slate-700 bg-slate-900 text-slate-400 hover:border-slate-500 hover:text-slate-200'
                } disabled:cursor-not-allowed disabled:opacity-40`}
              >
                {fw === 'tensorflow' ? 'TF / Keras' : 'PyTorch'}
              </button>
            )
          })}
        </div>
        {capabilities[framework]?.gpus?.[0] && (
          <div className="text-[10px] text-emerald-400">
            GPU: {capabilities[framework].gpus[0]}
          </div>
        )}
      </div>

      {/* Optimizer, LR, Loss, Training Params */}
      <div className="space-y-2.5 border-t border-slate-800 pt-3">
        {coreParamNames.map((pname) => {
          const pschema = trainerSpec?.params.find((p) => p.name === pname)
          if (!pschema) return null
          return (
            <ParamField
              key={pname}
              schema={pschema}
              value={params[pname]}
              catalog={catalog}
              framework={framework}
              onChange={(val) => {
                if (pname === 'optimizer') {
                  const nextSpec = catalog?.optimizers.find((o) => o.id === String(val))
                  const defaults: Record<string, unknown> = {}
                  for (const sp of nextSpec?.params ?? []) {
                    defaults[sp.name] = sp.default
                  }
                  updateNodeParams(nodeId, { optimizer: val, optimizer_params: defaults }, true)
                } else {
                  updateNodeParams(nodeId, { [pname]: val }, true)
                }
              }}
            />
          )
        })}
      </div>

      {/* Optimizer-specific params */}
      {optSpec?.params && optSpec.params.length > 0 && (
        <div className="space-y-2 rounded-xl border border-slate-800 bg-slate-900/50 p-2.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            {optSpec.label} Options
          </div>
          {optSpec.params.map((sp) => (
            <ParamField
              key={sp.name}
              schema={sp}
              value={optParams[sp.name] ?? sp.default}
              catalog={catalog}
              framework={framework}
              onChange={(val) =>
                updateNodeParams(
                  nodeId,
                  { optimizer_params: { ...optParams, [sp.name]: val } },
                  true,
                )
              }
            />
          ))}
        </div>
      )}

      {/* Save Formats & Quantization */}
      <div className="space-y-2 border-t border-slate-800 pt-3">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Save Formats &amp; Quantization
          </span>
          <button
            type="button"
            aria-label="Add export"
            onClick={addExport}
            className="flex items-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 text-[10px] font-medium text-sky-300 hover:border-sky-500"
          >
            <Plus className="h-3 w-3" /> Add
          </button>
        </div>

        <div className="space-y-2">
          {exportsList.map((row, idx) => {
            const quants = availableQuantsFor(row.format)
            const fmtSpec = fwExportMatrix[row.format]
            return (
              <div
                key={idx}
                className="space-y-1.5 rounded-lg border border-slate-800 bg-slate-900/70 p-2"
              >
                <div className="flex items-center gap-1.5">
                  <select
                    aria-label={`Export format ${idx}`}
                    value={row.format}
                    onChange={(e) => updateExport(idx, { format: e.target.value })}
                    className="flex-1 min-w-0 rounded border border-slate-700 bg-slate-950 px-1.5 py-1 text-[11px] text-slate-100"
                  >
                    {availableFormats.map((fmt) => (
                      <option key={fmt} value={fmt}>
                        {fwExportMatrix[fmt]?.label ?? fmt}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    aria-label={`Remove export ${idx}`}
                    onClick={() => removeExport(idx)}
                    title="Remove export"
                    className="rounded p-1 text-slate-500 hover:text-rose-400"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>

                <select
                  aria-label={`Export quantization ${idx}`}
                  value={row.quantization}
                  onChange={(e) => updateExport(idx, { quantization: e.target.value })}
                  className="w-full rounded border border-slate-700 bg-slate-950 px-1.5 py-1 text-[11px] text-slate-200"
                >
                  {quants.map((q) => (
                    <option key={q} value={q}>
                      Quantization: {q}
                    </option>
                  ))}
                </select>

                {fmtSpec?.options
                  ?.filter(
                    (opt) =>
                      !opt.for_quantization || opt.for_quantization.includes(row.quantization),
                  )
                  .map((opt) => (
                    <label
                      key={opt.name}
                      title={opt.help}
                      className="flex items-center justify-between pt-0.5 text-[10px] text-slate-300"
                    >
                      <span>{opt.name}</span>
                      <input
                        type="checkbox"
                        checked={Boolean(row.options?.[opt.name] ?? opt.default)}
                        onChange={(e) =>
                          updateExport(idx, {
                            options: { ...(row.options ?? {}), [opt.name]: e.target.checked },
                          })
                        }
                        className="accent-sky-500"
                      />
                    </label>
                  ))}
              </div>
            )
          })}
        </div>
      </div>
    </div>
  )
}
