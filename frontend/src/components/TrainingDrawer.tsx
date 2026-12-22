import { useState } from 'react'
import { AlertCircle, AlertTriangle, ChevronDown, ChevronUp, Download, Loader2, Package } from 'lucide-react'
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { api } from '../api'
import { formatBytes } from '../graphAdapter'
import { exportKey, useStore } from '../store'

function formatMetric(value: number | null | undefined): string {
  return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(4) : '—'
}

export function TrainingDrawer() {
  const open = useStore((s) => s.drawerOpen)
  const tab = useStore((s) => s.drawerTab)
  const jobId = useStore((s) => s.activeJobId)
  const status = useStore((s) => s.jobStatus)
  const framework = useStore((s) => s.jobFramework)
  const epochs = useStore((s) => s.jobEpochs)
  const logs = useStore((s) => s.jobLogs)
  const exportsList = useStore((s) => s.jobExports)
  const pendingExports = useStore((s) => s.pendingExports)
  const confusion = useStore((s) => s.jobConfusion)
  const metrics = useStore((s) => s.jobMetrics)
  const jobError = useStore((s) => s.jobError)
  const code = useStore((s) => s.jobCode)
  const catalog = useStore((s) => s.catalog)
  const capabilities = useStore((s) => s.capabilities)

  const setOpen = useStore((s) => s.setDrawerOpen)
  const setTab = useStore((s) => s.setDrawerTab)
  const requestAdditionalExport = useStore((s) => s.requestAdditionalExport)

  const [extraFmt, setExtraFmt] = useState('')
  const [extraQuant, setExtraQuant] = useState('none')

  const fw = framework ?? 'tensorflow'
  const fwMatrix = catalog?.exports?.[fw] ?? {}
  const fwCap = capabilities?.[fw]?.formats ?? {}
  const availFormats = Object.keys(fwMatrix).filter(
    (f) => Object.keys(fwCap).length === 0 || f in fwCap,
  )
  const activeExtraFmt = extraFmt && availFormats.includes(extraFmt) ? extraFmt : availFormats[0] ?? ''
  const availQuants = activeExtraFmt
    ? (fwMatrix[activeExtraFmt]?.quantizations ?? ['none']).filter(
        (q) => !fwCap[activeExtraFmt] || fwCap[activeExtraFmt].includes(q),
      )
    : ['none']
  const activeExtraQuant = availQuants.includes(extraQuant) ? extraQuant : availQuants[0] ?? 'none'
  const isExtraPending = pendingExports.includes(exportKey(activeExtraFmt, activeExtraQuant))

  const chartData = epochs.map((e) => ({
    epoch: e.epoch,
    ...e.logs,
  }))
  const metricKey =
    chartData.length > 0
      ? Object.keys(chartData[0]).find((k) => k !== 'epoch' && k !== 'loss' && k !== 'val_loss' && !k.startsWith('val_'))
      : undefined

  const tabs: { id: typeof tab; label: string }[] = [
    { id: 'charts', label: 'Charts' },
    { id: 'matrix', label: 'Confusion' },
    { id: 'exports', label: `Exports (${exportsList.length})` },
    { id: 'code', label: 'Code' },
    { id: 'logs', label: 'Logs' },
  ]

  const statusColor =
    status === 'done'
      ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40'
      : status === 'error' || status === 'failed'
        ? 'bg-rose-500/20 text-rose-300 border-rose-500/40'
        : status === 'stopped'
          ? 'bg-amber-500/20 text-amber-300 border-amber-500/40'
          : 'bg-sky-500/20 text-sky-300 border-sky-500/40'

  return (
    <section
      className={`flex shrink-0 flex-col border-t border-slate-800 bg-slate-950 transition-all ${
        open ? 'h-72' : 'h-9'
      }`}
    >
      <div className="flex h-9 shrink-0 items-center justify-between border-b border-slate-800/80 px-3">
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={() => setOpen(!open)}
            className="flex items-center gap-1.5 text-xs font-semibold text-slate-200 hover:text-white"
          >
            {open ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronUp className="h-3.5 w-3.5" />}
            Training
          </button>
          {status && (
            <span className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold uppercase ${statusColor}`}>
              {status}
            </span>
          )}
          {metrics && (
            <span className="text-[11px] font-mono text-slate-300">
              {Object.entries(metrics)
                .map(([k, v]) => `${k}: ${formatMetric(v)}`)
                .join(' · ')}
            </span>
          )}
        </div>

        <div className="flex items-center gap-1">
          {tabs.map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => {
                setOpen(true)
                setTab(t.id)
              }}
              className={`rounded-md px-2 py-0.5 text-[11px] font-medium transition ${
                open && tab === t.id
                  ? 'bg-slate-800 text-sky-300'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
      </div>

      {open && (
        <div className="flex-1 overflow-auto p-3">
          {jobError && (status === 'error' || status === 'failed') && (
            <div className="mb-2 flex items-start gap-2 rounded-lg border border-rose-500/40 bg-rose-950/30 px-2.5 py-1.5 text-[11px] text-rose-200">
              <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-rose-400" />
              <span className="break-words">{jobError}</span>
            </div>
          )}
          {pendingExports.length > 0 && (
            <div className="mb-2 flex items-center gap-1.5 rounded-lg border border-sky-500/30 bg-sky-950/20 px-2.5 py-1 text-[11px] text-sky-200">
              <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-sky-400" />
              <span>Pending exports: {pendingExports.map((k) => k.replace('::', ' / ')).join(', ')}</span>
            </div>
          )}
          {tab === 'charts' && (
            <div className="grid h-full grid-cols-1 gap-3 md:grid-cols-2">
              <div className="flex flex-col rounded-lg border border-slate-800 bg-slate-900/40 p-2">
                <div className="mb-1 text-[11px] font-semibold text-slate-400">Loss</div>
                {chartData.length === 0 ? (
                  <div className="flex flex-1 items-center justify-center text-xs text-slate-500">
                    Waiting for epochs...
                  </div>
                ) : (
                  <ResponsiveContainer width="100%" height={175}>
                    <LineChart data={chartData}>
                      <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                      <XAxis dataKey="epoch" stroke="#64748b" fontSize={10} />
                      <YAxis stroke="#64748b" fontSize={10} />
                      <Tooltip contentStyle={{ background: '#0f172a', border: '1px solid #334155', fontSize: 11 }} />
                      <Legend wrapperStyle={{ fontSize: 10 }} />
                      <Line type="monotone" dataKey="loss" stroke="#38bdf8" strokeWidth={2} dot={false} />
                      <Line type="monotone" dataKey="val_loss" stroke="#f97316" strokeWidth={2} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                )}
              </div>

              <div className="flex flex-col rounded-lg border border-slate-800 bg-slate-900/40 p-2">
                <div className="mb-1 text-[11px] font-semibold text-slate-400">
                  {metricKey ? metricKey.toUpperCase() : 'Metric'}
                </div>
                {chartData.length === 0 || !metricKey ? (
                  <div className="flex flex-1 items-center justify-center text-xs text-slate-500">
                    No metric data yet
                  </div>
                ) : (
                  <ResponsiveContainer width="100%" height={175}>
                    <LineChart data={chartData}>
                      <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                      <XAxis dataKey="epoch" stroke="#64748b" fontSize={10} />
                      <YAxis stroke="#64748b" fontSize={10} />
                      <Tooltip contentStyle={{ background: '#0f172a', border: '1px solid #334155', fontSize: 11 }} />
                      <Legend wrapperStyle={{ fontSize: 10 }} />
                      <Line type="monotone" dataKey={metricKey} stroke="#22c55e" strokeWidth={2} dot={false} />
                      <Line type="monotone" dataKey={`val_${metricKey}`} stroke="#a855f7" strokeWidth={2} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                )}
              </div>
            </div>
          )}

          {tab === 'matrix' && (
            <div>
              {!confusion ? (
                <div className="py-8 text-center text-xs text-slate-500">
                  No confusion matrix available yet.
                </div>
              ) : (
                <div className="overflow-auto">
                  <table className="border-collapse text-[11px]">
                    <thead>
                      <tr>
                        <th className="p-1.5 text-slate-500">True \ Pred</th>
                        {confusion.labels.map((lbl) => (
                          <th key={lbl} className="p-1.5 font-medium text-slate-300">
                            {lbl}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {confusion.matrix.map((row, ri) => {
                        const rowMax = Math.max(1, ...row)
                        return (
                          <tr key={ri}>
                            <td className="p-1.5 font-medium text-slate-300">{confusion.labels[ri]}</td>
                            {row.map((val, ci) => {
                              const alpha = val / rowMax
                              return (
                                <td
                                  key={ci}
                                  className="border border-slate-800 px-3 py-1.5 text-center font-mono text-slate-100"
                                  style={{
                                    backgroundColor:
                                      ri === ci
                                        ? `rgba(14, 165, 233, ${0.15 + alpha * 0.65})`
                                        : `rgba(244, 63, 94, ${alpha * 0.45})`,
                                  }}
                                >
                                  {val}
                                </td>
                              )
                            })}
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          {tab === 'exports' && (
            <div className="space-y-3">
              {jobId && (
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <select
                      value={activeExtraFmt}
                      onChange={(e) => {
                        setExtraFmt(e.target.value)
                        setExtraQuant('none')
                      }}
                      className="rounded border border-slate-700 bg-slate-900 px-2 py-1 text-xs"
                    >
                      {availFormats.map((f) => (
                        <option key={f} value={f}>
                          {fwMatrix[f]?.label ?? f}
                        </option>
                      ))}
                    </select>
                    <select
                      aria-label="Additional export quantization"
                      value={activeExtraQuant}
                      onChange={(e) => setExtraQuant(e.target.value)}
                      className="rounded border border-slate-700 bg-slate-900 px-2 py-1 text-xs"
                    >
                      {availQuants.map((q) => (
                        <option key={q} value={q}>
                          {q}
                        </option>
                      ))}
                    </select>
                    <button
                      type="button"
                      disabled={
                        (status !== 'done' && status !== 'stopped') ||
                        !activeExtraFmt ||
                        isExtraPending
                      }
                      onClick={() =>
                        requestAdditionalExport({
                          format: activeExtraFmt,
                          quantization: activeExtraQuant,
                          options: {},
                        })
                      }
                      className="inline-flex items-center gap-1 rounded-lg bg-sky-600 px-2.5 py-1 text-xs font-medium text-white hover:bg-sky-500 disabled:opacity-40"
                    >
                      {isExtraPending && <Loader2 className="h-3 w-3 animate-spin" />}
                      {isExtraPending ? 'Exporting...' : 'Export another'}
                    </button>
                  </div>

                  <div className="flex items-center gap-2 text-xs">
                    <a
                      href={api.jobFileUrl(jobId, 'train.py')}
                      className="flex items-center gap-1 rounded border border-slate-700 px-2 py-1 text-slate-300 hover:border-sky-500"
                    >
                      <Download className="h-3 w-3" /> train.py
                    </a>
                    <a
                      href={api.jobFileUrl(jobId, 'model_def.py')}
                      className="flex items-center gap-1 rounded border border-slate-700 px-2 py-1 text-slate-300 hover:border-sky-500"
                    >
                      <Download className="h-3 w-3" /> model_def.py
                    </a>
                    <a
                      href={api.jobFileUrl(jobId, 'bundle.zip')}
                      className="flex items-center gap-1 rounded border border-emerald-600/60 bg-emerald-500/10 px-2 py-1 text-emerald-300 hover:bg-emerald-500/20"
                    >
                      <Package className="h-3 w-3" /> bundle.zip
                    </a>
                  </div>
                </div>
              )}

              <div className="overflow-x-auto rounded-lg border border-slate-800">
                <table className="w-full text-xs">
                  <thead className="bg-slate-900 text-slate-400">
                    <tr>
                      <th className="px-2.5 py-1.5 text-left">Format</th>
                      <th className="px-2.5 py-1.5 text-left">Quantization</th>
                      <th className="px-2.5 py-1.5 text-right">Size</th>
                      <th className="px-2.5 py-1.5 text-right">vs Baseline</th>
                      <th className="px-2.5 py-1.5 text-right">Metric</th>
                      <th className="px-2.5 py-1.5 text-left">Notes</th>
                      <th className="px-2.5 py-1.5 text-right">Download</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {exportsList.length === 0 && (
                      <tr>
                        <td colSpan={7} className="px-3 py-6 text-center text-slate-500">
                          No exports produced yet.
                        </td>
                      </tr>
                    )}
                    {exportsList.map((r, i) => {
                      const hasMetric = typeof r.metric_value === 'number' && Number.isFinite(r.metric_value)
                      const hasBaselineMetric =
                        typeof r.baseline_metric_value === 'number' && Number.isFinite(r.baseline_metric_value)
                      const ratio =
                        r.baseline_size_bytes > 0
                          ? ((r.size_bytes - r.baseline_size_bytes) / r.baseline_size_bytes) * 100
                          : 0
                      const delta =
                        hasMetric && hasBaselineMetric
                          ? r.metric_value! - r.baseline_metric_value!
                          : null
                      return (
                        <tr key={i} className="hover:bg-slate-900/50">
                          <td className="px-2.5 py-1.5 font-medium text-slate-200">{r.format}</td>
                          <td className="px-2.5 py-1.5 font-mono text-slate-300">{r.quantization}</td>
                          <td className="px-2.5 py-1.5 text-right font-mono text-slate-300">
                            {formatBytes(r.size_bytes)}
                          </td>
                          <td className="px-2.5 py-1.5 text-right font-mono text-slate-400">
                            {ratio === 0 ? 'baseline' : `${ratio > 0 ? '+' : ''}${ratio.toFixed(1)}%`}
                          </td>
                          <td className="px-2.5 py-1.5 text-right font-mono text-slate-200">
                            {formatMetric(r.metric_value)}
                            {delta !== null && Math.abs(delta) > 0.0001 && (
                              <span className="ml-1 text-[10px] text-slate-400">
                                ({delta > 0 ? '+' : ''}{delta.toFixed(4)})
                              </span>
                            )}
                          </td>
                          <td className="max-w-[220px] truncate px-2.5 py-1.5 text-[10px] text-amber-300" title={[...(r.warnings || []), r.error].filter(Boolean).join('\n')}>
                            {r.error ? <span className="text-rose-400">{r.error}</span> : r.warnings?.join(' · ') || 'OK'}
                          </td>
                          <td className="px-2.5 py-1.5 text-right">
                            {jobId && !r.error && (
                              <a
                                href={api.jobFileUrl(jobId, r.file)}
                                className="inline-flex items-center gap-1 text-sky-400 hover:underline"
                              >
                                <Download className="h-3 w-3" /> {r.file}
                              </a>
                            )}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {tab === 'code' && (
            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
              <div>
                <div className="mb-1 text-[11px] font-semibold text-slate-400">model_def.py</div>
                <pre className="max-h-48 overflow-auto rounded-lg border border-slate-800 bg-slate-900 p-2 text-[10px] font-mono text-slate-300">
                  {code.model_def_py || '# Train a model to generate code'}
                </pre>
              </div>
              <div>
                <div className="mb-1 text-[11px] font-semibold text-slate-400">train.py</div>
                <pre className="max-h-48 overflow-auto rounded-lg border border-slate-800 bg-slate-900 p-2 text-[10px] font-mono text-slate-300">
                  {code.train_py || '# Train a model to generate code'}
                </pre>
              </div>
            </div>
          )}

          {tab === 'logs' && (
            <pre className="h-full overflow-auto rounded-lg border border-slate-800 bg-slate-900 p-2 text-[10px] font-mono text-slate-300">
              {logs.length > 0 ? logs.join('\n') : 'No logs yet.'}
            </pre>
          )}
        </div>
      )}
    </section>
  )
}
