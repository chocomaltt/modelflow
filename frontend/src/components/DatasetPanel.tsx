import { useEffect, useRef, useState } from 'react'
import { Database, Loader2, Trash2, UploadCloud } from 'lucide-react'
import { api } from '../api'
import { useStore } from '../store'
import type { DatasetInfo, DatasetPreview } from '../types'

type SourceTab = 'sample' | 'url' | 'upload' | 'hf' | 'kaggle' | 'gdrive'

interface DatasetPanelProps {
  nodeId: string
  datasetId: string
}

export function DatasetPanel({ nodeId, datasetId }: DatasetPanelProps) {
  const datasets = useStore((s) => s.datasets)
  const builtins = useStore((s) => s.builtins)
  const updateNodeParams = useStore((s) => s.updateNodeParams)
  const refreshDatasets = useStore((s) => s.refreshDatasets)
  const pushToast = useStore((s) => s.pushToast)

  const [tab, setTab] = useState<SourceTab>('sample')
  const [loading, setLoading] = useState(false)
  const [preparing, setPreparing] = useState(false)
  const [preview, setPreview] = useState<DatasetPreview | null>(null)

  // Source inputs
  const [urlInput, setUrlInput] = useState('')
  const [hfRepo, setHfRepo] = useState('')
  const [hfConfig, setHfConfig] = useState('')
  const [hfSplit, setHfSplit] = useState('train')
  const [kaggleSlug, setKaggleSlug] = useState('')
  const [gdriveUrl, setGdriveUrl] = useState('')
  const fileRef = useRef<HTMLInputElement>(null)

  // Prepare form state
  const [selectedCsv, setSelectedCsv] = useState<string>('')
  const [target, setTarget] = useState<string>('')
  const [textCol, setTextCol] = useState<string>('')
  const [task, setTask] = useState<'auto' | 'binary' | 'multiclass' | 'regression'>('auto')
  const [imgH, setImgH] = useState(64)
  const [imgW, setImgW] = useState(64)
  const [grayscale, setGrayscale] = useState(false)
  const [valSplit, setValSplit] = useState(0.2)
  const [maxLen, setMaxLen] = useState(200)
  const [vocabSize, setVocabSize] = useState(20000)

  const activeDs: DatasetInfo | undefined = datasets.find((d) => d.id === datasetId)

  useEffect(() => {
    if (!activeDs?.profile) {
      setPreview(null)
      return
    }
    const p = activeDs.profile
    setSelectedCsv(p.selected_csv ?? '')
    setTarget(p.suggested_target ?? '')
    setTextCol(p.suggested_text_col ?? '')
    if (p.kind === 'hf_image' && p.image_shape && p.image_shape.length >= 2) {
      setImgH(p.image_shape[0])
      setImgW(p.image_shape[1])
      setGrayscale(p.image_shape[2] === 1)
    }
    api
      .previewDataset(activeDs.id, p.selected_csv)
      .then(setPreview)
      .catch(() => setPreview(null))
  }, [activeDs?.id, activeDs?.profile?.selected_csv])

  const selectLoaded = async (info: DatasetInfo) => {
    await refreshDatasets()
    updateNodeParams(nodeId, { dataset_id: info.id }, true)
    pushToast('success', `Loaded dataset "${info.name}"`)
  }

  const runLoad = async (fn: () => Promise<DatasetInfo>) => {
    setLoading(true)
    try {
      const info = await fn()
      await selectLoaded(info)
    } catch (err) {
      pushToast('error', err instanceof Error ? err.message : String(err))
    } finally {
      setLoading(false)
    }
  }

  const handlePrepare = async () => {
    if (!activeDs) return
    setPreparing(true)
    try {
      const kind = activeDs.profile?.kind
      const cfg: Record<string, unknown> = {
        val_split: valSplit,
        task,
      }
      if (kind === 'image_folder' || kind === 'hf_image') {
        cfg.image_size = [imgH, imgW]
        cfg.grayscale = grayscale
      } else {
        if (selectedCsv) cfg.selected_csv = selectedCsv
        if (target) cfg.target = target
        if (kind === 'text') {
          if (textCol) cfg.text_column = textCol
          cfg.max_len = maxLen
          cfg.vocab_size = vocabSize
        }
      }
      await api.prepareDataset(activeDs.id, cfg)
      await refreshDatasets()
      useStore.getState().scheduleValidate()
      pushToast('success', 'Dataset prepared and split successfully.')
    } catch (err) {
      pushToast('error', `Prepare failed: ${err instanceof Error ? err.message : String(err)}`)
    } finally {
      setPreparing(false)
    }
  }

  const handleDelete = async (id: string) => {
    try {
      await api.deleteDataset(id)
      if (id === datasetId) updateNodeParams(nodeId, { dataset_id: '' }, true)
      await refreshDatasets()
      pushToast('info', 'Dataset deleted.')
    } catch (err) {
      pushToast('error', err instanceof Error ? err.message : String(err))
    }
  }

  const tabs: { id: SourceTab; label: string }[] = [
    { id: 'sample', label: 'Sample' },
    { id: 'url', label: 'URL' },
    { id: 'upload', label: 'Upload' },
    { id: 'hf', label: 'HF' },
    { id: 'kaggle', label: 'Kaggle' },
    { id: 'gdrive', label: 'GDrive' },
  ]

  return (
    <div className="space-y-4">
      {/* Loaded datasets selector */}
      {datasets.length > 0 && (
        <div className="space-y-1">
          <label className="text-[11px] font-medium text-slate-400">Active Dataset</label>
          <div className="flex gap-1.5">
            <select
              value={datasetId}
              onChange={(e) => updateNodeParams(nodeId, { dataset_id: e.target.value }, true)}
              className="flex-1 min-w-0 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1.5 text-xs text-slate-100 outline-none focus:border-sky-500"
            >
              <option value="">-- Select dataset --</option>
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} {d.prepared ? '✓' : '(unprepared)'}
                </option>
              ))}
            </select>
            {activeDs && (
              <button
                type="button"
                onClick={() => handleDelete(activeDs.id)}
                title="Delete dataset"
                className="rounded-lg border border-slate-700 p-1.5 text-slate-400 hover:border-rose-500/60 hover:text-rose-400"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            )}
          </div>
        </div>
      )}

      {/* Source Tabs */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-2.5 space-y-2.5">
        <div className="flex flex-wrap gap-1">
          {tabs.map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setTab(t.id)}
              className={`rounded-md px-2 py-1 text-[10px] font-semibold transition ${
                tab === t.id
                  ? 'bg-sky-600 text-white'
                  : 'bg-slate-800/80 text-slate-400 hover:text-slate-200'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>

        {loading && (
          <div className="flex items-center gap-2 py-2 text-xs text-sky-400">
            <Loader2 className="h-3.5 w-3.5 animate-spin" /> Loading dataset...
          </div>
        )}

        {tab === 'sample' && (
          <div className="grid grid-cols-1 gap-1.5 max-h-48 overflow-y-auto pr-1">
            {builtins.map((b) => (
              <button
                key={b.id}
                type="button"
                disabled={loading}
                onClick={() => runLoad(() => api.loadBuiltin(b.id))}
                className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/70 px-2.5 py-1.5 text-left text-xs hover:border-sky-500/60 disabled:opacity-50"
              >
                <span className="truncate font-medium text-slate-200">{b.name}</span>
                <span className="ml-2 shrink-0 rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-400">
                  {b.kind}
                </span>
              </button>
            ))}
          </div>
        )}

        {tab === 'url' && (
          <div className="space-y-2">
            <input
              type="url"
              value={urlInput}
              onChange={(e) => setUrlInput(e.target.value)}
              placeholder="https://example.com/data.csv or .zip"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 outline-none focus:border-sky-500"
            />
            <button
              type="button"
              disabled={loading || !urlInput.trim()}
              onClick={() => runLoad(() => api.loadUrl(urlInput.trim()))}
              className="w-full rounded-lg bg-sky-600 py-1.5 text-xs font-semibold text-white hover:bg-sky-500 disabled:opacity-40"
            >
              Fetch URL
            </button>
          </div>
        )}

        {tab === 'upload' && (
          <div>
            <input
              ref={fileRef}
              type="file"
              accept=".csv,.tsv,.zip"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0]
                if (file) runLoad(() => api.loadUpload(file))
                e.target.value = ''
              }}
            />
            <button
              type="button"
              disabled={loading}
              onClick={() => fileRef.current?.click()}
              className="flex w-full flex-col items-center justify-center gap-1 rounded-lg border border-dashed border-slate-700 bg-slate-950/60 py-5 text-xs text-slate-400 hover:border-sky-500 hover:text-slate-200"
            >
              <UploadCloud className="h-5 w-5" />
              <span>Upload CSV, TSV, or image-folder ZIP</span>
            </button>
          </div>
        )}

        {tab === 'hf' && (
          <div className="space-y-2">
            <input
              value={hfRepo}
              onChange={(e) => setHfRepo(e.target.value)}
              placeholder="Repo ID (e.g. scikit-learn/iris)"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 outline-none focus:border-sky-500"
            />
            <div className="grid grid-cols-2 gap-1.5">
              <input
                value={hfConfig}
                onChange={(e) => setHfConfig(e.target.value)}
                placeholder="Config (optional)"
                className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-100 outline-none"
              />
              <input
                value={hfSplit}
                onChange={(e) => setHfSplit(e.target.value)}
                placeholder="Split (train)"
                className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-100 outline-none"
              />
            </div>
            <button
              type="button"
              disabled={loading || !hfRepo.trim()}
              onClick={() => runLoad(() => api.loadHf(hfRepo.trim(), hfConfig.trim(), hfSplit.trim()))}
              className="w-full rounded-lg bg-sky-600 py-1.5 text-xs font-semibold text-white hover:bg-sky-500 disabled:opacity-40"
            >
              Pull from Hugging Face
            </button>
          </div>
        )}

        {tab === 'kaggle' && (
          <div className="space-y-2">
            <input
              value={kaggleSlug}
              onChange={(e) => setKaggleSlug(e.target.value)}
              placeholder="owner/dataset-slug"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 outline-none focus:border-sky-500"
            />
            <div className="text-[10px] text-slate-500">
              Uses Kaggle username/key from Settings (sent per request, never saved server-side).
            </div>
            <button
              type="button"
              disabled={loading || !kaggleSlug.trim()}
              onClick={() => runLoad(() => api.loadKaggle(kaggleSlug.trim()))}
              className="w-full rounded-lg bg-sky-600 py-1.5 text-xs font-semibold text-white hover:bg-sky-500 disabled:opacity-40"
            >
              Download from Kaggle
            </button>
          </div>
        )}

        {tab === 'gdrive' && (
          <div className="space-y-2">
            <input
              value={gdriveUrl}
              onChange={(e) => setGdriveUrl(e.target.value)}
              placeholder="Public Google Drive link"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 outline-none focus:border-sky-500"
            />
            <button
              type="button"
              disabled={loading || !gdriveUrl.trim()}
              onClick={() => runLoad(() => api.loadGdrive(gdriveUrl.trim()))}
              className="w-full rounded-lg bg-sky-600 py-1.5 text-xs font-semibold text-white hover:bg-sky-500 disabled:opacity-40"
            >
              Fetch Public Drive Link
            </button>
          </div>
        )}
      </div>

      {/* Prepare Form */}
      {activeDs && activeDs.profile && (
        <div className="space-y-2.5 rounded-xl border border-slate-800 bg-slate-900/50 p-3">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
            <Database className="h-3.5 w-3.5 text-sky-400" />
            <span>Prepare: {activeDs.name}</span>
          </div>
          <div className="text-[11px] text-slate-400">
            Kind: <span className="text-slate-200">{activeDs.profile.kind}</span> · Rows:{' '}
            <span className="text-slate-200">{activeDs.profile.n_rows}</span>
          </div>

          {activeDs.profile.csv_files.length > 1 && (
            <div className="space-y-1">
              <label className="text-[11px] text-slate-400">CSV File</label>
              <select
                value={selectedCsv}
                onChange={async (e) => {
                  const val = e.target.value
                  setSelectedCsv(val)
                  await api.getDataset(activeDs.id, val)
                  await refreshDatasets()
                }}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-xs"
              >
                {activeDs.profile.csv_files.map((f) => (
                  <option key={f} value={f}>
                    {f}
                  </option>
                ))}
              </select>
            </div>
          )}

          {(activeDs.profile.kind === 'tabular' || activeDs.profile.kind === 'text') && (
            <>
              <div className="space-y-1">
                <label className="text-[11px] text-slate-400">Target Column</label>
                <select
                  value={target}
                  onChange={(e) => setTarget(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-xs"
                >
                  {(activeDs.profile.columns ?? []).map((c) => (
                    <option key={c.name} value={c.name}>
                      {c.name} ({c.dtype}, {c.unique} uniq)
                    </option>
                  ))}
                </select>
              </div>
              <div className="space-y-1">
                <label className="text-[11px] text-slate-400">Task</label>
                <select
                  value={task}
                  onChange={(e) => setTask(e.target.value as typeof task)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-xs"
                >
                  <option value="auto">Auto-detect</option>
                  <option value="binary">Binary classification</option>
                  <option value="multiclass">Multiclass classification</option>
                  <option value="regression">Regression</option>
                </select>
              </div>
              {activeDs.profile.kind === 'text' && (
                <>
                  <div className="space-y-1">
                    <label className="text-[11px] text-slate-400">Text Column</label>
                    <select
                      value={textCol}
                      onChange={(e) => setTextCol(e.target.value)}
                      className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-xs"
                    >
                      {(activeDs.profile.columns ?? []).map((c) => (
                        <option key={c.name} value={c.name}>
                          {c.name}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="grid grid-cols-2 gap-1.5">
                    <div>
                      <label className="text-[10px] text-slate-400">Max Len</label>
                      <input
                        type="number"
                        value={maxLen}
                        onChange={(e) => setMaxLen(parseInt(e.target.value, 10) || 200)}
                        className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs font-mono"
                      />
                    </div>
                    <div>
                      <label className="text-[10px] text-slate-400">Vocab Size</label>
                      <input
                        type="number"
                        value={vocabSize}
                        onChange={(e) => setVocabSize(parseInt(e.target.value, 10) || 20000)}
                        className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs font-mono"
                      />
                    </div>
                  </div>
                </>
              )}
            </>
          )}

          {(activeDs.profile.kind === 'image_folder' || activeDs.profile.kind === 'hf_image') && (
            <div className="space-y-2">
              <div className="grid grid-cols-2 gap-1.5">
                <div>
                  <label className="text-[10px] text-slate-400">Height</label>
                  <input
                    type="number"
                    value={imgH}
                    onChange={(e) => setImgH(parseInt(e.target.value, 10) || 64)}
                    className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs font-mono"
                  />
                </div>
                <div>
                  <label className="text-[10px] text-slate-400">Width</label>
                  <input
                    type="number"
                    value={imgW}
                    onChange={(e) => setImgW(parseInt(e.target.value, 10) || 64)}
                    className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs font-mono"
                  />
                </div>
              </div>
              <label className="flex items-center justify-between text-xs text-slate-300">
                <span>Grayscale</span>
                <input
                  type="checkbox"
                  checked={grayscale}
                  onChange={(e) => setGrayscale(e.target.checked)}
                  className="accent-sky-500"
                />
              </label>
            </div>
          )}

          <div className="space-y-1">
            <label className="text-[11px] text-slate-400">Validation Split ({Math.round(valSplit * 100)}%)</label>
            <input
              type="range"
              min={0.1}
              max={0.4}
              step={0.05}
              value={valSplit}
              onChange={(e) => setValSplit(parseFloat(e.target.value))}
              className="w-full accent-sky-500"
            />
          </div>

          <button
            type="button"
            disabled={preparing}
            onClick={handlePrepare}
            className="flex w-full items-center justify-center gap-1.5 rounded-lg bg-emerald-600 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
          >
            {preparing && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            Prepare Dataset
          </button>
        </div>
      )}

      {/* Meta Summary */}
      {activeDs?.meta && (
        <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/20 p-3 text-[11px] space-y-1">
          <div className="font-semibold text-emerald-300">Prepared Metadata</div>
          <div className="grid grid-cols-2 gap-y-0.5 text-slate-300">
            <span className="text-slate-400">Task:</span>
            <span>{activeDs.meta.task}</span>
            <span className="text-slate-400">Input shape:</span>
            <span className="font-mono">({activeDs.meta.input_shape.join(', ')})</span>
            <span className="text-slate-400">Train / Val:</span>
            <span className="font-mono">{activeDs.meta.n_train} / {activeDs.meta.n_val}</span>
            {activeDs.meta.num_classes > 0 && (
              <>
                <span className="text-slate-400">Classes:</span>
                <span>{activeDs.meta.num_classes}</span>
              </>
            )}
            {activeDs.meta.vocab_size > 0 && (
              <>
                <span className="text-slate-400">Vocab size:</span>
                <span>{activeDs.meta.vocab_size}</span>
              </>
            )}
          </div>
        </div>
      )}

      {/* Preview */}
      {preview && (
        <div className="space-y-1.5">
          <div className="text-[11px] font-semibold text-slate-400">Preview</div>
          {preview.kind === 'image' && preview.samples ? (
            <div className="grid grid-cols-4 gap-1.5">
              {preview.samples.map((s, i) => (
                <div key={i} className="rounded border border-slate-800 bg-slate-900 p-1 text-center">
                  <img src={s.data_url} alt={s.label} className="mx-auto h-10 w-10 rounded object-cover" />
                  <div className="mt-0.5 truncate text-[9px] text-slate-400">{s.label}</div>
                </div>
              ))}
            </div>
          ) : (
            <div className="max-h-40 overflow-auto rounded-lg border border-slate-800">
              <table className="w-full text-[10px]">
                <thead className="sticky top-0 bg-slate-900 text-slate-400">
                  <tr>
                    {(preview.columns ?? []).slice(0, 6).map((c) => (
                      <th key={c} className="px-1.5 py-1 text-left font-medium">
                        {c}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {(preview.rows ?? []).slice(0, 8).map((row, rIdx) => (
                    <tr key={rIdx}>
                      {(preview.columns ?? []).slice(0, 6).map((c) => (
                        <td key={c} className="max-w-[80px] truncate px-1.5 py-1 text-slate-300">
                          {String(row[c] ?? '')}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
