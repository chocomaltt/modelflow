import { useEffect, useRef, useState } from 'react'
import {
  CheckCircle2,
  Download,
  FilePlus2,
  LayoutTemplate,
  Lightbulb,
  Play,
  Redo2,
  Settings,
  Square,
  Undo2,
  Upload,
} from 'lucide-react'
import { validateProjectGraph } from '../graphAdapter'
import { useStore } from '../store'
import type { FrameworkName, ProjectFile } from '../types'

export function Toolbar() {
  const projectName = useStore((s) => s.projectName)
  const setProjectName = useStore((s) => s.setProjectName)
  const graph = useStore((s) => s.graph)
  const capabilities = useStore((s) => s.capabilities)
  const templates = useStore((s) => s.templates)
  const pastLen = useStore((s) => s.past.length)
  const futureLen = useStore((s) => s.future.length)
  const validation = useStore((s) => s.validation)
  const jobStatus = useStore((s) => s.jobStatus)
  const suggestionsCount = useStore((s) => s.suggestions.length)
  const suggestionsOpen = useStore((s) => s.suggestionsOpen)

  const newProject = useStore((s) => s.newProject)
  const importProject = useStore((s) => s.importProject)
  const applyTemplate = useStore((s) => s.applyTemplate)
  const undo = useStore((s) => s.undo)
  const redo = useStore((s) => s.redo)
  const runValidateAndSuggest = useStore((s) => s.runValidateAndSuggest)
  const startTraining = useStore((s) => s.startTraining)
  const stopTraining = useStore((s) => s.stopTraining)
  const setSuggestionsOpen = useStore((s) => s.setSuggestionsOpen)
  const setSettingsOpen = useStore((s) => s.setSettingsOpen)
  const pushToast = useStore((s) => s.pushToast)

  const fileRef = useRef<HTMLInputElement>(null)
  const [tmplOpen, setTmplOpen] = useState(false)

  useEffect(() => {
    if (!tmplOpen) return
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setTmplOpen(false)
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [tmplOpen])

  const trainer = graph.nodes.find((n) => n.type === 'Trainer')
  const framework = (trainer?.params.framework as FrameworkName) ?? 'tensorflow'
  const fwCap = capabilities[framework]
  const gpuLabel = fwCap?.gpus?.[0]
    ? fwCap.gpus[0].replace('NVIDIA GeForce ', '')
    : fwCap?.available
      ? 'CPU only'
      : 'Unavailable'

  const isRunning = jobStatus === 'running' || jobStatus === 'queued' || jobStatus === 'submitting'

  const onExportJson = () => {
    const payload: ProjectFile = { name: projectName, graph }
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${projectName.toLowerCase().replace(/[^a-z0-9_-]+/g, '_') || 'modelflow'}.json`
    a.click()
    globalThis.setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  const onImportJson = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    try {
      const text = await file.text()
      const parsed = JSON.parse(text)
      const checked = validateProjectGraph(parsed.graph ?? parsed)
      if (!checked.ok) {
        throw new Error(checked.error)
      }
      importProject(parsed.name || file.name.replace(/\.json$/i, ''), checked.graph)
    } catch (err) {
      pushToast('error', `Import failed: ${err instanceof Error ? err.message : String(err)}`)
    } finally {
      e.target.value = ''
    }
  }

  const onNewProject = () => {
    if (!window.confirm('Start a new project? Unsaved canvas changes and undo history will be cleared.')) {
      return
    }
    newProject()
  }

  return (
    <header className="flex h-13 shrink-0 items-center justify-between gap-3 border-b border-slate-800 bg-slate-950 px-3">
      <div className="flex items-center gap-2.5 min-w-0">
        <div className="flex items-center gap-2">
          <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-gradient-to-br from-sky-500 to-violet-600 text-xs font-bold text-white shadow">
            MF
          </div>
          <span className="hidden text-sm font-semibold tracking-tight text-slate-100 sm:inline">
            ModelFlow
          </span>
        </div>

        <input
          value={projectName}
          onChange={(e) => setProjectName(e.target.value)}
          aria-label="Project name"
          className="w-36 rounded-md border border-transparent bg-slate-900/60 px-2 py-1 text-xs text-slate-200 outline-none focus:border-slate-600 sm:w-44"
        />

        <div className="flex items-center gap-1 border-l border-slate-800 pl-2">
          <button
            type="button"
            aria-label="New project"
            onClick={onNewProject}
            title="New project"
            className="rounded-md p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
          >
            <FilePlus2 className="h-4 w-4" />
          </button>
          <button
            type="button"
            aria-label="Import JSON"
            onClick={() => fileRef.current?.click()}
            title="Import JSON"
            className="rounded-md p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
          >
            <Upload className="h-4 w-4" />
          </button>
          <input ref={fileRef} type="file" accept=".json" onChange={onImportJson} className="hidden" />
          <button
            type="button"
            aria-label="Export JSON"
            onClick={onExportJson}
            title="Export JSON"
            className="rounded-md p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
          >
            <Download className="h-4 w-4" />
          </button>
        </div>

        <div className="relative">
          <button
            type="button"
            aria-expanded={tmplOpen}
            onClick={() => setTmplOpen((v) => !v)}
            className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:border-slate-500"
          >
            <LayoutTemplate className="h-3.5 w-3.5 text-sky-400" />
            Templates
          </button>
          {tmplOpen && (
            <>
              <div className="fixed inset-0 z-40" onClick={() => setTmplOpen(false)} />
              <div className="absolute left-0 top-9 z-50 w-72 rounded-xl border border-slate-700 bg-slate-900 p-1.5 shadow-2xl">
                {templates.length === 0 && (
                  <div className="px-2.5 py-2 text-xs text-slate-400">No templates available.</div>
                )}
                {templates.map((t) => (
                  <button
                    key={t.name}
                    type="button"
                    onClick={() => {
                      setTmplOpen(false)
                      applyTemplate(t.name)
                    }}
                    className="w-full rounded-lg px-2.5 py-2 text-left transition hover:bg-slate-800"
                  >
                    <div className="text-xs font-semibold text-slate-100">{t.label}</div>
                    <div className="mt-0.5 text-[11px] text-slate-400">{t.description}</div>
                  </button>
                ))}
              </div>
            </>
          )}
        </div>

        <div className="flex items-center gap-0.5 border-l border-slate-800 pl-2">
          <button
            type="button"
            aria-label="Undo"
            disabled={pastLen === 0}
            onClick={undo}
            title="Undo (Ctrl+Z)"
            className="rounded-md p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100 disabled:opacity-30"
          >
            <Undo2 className="h-4 w-4" />
          </button>
          <button
            type="button"
            aria-label="Redo"
            disabled={futureLen === 0}
            onClick={redo}
            title="Redo (Ctrl+Shift+Z / Ctrl+Y)"
            className="rounded-md p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100 disabled:opacity-30"
          >
            <Redo2 className="h-4 w-4" />
          </button>
        </div>
      </div>

      <div className="flex items-center gap-2">
        <span
          className={`hidden items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium md:flex ${
            framework === 'pytorch'
              ? 'border-orange-500/40 bg-orange-500/10 text-orange-300'
              : 'border-sky-500/40 bg-sky-500/10 text-sky-300'
          }`}
        >
          <span>{framework === 'pytorch' ? 'PyTorch' : 'TF / Keras'}</span>
          <span className="text-slate-500">·</span>
          <span className="text-slate-300">{gpuLabel}</span>
        </span>

        <button
          type="button"
          onClick={runValidateAndSuggest}
          className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
            validation?.valid
              ? 'border-emerald-500/50 bg-emerald-500/10 text-emerald-300'
              : 'border-slate-700 bg-slate-900 text-slate-200 hover:border-slate-500'
          }`}
        >
          <CheckCircle2 className="h-3.5 w-3.5" />
          Validate
        </button>

        <button
          type="button"
          aria-label="Toggle suggestions"
          aria-expanded={suggestionsOpen}
          onClick={() => setSuggestionsOpen(!suggestionsOpen)}
          className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
            suggestionsOpen
              ? 'border-amber-500/50 bg-amber-500/15 text-amber-200'
              : 'border-slate-700 bg-slate-900 text-slate-300 hover:border-slate-500'
          }`}
        >
          <Lightbulb className="h-3.5 w-3.5" />
          <span>{suggestionsCount}</span>
        </button>

        {isRunning ? (
          <button
            type="button"
            onClick={stopTraining}
            className="flex items-center gap-1.5 rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-rose-500"
          >
            <Square className="h-3.5 w-3.5 fill-current" />
            Stop
          </button>
        ) : (
          <button
            type="button"
            onClick={startTraining}
            className="flex items-center gap-1.5 rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-sky-500"
          >
            <Play className="h-3.5 w-3.5 fill-current" />
            Train
          </button>
        )}

        <button
          type="button"
          aria-label="API Keys & Settings"
          onClick={() => setSettingsOpen(true)}
          title="API Keys & Settings"
          className="rounded-lg border border-slate-800 p-1.5 text-slate-400 hover:border-slate-600 hover:text-slate-100"
        >
          <Settings className="h-4 w-4" />
        </button>
      </div>
    </header>
  )
}
