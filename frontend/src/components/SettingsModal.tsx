import { useEffect, useState } from 'react'
import { X } from 'lucide-react'
import { useStore } from '../store'
import type { AppSettings } from '../types'

function SettingsDialog({
  settings,
  onClose,
  onSave,
}: {
  settings: AppSettings
  onClose: () => void
  onSave: (s: AppSettings) => void
}) {
  const [kaggleUsername, setKaggleUsername] = useState(settings.kaggleUsername)
  const [kaggleKey, setKaggleKey] = useState(settings.kaggleKey)
  const [geminiKey, setGeminiKey] = useState(settings.geminiKey)

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [onClose])

  const save = () => {
    onSave({
      kaggleUsername: kaggleUsername.trim(),
      kaggleKey: kaggleKey.trim(),
      geminiKey: geminiKey.trim(),
    })
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="settings-modal-title"
        className="w-full max-w-md rounded-2xl border border-slate-700 bg-slate-900 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-slate-800 px-4 py-3">
          <h2 id="settings-modal-title" className="text-sm font-semibold text-slate-100">
            API Keys &amp; Settings
          </h2>
          <button
            type="button"
            aria-label="Close settings"
            onClick={onClose}
            className="text-slate-400 hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-4 p-4 text-xs">
          <p className="text-[11px] leading-relaxed text-slate-400">
            Keys are stored only in your browser&apos;s <code className="text-slate-300">localStorage</code> and sent per request header. They are never logged or saved on the server.
          </p>

          <div className="space-y-2">
            <div className="font-semibold text-slate-200">Kaggle API</div>
            <input
              type="text"
              aria-label="Kaggle Username"
              value={kaggleUsername}
              onChange={(e) => setKaggleUsername(e.target.value)}
              placeholder="Kaggle Username"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-slate-100 outline-none focus:border-sky-500"
            />
            <input
              type="password"
              aria-label="Kaggle API Key"
              value={kaggleKey}
              onChange={(e) => setKaggleKey(e.target.value)}
              placeholder="Kaggle API Key"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-slate-100 outline-none focus:border-sky-500"
            />
          </div>

          <div className="space-y-2">
            <div className="font-semibold text-slate-200">Gemini API (optional AI suggestions)</div>
            <input
              type="password"
              aria-label="Gemini API Key"
              value={geminiKey}
              onChange={(e) => setGeminiKey(e.target.value)}
              placeholder="Gemini API Key"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-slate-100 outline-none focus:border-sky-500"
            />
          </div>
        </div>

        <div className="flex justify-end gap-2 border-t border-slate-800 px-4 py-3">
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-slate-700 px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-800"
          >
            Cancel
          </button>
          <button
            type="button"
            onClick={save}
            className="rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-sky-500"
          >
            Save
          </button>
        </div>
      </div>
    </div>
  )
}

export function SettingsModal() {
  const open = useStore((s) => s.settingsOpen)
  const settings = useStore((s) => s.settings)
  const setOpen = useStore((s) => s.setSettingsOpen)
  const updateSettings = useStore((s) => s.updateSettings)
  const pushToast = useStore((s) => s.pushToast)

  if (!open) return null

  return (
    <SettingsDialog
      settings={settings}
      onClose={() => setOpen(false)}
      onSave={(next) => {
        updateSettings(next)
        setOpen(false)
        pushToast('success', 'Settings saved locally in browser storage.')
      }}
    />
  )
}
