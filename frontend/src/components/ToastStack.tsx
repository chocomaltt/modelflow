import { X } from 'lucide-react'
import { useStore } from '../store'

export function ToastStack() {
  const toasts = useStore((s) => s.toasts)
  const dismiss = useStore((s) => s.dismissToast)

  if (toasts.length === 0) return null

  return (
    <div className="fixed top-16 left-1/2 z-50 flex -translate-x-1/2 flex-col items-center gap-2 pointer-events-none">
      {toasts.map((t) => {
        const cls =
          t.kind === 'error'
            ? 'border-rose-500/60 bg-rose-950/95 text-rose-100'
            : t.kind === 'warning'
              ? 'border-amber-500/60 bg-amber-950/95 text-amber-100'
              : t.kind === 'success'
                ? 'border-emerald-500/60 bg-emerald-950/95 text-emerald-100'
                : 'border-sky-500/60 bg-slate-900/95 text-slate-100'
        return (
          <div
            key={t.id}
            role={t.kind === 'error' ? 'alert' : 'status'}
            aria-live={t.kind === 'error' ? 'assertive' : 'polite'}
            className={`pointer-events-auto flex max-w-md items-start gap-2 rounded-xl border px-3 py-2 text-xs shadow-xl backdrop-blur ${cls}`}
          >
            <span className="flex-1 leading-snug">{t.text}</span>
            <button
              type="button"
              aria-label="Dismiss notification"
              onClick={() => dismiss(t.id)}
              className="opacity-60 hover:opacity-100"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )
      })}
    </div>
  )
}
