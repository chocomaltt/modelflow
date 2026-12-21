import { AlertCircle, AlertTriangle, Info, Loader2, Sparkles, Wand2, X } from 'lucide-react'
import { useStore } from '../store'

export function SuggestionsPanel() {
  const open = useStore((s) => s.suggestionsOpen)
  const suggestions = useStore((s) => s.suggestions)
  const nextCandidates = useStore((s) => s.nextCandidates)
  const selectedNodeId = useStore((s) => s.selectedNodeId)
  const geminiConfigured = useStore((s) => s.geminiConfigured)
  const settings = useStore((s) => s.settings)
  const llmAdvice = useStore((s) => s.llmAdvice)
  const llmLoading = useStore((s) => s.llmLoading)

  const setOpen = useStore((s) => s.setSuggestionsOpen)
  const applyFix = useStore((s) => s.applyFix)
  const insertNextLayer = useStore((s) => s.insertNextLayer)
  const selectNode = useStore((s) => s.selectNode)
  const askGemini = useStore((s) => s.askGemini)

  if (!open) return null

  const canAskAi = geminiConfigured || Boolean(settings.geminiKey.trim())
  const errors = suggestions.filter((s) => s.severity === 'error')
  const warnings = suggestions.filter((s) => s.severity === 'warning')
  const tips = suggestions.filter((s) => s.severity === 'tip')

  const groups = [
    { label: 'Errors', items: errors, icon: AlertCircle, color: 'text-rose-400', border: 'border-rose-500/40 bg-rose-950/20' },
    { label: 'Warnings', items: warnings, icon: AlertTriangle, color: 'text-amber-400', border: 'border-amber-500/40 bg-amber-950/20' },
    { label: 'Tips', items: tips, icon: Info, color: 'text-sky-400', border: 'border-sky-500/40 bg-sky-950/20' },
  ].filter((g) => g.items.length > 0)

  return (
    <aside className="flex w-72 shrink-0 flex-col border-l border-slate-800 bg-slate-950/95">
      <div className="flex items-center justify-between border-b border-slate-800 px-3 py-2.5">
        <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
          <Sparkles className="h-3.5 w-3.5 text-amber-400" />
          <span>Suggestions ({suggestions.length})</span>
        </div>
        <button
          type="button"
          aria-label="Close suggestions"
          onClick={() => setOpen(false)}
          className="rounded p-1 text-slate-500 hover:text-slate-200"
        >
          <X className="h-3.5 w-3.5" />
        </button>
      </div>

      <div className="flex-1 overflow-y-auto p-3 space-y-4">
        {/* Next layer hints for selected node */}
        {selectedNodeId && nextCandidates.length > 0 && (
          <div className="space-y-1.5">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              Suggested Next Layer
            </div>
            <div className="flex flex-wrap gap-1.5">
              {nextCandidates.slice(0, 6).map((c) => (
                <button
                  key={c.type}
                  type="button"
                  title={c.reason}
                  onClick={() => insertNextLayer(c.type, c.params)}
                  className="rounded-md border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] font-medium text-sky-300 transition hover:border-sky-500 hover:bg-sky-500/10"
                >
                  + {c.label}
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Rule-based suggestions */}
        {groups.length === 0 ? (
          <div className="rounded-lg border border-emerald-500/30 bg-emerald-950/20 p-3 text-xs text-emerald-300">
            No architecture issues detected.
          </div>
        ) : (
          groups.map(({ label, items, icon: Icon, color, border }) => (
            <div key={label} className="space-y-1.5">
              <div className={`flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider ${color}`}>
                <Icon className="h-3 w-3" /> {label} ({items.length})
              </div>
              {items.map((s) => (
                <div key={s.id} className={`rounded-lg border p-2.5 text-[11px] space-y-1.5 ${border}`}>
                  {s.node_id ? (
                    <button
                      type="button"
                      onClick={() => selectNode(s.node_id!)}
                      className="text-left leading-relaxed text-slate-200 hover:underline"
                    >
                      {s.message}
                    </button>
                  ) : (
                    <div className="leading-relaxed text-slate-200">{s.message}</div>
                  )}
                  {s.fix && (
                    <button
                      type="button"
                      onClick={() => applyFix(s.fix!)}
                      className="inline-flex items-center gap-1 rounded bg-slate-800 px-2 py-1 text-[10px] font-semibold text-sky-300 hover:bg-slate-700"
                    >
                      <Wand2 className="h-3 w-3" /> Apply fix
                    </button>
                  )}
                </div>
              ))}
            </div>
          ))
        )}

        {/* Optional Gemini AI Advice */}
        {canAskAi && (
          <div className="border-t border-slate-800 pt-3 space-y-2">
            <button
              type="button"
              disabled={llmLoading}
              onClick={askGemini}
              className="flex w-full items-center justify-center gap-1.5 rounded-lg bg-gradient-to-r from-violet-600 to-sky-600 py-1.5 text-xs font-semibold text-white hover:opacity-90 disabled:opacity-50"
            >
              {llmLoading ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Sparkles className="h-3.5 w-3.5" />
              )}
              Ask AI (Gemini)
            </button>

            {llmAdvice && (
              <div className="space-y-2 rounded-lg border border-violet-500/40 bg-violet-950/20 p-2.5 text-[11px] text-slate-200">
                <div className="whitespace-pre-wrap leading-relaxed">{llmAdvice.advice_markdown}</div>
                {llmAdvice.fixes.length > 0 && (
                  <div className="space-y-1 border-t border-violet-500/30 pt-2">
                    {llmAdvice.fixes.map((fix, i) => (
                      <button
                        key={i}
                        type="button"
                        onClick={() => applyFix(fix)}
                        className="flex w-full items-center gap-1 rounded bg-violet-600/30 px-2 py-1 text-left text-[10px] font-medium text-violet-200 hover:bg-violet-600/50"
                      >
                        <Wand2 className="h-3 w-3 shrink-0" />
                        <span className="truncate">
                          {fix.op}: {fix.layer_type || fix.param || fix.template || fix.node_id}
                        </span>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>
    </aside>
  )
}
