import type { Catalog, FrameworkName, ParamSchema } from '../types'

interface ParamFieldProps {
  schema: ParamSchema
  value: unknown
  onChange: (value: unknown) => void
  catalog: Catalog | null
  framework: FrameworkName
}

function getChoiceOptions(schema: ParamSchema, catalog: Catalog | null, framework: FrameworkName) {
  if (schema.options) {
    return schema.options.map((o) => ({ id: o, label: o, supported: true }))
  }
  if (!schema.options_ref || !catalog) return []
  const list = catalog[schema.options_ref as keyof Catalog]
  if (!Array.isArray(list)) return []
  return list.map((item) => {
    const it = item as { id: string; label: string; frameworks?: FrameworkName[] }
    return {
      id: it.id,
      label: it.label,
      supported: !it.frameworks || it.frameworks.includes(framework),
    }
  })
}

export function ParamField({ schema, value, onChange, catalog, framework }: ParamFieldProps) {
  const label = schema.name.replace(/_/g, ' ')

  if (schema.kind === 'bool') {
    return (
      <label className="flex items-center justify-between gap-2 py-1 text-xs cursor-pointer" title={schema.help}>
        <span className="text-slate-300 capitalize">{label}</span>
        <input
          type="checkbox"
          checked={Boolean(value ?? schema.default)}
          onChange={(e) => onChange(e.target.checked)}
          className="h-4 w-4 rounded border-slate-600 bg-slate-900 accent-sky-500"
        />
      </label>
    )
  }

  if (schema.kind === 'choice') {
    const options = getChoiceOptions(schema, catalog, framework)
    return (
      <div className="space-y-1" title={schema.help}>
        <label className="block text-[11px] font-medium text-slate-400 capitalize">{label}</label>
        <select
          value={String(value ?? schema.default)}
          onChange={(e) => onChange(e.target.value)}
          className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-100 outline-none focus:border-sky-500"
        >
          {options.map((opt) => (
            <option key={opt.id} value={opt.id} disabled={!opt.supported}>
              {opt.label}{!opt.supported ? ` (${framework} N/A)` : ''}
            </option>
          ))}
        </select>
      </div>
    )
  }

  if (schema.kind === 'multi_choice') {
    const options = getChoiceOptions(schema, catalog, framework)
    const selected = Array.isArray(value) ? (value as string[]) : []
    const toggle = (id: string) => {
      if (selected.includes(id)) {
        const next = selected.filter((x) => x !== id)
        onChange(next.length > 0 ? next : ['auto'])
      } else {
        onChange([...selected.filter((x) => x !== 'auto' || id === 'auto'), id])
      }
    }
    return (
      <div className="space-y-1" title={schema.help}>
        <label className="block text-[11px] font-medium text-slate-400 capitalize">{label}</label>
        <div className="flex flex-wrap gap-1.5">
          {options.map((opt) => {
            const active = selected.includes(opt.id)
            return (
              <button
                key={opt.id}
                type="button"
                disabled={!opt.supported}
                onClick={() => toggle(opt.id)}
                className={`rounded-md border px-2 py-0.5 text-[11px] transition ${
                  active
                    ? 'border-sky-500 bg-sky-500/20 text-sky-200'
                    : 'border-slate-700 bg-slate-900 text-slate-400 hover:border-slate-500'
                } disabled:opacity-40`}
              >
                {opt.label}
              </button>
            )
          })}
        </div>
      </div>
    )
  }

  if (schema.kind === 'int' || schema.kind === 'float') {
    const step = schema.step ?? (schema.kind === 'int' ? 1 : 0.001)
    return (
      <div className="space-y-1" title={schema.help}>
        <label className="block text-[11px] font-medium text-slate-400 capitalize">{label}</label>
        <input
          type="number"
          min={schema.min}
          max={schema.max}
          step={step}
          value={value === undefined || value === null ? '' : String(value)}
          onChange={(e) => {
            const raw = e.target.value
            if (raw === '') return
            const num = schema.kind === 'int' ? parseInt(raw, 10) : parseFloat(raw)
            if (!Number.isNaN(num)) onChange(num)
          }}
          className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-100 font-mono outline-none focus:border-sky-500"
        />
      </div>
    )
  }

  if (schema.kind === 'int_auto') {
    const isAuto = value === 'auto' || value === undefined || value === null
    return (
      <div className="space-y-1" title={schema.help}>
        <div className="flex items-center justify-between">
          <label className="text-[11px] font-medium text-slate-400 capitalize">{label}</label>
          <button
            type="button"
            onClick={() => onChange(isAuto ? (schema.min ?? 16) : 'auto')}
            className={`text-[10px] px-1.5 py-0.5 rounded border ${
              isAuto
                ? 'border-sky-500/60 bg-sky-500/20 text-sky-300'
                : 'border-slate-700 text-slate-400 hover:text-slate-200'
            }`}
          >
            {isAuto ? 'auto' : 'manual'}
          </button>
        </div>
        {!isAuto && (
          <input
            type="number"
            min={schema.min ?? 1}
            max={schema.max}
            value={String(value)}
            onChange={(e) => {
              const num = parseInt(e.target.value, 10)
              if (!Number.isNaN(num)) onChange(num)
            }}
            className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-100 font-mono outline-none focus:border-sky-500"
          />
        )}
      </div>
    )
  }

  if (schema.kind === 'int_tuple') {
    const arr = Array.isArray(value) ? value.map(Number) : (schema.default as number[])
    const len = schema.len ?? 2
    return (
      <div className="space-y-1" title={schema.help}>
        <label className="block text-[11px] font-medium text-slate-400 capitalize">{label}</label>
        <div className="grid grid-cols-2 gap-1.5">
          {Array.from({ length: len }).map((_, idx) => (
            <input
              key={idx}
              type="number"
              min={schema.min ?? 1}
              max={schema.max}
              value={arr[idx] ?? 1}
              onChange={(e) => {
                const num = parseInt(e.target.value, 10)
                if (Number.isNaN(num)) return
                const next = [...arr]
                next[idx] = num
                onChange(next)
              }}
              className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-slate-100 font-mono outline-none focus:border-sky-500"
            />
          ))}
        </div>
      </div>
    )
  }

  if (schema.kind === 'int_list') {
    const text = Array.isArray(value) ? value.join(', ') : ''
    return (
      <div className="space-y-1" title={schema.help}>
        <label className="block text-[11px] font-medium text-slate-400 capitalize">{label}</label>
        <input
          type="text"
          defaultValue={text}
          key={text}
          placeholder="e.g. 28, 28, 1"
          onBlur={(e) => {
            const parts = e.target.value
              .split(',')
              .map((s) => parseInt(s.trim(), 10))
              .filter((n) => !Number.isNaN(n))
            if (parts.length > 0) onChange(parts)
          }}
          className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-100 font-mono outline-none focus:border-sky-500"
        />
      </div>
    )
  }

  return (
    <div className="space-y-1" title={schema.help}>
      <label className="block text-[11px] font-medium text-slate-400 capitalize">{label}</label>
      <input
        type="text"
        value={String(value ?? '')}
        onChange={(e) => onChange(e.target.value)}
        className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-100 outline-none focus:border-sky-500"
      />
    </div>
  )
}
