import { useId, useState } from 'react'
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

function NumberInput({
  id,
  value,
  kind,
  min,
  max,
  step,
  onCommit,
  className,
}: {
  id: string
  value: unknown
  kind: 'int' | 'float'
  min?: number
  max?: number
  step?: number
  onCommit: (num: number) => void
  className: string
}) {
  const externalText = value === undefined || value === null ? '' : String(value)
  const [draft, setDraft] = useState<string | null>(null)
  const shown = draft ?? externalText

  const parse = (raw: string): number | null => {
    if (raw.trim() === '') return null
    const num = kind === 'int' ? parseInt(raw, 10) : parseFloat(raw)
    return Number.isFinite(num) ? num : null
  }

  return (
    <input
      id={id}
      type="number"
      min={min}
      max={max}
      step={step}
      value={shown}
      onChange={(e) => {
        const raw = e.target.value
        setDraft(raw)
        const num = parse(raw)
        if (num !== null) onCommit(num)
      }}
      onBlur={() => {
        setDraft(null)
      }}
      className={className}
    />
  )
}

function IntListInput({
  id,
  value,
  onCommit,
}: {
  id: string
  value: unknown
  onCommit: (nums: number[]) => void
}) {
  const externalText = Array.isArray(value) ? value.join(', ') : ''
  const [draft, setDraft] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const shown = draft ?? externalText

  const commit = (raw: string) => {
    const tokens = raw
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean)
    if (tokens.length === 0) {
      setError('Enter one or more comma-separated integers.')
      return
    }
    const nums: number[] = []
    for (const t of tokens) {
      if (!/^-?\d+$/.test(t)) {
        setError(`Invalid integer: "${t}"`)
        return
      }
      nums.push(parseInt(t, 10))
    }
    setError(null)
    onCommit(nums)
    setDraft(null)
  }

  return (
    <>
      <input
        id={id}
        type="text"
        value={shown}
        placeholder="e.g. 28, 28, 1"
        onChange={(e) => {
          setDraft(e.target.value)
          setError(null)
        }}
        onBlur={(e) => commit(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Enter') {
            commit((e.target as HTMLInputElement).value)
          }
        }}
        className={`w-full rounded-lg border bg-slate-900 px-2.5 py-1.5 text-xs text-slate-100 font-mono outline-none ${
          error ? 'border-rose-500' : 'border-slate-700 focus:border-sky-500'
        }`}
      />
      {error && <div className="text-[10px] text-rose-400">{error}</div>}
    </>
  )
}

export function ParamField({ schema, value, onChange, catalog, framework }: ParamFieldProps) {
  const fieldId = useId()
  const label = schema.name.replace(/_/g, ' ')

  if (schema.kind === 'bool') {
    return (
      <label
        htmlFor={fieldId}
        className="flex items-center justify-between gap-2 py-1 text-xs cursor-pointer"
        title={schema.help}
      >
        <span className="text-slate-300 capitalize">{label}</span>
        <input
          id={fieldId}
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
        <label htmlFor={fieldId} className="block text-[11px] font-medium text-slate-400 capitalize">
          {label}
        </label>
        <select
          id={fieldId}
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
        <span className="block text-[11px] font-medium text-slate-400 capitalize">{label}</span>
        <div className="flex flex-wrap gap-1.5">
          {options.map((opt) => {
            const active = selected.includes(opt.id)
            return (
              <button
                key={opt.id}
                type="button"
                disabled={!opt.supported}
                aria-pressed={active}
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
        <label htmlFor={fieldId} className="block text-[11px] font-medium text-slate-400 capitalize">
          {label}
        </label>
        <NumberInput
          id={fieldId}
          value={value}
          kind={schema.kind}
          min={schema.min}
          max={schema.max}
          step={step}
          onCommit={onChange}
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
          <label htmlFor={fieldId} className="text-[11px] font-medium text-slate-400 capitalize">
            {label}
          </label>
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
          <NumberInput
            id={fieldId}
            value={value}
            kind="int"
            min={schema.min ?? 1}
            max={schema.max}
            onCommit={onChange}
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
        <label htmlFor={`${fieldId}-0`} className="block text-[11px] font-medium text-slate-400 capitalize">
          {label}
        </label>
        <div className="grid grid-cols-2 gap-1.5">
          {Array.from({ length: len }).map((_, idx) => (
            <NumberInput
              key={idx}
              id={`${fieldId}-${idx}`}
              value={arr[idx] ?? 1}
              kind="int"
              min={schema.min ?? 1}
              max={schema.max}
              onCommit={(num) => {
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
    return (
      <div className="space-y-1" title={schema.help}>
        <label htmlFor={fieldId} className="block text-[11px] font-medium text-slate-400 capitalize">
          {label}
        </label>
        <IntListInput id={fieldId} value={value} onCommit={onChange} />
      </div>
    )
  }

  return (
    <div className="space-y-1" title={schema.help}>
      <label htmlFor={fieldId} className="block text-[11px] font-medium text-slate-400 capitalize">
        {label}
      </label>
      <input
        id={fieldId}
        type="text"
        value={String(value ?? '')}
        onChange={(e) => onChange(e.target.value)}
        className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-100 outline-none focus:border-sky-500"
      />
    </div>
  )
}
