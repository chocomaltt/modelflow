import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { api, saveSettings, subscribeJob } from './api'
import { makeDefaultGraph, validateProjectGraph } from './graphAdapter'
import { handleJobEvent, useStore } from './store'
import { SettingsModal } from './components/SettingsModal'
import { TrainingDrawer } from './components/TrainingDrawer'
import { DatasetPanel } from './components/DatasetPanel'
import { ParamField } from './components/ParamField'
import type { DatasetInfo, JobDetails, JobEvent } from './types'

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe('validateProjectGraph', () => {
  it('accepts valid graph and rejects malformed graphs', () => {
    const valid = validateProjectGraph(makeDefaultGraph())
    expect(valid.ok).toBe(true)

    expect(validateProjectGraph({ nodes: [] }).ok).toBe(false)
    expect(
      validateProjectGraph({
        nodes: [
          { id: 'a', type: 'Dataset', position: { x: 0, y: 0 }, params: {} },
          { id: 'a', type: 'Output', position: { x: 1, y: 1 }, params: {} },
        ],
        edges: [],
      }).ok,
    ).toBe(false)
    expect(
      validateProjectGraph({
        nodes: [{ id: 'a', type: 'Dataset', position: { x: 0, y: 0 }, params: {} }],
        edges: [{ id: 'e1', source: 'a', target: 'missing' }],
      }).ok,
    ).toBe(false)
    expect(
      validateProjectGraph({
        nodes: [{ id: 'a', type: 'Dataset', position: { x: 'bad', y: 0 }, params: {} }],
        edges: [],
      }).ok,
    ).toBe(false)
  })
})

describe('api CSRF header, ValidationResult formatting, and WS close codes', () => {
  it('sends X-ModelFlow-CSRF: 1 on mutating requests and omits it on GET', async () => {
    const fetchMock = vi.fn().mockImplementation(() =>
      Promise.resolve(new Response(JSON.stringify({}), { status: 200 })),
    )
    vi.stubGlobal('fetch', fetchMock)

    await api.listDatasets()
    const getHeaders = fetchMock.mock.calls[0][1].headers as Record<string, string>
    expect(getHeaders['X-ModelFlow-CSRF']).toBeUndefined()

    await api.deleteDataset('ds1')
    const delHeaders = fetchMock.mock.calls[1][1].headers as Record<string, string>
    expect(delHeaders['X-ModelFlow-CSRF']).toBe('1')

    await api.createJob(makeDefaultGraph())
    const postHeaders = fetchMock.mock.calls[2][1].headers as Record<string, string>
    expect(postHeaders['X-ModelFlow-CSRF']).toBe('1')
  })

  it('scopes Kaggle and Gemini API key headers strictly to their respective endpoints', async () => {
    saveSettings({ kaggleUsername: 'kuser', kaggleKey: 'ksecret', geminiKey: 'gsecret' })
    const fetchMock = vi.fn().mockImplementation(() =>
      Promise.resolve(new Response(JSON.stringify({}), { status: 200 })),
    )
    vi.stubGlobal('fetch', fetchMock)

    await api.health()
    const healthHeaders = fetchMock.mock.calls[0][1].headers as Record<string, string>
    expect(healthHeaders['X-Kaggle-Username']).toBeUndefined()
    expect(healthHeaders['X-Kaggle-Key']).toBeUndefined()
    expect(healthHeaders['X-Gemini-Key']).toBeUndefined()

    await api.createJob(makeDefaultGraph())
    const jobHeaders = fetchMock.mock.calls[1][1].headers as Record<string, string>
    expect(jobHeaders['X-Kaggle-Username']).toBeUndefined()
    expect(jobHeaders['X-Kaggle-Key']).toBeUndefined()
    expect(jobHeaders['X-Gemini-Key']).toBeUndefined()

    await api.loadKaggle('owner/dataset')
    const kaggleHeaders = fetchMock.mock.calls[2][1].headers as Record<string, string>
    expect(kaggleHeaders['X-Kaggle-Username']).toBe('kuser')
    expect(kaggleHeaders['X-Kaggle-Key']).toBe('ksecret')
    expect(kaggleHeaders['X-Gemini-Key']).toBeUndefined()

    await api.suggestLlm(makeDefaultGraph())
    const llmHeaders = fetchMock.mock.calls[3][1].headers as Record<string, string>
    expect(llmHeaders['X-Gemini-Key']).toBe('gsecret')
    expect(llmHeaders['X-Kaggle-Username']).toBeUndefined()
    expect(llmHeaders['X-Kaggle-Key']).toBeUndefined()

    saveSettings({ kaggleUsername: '', kaggleKey: '', geminiKey: '' })
  })

  it('formats ValidationResult detail cleanly instead of raw JSON', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          detail: {
            valid: false,
            global_errors: ['Objective mismatch'],
            nodes: { n3: { errors: ['Output units invalid'] } },
          },
        }),
        { status: 400 },
      ),
    )
    vi.stubGlobal('fetch', fetchMock)

    await expect(api.createJob(makeDefaultGraph())).rejects.toThrow(
      'Objective mismatch · n3: Output units invalid',
    )
  })

  it('does not retry WebSocket on 4403 or 4404 close codes', () => {
    vi.useFakeTimers()
    let instances = 0
    const created: { onclose: ((ev: { code: number }) => void) | null; close: () => void }[] = []

    class FakeWS {
      onopen: (() => void) | null = null
      onmessage: ((ev: { data: string }) => void) | null = null
      onclose: ((ev: { code: number }) => void) | null = null
      onerror: (() => void) | null = null
      constructor() {
        instances += 1
        created.push(this)
      }
      close() {}
    }
    vi.stubGlobal('WebSocket', FakeWS)

    const onClose = vi.fn()
    subscribeJob('job_1', () => {}, onClose)
    expect(instances).toBe(1)

    created[0].onclose?.({ code: 4403 })
    vi.advanceTimersByTime(10000)
    expect(instances).toBe(1)
    expect(onClose).toHaveBeenCalledWith(4403)

    subscribeJob('job_2', () => {}, onClose)
    expect(instances).toBe(2)
    created[1].onclose?.({ code: 4404 })
    vi.advanceTimersByTime(10000)
    expect(instances).toBe(2)
    expect(onClose).toHaveBeenCalledWith(4404)
    vi.useRealTimers()
  })
})

describe('store handleJobEvent export scope & stale job guard', () => {
  it('ignores scope="export" errors for parent job status and clears pendingExports on export event', () => {
    useStore.setState({
      activeJobId: 'job_a',
      jobStatus: 'done',
      jobError: null,
      jobLogs: [],
      jobExports: [],
      pendingExports: ['onnx::dynamic_int8'],
      toasts: [],
    })

    const errEv: JobEvent = {
      type: 'error',
      scope: 'export',
      message: 'Export worker exited with code 1',
    }
    handleJobEvent('job_a', errEv, useStore.getState, useStore.setState)
    expect(useStore.getState().jobStatus).toBe('done')
    expect(useStore.getState().jobError).toBeNull()

    const expEv: JobEvent = {
      type: 'export',
      result: {
        format: 'onnx',
        quantization: 'dynamic_int8',
        file: 'model.onnx',
        size_bytes: 0,
        baseline_size_bytes: 100,
        metric_name: null,
        metric_value: null,
        baseline_metric_value: null,
        warnings: [],
        error: 'Export worker exited with code 1',
      },
    }
    handleJobEvent('job_a', expEv, useStore.getState, useStore.setState)
    expect(useStore.getState().pendingExports).toEqual([])
    expect(useStore.getState().jobExports[0].error).toBe('Export worker exited with code 1')
  })

  it('ignores events and stale getJob results for non-active jobs', async () => {
    let resolveOld!: (v: JobDetails) => void
    vi.spyOn(api, 'getJob').mockImplementation(
      () => new Promise<JobDetails>((res) => { resolveOld = res }),
    )

    useStore.setState({
      activeJobId: 'job_old',
      jobStatus: 'running',
      jobMetrics: null,
    })

    handleJobEvent('job_old', { type: 'done' }, useStore.getState, useStore.setState)
    useStore.setState({ activeJobId: 'job_new', jobStatus: 'running', jobMetrics: { accuracy: 0.9 } })

    resolveOld({
      id: 'job_old',
      status: 'done',
      framework: 'tensorflow',
      created_at: '',
      exports: [],
      eval: { metrics: { accuracy: 0.1 }, confusion_matrix: null },
      code: { train_py: null, model_def_py: null },
    })
    await Promise.resolve()
    await Promise.resolve()

    expect(useStore.getState().jobStatus).toBe('running')
    expect(useStore.getState().jobMetrics).toEqual({ accuracy: 0.9 })
  })
})

describe('UI component regression tests', () => {
  it('TrainingDrawer renders null/non-finite metrics safely without crashing', () => {
    useStore.setState({
      drawerOpen: true,
      drawerTab: 'exports',
      activeJobId: 'job_1',
      jobStatus: 'done',
      jobFramework: 'tensorflow',
      jobMetrics: { accuracy: 0.91234, loss: null },
      jobExports: [
        {
          format: 'keras',
          quantization: 'none',
          file: 'model.keras',
          size_bytes: 1024,
          baseline_size_bytes: 1024,
          metric_name: 'accuracy',
          metric_value: null,
          baseline_metric_value: 0.9,
          warnings: [],
          error: null,
        },
      ],
      pendingExports: [],
    })

    render(<TrainingDrawer />)
    expect(screen.getByText(/accuracy: 0\.9123 · loss: —/)).toBeTruthy()
    expect(screen.getByText('model.keras')).toBeTruthy()
  })

  it('SettingsModal resets discarded drafts on Cancel and reopen', () => {
    useStore.setState({
      settingsOpen: true,
      settings: { kaggleUsername: 'orig', kaggleKey: '', geminiKey: '' },
    })

    const { rerender } = render(<SettingsModal />)
    const input = screen.getByLabelText('Kaggle Username') as HTMLInputElement
    fireEvent.change(input, { target: { value: 'leaked_draft' } })
    expect(input.value).toBe('leaked_draft')

    fireEvent.click(screen.getByText('Cancel'))
    act(() => {
      useStore.setState({ settingsOpen: true })
    })
    rerender(<SettingsModal />)

    expect((screen.getByLabelText('Kaggle Username') as HTMLInputElement).value).toBe('orig')
  })

  it('DatasetPanel updates columns and preview on read-only selected_csv switch and shows truncation warnings', async () => {
    const baseDs: DatasetInfo = {
      id: 'ds_multi',
      name: 'MultiCSV',
      source: 'upload',
      created_at: '2026-01-01',
      prepared: false,
      profile: {
        kind: 'tabular',
        n_rows: 100,
        csv_files: ['a.csv', 'b.csv'],
        selected_csv: 'a.csv',
        columns: [{ name: 'col_a', dtype: 'float64', missing: 0, unique: 10, mean_len: 0 }],
        suggested_target: 'col_a',
        truncated: true,
        warnings: ['Truncated to 200000 rows.'],
      },
    }

    useStore.setState({ datasets: [baseDs], builtins: [] })

    vi.spyOn(api, 'getDataset').mockResolvedValue({
      ...baseDs,
      profile: {
        ...baseDs.profile!,
        selected_csv: 'b.csv',
        columns: [{ name: 'col_b', dtype: 'int64', missing: 0, unique: 3, mean_len: 0 }],
        suggested_target: 'col_b',
      },
    })

    const previewSpy = vi.spyOn(api, 'previewDataset').mockImplementation(async (_id, csv) => ({
      kind: 'tabular',
      columns: [csv === 'b.csv' ? 'preview_b' : 'preview_a'],
      rows: [{ [csv === 'b.csv' ? 'preview_b' : 'preview_a']: csv === 'b.csv' ? 'val_b' : 'val_a' }],
    }))

    render(<DatasetPanel nodeId="n1" datasetId="ds_multi" />)

    expect(screen.getByText(/Truncated to 200000 rows/)).toBeTruthy()
    await waitFor(() => expect(screen.getByText('val_a')).toBeTruthy())

    fireEvent.change(screen.getByLabelText(/CSV File/i), { target: { value: 'b.csv' } })

    await waitFor(() => expect(screen.getByText(/col_b/)).toBeTruthy())
    await waitFor(() => expect(screen.getByText('val_b')).toBeTruthy())
    expect(previewSpy).toHaveBeenCalledWith('ds_multi', 'b.csv')
  })

  it('ParamField shows inline validation error for invalid int_list entries', () => {
    const onChange = vi.fn()
    render(
      <ParamField
        schema={{ name: 'target_shape', kind: 'int_list', default: [28, 28, 1] }}
        value={[28, 28, 1]}
        onChange={onChange}
        catalog={null}
        framework="tensorflow"
      />,
    )

    const input = screen.getByLabelText('target shape') as HTMLInputElement
    fireEvent.change(input, { target: { value: '28, abc' } })
    fireEvent.blur(input)

    expect(screen.getByText(/Invalid integer: "abc"/)).toBeTruthy()
    expect(onChange).not.toHaveBeenCalled()
  })
})
