import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { api, buildPrepareConfig, formatErrorDetail, saveSettings, subscribeJob } from './api'
import {
  filterDeletableElements,
  makeDefaultGraph,
  toFlowEdges,
  toFlowNodes,
  validateProjectGraph,
} from './graphAdapter'
import { handleJobEvent, useStore } from './store'
import { Canvas } from './components/Canvas'
import { SettingsModal } from './components/SettingsModal'
import { TrainingDrawer } from './components/TrainingDrawer'
import { DatasetPanel } from './components/DatasetPanel'
import { ParamField } from './components/ParamField'
import type { DatasetInfo, JobDetails, JobEvent, ValidationResult } from './types'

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

  it('formats FastAPI 422 Pydantic validation error arrays into clean loc: msg strings', async () => {
    expect(
      formatErrorDetail([
        {
          type: 'value_error',
          loc: ['body', 'val_split'],
          msg: 'val_split must be between 0.05 and 0.5.',
        },
        {
          type: 'int_type',
          loc: ['body', 'image_size', 0],
          msg: 'Input should be a valid integer',
        },
        {
          type: 'missing',
          loc: ['body'],
          msg: 'Field required',
        },
      ]),
    ).toBe(
      'val_split: val_split must be between 0.05 and 0.5. · image_size.0: Input should be a valid integer · body: Field required',
    )

    const fetchMock = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          detail: [
            { loc: ['body', 'vocab_size'], msg: 'Input should be greater than or equal to 2' },
            { loc: ['body', 'unknown_key'], msg: 'Extra inputs are not permitted' },
          ],
        }),
        { status: 422, statusText: 'Unprocessable Entity' },
      ),
    )
    vi.stubGlobal('fetch', fetchMock)

    await expect(api.prepareDataset('ds1', { val_split: 0.2, task: 'auto' })).rejects.toThrow(
      'vocab_size: Input should be greater than or equal to 2 · unknown_key: Extra inputs are not permitted',
    )
  })

  it('does not retry WebSocket on 1000, 4403, or 4404 close codes', () => {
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

    subscribeJob('job_3', () => {}, onClose)
    expect(instances).toBe(3)
    created[2].onclose?.({ code: 1000 })
    vi.advanceTimersByTime(10000)
    expect(instances).toBe(3)
    expect(onClose).toHaveBeenCalledWith(1000)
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

describe('Slice 1C: singleton node delete protection', () => {
  it('marks Dataset, Output, and Trainer as non-deletable and preserves their edges in filterDeletableElements', () => {
    const graph = makeDefaultGraph()
    const withBranch = {
      ...graph,
      nodes: [
        ...graph.nodes,
        { id: 'n5', type: 'Dropout', position: { x: 260, y: 140 }, params: { rate: 0.2 } },
      ],
      edges: [
        ...graph.edges,
        { id: 'e4', source: 'n2', target: 'n5' },
      ],
    }

    const flowNodes = toFlowNodes(withBranch)
    const flowEdges = toFlowEdges(withBranch)

    expect(flowNodes.find((n) => n.id === 'n1')?.deletable).toBe(false)
    expect(flowNodes.find((n) => n.id === 'n2')?.deletable).toBe(true)
    expect(flowNodes.find((n) => n.id === 'n3')?.deletable).toBe(false)
    expect(flowNodes.find((n) => n.id === 'n4')?.deletable).toBe(false)
    expect(flowNodes.find((n) => n.id === 'n5')?.deletable).toBe(true)

    // Case 1: Single singleton selected (even when its connected edge is included by box-select)
    const nodesWithDatasetSelected = flowNodes.map((n) => ({ ...n, selected: n.id === 'n1' }))
    const res1 = filterDeletableElements(
      [nodesWithDatasetSelected[0]],
      [flowEdges[0]],
      nodesWithDatasetSelected,
    )
    expect(res1.nodes).toEqual([])
    expect(res1.edges).toEqual([])
    expect(res1.blockedSingletons.map((n) => n.id)).toEqual(['n1'])

    // Case 2: Multi-select singleton (Dataset + Output + Trainer) alongside non-singleton Dropout (n5)
    const multiSelected = flowNodes.map((n) => ({
      ...n,
      selected: n.id === 'n1' || n.id === 'n3' || n.id === 'n4' || n.id === 'n5',
    }))
    const n5 = multiSelected.find((n) => n.id === 'n5')!
    const res2 = filterDeletableElements([n5], flowEdges, multiSelected)
    expect(res2.nodes.map((n) => n.id)).toEqual(['n5'])
    // e1 (n1->n2), e2 (n2->n3), e3 (n3->n4) touch protected singletons and no deleted node -> all survive!
    // Only e4 (n2->n5) is deleted with n5.
    expect(res2.edges.map((e) => e.id)).toEqual(['e4'])
    expect(res2.blockedSingletons.map((n) => n.id)).toEqual(['n1', 'n3', 'n4'])

    // Case 3: Deleting an explicitly selected edge without any selected singleton still works
    const res3 = filterDeletableElements([], [flowEdges[0]], flowNodes)
    expect(res3.nodes).toEqual([])
    expect(res3.edges.map((e) => e.id)).toEqual(['e1'])
    expect(res3.blockedSingletons).toEqual([])
  })

  it('Canvas keyboard Delete/Backspace keeps singleton nodes and all their connected edges intact', async () => {
    class MockResizeObserver {
      observe() {}
      unobserve() {}
      disconnect() {}
    }
    vi.stubGlobal('ResizeObserver', MockResizeObserver)
    vi.spyOn(api, 'suggestNext').mockResolvedValue([])

    const graph = makeDefaultGraph()
    useStore.setState({
      graph,
      selectedNodeId: 'n1',
      toasts: [],
      catalog: null,
      validation: null,
      drawerOpen: false,
    })

    render(<Canvas />)

    await act(async () => {
      fireEvent.keyDown(document, { key: 'Delete', code: 'Delete' })
    })
    await waitFor(() =>
      expect(
        useStore.getState().toasts.some((t) => t.kind === 'warning' && t.text.includes('Dataset')),
      ).toBe(true),
    )
    await act(async () => {
      fireEvent.keyUp(document, { key: 'Delete', code: 'Delete' })
    })

    expect(useStore.getState().graph.nodes.map((n) => n.id)).toEqual(['n1', 'n2', 'n3', 'n4'])
    expect(useStore.getState().graph.edges.map((e) => e.id)).toEqual(['e1', 'e2', 'e3'])

    // Also confirm Output node (n3) and its edges (e2, e3) survive Backspace
    useStore.setState({ toasts: [] })
    act(() => {
      useStore.getState().selectNode('n3')
    })
    await act(async () => {
      fireEvent.keyDown(document, { key: 'Backspace', code: 'Backspace' })
    })
    await waitFor(() =>
      expect(
        useStore.getState().toasts.some((t) => t.kind === 'warning' && t.text.includes('Output')),
      ).toBe(true),
    )
    await act(async () => {
      fireEvent.keyUp(document, { key: 'Backspace', code: 'Backspace' })
    })

    expect(useStore.getState().graph.nodes.map((n) => n.id)).toEqual(['n1', 'n2', 'n3', 'n4'])
    expect(useStore.getState().graph.edges.map((e) => e.id)).toEqual(['e1', 'e2', 'e3'])

    // Confirm Trainer node (n4) and its incoming edge (e3) survive Delete
    useStore.setState({ toasts: [] })
    act(() => {
      useStore.getState().selectNode('n4')
    })
    await act(async () => {
      fireEvent.keyDown(document, { key: 'Delete', code: 'Delete' })
    })
    await waitFor(() =>
      expect(
        useStore.getState().toasts.some((t) => t.kind === 'warning' && t.text.includes('Trainer')),
      ).toBe(true),
    )
    await act(async () => {
      fireEvent.keyUp(document, { key: 'Delete', code: 'Delete' })
    })

    expect(useStore.getState().graph.nodes.map((n) => n.id)).toEqual(['n1', 'n2', 'n3', 'n4'])
    expect(useStore.getState().graph.edges.map((e) => e.id)).toEqual(['e1', 'e2', 'e3'])

    // Confirm non-singleton Dense node (n2) CAN still be deleted via keyboard Delete
    act(() => {
      useStore.getState().selectNode('n2')
    })
    await act(async () => {
      fireEvent.keyDown(document, { key: 'Delete', code: 'Delete' })
    })
    await waitFor(() =>
      expect(useStore.getState().graph.nodes.map((n) => n.id)).toEqual(['n1', 'n3', 'n4']),
    )
    await act(async () => {
      fireEvent.keyUp(document, { key: 'Delete', code: 'Delete' })
    })
    // e3 (n3 -> n4) stays intact while e1/e2 (incident to deleted n2) are removed
    expect(useStore.getState().graph.edges.map((e) => e.id)).toEqual(['e3'])
  })
})

describe('Slice 1C: WebSocket lifecycle, disconnect recovery, and validation race/error handling', () => {
  it('closes WebSocket on terminal status / done when pendingExports is empty and prevents getJob reverting terminal status', async () => {
    const sockets: {
      onmessage: ((ev: { data: string }) => void) | null
      onclose: ((ev: { code: number }) => void) | null
      close: ReturnType<typeof vi.fn>
    }[] = []

    class FakeWS {
      onopen: (() => void) | null = null
      onmessage: ((ev: { data: string }) => void) | null = null
      onclose: ((ev: { code: number }) => void) | null = null
      onerror: (() => void) | null = null
      close = vi.fn()
      constructor() {
        sockets.push(this)
      }
    }
    vi.stubGlobal('WebSocket', FakeWS)
    vi.spyOn(api, 'createJob').mockResolvedValue({
      job_id: 'job_done_1',
      status: 'running',
      framework: 'tensorflow',
    })
    vi.spyOn(api, 'getJob').mockResolvedValue({
      id: 'job_done_1',
      status: 'running', // Stale server response must NOT revert terminal 'done'
      framework: 'tensorflow',
      created_at: '',
      exports: [],
      code: { train_py: 'print(1)', model_def_py: 'pass' },
    })

    await useStore.getState().startTraining()
    expect(sockets).toHaveLength(1)

    // Receiving status='done' with empty pendingExports immediately closes the WS
    sockets[0].onmessage?.({ data: JSON.stringify({ type: 'status', status: 'done' }) })
    expect(useStore.getState().jobStatus).toBe('done')
    expect(sockets[0].close).toHaveBeenCalledTimes(1)

    // A late `done` event whose getJob returns stale 'running' must keep status='done'
    handleJobEvent('job_done_1', { type: 'done' }, useStore.getState, useStore.setState)
    await waitFor(() => expect(useStore.getState().jobCode.train_py).toBe('print(1)'))
    expect(useStore.getState().jobStatus).toBe('done')

    // Test status='failed' also closes WS when pendingExports is empty
    vi.spyOn(api, 'createJob').mockResolvedValueOnce({
      job_id: 'job_fail_1',
      status: 'running',
      framework: 'tensorflow',
    })
    await useStore.getState().startTraining()
    expect(sockets).toHaveLength(2)
    sockets[1].onmessage?.({
      data: JSON.stringify({ type: 'status', status: 'failed', message: 'OOM' }),
    })
    expect(useStore.getState().jobStatus).toBe('failed')
    expect(sockets[1].close).toHaveBeenCalledTimes(1)
  })

  it('surfaces api.getJob failure on done event via error toast instead of swallowing it', async () => {
    vi.spyOn(api, 'getJob').mockRejectedValue(new Error('500 Internal Server Error'))
    useStore.setState({
      activeJobId: 'job_err_get',
      jobStatus: 'running',
      pendingExports: [],
      toasts: [],
    })

    handleJobEvent('job_err_get', { type: 'done' }, useStore.getState, useStore.setState)
    await waitFor(() =>
      expect(
        useStore
          .getState()
          .toasts.some((t) => t.kind === 'error' && t.text.includes('500 Internal Server Error')),
      ).toBe(true),
    )
    expect(useStore.getState().jobStatus).toBe('done')
  })

  it('clears pendingExports, reconciles via getJob, and toasts on permanent WS disconnect', async () => {
    vi.useFakeTimers()
    const sockets: {
      onclose: ((ev: { code: number }) => void) | null
      close: ReturnType<typeof vi.fn>
    }[] = []

    class FakeWS {
      onopen: (() => void) | null = null
      onmessage: ((ev: { data: string }) => void) | null = null
      onclose: ((ev: { code: number }) => void) | null = null
      onerror: (() => void) | null = null
      close = vi.fn()
      constructor() {
        sockets.push(this)
      }
    }
    vi.stubGlobal('WebSocket', FakeWS)
    vi.spyOn(api, 'createJob').mockResolvedValue({
      job_id: 'job_disc_1',
      status: 'running',
      framework: 'pytorch',
    })
    const getJobSpy = vi.spyOn(api, 'getJob').mockResolvedValue({
      id: 'job_disc_1',
      status: 'done',
      framework: 'pytorch',
      created_at: '',
      exports: [
        {
          format: 'onnx',
          quantization: 'none',
          file: 'model.onnx',
          size_bytes: 512,
          baseline_size_bytes: 512,
          metric_name: 'accuracy',
          metric_value: 0.95,
          baseline_metric_value: 0.95,
          warnings: [],
          error: null,
        },
      ],
      code: { train_py: null, model_def_py: null },
    })

    useStore.setState({ toasts: [] })
    await useStore.getState().startTraining()
    useStore.setState({ pendingExports: ['onnx::none'] })

    // Simulate initial drop + 5 failed reconnect attempts => permanent disconnect
    for (let i = 0; i < 6; i++) {
      sockets[sockets.length - 1].onclose?.({ code: 1006 })
      if (i < 5) vi.advanceTimersByTime(5000)
    }

    vi.useRealTimers()
    await waitFor(() => expect(getJobSpy).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(useStore.getState().jobStatus).toBe('done'))

    expect(useStore.getState().pendingExports).toEqual([])
    expect(useStore.getState().jobExports).toHaveLength(1)
    expect(useStore.getState().jobExports[0].file).toBe('model.onnx')
    expect(
      useStore
        .getState()
        .toasts.some((t) => t.kind === 'warning' && t.text.toLowerCase().includes('disconnected')),
    ).toBe(true)
  })

  it('discards out-of-order runValidateAndSuggest responses and clears stale validation + toasts on error', async () => {
    let resolveFirst!: (v: ValidationResult) => void
    let resolveSecond!: (v: ValidationResult) => void
    const signals: (AbortSignal | undefined)[] = []

    const valSpy = vi.spyOn(api, 'validateGraph').mockImplementation((_g, signal) => {
      signals.push(signal)
      return new Promise<ValidationResult>((res) => {
        if (signals.length === 1) resolveFirst = res
        else resolveSecond = res
      })
    })
    vi.spyOn(api, 'suggest').mockResolvedValue([])

    const p1 = useStore.getState().runValidateAndSuggest()
    const p2 = useStore.getState().runValidateAndSuggest()

    expect(valSpy).toHaveBeenCalledTimes(2)
    expect(signals[0]?.aborted).toBe(true)
    expect(signals[1]?.aborted).toBe(false)

    const newerVal: ValidationResult = {
      valid: true,
      nodes: {},
      global_errors: [],
      total_params: 256,
      trainable_params: 256,
      topo_order: ['n1', 'n2', 'n3', 'n4'],
      resolved: {},
    }
    const staleVal: ValidationResult = {
      valid: false,
      nodes: {},
      global_errors: ['Stale error from older request'],
      total_params: 10,
      trainable_params: 10,
      topo_order: [],
      resolved: {},
    }

    // Newer response finishes first; older response finishes later and must be ignored
    resolveSecond(newerVal)
    await p2
    expect(useStore.getState().validation).toEqual(newerVal)

    resolveFirst(staleVal)
    await p1
    expect(useStore.getState().validation).toEqual(newerVal)
    expect(useStore.getState().validating).toBe(false)

    // Non-abort error must clear stale green validation and show an error toast
    useStore.setState({ toasts: [] })
    vi.spyOn(api, 'validateGraph').mockRejectedValueOnce(new Error('500 Backend down'))
    await useStore.getState().runValidateAndSuggest()

    expect(useStore.getState().validation).toBeNull()
    expect(useStore.getState().validating).toBe(false)
    expect(
      useStore
        .getState()
        .toasts.some((t) => t.kind === 'error' && t.text.includes('500 Backend down')),
    ).toBe(true)
  })
})

describe('Slice 1C: PrepareConfig payload builder & HF repo UI alignment', () => {
  it('builds strict PrepareConfig payloads matching Slice 1B bounds and allowed keys', () => {
    const imgCfg = buildPrepareConfig({
      kind: 'hf_image',
      valSplit: 0.9,
      task: 'auto',
      imgH: '4096',
      imgW: '0',
      grayscale: true,
      selectedCsv: 'ignored.csv',
      target: 'ignored',
    })
    expect(imgCfg).toEqual({
      val_split: 0.5,
      task: 'auto',
      image_size: [1024, 1],
      grayscale: true,
    })

    const textCfg = buildPrepareConfig({
      kind: 'text',
      valSplit: 0.01,
      task: 'binary',
      selectedCsv: ' reviews.csv ',
      target: ' label ',
      textColumn: ' text ',
      maxLen: '99999',
      vocabSize: '1',
    })
    expect(textCfg).toEqual({
      val_split: 0.05,
      task: 'binary',
      selected_csv: 'reviews.csv',
      target: 'label',
      text_column: 'text',
      max_len: 10000,
      vocab_size: 2,
    })

    const tabCfg = buildPrepareConfig({
      kind: 'tabular',
      valSplit: 0.2,
      task: 'regression',
      selectedCsv: '   ',
      target: 'price',
    })
    expect(tabCfg).toEqual({
      val_split: 0.2,
      task: 'regression',
      target: 'price',
    })
  })

  it('shows canonical owner/repo hint on DatasetPanel HF tab and submits valid PrepareConfig', async () => {
    const textDs: DatasetInfo = {
      id: 'ds_text',
      name: 'Reviews',
      source: 'upload',
      created_at: '2026-01-01',
      prepared: false,
      profile: {
        kind: 'text',
        n_rows: 50,
        csv_files: ['reviews.csv'],
        selected_csv: 'reviews.csv',
        columns: [
          { name: 'review', dtype: 'object', missing: 0, unique: 50, mean_len: 80 },
          { name: 'sentiment', dtype: 'object', missing: 0, unique: 2, mean_len: 3 },
        ],
        suggested_target: 'sentiment',
        suggested_text_col: 'review',
      },
    }
    useStore.setState({ datasets: [textDs], builtins: [] })
    vi.spyOn(api, 'previewDataset').mockResolvedValue({ kind: 'text', columns: [], rows: [] })
    vi.spyOn(api, 'listDatasets').mockResolvedValue([textDs])
    const prepareSpy = vi.spyOn(api, 'prepareDataset').mockResolvedValue({ ...textDs, prepared: true })

    render(<DatasetPanel nodeId="n1" datasetId="ds_text" />)

    fireEvent.click(screen.getByRole('button', { name: 'HF' }))
    expect(screen.getByPlaceholderText(/owner\/repo/i)).toBeTruthy()
    expect(screen.getByText(/Use canonical owner\/repo format/i)).toBeTruthy()

    // Enter vocab_size=1 (below Slice 1B minimum of 2) and click Prepare
    const vocabInput = screen.getByLabelText('Vocab Size') as HTMLInputElement
    fireEvent.change(vocabInput, { target: { value: '1' } })
    fireEvent.click(screen.getByRole('button', { name: 'Prepare Dataset' }))

    await waitFor(() => expect(prepareSpy).toHaveBeenCalledTimes(1))
    expect(prepareSpy).toHaveBeenCalledWith('ds_text', {
      val_split: 0.2,
      task: 'auto',
      selected_csv: 'reviews.csv',
      target: 'sentiment',
      text_column: 'review',
      max_len: 200,
      vocab_size: 2,
    })
  })
})
