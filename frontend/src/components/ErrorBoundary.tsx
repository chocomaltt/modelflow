import { Component, type ErrorInfo, type ReactNode } from 'react'

interface ErrorBoundaryProps {
  children: ReactNode
}

interface ErrorBoundaryState {
  error: Error | null
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error }
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('ModelFlow UI crash:', error, info)
  }

  handleResetProject = () => {
    try {
      localStorage.removeItem('modelflow_project_v1')
    } catch {
      // ignore storage errors
    }
    window.location.reload()
  }

  render() {
    if (!this.state.error) return this.props.children
    return (
      <div className="flex h-screen w-screen items-center justify-center bg-slate-950 p-6 text-slate-100">
        <div
          role="alert"
          className="w-full max-w-md space-y-4 rounded-2xl border border-rose-500/40 bg-slate-900 p-6 shadow-2xl"
        >
          <h1 className="text-base font-semibold text-rose-300">Something went wrong</h1>
          <p className="text-xs leading-relaxed text-slate-300">
            The studio hit an unexpected rendering error. You can reload the page or reset the saved local project if it is corrupted.
          </p>
          <pre className="max-h-32 overflow-auto rounded-lg border border-slate-800 bg-slate-950 p-2 text-[11px] font-mono text-rose-200">
            {this.state.error.message}
          </pre>
          <div className="flex justify-end gap-2">
            <button
              type="button"
              onClick={() => window.location.reload()}
              className="rounded-lg border border-slate-700 px-3 py-1.5 text-xs text-slate-200 hover:bg-slate-800"
            >
              Reload
            </button>
            <button
              type="button"
              onClick={this.handleResetProject}
              className="rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-rose-500"
            >
              Reset local project
            </button>
          </div>
        </div>
      </div>
    )
  }
}
