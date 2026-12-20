import { useEffect } from 'react'
import { Canvas } from './components/Canvas'
import { Inspector } from './components/Inspector'
import { Palette } from './components/Palette'
import { SettingsModal } from './components/SettingsModal'
import { SuggestionsPanel } from './components/SuggestionsPanel'
import { ToastStack } from './components/ToastStack'
import { Toolbar } from './components/Toolbar'
import { TrainingDrawer } from './components/TrainingDrawer'
import { useStore } from './store'

export default function App() {
  const bootstrap = useStore((s) => s.bootstrap)

  useEffect(() => {
    bootstrap()
  }, [bootstrap])

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-slate-950 text-slate-100">
      <Toolbar />
      <div className="flex min-h-0 flex-1 overflow-hidden">
        <Palette />
        <main className="flex min-w-0 flex-1 flex-col overflow-hidden">
          <Canvas />
          <TrainingDrawer />
        </main>
        <SuggestionsPanel />
        <Inspector />
      </div>
      <SettingsModal />
      <ToastStack />
    </div>
  )
}
