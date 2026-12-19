import { useEffect, useRef, useState } from 'react'
import {
  Activity,
  Bot,
  Cpu,
  Lock,
  Repeat,
  Sliders,
  Upload,
} from 'lucide-react'
import CopilotTab from './components/CopilotTab'
import ModelPrivacyTab from './components/ModelPrivacyTab'
import OverviewTab from './components/OverviewTab'
import RecurringTab from './components/RecurringTab'
import WhatIfTab from './components/WhatIfTab'

const TABS = [
  { id: 'overview', label: 'Overview & Stress Radar', icon: Activity },
  { id: 'recurring', label: 'Recurring & Subscriptions', icon: Repeat },
  { id: 'whatif', label: 'What-If & Affordability', icon: Sliders },
  { id: 'copilot', label: 'NL Copilot & Ledger', icon: Bot },
  { id: 'lab', label: 'Privacy Shield & Model Lab', icon: Cpu },
]

export default function App() {
  const [personas, setPersonas] = useState([])
  const [personaId, setPersonaId] = useState('aarav')
  const [horizonDays, setHorizonDays] = useState(60)
  const [safetyThreshold, setSafetyThreshold] = useState(10000)
  const [activeTab, setActiveTab] = useState('overview')
  const [dashboard, setDashboard] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const fileInputRef = useRef(null)

  const fetchPersonas = async () => {
    const res = await fetch('/api/personas')
    const json = await res.json()
    setPersonas(json.personas || [])
  }

  const fetchDashboard = async (pid = personaId, h = horizonDays, floor = safetyThreshold) => {
    setLoading(true)
    setError('')
    try {
      const res = await fetch(
        `/api/dashboard/${pid}?horizon_days=${h}&safety_threshold=${floor}`,
      )
      if (!res.ok) throw new Error(await res.text())
      setDashboard(await res.json())
    } catch (err) {
      setError(err.message || 'Failed to load financial analysis')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchPersonas()
  }, [])

  useEffect(() => {
    fetchDashboard(personaId, horizonDays, safetyThreshold)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [personaId, horizonDays, safetyThreshold])

  const handleCsvUpload = async (e) => {
    const file = e.target.files?.[0]
    if (!file) return
    const form = new FormData()
    form.append('file', file)
    form.append('starting_balance', '50000')
    setLoading(true)
    setError('')
    try {
      const res = await fetch('/api/upload-csv', { method: 'POST', body: form })
      if (!res.ok) {
        const errBody = await res.json()
        throw new Error(errBody.detail || 'CSV upload failed')
      }
      const data = await res.json()
      await fetchPersonas()
      setPersonaId('custom')
      setDashboard(data)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
      e.target.value = ''
    }
  }

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Top Header */}
      <header className="sticky top-0 z-30 border-b border-slate-800/90 bg-slate-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-emerald-500 to-cyan-500 text-slate-950 shadow-lg shadow-emerald-500/20">
              <Activity className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-slate-100">
                  FinPulse AI
                </h1>
                <span className="flex items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[10px] font-medium text-emerald-300">
                  <Lock className="h-2.5 w-2.5" /> On-Device Private
                </span>
              </div>
              <p className="text-[11px] text-slate-400">
                Personal Financial Health, Cash-Flow & What-If Copilot
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            {/* Persona Selector */}
            <select
              value={personaId}
              onChange={(e) => setPersonaId(e.target.value)}
              className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-100 focus:border-cyan-500 focus:outline-none"
            >
              {personas.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name} — {p.role.split('(')[0].trim()}
                </option>
              ))}
            </select>

            {/* Horizon Selector */}
            <select
              value={horizonDays}
              onChange={(e) => setHorizonDays(Number(e.target.value))}
              className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-200"
            >
              <option value={30}>30d Forecast</option>
              <option value={60}>60d Forecast</option>
              <option value={90}>90d Forecast</option>
            </select>

            {/* Safety Floor */}
            <div className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1">
              <span className="text-[11px] text-slate-400">Floor ₹</span>
              <input
                type="number"
                step={2500}
                min={0}
                value={safetyThreshold}
                onChange={(e) => setSafetyThreshold(Number(e.target.value) || 0)}
                className="w-16 bg-transparent font-mono text-xs text-slate-100 focus:outline-none"
              />
            </div>

            {/* Custom CSV Upload */}
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv"
              onChange={handleCsvUpload}
              className="hidden"
            />
            <button
              onClick={() => fileInputRef.current?.click()}
              className="flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-3 py-1.5 text-xs font-medium text-cyan-300 transition hover:bg-cyan-500/20"
            >
              <Upload className="h-3.5 w-3.5" /> Upload CSV
            </button>
          </div>
        </div>

        {/* Navigation Tabs */}
        <div className="mx-auto flex max-w-7xl gap-1 overflow-x-auto px-4 sm:px-6">
          {TABS.map((tab) => {
            const Icon = tab.icon
            const active = activeTab === tab.id
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`flex items-center gap-2 whitespace-nowrap border-b-2 px-3.5 py-2.5 text-xs font-medium transition ${
                  active
                    ? 'border-emerald-400 text-emerald-300'
                    : 'border-transparent text-slate-400 hover:text-slate-200'
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {tab.label}
              </button>
            )
          })}
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {error && (
          <div className="mb-4 rounded-lg border border-rose-500/40 bg-rose-950/40 p-3 text-xs text-rose-200">
            {error}
          </div>
        )}

        {dashboard && (
          <div className="mb-5 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800/80 bg-slate-900/40 px-4 py-2.5 text-xs">
            <div>
              <span className="font-semibold text-slate-100">{dashboard.persona.name}</span>
              <span className="mx-2 text-slate-600">·</span>
              <span className="text-slate-400">{dashboard.persona.summary}</span>
            </div>
            <div className="font-mono text-[11px] text-slate-400">
              {dashboard.transaction_count} txns ({dashboard.date_range.start} →{' '}
              {dashboard.date_range.end})
            </div>
          </div>
        )}

        {loading && !dashboard ? (
          <div className="flex h-64 items-center justify-center text-sm text-slate-400">
            Running on-device PII scrub, ML categorization, & DL quantile forecast...
          </div>
        ) : dashboard ? (
          <>
            {activeTab === 'overview' && (
              <OverviewTab
                data={dashboard}
                onJumpToWhatIf={() => setActiveTab('whatif')}
              />
            )}
            {activeTab === 'recurring' && <RecurringTab recurring={dashboard.recurring} />}
            {activeTab === 'whatif' && (
              <WhatIfTab
                personaId={personaId}
                recurring={dashboard.recurring}
                horizonDays={horizonDays}
                safetyThreshold={safetyThreshold}
              />
            )}
            {activeTab === 'copilot' && (
              <CopilotTab personaId={personaId} transactions={dashboard.transactions} />
            )}
            {activeTab === 'lab' && <ModelPrivacyTab data={dashboard} />}
          </>
        ) : null}
      </main>
    </div>
  )
}
