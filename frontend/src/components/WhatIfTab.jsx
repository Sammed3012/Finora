import { useEffect, useState } from 'react'
import { CheckCircle2, HelpCircle, Play, RotateCcw, ShieldAlert, Sliders } from 'lucide-react'
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { formatINR, formatINRCompact } from '../utils/format'

const ADJUSTABLE_CATEGORIES = [
  'Dining & Food',
  'Shopping & Lifestyle',
  'Groceries',
  'Transport & Fuel',
]

export default function WhatIfTab({ personaId, recurring, horizonDays, safetyThreshold }) {
  const [cancelMerchants, setCancelMerchants] = useState([])
  const [catAdjustments, setCatAdjustments] = useState({
    'Dining & Food': -25,
    'Shopping & Lifestyle': 0,
    Groceries: 0,
    'Transport & Fuel': 0,
  })
  const [incomePct, setIncomePct] = useState(0)
  const [oneTimeAmt, setOneTimeAmt] = useState(0)
  const [newEmi, setNewEmi] = useState(0)
  const [simResult, setSimResult] = useState(null)
  const [loadingSim, setLoadingSim] = useState(false)

  // USP 3 Affordability state
  const [affordName, setAffordName] = useState('New Smartphone')
  const [affordAmt, setAffordAmt] = useState(38000)
  const [affordIsEmi, setAffordIsEmi] = useState(false)
  const [affordResult, setAffordResult] = useState(null)
  const [loadingAfford, setLoadingAfford] = useState(false)

  const runSimulation = async () => {
    setLoadingSim(true)
    try {
      const res = await fetch('/api/what-if', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          persona_id: personaId,
          horizon_days: horizonDays,
          cancel_merchants: cancelMerchants,
          category_adjustments: catAdjustments,
          income_change_pct: Number(incomePct),
          one_time_expense_amount: Number(oneTimeAmt),
          one_time_expense_day: 12,
          new_monthly_emi: Number(newEmi),
          safety_threshold: Number(safetyThreshold),
        }),
      })
      const json = await res.json()
      setSimResult(json)
    } finally {
      setLoadingSim(false)
    }
  }

  const runAffordability = async () => {
    setLoadingAfford(true)
    try {
      const res = await fetch('/api/affordability', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          persona_id: personaId,
          item_name: affordName || 'Purchase',
          amount: Number(affordAmt) || 1000,
          is_monthly_emi: affordIsEmi,
          target_day: 10,
          safety_threshold: Number(safetyThreshold),
        }),
      })
      setAffordResult(await res.json())
    } finally {
      setLoadingAfford(false)
    }
  }

  useEffect(() => {
    setCancelMerchants([])
    runSimulation()
    runAffordability()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [personaId, horizonDays, safetyThreshold])

  const toggleMerchant = (m) => {
    setCancelMerchants((prev) =>
      prev.includes(m) ? prev.filter((x) => x !== m) : [...prev, m],
    )
  }

  const resetControls = () => {
    setCancelMerchants([])
    setCatAdjustments({
      'Dining & Food': 0,
      'Shopping & Lifestyle': 0,
      Groceries: 0,
      'Transport & Fuel': 0,
    })
    setIncomePct(0)
    setOneTimeAmt(0)
    setNewEmi(0)
  }

  const subscriptions = recurring.recurring_items.filter(
    (r) => r.kind === 'Subscription' || r.kind === 'Essential Fixed',
  )

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Controls */}
        <div className="space-y-5 rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <Sliders className="h-4 w-4 text-cyan-400" />
              Counterfactual Levers
            </div>
            <button
              onClick={resetControls}
              className="flex items-center gap-1 text-xs text-slate-400 hover:text-slate-200"
            >
              <RotateCcw className="h-3.5 w-3.5" /> Reset
            </button>
          </div>

          {/* Cancel subscriptions */}
          <div>
            <p className="mb-2 text-xs font-medium text-slate-300">
              Cancel / Pause Recurring Commitments
            </p>
            <div className="flex flex-wrap gap-2">
              {subscriptions.slice(0, 6).map((s) => {
                const active = cancelMerchants.includes(s.merchant)
                return (
                  <button
                    key={s.merchant}
                    onClick={() => toggleMerchant(s.merchant)}
                    className={`rounded-lg border px-2.5 py-1 text-[11px] transition ${
                      active
                        ? 'border-emerald-500/60 bg-emerald-500/20 text-emerald-200 line-through'
                        : 'border-slate-700 bg-slate-950/60 text-slate-300 hover:border-slate-600'
                    }`}
                  >
                    {s.merchant} ({formatINR(s.latest_amount)})
                  </button>
                )
              })}
            </div>
          </div>

          {/* Category Sliders */}
          <div className="space-y-3">
            <p className="text-xs font-medium text-slate-300">Discretionary Spend Adjustments</p>
            {ADJUSTABLE_CATEGORIES.map((cat) => (
              <div key={cat}>
                <div className="flex justify-between text-[11px]">
                  <span className="text-slate-400">{cat}</span>
                  <span
                    className={`font-mono font-semibold ${
                      catAdjustments[cat] < 0
                        ? 'text-emerald-400'
                        : catAdjustments[cat] > 0
                        ? 'text-rose-400'
                        : 'text-slate-300'
                    }`}
                  >
                    {catAdjustments[cat] > 0 ? '+' : ''}
                    {catAdjustments[cat]}%
                  </span>
                </div>
                <input
                  type="range"
                  min={-60}
                  max={60}
                  step={5}
                  value={catAdjustments[cat]}
                  onChange={(e) =>
                    setCatAdjustments((prev) => ({ ...prev, [cat]: Number(e.target.value) }))
                  }
                  className="mt-1 w-full accent-cyan-400"
                />
              </div>
            ))}
          </div>

          {/* Income Shock & Major Outflows */}
          <div className="space-y-3 border-t border-slate-800 pt-3">
            <div>
              <div className="flex justify-between text-[11px]">
                <span className="text-slate-400">Income Change / Shock</span>
                <span className="font-mono font-semibold text-cyan-300">
                  {incomePct > 0 ? '+' : ''}
                  {incomePct}%
                </span>
              </div>
              <input
                type="range"
                min={-40}
                max={40}
                step={5}
                value={incomePct}
                onChange={(e) => setIncomePct(Number(e.target.value))}
                className="mt-1 w-full accent-emerald-400"
              />
            </div>

            <div className="grid grid-cols-2 gap-2.5">
              <div>
                <label className="text-[11px] text-slate-400">One-Time Spend (₹)</label>
                <input
                  type="number"
                  min={0}
                  step={1000}
                  value={oneTimeAmt}
                  onChange={(e) => setOneTimeAmt(Number(e.target.value))}
                  className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-slate-100"
                />
              </div>
              <div>
                <label className="text-[11px] text-slate-400">New Monthly EMI (₹)</label>
                <input
                  type="number"
                  min={0}
                  step={1000}
                  value={newEmi}
                  onChange={(e) => setNewEmi(Number(e.target.value))}
                  className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-slate-100"
                />
              </div>
            </div>
          </div>

          <button
            onClick={runSimulation}
            disabled={loadingSim}
            className="flex w-full items-center justify-center gap-2 rounded-lg bg-gradient-to-r from-emerald-500 to-cyan-500 px-4 py-2.5 text-xs font-semibold text-slate-950 transition hover:brightness-110 disabled:opacity-60"
          >
            <Play className="h-3.5 w-3.5 fill-current" />
            {loadingSim ? 'Running 300 Monte Carlo Paths...' : 'Run Counterfactual Simulation'}
          </button>
        </div>

        {/* Simulation Output Chart & Deltas */}
        <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-5 lg:col-span-2">
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              Baseline vs. What-If Cash-Flow Trajectory ({horizonDays} Days)
            </h2>
            <p className="text-xs text-slate-400">
              Real-time counterfactual re-simulation over your recurring schedule + DL quantile spend model
            </p>
          </div>

          {simResult && (
            <>
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
                  <span className="text-[11px] text-slate-400">Net Horizon Impact</span>
                  <p
                    className={`mt-1 font-mono text-lg font-bold ${
                      simResult.net_horizon_impact >= 0 ? 'text-emerald-400' : 'text-rose-400'
                    }`}
                  >
                    {simResult.net_horizon_impact >= 0 ? '+' : ''}
                    {formatINR(simResult.net_horizon_impact)}
                  </p>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
                  <span className="text-[11px] text-slate-400">Simulated End P50</span>
                  <p className="mt-1 font-mono text-lg font-bold text-slate-100">
                    {formatINR(simResult.simulated_end_balance)}
                  </p>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
                  <span className="text-[11px] text-slate-400">Stress Risk Shift</span>
                  <p className="mt-1 font-mono text-lg font-bold text-cyan-300">
                    {simResult.baseline_stress_pct}% → {simResult.simulated_stress_pct}%
                  </p>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
                  <span className="text-[11px] text-slate-400">Health Score Delta</span>
                  <p
                    className={`mt-1 font-mono text-lg font-bold ${
                      simResult.health_score_delta >= 0 ? 'text-emerald-400' : 'text-rose-400'
                    }`}
                  >
                    {simResult.health_score_delta >= 0 ? '+' : ''}
                    {simResult.health_score_delta} pts
                  </p>
                </div>
              </div>

              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart
                    data={simResult.comparison_series.map((d) => ({
                      ...d,
                      shortDate: d.date.slice(5),
                    }))}
                  >
                    <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                    <XAxis dataKey="shortDate" stroke="#64748b" tick={{ fontSize: 11 }} minTickGap={24} />
                    <YAxis stroke="#64748b" tick={{ fontSize: 11 }} tickFormatter={formatINRCompact} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0f172a',
                        borderColor: '#334155',
                        borderRadius: '0.5rem',
                        fontSize: '12px',
                      }}
                      formatter={(v) => formatINR(v)}
                    />
                    <ReferenceLine y={safetyThreshold} stroke="#f43f5e" strokeDasharray="4 4" />
                    <Line
                      type="monotone"
                      dataKey="baseline_p50"
                      name="Baseline P50"
                      stroke="#64748b"
                      strokeDasharray="5 5"
                      strokeWidth={2}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="simulated_p50"
                      name="Simulated P50"
                      stroke="#10b981"
                      strokeWidth={2.5}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="simulated_p10"
                      name="Simulated Worst-Case P10"
                      stroke="#06b6d4"
                      strokeWidth={1.5}
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </>
          )}
        </div>
      </div>

      {/* USP 3: Affordability & Life-Event Copilot */}
      <div className="rounded-xl border border-cyan-500/30 bg-gradient-to-br from-slate-900 to-slate-950 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <span className="rounded-full bg-cyan-500/20 px-2.5 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-cyan-300">
              USP 3 · Affordability & Life-Event Copilot
            </span>
            <h2 className="mt-1.5 text-base font-semibold text-slate-100">
              &ldquo;Can I Afford This?&rdquo; Instant Downside Stress Verdict
            </h2>
          </div>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 lg:col-span-6">
            <div>
              <label className="text-[11px] text-slate-400">Item / Goal</label>
              <input
                type="text"
                value={affordName}
                onChange={(e) => setAffordName(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100"
              />
            </div>
            <div>
              <label className="text-[11px] text-slate-400">Amount (₹)</label>
              <input
                type="number"
                min={500}
                step={1000}
                value={affordAmt}
                onChange={(e) => setAffordAmt(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-xs text-slate-100"
              />
            </div>
            <div className="flex flex-col justify-between">
              <label className="flex items-center gap-2 text-xs text-slate-300">
                <input
                  type="checkbox"
                  checked={affordIsEmi}
                  onChange={(e) => setAffordIsEmi(e.target.checked)}
                  className="rounded border-slate-700 bg-slate-950 accent-cyan-400"
                />
                Monthly EMI?
              </label>
              <button
                onClick={runAffordability}
                disabled={loadingAfford}
                className="mt-2 rounded-lg bg-cyan-500 px-3 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-60"
              >
                {loadingAfford ? 'Checking...' : 'Check Affordability'}
              </button>
            </div>
          </div>

          {affordResult && (
            <div
              className={`rounded-lg border p-4 lg:col-span-6 ${
                affordResult.status === 'green'
                  ? 'border-emerald-500/40 bg-emerald-950/25'
                  : affordResult.status === 'amber'
                  ? 'border-amber-500/40 bg-amber-950/25'
                  : 'border-rose-500/40 bg-rose-950/30'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  {affordResult.status === 'green' ? (
                    <CheckCircle2 className="h-5 w-5 text-emerald-400" />
                  ) : affordResult.status === 'amber' ? (
                    <HelpCircle className="h-5 w-5 text-amber-400" />
                  ) : (
                    <ShieldAlert className="h-5 w-5 text-rose-400" />
                  )}
                  <span className="text-sm font-bold text-slate-100">{affordResult.verdict}</span>
                </div>
                <span className="font-mono text-xs text-slate-300">
                  P10 Min: {formatINR(affordResult.post_purchase_p10_min)}
                </span>
              </div>
              <p className="mt-2 text-xs text-slate-200">{affordResult.reason}</p>
              <p className="mt-1.5 text-[11px] text-cyan-300">
                Optimal Window: {affordResult.recommended_timing}
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
