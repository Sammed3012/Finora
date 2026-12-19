import {
  AlertTriangle,
  ArrowDownRight,
  ArrowUpRight,
  CheckCircle2,
  Flame,
  Info,
  ShieldAlert,
  TrendingUp,
} from 'lucide-react'
import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { CATEGORY_COLORS, formatINR, formatINRCompact } from '../utils/format'

const SEVERITY_STYLE = {
  critical: {
    border: 'border-rose-500/40 bg-rose-950/30',
    badge: 'bg-rose-500/20 text-rose-300 border-rose-500/30',
    icon: ShieldAlert,
    iconColor: 'text-rose-400',
  },
  warning: {
    border: 'border-amber-500/40 bg-amber-950/25',
    badge: 'bg-amber-500/20 text-amber-300 border-amber-500/30',
    icon: AlertTriangle,
    iconColor: 'text-amber-400',
  },
  info: {
    border: 'border-sky-500/30 bg-sky-950/20',
    badge: 'bg-sky-500/20 text-sky-300 border-sky-500/30',
    icon: Info,
    iconColor: 'text-sky-400',
  },
  positive: {
    border: 'border-emerald-500/30 bg-emerald-950/20',
    badge: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/30',
    icon: CheckCircle2,
    iconColor: 'text-emerald-400',
  },
}

export default function OverviewTab({ data, onJumpToWhatIf }) {
  const { health, forecast, monthly_history, category_breakdown } = data
  const { kpis, sub_scores, alerts } = health
  const { stress_radar, daily_forecast, monthly_forecast, safety_threshold } = forecast

  // Build band data for Recharts Area [p10, p90]
  const chartSeries = daily_forecast.map((d) => ({
    ...d,
    shortDate: d.date.slice(5),
    band: [d.balance_p10, d.balance_p90],
  }))

  const scoreColor =
    health.composite_score >= 78
      ? 'text-emerald-400'
      : health.composite_score >= 60
      ? 'text-cyan-400'
      : health.composite_score >= 42
      ? 'text-amber-400'
      : 'text-rose-400'

  return (
    <div className="space-y-6">
      {/* Top 4 KPI Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-slate-400">
            <span>Financial Health Index</span>
            <span className="rounded-full bg-slate-800 px-2 py-0.5 text-[11px] text-slate-300">
              {health.grade}
            </span>
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className={`font-mono text-3xl font-bold ${scoreColor}`}>
              {health.composite_score}
            </span>
            <span className="text-sm text-slate-500">/ 100</span>
          </div>
          <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-slate-800">
            <div
              className="h-full rounded-full bg-gradient-to-r from-emerald-500 to-cyan-400 transition-all"
              style={{ width: `${Math.min(100, health.composite_score)}%` }}
            />
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-slate-400">
            <span>Current Balance & Runway</span>
            <TrendingUp className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-2 font-mono text-3xl font-bold text-slate-100">
            {formatINR(kpis.current_balance)}
          </div>
          <p className="mt-2 text-xs text-slate-400">
            Essential Burn Runway:{' '}
            <span className="font-semibold text-cyan-300">
              {kpis.liquidity_runway_days.toFixed(0)} days
            </span>
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-slate-400">
            <span>Monthly Net & Savings Rate</span>
            {kpis.net_savings_rate_pct >= 15 ? (
              <ArrowUpRight className="h-4 w-4 text-emerald-400" />
            ) : (
              <ArrowDownRight className="h-4 w-4 text-amber-400" />
            )}
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="font-mono text-3xl font-bold text-slate-100">
              {kpis.net_savings_rate_pct}%
            </span>
            <span className="text-xs text-slate-400">true savings</span>
          </div>
          <p className="mt-2 text-xs text-slate-400">
            In: <span className="text-emerald-400">{formatINRCompact(kpis.avg_monthly_income)}</span>{' '}
            · Fixed:{' '}
            <span className="text-amber-300">{kpis.fixed_commitment_ratio_pct}%</span>
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-slate-400">
            <span>Stress Radar ({forecast.horizon_days}d)</span>
            <Flame
              className={`h-4 w-4 ${
                stress_radar.max_stress_probability_pct >= 30
                  ? 'text-rose-400'
                  : 'text-emerald-400'
              }`}
            />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span
              className={`font-mono text-3xl font-bold ${
                stress_radar.max_stress_probability_pct >= 30
                  ? 'text-rose-400'
                  : 'text-emerald-400'
              }`}
            >
              {stress_radar.max_stress_probability_pct}%
            </span>
            <span className="text-xs text-slate-400">floor breach risk</span>
          </div>
          <p className="mt-2 text-xs text-slate-400">
            P10 Min: <span className="font-mono text-slate-200">{formatINR(stress_radar.projected_min_balance_p10)}</span>
          </p>
        </div>
      </div>

      {/* Main Forecast Chart + Stress Radar */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 lg:col-span-2">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-slate-100">
                DL Quantile Cash-Flow Forecast & Minimum-Balance Radar
              </h2>
              <p className="text-xs text-slate-400">
                {forecast.model_architecture} · 300 Monte Carlo paths (P10–P90 envelope vs. P50 median)
              </p>
            </div>
            <div className="flex items-center gap-3 text-xs">
              <span className="flex items-center gap-1.5 text-emerald-300">
                <span className="h-2 w-2 rounded-full bg-emerald-400" /> P50 Median
              </span>
              <span className="flex items-center gap-1.5 text-cyan-300/80">
                <span className="h-2 w-4 rounded bg-cyan-500/30" /> P10–P90 Band
              </span>
              <span className="flex items-center gap-1.5 text-rose-400">
                <span className="h-0.5 w-4 bg-rose-500" /> Safety Floor
              </span>
            </div>
          </div>

          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={chartSeries} margin={{ top: 10, right: 12, left: 0, bottom: 0 }}>
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                <XAxis
                  dataKey="shortDate"
                  stroke="#64748b"
                  tick={{ fontSize: 11 }}
                  minTickGap={24}
                />
                <YAxis
                  stroke="#64748b"
                  tick={{ fontSize: 11 }}
                  tickFormatter={(v) => formatINRCompact(v)}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    borderColor: '#334155',
                    borderRadius: '0.5rem',
                    fontSize: '12px',
                  }}
                  formatter={(value, name) => {
                    if (Array.isArray(value)) {
                      return [`${formatINR(value[0])} – ${formatINR(value[1])}`, 'P10–P90 Range']
                    }
                    if (name === 'balance_p50') return [formatINR(value), 'Median Balance (P50)']
                    return [value, name]
                  }}
                />
                <ReferenceLine
                  y={safety_threshold}
                  stroke="#f43f5e"
                  strokeDasharray="4 4"
                  label={{
                    value: `Safety Floor ${formatINRCompact(safety_threshold)}`,
                    fill: '#fb7185',
                    fontSize: 11,
                    position: 'insideTopRight',
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="band"
                  stroke="none"
                  fill="#06b6d4"
                  fillOpacity={0.18}
                />
                <Line
                  type="monotone"
                  dataKey="balance_p50"
                  stroke="#10b981"
                  strokeWidth={2.5}
                  dot={false}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>

          <div className="mt-4 grid grid-cols-1 gap-3 rounded-lg border border-slate-800/80 bg-slate-950/60 p-3.5 sm:grid-cols-3">
            <div>
              <span className="text-[11px] uppercase tracking-wide text-slate-400">
                Lowest Projected P50
              </span>
              <p className="font-mono text-sm font-semibold text-slate-100">
                {formatINR(stress_radar.projected_min_balance_p50)}{' '}
                <span className="text-xs font-normal text-slate-400">
                  ({stress_radar.min_balance_date})
                </span>
              </p>
            </div>
            <div>
              <span className="text-[11px] uppercase tracking-wide text-slate-400">
                Crunch Window
              </span>
              <p className="text-sm font-semibold text-amber-300">
                {stress_radar.crunch_window
                  ? `${stress_radar.crunch_window.start_date} → ${stress_radar.crunch_window.end_date}`
                  : 'No Crunch Detected'}
              </p>
            </div>
            <div>
              <span className="text-[11px] uppercase tracking-wide text-slate-400">
                Safe Extra Daily Spend
              </span>
              <p className="font-mono text-sm font-semibold text-emerald-400">
                {formatINR(stress_radar.safe_to_spend_extra_daily)} / day
              </p>
            </div>
          </div>
        </div>

        {/* Personalized Proactive Alerts */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-base font-semibold text-slate-100">Personalized Alerts</h2>
            <span className="rounded-full bg-slate-800 px-2.5 py-0.5 text-xs text-slate-300">
              {alerts.length} active
            </span>
          </div>
          <div className="max-h-[370px] space-y-3 overflow-y-auto pr-1">
            {alerts.map((alert) => {
              const style = SEVERITY_STYLE[alert.severity] || SEVERITY_STYLE.info
              const Icon = style.icon
              return (
                <div key={alert.id} className={`rounded-lg border p-3.5 ${style.border}`}>
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <Icon className={`h-4 w-4 shrink-0 ${style.iconColor}`} />
                      <h3 className="text-xs font-semibold text-slate-100">{alert.title}</h3>
                    </div>
                    <span
                      className={`shrink-0 rounded-full border px-2 py-0.5 text-[10px] font-medium ${style.badge}`}
                    >
                      {alert.metric_badge}
                    </span>
                  </div>
                  <p className="mt-1.5 text-xs leading-relaxed text-slate-300">{alert.message}</p>
                  <button
                    onClick={onJumpToWhatIf}
                    className="mt-2 text-[11px] font-medium text-cyan-300 hover:text-cyan-200"
                  >
                    → {alert.action}
                  </button>
                </div>
              )
            })}
          </div>
        </div>
      </div>

      {/* Sub-scores, Monthly History + Forecast, and Category Spend */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* 5-Pillar Financial Health */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <h2 className="mb-3 text-base font-semibold text-slate-100">
            5-Pillar Health Breakdown
          </h2>
          <div className="space-y-3.5">
            {sub_scores.map((s) => (
              <div key={s.name}>
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-200">{s.name}</span>
                  <span className="font-mono font-semibold text-cyan-300">{s.score}/100</span>
                </div>
                <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className={`h-full rounded-full ${
                      s.score >= 70
                        ? 'bg-emerald-500'
                        : s.score >= 45
                        ? 'bg-amber-400'
                        : 'bg-rose-500'
                    }`}
                    style={{ width: `${s.score}%` }}
                  />
                </div>
                <p className="mt-1 text-[11px] text-slate-400">{s.detail}</p>
              </div>
            ))}
          </div>
        </div>

        {/* Historical Income vs Expense + Next Months */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <h2 className="mb-1 text-base font-semibold text-slate-100">
            Income vs. Expense Trajectory
          </h2>
          <p className="mb-3 text-xs text-slate-400">Recent months + projected cash flow</p>
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={[
                  ...monthly_history.slice(-6).map((m) => ({
                    label: m.month.slice(2),
                    Income: m.income,
                    Expense: m.expense,
                  })),
                  ...monthly_forecast.slice(0, 2).map((m) => ({
                    label: `${m.month.slice(0, 3)}*`,
                    Income: m.projected_income,
                    Expense: m.projected_expense,
                  })),
                ]}
              >
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                <XAxis dataKey="label" stroke="#64748b" tick={{ fontSize: 11 }} />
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
                <Bar dataKey="Income" fill="#10b981" radius={[3, 3, 0, 0]} />
                <Bar dataKey="Expense" fill="#f43f5e" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <p className="mt-2 text-[11px] text-slate-400">
            * Asterisk indicates forecasted months from DL + recurring schedule.
          </p>
        </div>

        {/* Last 30d Category Spend */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <h2 className="mb-1 text-base font-semibold text-slate-100">
            30-Day Outflow by Category
          </h2>
          <p className="mb-3 text-xs text-slate-400">ML-classified spending distribution</p>
          <div className="max-h-60 space-y-2.5 overflow-y-auto pr-1">
            {category_breakdown.map((item) => (
              <div key={item.category} className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="truncate font-medium text-slate-200">{item.category}</span>
                  <span className="font-mono text-slate-300">
                    {formatINR(item.amount)}{' '}
                    <span className="text-slate-500">({item.share_pct}%)</span>
                  </span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full rounded-full"
                    style={{
                      width: `${Math.min(100, item.share_pct)}%`,
                      backgroundColor: CATEGORY_COLORS[item.category] || '#64748b',
                    }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}
