import { AlertCircle, CalendarClock, Repeat, TrendingUp } from 'lucide-react'
import { formatINR } from '../utils/format'

export default function RecurringTab({ recurring }) {
  const {
    recurring_items,
    monthly_fixed_outflow,
    monthly_subscription_outflow,
    monthly_emi_outflow,
    price_hikes_detected,
  } = recurring

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="flex items-center justify-between text-xs uppercase tracking-wider text-slate-400">
            <span>Monthly Fixed Commitments</span>
            <Repeat className="h-4 w-4 text-cyan-400" />
          </div>
          <div className="mt-2 font-mono text-2xl font-bold text-slate-100">
            {formatINR(monthly_fixed_outflow)}
          </div>
          <p className="mt-1 text-xs text-slate-400">
            {recurring_items.length} recurring schedules detected
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="flex items-center justify-between text-xs uppercase tracking-wider text-slate-400">
            <span>Subscription Burn</span>
            <CalendarClock className="h-4 w-4 text-amber-400" />
          </div>
          <div className="mt-2 font-mono text-2xl font-bold text-amber-300">
            {formatINR(monthly_subscription_outflow)}
            <span className="text-xs font-normal text-slate-400"> / mo</span>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Annualized: {formatINR(monthly_subscription_outflow * 12)}
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="flex items-center justify-between text-xs uppercase tracking-wider text-slate-400">
            <span>Debt & EMI Obligations</span>
            <TrendingUp className="h-4 w-4 text-rose-400" />
          </div>
          <div className="mt-2 font-mono text-2xl font-bold text-rose-300">
            {formatINR(monthly_emi_outflow)}
            <span className="text-xs font-normal text-slate-400"> / mo</span>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Price hikes flagged: {price_hikes_detected.length}
          </p>
        </div>
      </div>

      {price_hikes_detected.length > 0 && (
        <div className="rounded-xl border border-amber-500/40 bg-amber-950/25 p-4">
          <div className="flex items-center gap-2 text-sm font-semibold text-amber-300">
            <AlertCircle className="h-4 w-4" />
            Subscription Creep / Price Hikes Detected
          </div>
          <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {price_hikes_detected.map((h) => (
              <div
                key={h.merchant}
                className="rounded-lg border border-amber-500/30 bg-slate-950/60 p-3 text-xs"
              >
                <div className="flex items-center justify-between font-semibold text-slate-100">
                  <span>{h.merchant}</span>
                  <span className="rounded-full bg-amber-500/20 px-2 py-0.5 text-amber-300">
                    +{h.hike_pct}%
                  </span>
                </div>
                <p className="mt-1 text-slate-300">
                  {formatINR(h.previous_amount)} → <span className="font-semibold">{formatINR(h.current_amount)}</span>
                  {' '}(+{formatINR(h.annual_impact)}/yr)
                </p>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/70">
        <div className="border-b border-slate-800 px-5 py-4">
          <h2 className="text-base font-semibold text-slate-100">
            Detected Recurring Commitments & Payment Calendar
          </h2>
          <p className="text-xs text-slate-400">
            Canonicalized across noisy bank narrations using inter-arrival interval clustering
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-950/70 text-[11px] uppercase tracking-wider text-slate-400">
              <tr>
                <th className="px-4 py-3">Merchant</th>
                <th className="px-4 py-3">Kind</th>
                <th className="px-4 py-3">Cadence</th>
                <th className="px-4 py-3">Typical Day</th>
                <th className="px-4 py-3">Latest</th>
                <th className="px-4 py-3">Annual Cost</th>
                <th className="px-4 py-3">Next Expected</th>
                <th className="px-4 py-3">Regularity</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80">
              {recurring_items.map((item) => (
                <tr key={item.merchant} className="hover:bg-slate-800/40">
                  <td className="px-4 py-3 font-medium text-slate-100">
                    <div className="flex items-center gap-2">
                      <span>{item.merchant}</span>
                      {item.price_hike_pct > 0 && (
                        <span className="rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] font-semibold text-amber-300">
                          +{item.price_hike_pct}% hike
                        </span>
                      )}
                    </div>
                  </td>
                  <td className="px-4 py-3 text-slate-300">{item.kind}</td>
                  <td className="px-4 py-3">
                    <span className="rounded-full bg-slate-800 px-2 py-0.5 text-[11px] text-cyan-300">
                      {item.cadence}
                    </span>
                  </td>
                  <td className="px-4 py-3 font-mono text-slate-300">Day {item.typical_day}</td>
                  <td className="px-4 py-3 font-mono font-semibold text-slate-100">
                    {formatINR(item.latest_amount)}
                  </td>
                  <td className="px-4 py-3 font-mono text-slate-300">
                    {formatINR(item.annual_cost)}
                  </td>
                  <td className="px-4 py-3 font-mono text-slate-300">
                    {item.next_expected_date}
                  </td>
                  <td className="px-4 py-3 font-mono text-emerald-400">
                    {Math.round(item.regularity_score * 100)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
