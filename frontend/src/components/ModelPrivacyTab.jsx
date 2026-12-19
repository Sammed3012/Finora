import { Cpu, FileCheck2, ShieldCheck } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { formatINR } from '../utils/format'

export default function ModelPrivacyTab({ data }) {
  const { privacy_audit, model_metrics, assumptions_and_limitations, persona_categorization_accuracy } = data
  const catMetrics = model_metrics.categorizer
  const fcMetrics = model_metrics.forecaster

  return (
    <div className="space-y-6">
      {/* USP 2: On-Device Privacy Shield Audit */}
      <div className="rounded-xl border border-emerald-500/30 bg-slate-900/70 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <ShieldCheck className="h-5 w-5 text-emerald-400" />
            <div>
              <h2 className="text-base font-semibold text-slate-100">
                USP 2 · On-Device Privacy Shield & PII Scrubbing Audit
              </h2>
              <p className="text-xs text-slate-400">
                Sensitive UPI handles, card digits, masked accounts, UTR references, and phone numbers are stripped locally before ML/DL inference
              </p>
            </div>
          </div>
          <span className="rounded-full bg-emerald-500/20 px-3 py-1 font-mono text-xs font-semibold text-emerald-300">
            {privacy_audit.total_pii_masked || 0} PII tokens masked
          </span>
        </div>

        <div className="mt-4 flex flex-wrap gap-2">
          {Object.entries(privacy_audit.redactions_by_type || {}).map(([k, v]) => (
            <span
              key={k}
              className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 font-mono text-xs text-slate-300"
            >
              {k}: <span className="font-semibold text-emerald-400">{v}</span>
            </span>
          ))}
        </div>

        {privacy_audit.sample_diffs?.length > 0 && (
          <div className="mt-4 overflow-x-auto rounded-lg border border-slate-800">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-950 text-[11px] uppercase text-slate-400">
                <tr>
                  <th className="px-3 py-2">Raw Bank Narration</th>
                  <th className="px-3 py-2">Sanitized Model Input</th>
                  <th className="px-3 py-2">Masked Tokens</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80 font-mono text-[11px]">
                {privacy_audit.sample_diffs.map((s, i) => (
                  <tr key={i}>
                    <td className="px-3 py-2 text-rose-300/90">{s.raw_preview}</td>
                    <td className="px-3 py-2 text-emerald-300">{s.sanitized}</td>
                    <td className="px-3 py-2 text-slate-400">{s.tokens_masked}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* ML & DL Engineering Benchmarks */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <Cpu className="h-4 w-4 text-cyan-400" />
            ML Transaction Categorizer Evaluation
          </div>
          <p className="mt-1 text-xs text-slate-400">{catMetrics.model_name}</p>

          <div className="mt-4 grid grid-cols-3 gap-3">
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
              <span className="text-[11px] text-slate-400">Held-Out Accuracy</span>
              <p className="mt-1 font-mono text-xl font-bold text-emerald-400">
                {(catMetrics.accuracy * 100).toFixed(1)}%
              </p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
              <span className="text-[11px] text-slate-400">Macro F1</span>
              <p className="mt-1 font-mono text-xl font-bold text-cyan-300">
                {(catMetrics.macro_f1 * 100).toFixed(1)}%
              </p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
              <span className="text-[11px] text-slate-400">Dataset Size</span>
              <p className="mt-1 font-mono text-xl font-bold text-slate-200">
                {catMetrics.dataset_size.toLocaleString()}
              </p>
            </div>
          </div>

          {persona_categorization_accuracy !== null && (
            <p className="mt-3 text-xs text-slate-300">
              Live Persona Ledger Zero-Shot Agreement:{' '}
              <span className="font-mono font-semibold text-emerald-400">
                {(persona_categorization_accuracy * 100).toFixed(1)}%
              </span>
            </p>
          )}

          <div className="mt-4 h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={catMetrics.per_class.map((c) => ({
                  name: c.category.split(' ')[0],
                  F1: Number((c.f1 * 100).toFixed(1)),
                }))}
              >
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                <XAxis dataKey="name" stroke="#64748b" tick={{ fontSize: 10 }} />
                <YAxis stroke="#64748b" domain={[80, 100]} tick={{ fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    borderColor: '#334155',
                    borderRadius: '0.5rem',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="F1" fill="#06b6d4" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* DL Forecaster & Assumptions */}
        <div className="space-y-6">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
            <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <Cpu className="h-4 w-4 text-emerald-400" />
              DL Sequence Forecaster Backtest (Walk-Forward)
            </div>
            <p className="mt-1 text-xs text-slate-400">{fcMetrics.architecture}</p>
            <div className="mt-4 grid grid-cols-3 gap-3">
              <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
                <span className="text-[11px] text-slate-400">Daily Spend MAE</span>
                <p className="mt-1 font-mono text-lg font-bold text-slate-100">
                  {formatINR(fcMetrics.validation.mae)}
                </p>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
                <span className="text-[11px] text-slate-400">Daily Spend RMSE</span>
                <p className="mt-1 font-mono text-lg font-bold text-slate-100">
                  {formatINR(fcMetrics.validation.rmse)}
                </p>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
                <span className="text-[11px] text-slate-400">P10–P90 Coverage</span>
                <p className="mt-1 font-mono text-lg font-bold text-emerald-400">
                  {(fcMetrics.validation.coverage_80pct * 100).toFixed(1)}%
                </p>
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
            <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <FileCheck2 className="h-4 w-4 text-amber-400" />
              Documented Assumptions & Limitations
            </div>
            <div className="mt-3 space-y-3 text-xs text-slate-300">
              <div>
                <h3 className="font-semibold text-emerald-300">Key Assumptions</h3>
                <ul className="mt-1 list-disc space-y-1 pl-4 text-slate-400">
                  {assumptions_and_limitations.key_assumptions.map((a, i) => (
                    <li key={i}>{a}</li>
                  ))}
                </ul>
              </div>
              <div>
                <h3 className="font-semibold text-amber-300">Known Limitations</h3>
                <ul className="mt-1 list-disc space-y-1 pl-4 text-slate-400">
                  {assumptions_and_limitations.known_limitations.map((l, i) => (
                    <li key={i}>{l}</li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
