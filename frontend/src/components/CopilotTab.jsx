import { useState } from 'react'
import { Bot, ChevronDown, ChevronUp, Lock, Search, Send, Sparkles } from 'lucide-react'
import { CATEGORY_COLORS, formatINR } from '../utils/format'

const STARTER_PROMPTS = [
  'How much did I spend on food last month?',
  'Which subscriptions increased in price?',
  'When is my lowest balance next month?',
  'Can I afford a ₹40,000 laptop?',
  'What is my financial health score?',
]

export default function CopilotTab({ personaId, transactions }) {
  const [query, setQuery] = useState('')
  const [messages, setMessages] = useState([
    {
      role: 'assistant',
      text: 'Ask me anything about your cash flow, spending trends, recurring bills, or affordability. All queries execute 100% locally with zero external API calls.',
      evidence: null,
    },
  ])
  const [loading, setLoading] = useState(false)
  const [expandedIdx, setExpandedIdx] = useState(null)

  // Transaction Ledger filters
  const [searchTerm, setSearchTerm] = useState('')
  const [catFilter, setCatFilter] = useState('ALL')

  const sendQuery = async (textOverride) => {
    const q = (textOverride ?? query).trim()
    if (!q) return
    setMessages((prev) => [...prev, { role: 'user', text: q }])
    if (!textOverride) setQuery('')
    setLoading(true)
    try {
      const res = await fetch('/api/nl-query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ persona_id: personaId, query: q }),
      })
      const json = await res.json()
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          text: json.answer,
          evidence: {
            intent: json.intent,
            query: json.evidence_query,
            rows: json.supporting_rows || [],
          },
        },
      ])
    } finally {
      setLoading(false)
    }
  }

  const categories = ['ALL', ...new Set(transactions.map((t) => t.predicted_category))]
  const filteredTxs = transactions.filter((t) => {
    const matchCat = catFilter === 'ALL' || t.predicted_category === catFilter
    const matchSearch =
      !searchTerm ||
      t.sanitized_description.toLowerCase().includes(searchTerm.toLowerCase()) ||
      t.predicted_category.toLowerCase().includes(searchTerm.toLowerCase())
    return matchCat && matchSearch
  })

  return (
    <div className="space-y-6">
      {/* NL Financial Copilot */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-500/20 text-emerald-400">
              <Bot className="h-4 w-4" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                Natural-Language Financial Copilot
              </h2>
              <p className="text-[11px] text-slate-400">
                Deterministic local intent & ledger query engine with auditable evidence
              </p>
            </div>
          </div>
          <span className="flex items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-[11px] text-emerald-300">
            <Lock className="h-3 w-3" /> Zero-Leakage Local Inference
          </span>
        </div>

        {/* Starter Prompts */}
        <div className="mt-3 flex flex-wrap gap-2">
          {STARTER_PROMPTS.map((p) => (
            <button
              key={p}
              onClick={() => sendQuery(p)}
              className="flex items-center gap-1 rounded-full border border-slate-700 bg-slate-950/70 px-3 py-1 text-[11px] text-slate-300 transition hover:border-cyan-500/50 hover:text-cyan-200"
            >
              <Sparkles className="h-3 w-3 text-cyan-400" />
              {p}
            </button>
          ))}
        </div>

        {/* Chat Feed */}
        <div className="mt-4 max-h-80 space-y-3 overflow-y-auto rounded-lg border border-slate-800/80 bg-slate-950/50 p-4">
          {messages.map((m, idx) => (
            <div
              key={idx}
              className={`flex flex-col ${m.role === 'user' ? 'items-end' : 'items-start'}`}
            >
              <div
                className={`max-w-3xl rounded-xl px-4 py-2.5 text-xs leading-relaxed ${
                  m.role === 'user'
                    ? 'bg-cyan-500/20 text-cyan-100 border border-cyan-500/30'
                    : 'bg-slate-900 text-slate-200 border border-slate-800'
                }`}
              >
                <p>{m.text}</p>
                {m.evidence && (
                  <div className="mt-2 border-t border-slate-800 pt-2">
                    <button
                      onClick={() => setExpandedIdx(expandedIdx === idx ? null : idx)}
                      className="flex items-center gap-1 text-[11px] font-medium text-emerald-400 hover:text-emerald-300"
                    >
                      {expandedIdx === idx ? (
                        <ChevronUp className="h-3.5 w-3.5" />
                      ) : (
                        <ChevronDown className="h-3.5 w-3.5" />
                      )}
                      Inspect Evidence & Query Logic ({m.evidence.intent})
                    </button>
                    {expandedIdx === idx && (
                      <div className="mt-2 rounded bg-slate-950 p-2.5 font-mono text-[11px] text-slate-300">
                        <div className="text-cyan-300">EXEC: {m.evidence.query}</div>
                        {m.evidence.rows?.length > 0 && (
                          <pre className="mt-2 max-h-40 overflow-auto text-[10px] text-slate-400">
                            {JSON.stringify(m.evidence.rows.slice(0, 5), null, 2)}
                          </pre>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          ))}
          {loading && <div className="text-xs text-slate-400">Analyzing local ledger...</div>}
        </div>

        {/* Input */}
        <form
          onSubmit={(e) => {
            e.preventDefault()
            sendQuery()
          }}
          className="mt-3 flex gap-2"
        >
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Ask e.g. 'How much did I spend on dining last 90 days?' or 'Can I afford a 25000 trip?'"
            className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-xs text-slate-100 placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
          />
          <button
            type="submit"
            disabled={loading}
            className="flex items-center gap-1.5 rounded-lg bg-emerald-500 px-4 py-2.5 text-xs font-semibold text-slate-950 hover:bg-emerald-400 disabled:opacity-60"
          >
            <Send className="h-3.5 w-3.5" /> Ask
          </button>
        </form>
      </div>

      {/* Categorized & Scrubbed Transaction Ledger */}
      <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/70">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 px-5 py-4">
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              PII-Scrubbed & ML-Categorized Ledger (Latest 150)
            </h2>
            <p className="text-xs text-slate-400">
              Every row shows sanitized narration, predicted category, confidence, and top explanation tokens
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="absolute left-2.5 top-2.5 h-3.5 w-3.5 text-slate-500" />
              <input
                type="text"
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                placeholder="Search narration..."
                className="rounded-lg border border-slate-700 bg-slate-950 py-1.5 pl-8 pr-3 text-xs text-slate-100"
              />
            </div>
            <select
              value={catFilter}
              onChange={(e) => setCatFilter(e.target.value)}
              className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100"
            >
              {categories.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="max-h-96 overflow-auto">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 bg-slate-950 text-[11px] uppercase tracking-wider text-slate-400">
              <tr>
                <th className="px-4 py-3">Date</th>
                <th className="px-4 py-3">Sanitized Narration</th>
                <th className="px-4 py-3">Predicted Category</th>
                <th className="px-4 py-3">Confidence</th>
                <th className="px-4 py-3">ML Tokens</th>
                <th className="px-4 py-3 text-right">Amount</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {filteredTxs.slice(0, 80).map((t, i) => (
                <tr key={i} className="hover:bg-slate-800/40">
                  <td className="whitespace-nowrap px-4 py-2.5 font-mono text-slate-400">
                    {t.date}
                  </td>
                  <td className="max-w-xs truncate px-4 py-2.5 font-mono text-[11px] text-slate-200">
                    {t.sanitized_description}
                  </td>
                  <td className="px-4 py-2.5">
                    <span
                      className="inline-flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-950 px-2.5 py-0.5 text-[11px]"
                      style={{ color: CATEGORY_COLORS[t.predicted_category] || '#cbd5e1' }}
                    >
                      {t.predicted_category}
                    </span>
                  </td>
                  <td className="px-4 py-2.5 font-mono">
                    <span
                      className={
                        t.confidence >= 0.85
                          ? 'text-emerald-400'
                          : t.confidence >= 0.65
                          ? 'text-cyan-300'
                          : 'text-amber-400'
                      }
                    >
                      {Math.round(t.confidence * 100)}%
                    </span>
                  </td>
                  <td className="px-4 py-2.5 font-mono text-[11px] text-slate-400">
                    {t.explanation_tokens}
                  </td>
                  <td
                    className={`whitespace-nowrap px-4 py-2.5 text-right font-mono font-semibold ${
                      t.type === 'credit' ? 'text-emerald-400' : 'text-slate-100'
                    }`}
                  >
                    {t.type === 'credit' ? '+' : '-'}
                    {formatINR(t.amount)}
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
