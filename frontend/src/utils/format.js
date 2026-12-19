export function formatINR(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return '₹0'
  const num = Number(val)
  const sign = num < 0 ? '-' : ''
  return (
    sign +
    '₹' +
    Math.abs(num).toLocaleString('en-IN', {
      maximumFractionDigits: 0,
    })
  )
}

export function formatINRCompact(val) {
  const num = Number(val || 0)
  const abs = Math.abs(num)
  const sign = num < 0 ? '-' : ''
  if (abs >= 100000) return `${sign}₹${(abs / 100000).toFixed(2)}L`
  if (abs >= 1000) return `${sign}₹${(abs / 1000).toFixed(1)}k`
  return `${sign}₹${abs.toFixed(0)}`
}

export const CATEGORY_COLORS = {
  'Salary & Income': '#10b981',
  'Housing & Rent': '#6366f1',
  'Debt & EMI': '#f43f5e',
  'Subscriptions': '#f59e0b',
  'Groceries': '#14b8a6',
  'Dining & Food': '#fb923c',
  'Transport & Fuel': '#38bdf8',
  'Utilities & Bills': '#a78bfa',
  'Shopping & Lifestyle': '#ec4899',
  'Healthcare & Insurance': '#22d3ee',
  'Investments & Savings': '#34d399',
}
