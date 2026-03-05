import { useState } from 'react'
import { Moon, Sun, X } from 'lucide-react'
import { useTheme } from '@/contexts/ThemeContext'
import { cn } from '@/utils/cn'

export function ThemeToggle() {
  const { theme, toggleTheme } = useTheme()

  return (
    <button
      onClick={toggleTheme}
      className={cn(
        'p-2 rounded-lg hover:bg-gray-100 dark:hover:bg-gray-700',
        'transition-colors',
        'focus:outline-none focus:ring-2 focus:ring-primary-500'
      )}
      aria-label="Toggle theme"
    >
      {theme === 'dark' ? (
        <Sun className="w-5 h-5 text-yellow-500" />
      ) : (
        <Moon className="w-5 h-5 text-gray-600" />
      )}
    </button>
  )
}


export function AdvancedFilters() {
  const [isOpen, setIsOpen] = useState(false)
  const [filters, setFilters] = useState({
    riskLevel: '',
    status: '',
    amountRange: [0, 100000],
    dateRange: '',
    claimType: '',
  })

  return (
    <div className="relative">
      <button
        onClick={() => setIsOpen(!isOpen)}
        className={cn(
          'btn btn-outline gap-2',
          isOpen && 'ring-2 ring-primary-500'
        )}
      >
        <span>Advanced Filters</span>
        {isOpen ? (
          <X className="w-4 h-4" />
        ) : (
          <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 4v16m8-8H4" />
          </svg>
        )}
      </button>

      {isOpen && (
        <div className="absolute right-0 mt-2 w-80 bg-white dark:bg-gray-800 rounded-lg shadow-lg border border-gray-200 dark:border-gray-700 p-4 z-10 animate-fade-in">
          <div className="space-y-4">
            <div>
              <label className="label">Risk Level</label>
              <select
                className="select"
                value={filters.riskLevel}
                onChange={(e) => setFilters({ ...filters, riskLevel: e.target.value })}
              >
                <option value="">All Levels</option>
                <option value="LOW">Low Risk</option>
                <option value="MEDIUM">Medium Risk</option>
                <option value="HIGH">High Risk</option>
              </select>
            </div>

            <div>
              <label className="label">Status</label>
              <select
                className="select"
                value={filters.status}
                onChange={(e) => setFilters({ ...filters, status: e.target.value })}
              >
                <option value="">All Statuses</option>
                <option value="pending">Pending</option>
                <option value="under_review">Under Review</option>
                <option value="approved">Approved</option>
                <option value="denied">Denied</option>
                <option value="investigating">Investigating</option>
              </select>
            </div>

            <div>
              <label className="label">Claim Type</label>
              <select
                className="select"
                value={filters.claimType}
                onChange={(e) => setFilters({ ...filters, claimType: e.target.value })}
              >
                <option value="">All Types</option>
                <option value="collision">Collision</option>
                <option value="comprehensive">Comprehensive</option>
                <option value="liability">Liability</option>
                <option value="other">Other</option>
              </select>
            </div>

            <div>
              <label className="label">Amount Range</label>
              <div className="flex gap-2 items-center">
                <input
                  type="number"
                  className="input"
                  placeholder="Min"
                  value={filters.amountRange[0]}
                  onChange={(e) => setFilters({
                    ...filters,
                    amountRange: [Number(e.target.value), filters.amountRange[1]]
                  })}
                />
                <span className="text-gray-500">to</span>
                <input
                  type="number"
                  className="input"
                  placeholder="Max"
                  value={filters.amountRange[1]}
                  onChange={(e) => setFilters({
                    ...filters,
                    amountRange: [filters.amountRange[0], Number(e.target.value)]
                  })}
                />
              </div>
            </div>

            <div className="flex gap-2 justify-end">
              <button
                onClick={() => setFilters({
                  riskLevel: '',
                  status: '',
                  amountRange: [0, 100000],
                  dateRange: '',
                  claimType: '',
                })}
                className="btn btn-ghost text-sm"
              >
                Clear
              </button>
              <button
                onClick={() => setIsOpen(false)}
                className="btn btn-primary text-sm"
              >
                Apply
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
