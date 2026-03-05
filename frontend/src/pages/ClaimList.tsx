import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { Search, Filter, ArrowUpDown, Eye, Download, FileText, Printer } from 'lucide-react'
import { claimsApi } from '@/services/api'
import { exportClaimsToCSV, printClaimsList } from '@/utils/export'
import type { RiskLevel, ClaimStatus } from '@/types'

const riskLevels: RiskLevel[] = ['LOW', 'MEDIUM', 'HIGH']
const statuses: ClaimStatus[] = ['pending', 'under_review', 'approved', 'denied', 'investigating']

export default function ClaimList() {
  const [page, setPage] = useState(1)
  const [pageSize] = useState(20)
  const [searchTerm, setSearchTerm] = useState('')
  const [riskFilter, setRiskFilter] = useState<string>('')
  const [statusFilter, setStatusFilter] = useState<string>('')
  const [sortBy, setSortBy] = useState('claim_date')
  const [sortOrder, setSortOrder] = useState<'asc' | 'desc'>('desc')

  const { data, isLoading } = useQuery({
    queryKey: ['claims', { page, pageSize, risk_level: riskFilter, status: statusFilter, sort_by: sortBy, order: sortOrder }],
    queryFn: () =>
      claimsApi.listClaims({
        page,
        page_size: pageSize,
        risk_level: riskFilter || undefined,
        status: statusFilter || undefined,
        sort_by: sortBy,
        order: sortOrder,
      }),
  })

  const claims = data?.claims || []
  const total = data?.total || 0

  const handleSort = (field: string) => {
    if (sortBy === field) {
      setSortOrder(sortOrder === 'asc' ? 'desc' : 'asc')
    } else {
      setSortBy(field)
      setSortOrder('desc')
    }
  }

  const filteredClaims = claims.filter(claim =>
    claim.claim_id.toLowerCase().includes(searchTerm.toLowerCase()) ||
    claim.policy_number.toLowerCase().includes(searchTerm.toLowerCase())
  )

  return (
    <div className="space-y-6 animate-fade-in">
      {/* Header */}
      <div className="flex items-center justify-between flex-wrap gap-4">
        <div>
          <h2 className="text-2xl font-bold text-gray-900 dark:text-gray-100">Claims</h2>
          <p className="text-gray-600 dark:text-gray-400 mt-1">View and manage all submitted claims</p>
        </div>

        {/* Export buttons */}
        <div className="flex items-center gap-2">
          <button
            onClick={() => exportClaimsToCSV(claims, 'claims.csv')}
            disabled={filteredClaims.length === 0}
            className="btn btn-outline gap-2"
            title="Export to CSV"
          >
            <Download className="w-4 h-4" />
            Export CSV
          </button>
          <button
            onClick={() => printClaimsList(filteredClaims)}
            disabled={filteredClaims.length === 0}
            className="btn btn-outline gap-2"
            title="Print list"
          >
            <Printer className="w-4 h-4" />
            Print
          </button>
        </div>
      </div>

      {/* Filters */}
      <div className="card">
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
          {/* Search */}
          <div className="md:col-span-2">
            <div className="relative">
              <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-5 h-5 text-gray-400" />
              <input
                type="text"
                className="input pl-10"
                placeholder="Search by claim ID or policy number..."
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
              />
            </div>
          </div>

          {/* Risk Level Filter */}
          <div>
            <select
              className="select"
              value={riskFilter}
              onChange={(e) => setRiskFilter(e.target.value)}
            >
              <option value="">All Risk Levels</option>
              {riskLevels.map((level) => (
                <option key={level} value={level}>
                  {level}
                </option>
              ))}
            </select>
          </div>

          {/* Status Filter */}
          <div>
            <select
              className="select"
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
            >
              <option value="">All Statuses</option>
              {statuses.map((status) => (
                <option key={status} value={status}>
                  {status.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase())}
                </option>
              ))}
            </select>
          </div>
        </div>
      </div>

      {/* Claims Table */}
      <div className="card overflow-hidden">
        {isLoading ? (
          <div className="text-center py-12 text-gray-500">Loading claims...</div>
        ) : filteredClaims.length === 0 ? (
          <div className="text-center py-12 text-gray-500">
            {searchTerm || riskFilter || statusFilter
              ? 'No claims match your filters'
              : 'No claims yet. Submit a claim to get started.'}
          </div>
        ) : (
          <>
            <div className="overflow-x-auto">
              <table className="min-w-full divide-y divide-gray-200">
                <thead>
                  <tr>
                    <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                      Claim ID
                    </th>
                    <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                      <button
                        onClick={() => handleSort('amount')}
                        className="flex items-center gap-1 hover:text-gray-700"
                      >
                        Amount
                        {sortBy === 'amount' && <ArrowUpDown className="w-3 h-3" />}
                      </button>
                    </th>
                    <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                      Risk Level
                    </th>
                    <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                      Status
                    </th>
                    <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                      <button
                        onClick={() => handleSort('claim_date')}
                        className="flex items-center gap-1 hover:text-gray-700"
                      >
                        Date
                        {sortBy === 'claim_date' && <ArrowUpDown className="w-3 h-3" />}
                      </button>
                    </th>
                    <th className="px-4 py-3 text-right text-xs font-medium text-gray-500 uppercase tracking-wider">
                      Actions
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-gray-200">
                  {filteredClaims.map((claim) => (
                    <tr key={claim.claim_id} className="hover:bg-gray-50">
                      <td className="px-4 py-4 whitespace-nowrap">
                        <div className="text-sm font-medium text-gray-900">{claim.claim_id}</div>
                        <div className="text-sm text-gray-500">{claim.policy_number}</div>
                      </td>
                      <td className="px-4 py-4 whitespace-nowrap">
                        <div className="text-sm text-gray-900">
                          ${claim.amount.toLocaleString()}
                        </div>
                      </td>
                      <td className="px-4 py-4 whitespace-nowrap">
                        <span className={cn(
                          'badge',
                          (claim as any).risk_level === 'HIGH' ? 'badge-danger' :
                          (claim as any).risk_level === 'MEDIUM' ? 'badge-warning' :
                          'badge-success'
                        )}>
                          {(claim as any).risk_level || 'N/A'}
                        </span>
                      </td>
                      <td className="px-4 py-4 whitespace-nowrap">
                        <span className={cn(
                          'badge',
                          claim.status === 'denied' || claim.status === 'investigating' ? 'badge-danger' :
                          claim.status === 'under_review' ? 'badge-warning' :
                          claim.status === 'approved' ? 'badge-success' :
                          'badge-info'
                        )}>
                          {claim.status.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase())}
                        </span>
                      </td>
                      <td className="px-4 py-4 whitespace-nowrap text-sm text-gray-500">
                        {new Date(claim.claim_date).toLocaleDateString()}
                      </td>
                      <td className="px-4 py-4 whitespace-nowrap text-right text-sm">
                        <Link
                          to={`/network/${claim.claim_id}`}
                          className="text-primary-600 hover:text-primary-700 font-medium inline-flex items-center gap-1"
                        >
                          <Eye className="w-4 h-4" />
                          View
                        </Link>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Pagination */}
            {total > pageSize && (
              <div className="flex items-center justify-between px-4 py-3 border-t border-gray-200">
                <div className="text-sm text-gray-700">
                  Showing <span className="font-medium">{(page - 1) * pageSize + 1}</span> to{' '}
                  <span className="font-medium">{Math.min(page * pageSize, total)}</span> of{' '}
                  <span className="font-medium">{total}</span> claims
                </div>
                <div className="flex gap-2">
                  <button
                    onClick={() => setPage(p => Math.max(1, p - 1))}
                    disabled={page === 1}
                    className="btn btn-outline disabled:opacity-50 disabled:cursor-not-allowed"
                  >
                    Previous
                  </button>
                  <button
                    onClick={() => setPage(p => p + 1)}
                    disabled={page * pageSize >= total}
                    className="btn btn-outline disabled:opacity-50 disabled:cursor-not-allowed"
                  >
                    Next
                  </button>
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  )
}

function cn(...classes: (string | undefined | null | false)[]) {
  return classes.filter(Boolean).join(' ')
}
