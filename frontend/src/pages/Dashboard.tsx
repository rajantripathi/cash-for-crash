import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { ArrowUpRight, ArrowDownRight, TrendingUp, AlertTriangle } from 'lucide-react'
import { claimsApi } from '@/services/api'

export default function Dashboard() {
  const { data: claims, isLoading } = useQuery({
    queryKey: ['claims', { page_size: 10, sort_by: 'timestamp', order: 'desc' }],
    queryFn: () => claimsApi.listClaims({ page_size: 10, sort_by: 'timestamp', order: 'desc' }),
  })

  const recentClaims = claims?.claims || []

  // Calculate stats
  const totalClaims = recentClaims.length
  const highRiskCount = recentClaims.filter((c) => c.status === 'investigating').length
  const lowRiskCount = totalClaims - highRiskCount
  const avgProbability =
    totalClaims > 0
      ? recentClaims.reduce((sum, c) => sum + (c as any).fraud_probability || 0, 0) / totalClaims
      : 0

  const stats = [
    {
      name: 'Total Claims',
      value: totalClaims.toString(),
      change: '+12%',
      changeType: 'positive' as const,
      icon: TrendingUp,
    },
    {
      name: 'High Risk',
      value: highRiskCount.toString(),
      change: '+2',
      changeType: 'negative' as const,
      icon: AlertTriangle,
    },
    {
      name: 'Low Risk',
      value: lowRiskCount.toString(),
      change: '-5%',
      changeType: 'positive' as const,
      icon: TrendingUp,
    },
    {
      name: 'Avg Fraud Probability',
      value: `${(avgProbability * 100).toFixed(1)}%`,
      change: '-1.2%',
      changeType: 'positive' as const,
      icon: TrendingUp,
    },
  ]

  return (
    <div className="space-y-8 animate-fade-in">
      {/* Header */}
      <div>
        <h2 className="text-2xl font-bold text-gray-900">Dashboard</h2>
        <p className="text-gray-600 mt-1">Overview of fraud detection activity</p>
      </div>

      {/* Stats Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
        {stats.map((stat) => {
          const Icon = stat.icon
          return (
            <div key={stat.name} className="card">
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-sm font-medium text-gray-600">{stat.name}</p>
                  <p className="text-2xl font-bold text-gray-900 mt-1">{stat.value}</p>
                </div>
                <div className={cn(
                  'w-12 h-12 rounded-lg flex items-center justify-center',
                  stat.changeType === 'positive' ? 'bg-success-100' : 'bg-danger-100'
                )}>
                  <Icon className={cn(
                    'w-6 h-6',
                    stat.changeType === 'positive' ? 'text-success-600' : 'text-danger-600'
                  )} />
                </div>
              </div>
              <div className="flex items-center mt-3 text-sm">
                {stat.changeType === 'positive' ? (
                  <ArrowUpRight className="w-4 h-4 text-success-600 mr-1" />
                ) : (
                  <ArrowDownRight className="w-4 h-4 text-danger-600 mr-1" />
                )}
                <span className={cn(
                  'font-medium',
                  stat.changeType === 'positive' ? 'text-success-600' : 'text-danger-600'
                )}>
                  {stat.change}
                </span>
                <span className="text-gray-500 ml-1">from last month</span>
              </div>
            </div>
          )
        })}
      </div>

      {/* Recent Claims */}
      <div className="card">
        <div className="flex items-center justify-between mb-6">
          <h3 className="text-lg font-semibold text-gray-900">Recent Claims</h3>
          <Link to="/claims" className="text-primary-600 hover:text-primary-700 text-sm font-medium">
            View all →
          </Link>
        </div>

        {isLoading ? (
          <div className="text-center py-12 text-gray-500">Loading...</div>
        ) : recentClaims.length === 0 ? (
          <div className="text-center py-12 text-gray-500">No claims yet</div>
        ) : (
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-gray-200">
              <thead>
                <tr>
                  <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                    Claim ID
                  </th>
                  <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                    Amount
                  </th>
                  <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                    Risk Level
                  </th>
                  <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                    Date
                  </th>
                  <th className="px-4 py-3 text-right text-xs font-medium text-gray-500 uppercase tracking-wider">
                    Actions
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-200">
                {recentClaims.map((claim) => (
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
                        claim.status === 'investigating' ? 'badge-danger' :
                        claim.status === 'under_review' ? 'badge-warning' :
                        'badge-success'
                      )}>
                        {claim.status}
                      </span>
                    </td>
                    <td className="px-4 py-4 whitespace-nowrap text-sm text-gray-500">
                      {new Date(claim.claim_date).toLocaleDateString()}
                    </td>
                    <td className="px-4 py-4 whitespace-nowrap text-right text-sm">
                      <Link
                        to={`/network/${claim.claim_id}`}
                        className="text-primary-600 hover:text-primary-700 font-medium"
                      >
                        View
                      </Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Quick Actions */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <Link
          to="/submit"
          className="card hover:shadow-md transition-shadow cursor-pointer group"
        >
          <div className="flex items-center gap-4">
            <div className="w-12 h-12 bg-primary-100 rounded-lg flex items-center justify-center group-hover:bg-primary-200 transition-colors">
              <svg className="w-6 h-6 text-primary-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 4v16m8-8H4" />
              </svg>
            </div>
            <div>
              <h3 className="font-semibold text-gray-900">Submit New Claim</h3>
              <p className="text-sm text-gray-600 mt-1">Analyze a claim for fraud risk</p>
            </div>
          </div>
        </Link>

        <Link
          to="/claims"
          className="card hover:shadow-md transition-shadow cursor-pointer group"
        >
          <div className="flex items-center gap-4">
            <div className="w-12 h-12 bg-gray-100 rounded-lg flex items-center justify-center group-hover:bg-gray-200 transition-colors">
              <svg className="w-6 h-6 text-gray-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
              </svg>
            </div>
            <div>
              <h3 className="font-semibold text-gray-900">Browse Claims</h3>
              <p className="text-sm text-gray-600 mt-1">View and filter all claims</p>
            </div>
          </div>
        </Link>
      </div>
    </div>
  )
}

function cn(...classes: (string | undefined | null | false)[]) {
  return classes.filter(Boolean).join(' ')
}
