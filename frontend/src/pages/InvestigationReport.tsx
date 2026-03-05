import { useParams, useNavigate, Link } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { investigationApi, handleApiError } from '@/services/api'
import type { InvestigationReport } from '@/types'
import {
  ArrowLeft,
  FileText,
  AlertTriangle,
  CheckCircle,
  Clock,
  Users,
  Network,
  Search,
} from 'lucide-react'

export default function InvestigationReport() {
  const { claimId } = useParams<{ claimId: string }>()
  const navigate = useNavigate()

  const { data: report, isLoading, error } = useQuery({
    queryKey: ['investigation', claimId],
    queryFn: () => investigationApi.getReport(claimId!),
    enabled: !!claimId,
    retry: false,
  })

  if (isLoading) {
    return (
      <div className="flex items-center justify-center h-96">
        <div className="text-center">
          <div className="w-12 h-12 border-4 border-primary-200 border-t-primary-600 rounded-full animate-spin mx-auto mb-4" />
          <p className="text-gray-600">Loading investigation report...</p>
        </div>
      </div>
    )
  }

  if (error) {
    return (
      <div className="max-w-2xl mx-auto">
        <div className="card border-l-4 border-danger-500">
          <div className="flex items-center gap-3">
            <AlertTriangle className="w-6 h-6 text-danger-600" />
            <div>
              <h3 className="font-semibold text-danger-900">Investigation Not Found</h3>
              <p className="text-danger-700 text-sm mt-1">{handleApiError(error)}</p>
            </div>
          </div>
          <div className="mt-4 flex gap-3">
            <button
              onClick={() => navigate(-1)}
              className="btn btn-outline text-sm"
            >
              Go Back
            </button>
            <Link
              to={`/network/${claimId}`}
              className="btn btn-primary text-sm"
            >
              View Network Analysis
            </Link>
          </div>
        </div>
      </div>
    )
  }

  if (!report) {
    return null
  }

  const priorityColors = {
    LOW: 'bg-success-100 text-success-800 border-success-200',
    MEDIUM: 'bg-warning-100 text-warning-800 border-warning-200',
    HIGH: 'bg-danger-100 text-danger-800 border-danger-200',
    CRITICAL: 'bg-danger-100 text-danger-800 border-danger-200',
  }

  return (
    <div className="max-w-4xl mx-auto space-y-6 animate-fade-in">
      {/* Header */}
      <div className="flex items-center gap-4">
        <button
          onClick={() => navigate(-1)}
          className="p-2 hover:bg-gray-100 rounded-lg"
        >
          <ArrowLeft className="w-5 h-5 text-gray-600" />
        </button>
        <div>
          <h2 className="text-2xl font-bold text-gray-900">Investigation Report</h2>
          <p className="text-gray-600 mt-1">Claim ID: {claimId}</p>
        </div>
      </div>

      {/* Summary Card */}
      <div className={cn(
        'card border-l-4',
        report.risk_level === 'HIGH' ? 'border-danger-500' :
        report.risk_level === 'MEDIUM' ? 'border-warning-500' :
        'border-success-500'
      )}>
        <div className="flex items-start justify-between">
          <div className="flex items-start gap-4">
            <div className={cn(
              'w-12 h-12 rounded-lg flex items-center justify-center',
              report.risk_level === 'HIGH' ? 'bg-danger-100' :
              report.risk_level === 'MEDIUM' ? 'bg-warning-100' :
              'bg-success-100'
            )}>
              {report.risk_level === 'HIGH' ? (
                <AlertTriangle className="w-6 h-6 text-danger-600" />
              ) : (
                <CheckCircle className={cn(
                  'w-6 h-6',
                  report.risk_level === 'MEDIUM' ? 'text-warning-600' : 'text-success-600'
                )} />
              )}
            </div>
            <div>
              <div className="flex items-center gap-3">
                <h3 className="text-lg font-semibold text-gray-900">Investigation Summary</h3>
                <span className={cn(
                  'px-2.5 py-0.5 rounded-full text-xs font-medium border',
                  priorityColors[report.priority as keyof typeof priorityColors] || priorityColors.LOW
                )}>
                  {report.priority} Priority
                </span>
              </div>
              <p className="text-gray-700 mt-2">{report.summary}</p>
            </div>
          </div>
          <div className="text-right">
            <div className="text-sm text-gray-600">Fraud Probability</div>
            <div className="text-3xl font-bold text-gray-900">
              {(report.fraud_probability * 100).toFixed(1)}%
            </div>
          </div>
        </div>
      </div>

      {/* Recommendations */}
      {report.recommendations.length > 0 && (
        <div className="card">
          <div className="flex items-center gap-3 mb-4">
            <CheckCircle className="w-5 h-5 text-primary-600" />
            <h3 className="text-lg font-semibold text-gray-900">Recommendations</h3>
          </div>
          <ul className="space-y-3">
            {report.recommendations.map((rec, i) => (
              <li key={i} className="flex items-start gap-3">
                <span className="flex-shrink-0 w-6 h-6 rounded-full bg-primary-100 text-primary-700 text-sm font-medium flex items-center justify-center">
                  {i + 1}
                </span>
                <span className="text-gray-700">{rec}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Agent Results */}
      <div className="card">
        <div className="flex items-center gap-3 mb-6">
          <Users className="w-5 h-5 text-primary-600" />
          <h3 className="text-lg font-semibold text-gray-900">Agent Analysis Results</h3>
        </div>

        <div className="space-y-6">
          {/* Network Analyst */}
          {report.agent_results.network_analyst && (
            <div className="border border-gray-200 rounded-lg p-4">
              <div className="flex items-center gap-2 mb-3">
                <Network className="w-5 h-5 text-primary-600" />
                <h4 className="font-medium text-gray-900">Network Analyst</h4>
              </div>
              <div className="text-sm text-gray-700 space-y-1">
                {Object.entries(report.agent_results.network_analyst).map(([key, value]) => (
                  <div key={key} className="flex justify-between">
                    <span className="text-gray-600 capitalize">{key.replace(/_/g, ' ')}:</span>
                    <span className="font-medium">{String(value)}</span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Pattern Matcher */}
          {report.agent_results.pattern_matcher && (
            <div className="border border-gray-200 rounded-lg p-4">
              <div className="flex items-center gap-2 mb-3">
                <Search className="w-5 h-5 text-primary-600" />
                <h4 className="font-medium text-gray-900">Pattern Matcher</h4>
              </div>
              <div className="text-sm text-gray-700 space-y-1">
                {Object.entries(report.agent_results.pattern_matcher).map(([key, value]) => (
                  <div key={key} className="flex justify-between">
                    <span className="text-gray-600 capitalize">{key.replace(/_/g, ' ')}:</span>
                    <span className="font-medium">{String(value)}</span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Evidence Gatherer */}
          {report.agent_results.evidence_gatherer && (
            <div className="border border-gray-200 rounded-lg p-4">
              <div className="flex items-center gap-2 mb-3">
                <FileText className="w-5 h-5 text-primary-600" />
                <h4 className="font-medium text-gray-900">Evidence Gatherer</h4>
              </div>
              <div className="text-sm text-gray-700 space-y-1">
                {Object.entries(report.agent_results.evidence_gatherer).map(([key, value]) => (
                  <div key={key} className="flex justify-between">
                    <span className="text-gray-600 capitalize">{key.replace(/_/g, ' ')}:</span>
                    <span className="font-medium">{String(value)}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Full Report */}
      <div className="card">
        <div className="flex items-center justify-between mb-4">
          <div className="flex items-center gap-3">
            <FileText className="w-5 h-5 text-primary-600" />
            <h3 className="text-lg font-semibold text-gray-900">Full Investigation Report</h3>
          </div>
          <div className="flex items-center gap-2 text-sm text-gray-600">
            <Clock className="w-4 h-4" />
            {new Date(report.created_at).toLocaleString()}
          </div>
        </div>

        <div className="prose prose-sm max-w-none">
          <pre className="whitespace-pre-wrap text-sm text-gray-700 font-sans">
            {report.full_report}
          </pre>
        </div>
      </div>

      {/* Actions */}
      <div className="flex justify-between">
        <button
          onClick={() => navigate(-1)}
          className="btn btn-outline"
        >
          Back
        </button>
        <Link
          to={`/network/${claimId}`}
          className="btn btn-primary"
        >
          View Network Visualization
        </Link>
      </div>
    </div>
  )
}

function cn(...classes: (string | undefined | null | false)[]) {
  return classes.filter(Boolean).join(' ')
}
