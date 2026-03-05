import { useEffect, useRef, useState } from 'react'
import { useParams, useNavigate, Link } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import * as d3 from 'd3'
import { claimsApi } from '@/services/api'
import type { NetworkNode, NetworkEdge, ClaimScore, RiskLevel } from '@/types'
import { AlertTriangle, ArrowLeft, RefreshCw } from 'lucide-react'

export default function NetworkViz() {
  const { claimId } = useParams<{ claimId: string }>()
  const navigate = useNavigate()
  const svgRef = useRef<SVGSVGElement>(null)
  const [selectedNode, setSelectedNode] = useState<NetworkNode | null>(null)

  const { data: score, isLoading: scoreLoading } = useQuery({
    queryKey: ['claim', claimId, 'score'],
    queryFn: () => claimsApi.scoreClaim({
      policy_number: claimId || '',
      claim_date: new Date().toISOString(),
      claim_type: 'collision',
      amount: 0,
      estimated_damage: 0,
      location: { latitude: 0, longitude: 0 },
    }),
    enabled: !!claimId,
  })

  const { data: network, isLoading: networkLoading } = useQuery({
    queryKey: ['claim', claimId, 'network'],
    queryFn: () => claimsApi.getNetwork(claimId!),
    enabled: !!claimId,
  })

  useEffect(() => {
    if (!network || !svgRef.current) return

    const svg = d3.select(svgRef.current)
    svg.selectAll('*').remove()

    const width = svgRef.current.clientWidth
    const height = 600

    const g = svg.append('g')

    // Zoom behavior
    const zoom = d3.zoom<SVGSVGElement, unknown>()
      .scaleExtent([0.1, 4])
      .on('zoom', (event) => {
        g.attr('transform', event.transform)
      })
    svg.call(zoom)

    // Create simulation
    const simulation = d3.forceSimulation(network.nodes as any)
      .force('link', d3.forceLink(network.edges as any)
        .id((d: any) => d.id)
        .distance(100))
      .force('charge', d3.forceManyBody().strength(-300))
      .force('center', d3.forceCenter(width / 2, height / 2))
      .force('collision', d3.forceCollide().radius(30))

    // Create links
    const link = g.append('g')
      .selectAll('line')
      .data(network.edges)
      .join('line')
      .attr('stroke', '#94a3b8')
      .attr('stroke-width', 2)
      .attr('stroke-opacity', 0.6)

    // Create nodes
    const node = g.append('g')
      .selectAll('g')
      .data(network.nodes)
      .join('g')
      .attr('cursor', 'pointer')
      .call(d3.drag<SVGGElement, any>()
        .on('start', (event, d) => {
          if (!event.active) simulation.alphaTarget(0.3).restart()
          d.fx = d.x
          d.fy = d.y
        })
        .on('drag', (event, d) => {
          d.fx = event.x
          d.fy = event.y
        })
        .on('end', (event, d) => {
          if (!event.active) simulation.alphaTarget(0)
          d.fx = null
          d.fy = null
        }) as any
      )

    // Node circles
    node.append('circle')
      .attr('r', 20)
      .attr('fill', (d: any) => getNodeColor(d.type))
      .attr('stroke', '#fff')
      .attr('stroke-width', 2)

    // Node labels
    node.append('text')
      .text((d: any) => d.label?.substring(0, 10) || d.id.substring(0, 8))
      .attr('x', 0)
      .attr('y', 30)
      .attr('text-anchor', 'middle')
      .attr('font-size', '10px')
      .attr('fill', '#475569')

    // Node click handler
    node.on('click', (event, d: any) => {
      setSelectedNode(d)
    })

    // Update positions on tick
    simulation.on('tick', () => {
      link
        .attr('x1', (d: any) => d.source.x)
        .attr('y1', (d: any) => d.source.y)
        .attr('x2', (d: any) => d.target.x)
        .attr('y2', (d: any) => d.target.y)

      node
        .attr('transform', (d: any) => `translate(${d.x},${d.y})`)
    })

    return () => {
      simulation.stop()
    }
  }, [network])

  const getNodeColor = (type: string) => {
    const colors: Record<string, string> = {
      claim: '#3b82f6',
      driver: '#10b981',
      vehicle: '#f59e0b',
      location: '#8b5cf6',
      repair_shop: '#ef4444',
      witness: '#06b6d4',
    }
    return colors[type] || '#6b7280'
  }

  if (scoreLoading || networkLoading) {
    return (
      <div className="flex items-center justify-center h-96">
        <div className="text-center">
          <RefreshCw className="w-8 h-8 text-primary-600 animate-spin mx-auto mb-4" />
          <p className="text-gray-600">Loading network visualization...</p>
        </div>
      </div>
    )
  }

  return (
    <div className="space-y-6 animate-fade-in">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-4">
          <button
            onClick={() => navigate(-1)}
            className="p-2 hover:bg-gray-100 rounded-lg"
          >
            <ArrowLeft className="w-5 h-5 text-gray-600" />
          </button>
          <div>
            <h2 className="text-2xl font-bold text-gray-900">Network Analysis</h2>
            <p className="text-gray-600 mt-1">Claim ID: {claimId}</p>
          </div>
        </div>
      </div>

      {/* Risk Score */}
      {score && (
        <div className={cn(
          'card border-l-4',
          score.risk_level === 'HIGH' ? 'border-danger-500' :
          score.risk_level === 'MEDIUM' ? 'border-warning-500' :
          'border-success-500'
        )}>
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-4">
              <div className={cn(
                'w-12 h-12 rounded-full flex items-center justify-center',
                score.risk_level === 'HIGH' ? 'bg-danger-100' :
                score.risk_level === 'MEDIUM' ? 'bg-warning-100' :
                'bg-success-100'
              )}>
                <AlertTriangle className={cn(
                  'w-6 h-6',
                  score.risk_level === 'HIGH' ? 'text-danger-600' :
                  score.risk_level === 'MEDIUM' ? 'text-warning-600' :
                  'text-success-600'
                )} />
              </div>
              <div>
                <div className="text-sm text-gray-600">Risk Assessment</div>
                <div className="text-2xl font-bold text-gray-900">
                  {score.risk_level} Risk
                </div>
              </div>
            </div>
            <div className="text-right">
              <div className="text-sm text-gray-600">Fraud Probability</div>
              <div className="text-2xl font-bold text-gray-900">
                {(score.fraud_probability * 100).toFixed(1)}%
              </div>
            </div>
          </div>

          {/* Primary Factors */}
          {score.primary_factors.length > 0 && (
            <div className="mt-4 pt-4 border-t border-gray-200">
              <div className="text-sm font-medium text-gray-700 mb-2">Key Risk Factors:</div>
              <ul className="space-y-1">
                {score.primary_factors.map((factor, i) => (
                  <li key={i} className="text-sm text-gray-600 flex items-center gap-2">
                    <span className="w-1.5 h-1.5 rounded-full bg-primary-500" />
                    {factor}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}

      {/* Network Visualization */}
      <div className="card">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-lg font-semibold text-gray-900">Claim Network</h3>
          <Link
            to={`/investigation/${claimId}`}
            className="btn btn-primary text-sm"
          >
            View Full Investigation
          </Link>
        </div>

        <div className="rounded-lg border border-gray-200 overflow-hidden">
          <svg
            ref={svgRef}
            width="100%"
            height={600}
            className="bg-gray-50"
          />
        </div>

        {/* Legend */}
        <div className="flex flex-wrap gap-4 mt-4">
          <div className="flex items-center gap-2">
            <div className="w-4 h-4 rounded-full bg-blue-500" />
            <span className="text-sm text-gray-600">Claim</span>
          </div>
          <div className="flex items-center gap-2">
            <div className="w-4 h-4 rounded-full bg-green-500" />
            <span className="text-sm text-gray-600">Driver</span>
          </div>
          <div className="flex items-center gap-2">
            <div className="w-4 h-4 rounded-full bg-amber-500" />
            <span className="text-sm text-gray-600">Vehicle</span>
          </div>
          <div className="flex items-center gap-2">
            <div className="w-4 h-4 rounded-full bg-purple-500" />
            <span className="text-sm text-gray-600">Location</span>
          </div>
          <div className="flex items-center gap-2">
            <div className="w-4 h-4 rounded-full bg-red-500" />
            <span className="text-sm text-gray-600">Repair Shop</span>
          </div>
          <div className="flex items-center gap-2">
            <div className="w-4 h-4 rounded-full bg-cyan-500" />
            <span className="text-sm text-gray-600">Witness</span>
          </div>
        </div>
      </div>

      {/* Selected Node Details */}
      {selectedNode && (
        <div className="card">
          <h3 className="text-lg font-semibold text-gray-900 mb-4">
            Node Details: {selectedNode.label}
          </h3>
          <div className="space-y-2">
            <div className="text-sm">
              <span className="font-medium text-gray-700">Type:</span>{' '}
              <span className="text-gray-900 capitalize">{selectedNode.type}</span>
            </div>
            <div className="text-sm">
              <span className="font-medium text-gray-700">ID:</span>{' '}
              <span className="text-gray-900 font-mono">{selectedNode.id}</span>
            </div>
            {selectedNode.data && Object.keys(selectedNode.data).length > 0 && (
              <div className="mt-3 pt-3 border-t border-gray-200">
                <div className="text-sm font-medium text-gray-700 mb-2">Additional Data:</div>
                <div className="grid grid-cols-2 gap-2">
                  {Object.entries(selectedNode.data).map(([key, value]) => (
                    <div key={key} className="text-sm">
                      <span className="text-gray-600">{key}:</span>{' '}
                      <span className="text-gray-900">{String(value)}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  )
}

function cn(...classes: (string | undefined | null | false)[]) {
  return classes.filter(Boolean).join(' ')
}
