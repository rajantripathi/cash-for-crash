/**
 * Export utilities for Ghost Network frontend.
 * Provides functions to export data to CSV and PDF formats.
 */

import type { ClaimScore, ClaimDetail } from '@/types'


/**
 * Export claims data to CSV format
 */
export function exportClaimsToCSV(claims: ClaimDetail[], filename: string = 'claims.csv'): void {
  if (claims.length === 0) {
    return
  }

  // Define CSV headers
  const headers = [
    'Claim ID',
    'Policy Number',
    'Claim Date',
    'Claim Type',
    'Status',
    'Amount',
    'Estimated Damage',
    'Driver Age',
    'Vehicle Make',
    'Vehicle Model',
    'Vehicle Year',
    'Location',
    'Has Repair Shop',
    'Witness Count',
  ]

  // Convert claims to CSV rows
  const rows = claims.map(claim => [
    claim.claim_id,
    claim.policy_number,
    new Date(claim.claim_date).toLocaleDateString(),
    claim.claim_type,
    claim.status,
    claim.amount.toString(),
    claim.estimated_damage.toString(),
    claim.driver.age?.toString() || 'N/A',
    claim.vehicle.make || 'N/A',
    claim.vehicle.model || 'N/A',
    claim.vehicle.year?.toString() || 'N/A',
    `${claim.location.city || ''}, ${claim.location.state || ''}`,
    claim.repair_shop ? 'Yes' : 'No',
    claim.witnesses?.length.toString() || '0',
  ])

  // Combine headers and rows
  const csvContent = [
    headers.join(','),
    ...rows.map(row => row.map(cell => `"${cell}"`).join(',')),
  ].join('\n')

  // Create blob and download
  const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' })
  const link = document.createElement('a')
  const url = URL.createObjectURL(blob)

  link.setAttribute('href', url)
  link.setAttribute('download', filename)
  link.style.visibility = 'hidden'

  document.body.appendChild(link)
  link.click()
  document.body.removeChild(link)

  URL.revokeObjectURL(url)
}


/**
 * Export fraud scores to CSV format
 */
export function exportScoresToCSV(scores: ClaimScore[], filename: string = 'fraud_scores.csv'): void {
  if (scores.length === 0) {
    return
  }

  const headers = [
    'Claim ID',
    'Fraud Probability',
    'Risk Level',
    'Confidence',
    'Primary Factors',
    'Component Size',
    'Neighbor Count',
    'Has Cycles',
    'Timestamp',
  ]

  const rows = scores.map(score => [
    score.claim_id,
    (score.fraud_probability * 100).toFixed(2) + '%',
    score.risk_level,
    (score.confidence * 100).toFixed(2) + '%',
    score.primary_factors.join('; '),
    score.network_summary.component_size.toString(),
    score.network_summary.neighbor_count.toString(),
    score.network_summary.has_cycles ? 'Yes' : 'No',
    new Date(score.timestamp).toLocaleString(),
  ])

  const csvContent = [
    headers.join(','),
    ...rows.map(row => row.map(cell => `"${cell}"`).join(',')),
  ].join('\n')

  const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' })
  const link = document.createElement('a')
  const url = URL.createObjectURL(blob)

  link.setAttribute('href', url)
  link.setAttribute('download', filename)
  link.style.visibility = 'hidden'

  document.body.appendChild(link)
  link.click()
  document.body.removeChild(link)

  URL.revokeObjectURL(url)
}


/**
 * Export investigation report to PDF
 * Note: This is a simplified version that uses browser print
 * For full PDF generation, consider using jsPDF or similar library
 */
export function exportReportToPDF(claimId: string): void {
  // Get current page content
  const content = document.getElementById('investigation-report')
  if (!content) {
    return
  }

  // Create a new window for printing
  const printWindow = window.open('', '_blank')
  if (!printWindow) {
    return
  }

  // Copy styles
  printWindow.document.write(`
    <!DOCTYPE html>
    <html>
    <head>
      <title>Investigation Report - ${claimId}</title>
      <style>
        body { font-family: Arial, sans-serif; padding: 40px; }
        .card { border: 1px solid #e5e7eb; border-radius: 8px; padding: 24px; margin-bottom: 20px; }
        .badge-success { background: #dcfce7; color: #166534; padding: 4px 12px; border-radius: 9999px; }
        .badge-warning { background: #fef3c7; color: #92400e; padding: 4px 12px; border-radius: 9999px; }
        .badge-danger { background: #fee2e2; color: #991b1b; padding: 4px 12px; border-radius: 9999px; }
        h1, h2, h3 { margin-top: 0; }
        ul { margin: 0; padding-left: 20px; }
        li { margin: 4px 0; }
        @media print {
          body { padding: 0; }
          .no-print { display: none; }
        }
      </style>
    </head>
    <body>
      ${content.innerHTML}
    </body>
    </html>
  `)

  printWindow.document.close()

  // Wait for content to load, then print
  setTimeout(() => {
    printWindow.print()
    printWindow.close()
  }, 500)
}


/**
 * Export network visualization as image
 */
export function exportNetworkAsImage(claimId: string): void {
  const svgElement = document.querySelector('svg[data-network-viz]')
  if (!svgElement) {
    return
  }

  // Clone the SVG
  const serializer = new XMLSerializer()
  const svgString = serializer.serializeToString(svgElement)
  const svgBlob = new Blob([svgString], { type: 'image/svg+xml;charset=utf-8' })

  // Create canvas
  const canvas = document.createElement('canvas')
  const ctx = canvas.getContext('2d')
  if (!ctx) {
    return
  }

  // Get SVG dimensions
  const svgRect = svgElement.getBoundingClientRect()
  canvas.width = svgRect.width
  canvas.height = svgRect.height

  // Create image from SVG
  const img = new Image()
  const url = URL.createObjectURL(svgBlob)

  img.onload = () => {
    // Draw to canvas
    ctx.drawImage(img, 0, 0)
    URL.revokeObjectURL(url)

    // Export as PNG
    canvas.toBlob((blob) => {
      if (blob) {
        const link = document.createElement('a')
        const downloadUrl = URL.createObjectURL(blob)

        link.setAttribute('href', downloadUrl)
        link.setAttribute('download', `network-${claimId}.png`)
        link.style.visibility = 'hidden'

        document.body.appendChild(link)
        link.click()
        document.body.removeChild(link)

        URL.revokeObjectURL(downloadUrl)
      }
    })
  }

  img.src = url
}


/**
 * Print claims list
 */
export function printClaimsList(claims: ClaimDetail[]): void {
  if (claims.length === 0) {
    return
  }

  // Create printable HTML
  const printWindow = window.open('', '_blank')
  if (!printWindow) {
    return
  }

  const rows = claims.map(claim => `
    <tr>
      <td style="padding: 8px; border: 1px solid #e5e7eb;">${claim.claim_id}</td>
      <td style="padding: 8px; border: 1px solid #e5e7eb;">$${claim.amount.toLocaleString()}</td>
      <td style="padding: 8px; border: 1px solid #e5e7eb;">${claim.claim_type}</td>
      <td style="padding: 8px; border: 1px solid #e5e7eb;">${claim.status}</td>
      <td style="padding: 8px; border: 1px solid #e5e7eb;">${new Date(claim.claim_date).toLocaleDateString()}</td>
    </tr>
  `).join('')

  printWindow.document.write(`
    <!DOCTYPE html>
    <html>
    <head>
      <title>Claims List</title>
      <style>
        body { font-family: Arial, sans-serif; padding: 40px; }
        table { width: 100%; border-collapse: collapse; }
        th { background: #f3f4f6; padding: 8px; border: 1px solid #e5e7eb; text-align: left; }
        @page { size: landscape; }
      </style>
    </head>
    <body>
      <h1>Claims List</h1>
      <p>Total: ${claims.length} claims</p>
      <table>
        <thead>
          <tr>
            <th>Claim ID</th>
            <th>Amount</th>
            <th>Type</th>
            <th>Status</th>
            <th>Date</th>
          </tr>
        </thead>
        <tbody>
          ${rows}
        </tbody>
      </table>
      <script>
        window.onload = function() { window.print(); window.close(); }
      </script>
    </body>
    </html>
  `)

  printWindow.document.close()
}
