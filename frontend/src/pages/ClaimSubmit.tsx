import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { useNavigate } from 'react-router-dom'
import { claimsApi, handleApiError } from '@/services/api'
import type { ClaimSubmit } from '@/types'
import { AlertCircle, CheckCircle, Loader2 } from 'lucide-react'

type FormData = Omit<ClaimSubmit, 'claim_id' | 'witnesses'> & {
  witnesses: Array<{ relationship: string }>
}

const initialFormData: FormData = {
  policy_number: '',
  claim_date: new Date().toISOString().split('T')[0],
  claim_type: 'collision',
  amount: 0,
  estimated_damage: 0,
  driver: {
    age: undefined,
    license_number: '',
  },
  vehicle: {
    vin: '',
    make: '',
    model: '',
    year: undefined,
  },
  location: {
    latitude: 0,
    longitude: 0,
    city: '',
    state: '',
  },
  repair_shop: {
    name: '',
    address: '',
  },
  witnesses: [],
}

export default function ClaimSubmit() {
  const navigate = useNavigate()
  const [formData, setFormData] = useState<FormData>(initialFormData)
  const [error, setError] = useState<string | null>(null)
  const [success, setSuccess] = useState(false)

  const scoreMutation = useMutation({
    mutationFn: (data: ClaimSubmit) => claimsApi.scoreClaim(data),
    onSuccess: (result) => {
      setSuccess(true)
      setError(null)
      // Navigate to network view after short delay
      setTimeout(() => {
        navigate(`/network/${result.claim_id}`)
      }, 1500)
    },
    onError: (err) => {
      setError(handleApiError(err))
      setSuccess(false)
    },
  })

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setError(null)
    setSuccess(false)

    // Validate required fields
    if (!formData.policy_number || !formData.amount || formData.amount <= 0) {
      setError('Please fill in all required fields')
      return
    }

    // Convert to ClaimSubmit format
    const claimData: ClaimSubmit = {
      claim_id: `CLM-${Date.now()}`,
      ...formData,
      amount: Number(formData.amount),
      estimated_damage: Number(formData.estimated_damage),
      location: {
        ...formData.location,
        latitude: Number(formData.location.latitude),
        longitude: Number(formData.location.longitude),
      },
      witnesses: formData.witnesses.filter(w => w.relationship),
    }

    scoreMutation.mutate(claimData)
  }

  const updateField = (
    field: string,
    value: string | number | undefined,
    nested?: 'driver' | 'vehicle' | 'location' | 'repair_shop'
  ) => {
    setFormData(prev => {
      if (nested) {
        const nestedValue = prev[nested]
        return {
          ...prev,
          [nested]: {
            ...(nestedValue && typeof nestedValue === 'object' ? nestedValue : {}),
            [field]: value,
          },
        }
      }
      return { ...prev, [field]: value }
    })
  }

  return (
    <div className="max-w-3xl mx-auto animate-fade-in">
      {/* Header */}
      <div className="mb-8">
        <h2 className="text-2xl font-bold text-gray-900">Submit Claim for Analysis</h2>
        <p className="text-gray-600 mt-1">
          Enter claim details to analyze fraud risk using AI and network analysis
        </p>
      </div>

      {/* Success Message */}
      {success && (
        <div className="mb-6 p-4 bg-success-50 border border-success-200 rounded-md flex items-center gap-3">
          <CheckCircle className="w-5 h-5 text-success-600" />
          <div>
            <p className="font-medium text-success-900">Claim submitted successfully!</p>
            <p className="text-sm text-success-700">Redirecting to analysis...</p>
          </div>
        </div>
      )}

      {/* Error Message */}
      {error && (
        <div className="mb-6 p-4 bg-danger-50 border border-danger-200 rounded-md flex items-center gap-3">
          <AlertCircle className="w-5 h-5 text-danger-600" />
          <p className="text-danger-900">{error}</p>
        </div>
      )}

      {/* Form */}
      <form onSubmit={handleSubmit} className="space-y-6">
        {/* Claim Information */}
        <div className="card">
          <h3 className="text-lg font-semibold text-gray-900 mb-4">Claim Information</h3>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {/* Policy Number */}
            <div>
              <label className="label">Policy Number *</label>
              <input
                type="text"
                className="input"
                value={formData.policy_number}
                onChange={(e) => updateField('policy_number', e.target.value)}
                placeholder="e.g., POL-12345"
                required
              />
            </div>

            {/* Claim Date */}
            <div>
              <label className="label">Claim Date *</label>
              <input
                type="date"
                className="input"
                value={formData.claim_date}
                onChange={(e) => updateField('claim_date', e.target.value)}
                required
              />
            </div>

            {/* Claim Type */}
            <div>
              <label className="label">Claim Type</label>
              <select
                className="select"
                value={formData.claim_type}
                onChange={(e) => updateField('claim_type', e.target.value)}
              >
                <option value="collision">Collision</option>
                <option value="comprehensive">Comprehensive</option>
                <option value="liability">Liability</option>
                <option value="other">Other</option>
              </select>
            </div>

            {/* Amount */}
            <div>
              <label className="label">Claim Amount ($) *</label>
              <input
                type="number"
                className="input"
                value={formData.amount}
                onChange={(e) => updateField('amount', e.target.value)}
                placeholder="0.00"
                min="0"
                step="0.01"
                required
              />
            </div>

            {/* Estimated Damage */}
            <div>
              <label className="label">Estimated Damage ($)</label>
              <input
                type="number"
                className="input"
                value={formData.estimated_damage}
                onChange={(e) => updateField('estimated_damage', e.target.value)}
                placeholder="0.00"
                min="0"
                step="0.01"
              />
            </div>
          </div>
        </div>

        {/* Driver Information */}
        <div className="card">
          <h3 className="text-lg font-semibold text-gray-900 mb-4">Driver Information</h3>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {/* Age */}
            <div>
              <label className="label">Driver Age</label>
              <input
                type="number"
                className="input"
                value={formData.driver.age || ''}
                onChange={(e) => updateField('age', e.target.value ? parseInt(e.target.value) : undefined, 'driver')}
                placeholder="e.g., 35"
                min="16"
                max="120"
              />
            </div>

            {/* License Number */}
            <div>
              <label className="label">License Number</label>
              <input
                type="text"
                className="input"
                value={formData.driver.license_number}
                onChange={(e) => updateField('license_number', e.target.value, 'driver')}
                placeholder="e.g., LIC-12345"
              />
            </div>
          </div>
        </div>

        {/* Vehicle Information */}
        <div className="card">
          <h3 className="text-lg font-semibold text-gray-900 mb-4">Vehicle Information</h3>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {/* VIN */}
            <div>
              <label className="label">VIN</label>
              <input
                type="text"
                className="input"
                value={formData.vehicle.vin}
                onChange={(e) => updateField('vin', e.target.value, 'vehicle')}
                placeholder="Vehicle Identification Number"
              />
            </div>

            {/* Year */}
            <div>
              <label className="label">Year</label>
              <input
                type="number"
                className="input"
                value={formData.vehicle.year || ''}
                onChange={(e) => updateField('year', e.target.value ? parseInt(e.target.value) : undefined, 'vehicle')}
                placeholder="e.g., 2020"
                min="1900"
                max={new Date().getFullYear() + 1}
              />
            </div>

            {/* Make */}
            <div>
              <label className="label">Make</label>
              <input
                type="text"
                className="input"
                value={formData.vehicle.make}
                onChange={(e) => updateField('make', e.target.value, 'vehicle')}
                placeholder="e.g., Honda"
              />
            </div>

            {/* Model */}
            <div>
              <label className="label">Model</label>
              <input
                type="text"
                className="input"
                value={formData.vehicle.model}
                onChange={(e) => updateField('model', e.target.value, 'vehicle')}
                placeholder="e.g., Accord"
              />
            </div>
          </div>
        </div>

        {/* Location Information */}
        <div className="card">
          <h3 className="text-lg font-semibold text-gray-900 mb-4">Location Information</h3>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {/* Latitude */}
            <div>
              <label className="label">Latitude *</label>
              <input
                type="number"
                className="input"
                value={formData.location.latitude}
                onChange={(e) => updateField('latitude', e.target.value, 'location')}
                placeholder="e.g., 40.7128"
                step="any"
                required
              />
            </div>

            {/* Longitude */}
            <div>
              <label className="label">Longitude *</label>
              <input
                type="number"
                className="input"
                value={formData.location.longitude}
                onChange={(e) => updateField('longitude', e.target.value, 'location')}
                placeholder="e.g., -74.0060"
                step="any"
                required
              />
            </div>

            {/* City */}
            <div>
              <label className="label">City</label>
              <input
                type="text"
                className="input"
                value={formData.location.city}
                onChange={(e) => updateField('city', e.target.value, 'location')}
                placeholder="e.g., New York"
              />
            </div>

            {/* State */}
            <div>
              <label className="label">State</label>
              <input
                type="text"
                className="input"
                value={formData.location.state}
                onChange={(e) => updateField('state', e.target.value, 'location')}
                placeholder="e.g., NY"
              />
            </div>
          </div>
        </div>

        {/* Repair Shop (Optional) */}
        <div className="card">
          <h3 className="text-lg font-semibold text-gray-900 mb-4">
            Repair Shop <span className="text-sm font-normal text-gray-500">(Optional)</span>
          </h3>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {/* Name */}
            <div>
              <label className="label">Shop Name</label>
              <input
                type="text"
                className="input"
                value={formData.repair_shop?.name || ''}
                onChange={(e) => updateField('name', e.target.value, 'repair_shop')}
                placeholder="e.g., Quick Fix Auto"
              />
            </div>

            {/* Address */}
            <div>
              <label className="label">Address</label>
              <input
                type="text"
                className="input"
                value={formData.repair_shop?.address || ''}
                onChange={(e) => updateField('address', e.target.value, 'repair_shop')}
                placeholder="Street address"
              />
            </div>
          </div>
        </div>

        {/* Submit Button */}
        <div className="flex justify-end gap-4">
          <button
            type="button"
            onClick={() => navigate('/dashboard')}
            className="btn btn-outline"
            disabled={scoreMutation.isPending}
          >
            Cancel
          </button>
          <button
            type="submit"
            className="btn btn-primary"
            disabled={scoreMutation.isPending}
          >
            {scoreMutation.isPending ? (
              <>
                <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                Analyzing...
              </>
            ) : (
              'Analyze Claim'
            )}
          </button>
        </div>
      </form>
    </div>
  )
}
