import { createContext, useContext, useEffect, useState, ReactNode } from 'react'
import { ClaimStatus, RiskLevel } from '@/types'

interface UserPreferences {
  // Display preferences
  defaultPageSize: number
  autoRefresh: boolean
  refreshInterval: number

  // Claims list preferences
  claimsSortBy: string
  claimsSortOrder: 'asc' | 'desc'
  claimsColumns: string[]

  // Filtering preferences
  defaultRiskFilter: RiskLevel | ''
  defaultStatusFilter: ClaimStatus | ''

  // Network visualization preferences
  networkLayout: 'force' | 'hierarchical' | 'circular'
  nodeSize: 'small' | 'medium' | 'large'
  showLabels: boolean

  // Notification preferences
  emailNotifications: boolean
  highRiskAlerts: boolean
}

const DEFAULT_PREFERENCES: UserPreferences = {
  defaultPageSize: 20,
  autoRefresh: false,
  refreshInterval: 30000,

  claimsSortBy: 'claim_date',
  claimsSortOrder: 'desc',
  claimsColumns: ['claim_id', 'policy_number', 'amount', 'risk_level', 'status', 'claim_date'],

  defaultRiskFilter: '',
  defaultStatusFilter: '',

  networkLayout: 'force',
  nodeSize: 'medium',
  showLabels: true,

  emailNotifications: false,
  highRiskAlerts: true,
}

interface PreferencesContextType {
  preferences: UserPreferences
  updatePreferences: (updates: Partial<UserPreferences>) => void
  resetPreferences: () => void
}

const PreferencesContext = createContext<PreferencesContextType | undefined>(undefined)
const PREFS_KEY = 'ghost-network-preferences'

export function PreferencesProvider({ children }: { children: ReactNode }) {
  const [preferences, setPreferences] = useState<UserPreferences>(() => {
    // Load from localStorage
    const stored = localStorage.getItem(PREFS_KEY)
    if (stored) {
      try {
        return { ...DEFAULT_PREFERENCES, ...JSON.parse(stored) }
      } catch {
        return DEFAULT_PREFERENCES
      }
    }
    return DEFAULT_PREFERENCES
  })

  useEffect(() => {
    // Save to localStorage when preferences change
    localStorage.setItem(PREFS_KEY, JSON.stringify(preferences))
  }, [preferences])

  const updatePreferences = (updates: Partial<UserPreferences>) => {
    setPreferences(prev => ({ ...prev, ...updates }))
  }

  const resetPreferences = () => {
    setPreferences(DEFAULT_PREFERENCES)
  }

  return (
    <PreferencesContext.Provider value={{ preferences, updatePreferences, resetPreferences }}>
      {children}
    </PreferencesContext.Provider>
  )
}

export function usePreferences() {
  const context = useContext(PreferencesContext)
  if (context === undefined) {
    throw new Error('usePreferences must be used within a PreferencesProvider')
  }
  return context
}
