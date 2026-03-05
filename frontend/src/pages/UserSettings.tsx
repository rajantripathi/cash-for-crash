import { useState } from 'react'
import { useTheme } from '@/contexts/ThemeContext'
import { usePreferences } from '@/contexts/UserPreferencesContext'
import { Moon, Sun, Save, RotateCcw } from 'lucide-react'

export default function UserSettings() {
  const { theme, toggleTheme } = useTheme()
  const { preferences, updatePreferences, resetPreferences } = usePreferences()

  const [isSaving, setIsSaving] = useState(false)
  const [saveMessage, setSaveMessage] = useState('')

  const handleSave = () => {
    setIsSaving(true)
    setSaveMessage('')

    // Simulate save
    setTimeout(() => {
      setIsSaving(false)
      setSaveMessage('Settings saved successfully!')
      setTimeout(() => setSaveMessage(''), 3000)
    }, 500)
  }

  const handleReset = () => {
    if (confirm('Are you sure you want to reset all settings to defaults?')) {
      resetPreferences()
      setSaveMessage('Settings reset to defaults')
      setTimeout(() => setSaveMessage(''), 3000)
    }
  }

  return (
    <div className="max-w-3xl mx-auto space-y-8 animate-fade-in">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-bold text-gray-900 dark:text-gray-100">Settings</h2>
          <p className="text-gray-600 dark:text-gray-400 mt-1">
            Customize your Ghost Network experience
          </p>
        </div>

        <div className="flex items-center gap-2">
          {saveMessage && (
            <span className="text-sm text-success-600 dark:text-success-400">{saveMessage}</span>
          )}
        </div>
      </div>

      {/* Appearance Section */}
      <div className="card">
        <h3 className="text-lg font-semibold text-gray-900 dark:text-gray-100 mb-6">Appearance</h3>

        {/* Theme Toggle */}
        <div className="flex items-center justify-between py-4 border-b border-gray-200 dark:border-gray-700">
          <div>
            <p className="font-medium text-gray-900 dark:text-gray-100">Theme</p>
            <p className="text-sm text-gray-600 dark:text-gray-400">
              Choose between light and dark mode
            </p>
          </div>
          <button
            onClick={toggleTheme}
            className="btn btn-outline gap-2"
          >
            {theme === 'dark' ? (
              <>
                <Sun className="w-4 h-4" />
                Light Mode
              </>
            ) : (
              <>
                <Moon className="w-4 h-4" />
                Dark Mode
              </>
            )}
          </button>
        </div>

        {/* Network Visualization Preferences */}
        <div className="py-4 border-b border-gray-200 dark:border-gray-700">
          <p className="font-medium text-gray-900 dark:text-gray-100 mb-2">Network Visualization</p>
          <p className="text-sm text-gray-600 dark:text-gray-400 mb-4">
            Customize how network graphs are displayed
          </p>

          <div className="space-y-4">
            <div>
              <label className="label">Layout</label>
              <select
                className="select"
                value={preferences.networkLayout}
                onChange={(e) => updatePreferences({ networkLayout: e.target.value as any })}
              >
                <option value="force">Force-directed</option>
                <option value="hierarchical">Hierarchical</option>
                <option value="circular">Circular</option>
              </select>
            </div>

            <div>
              <label className="label">Node Size</label>
              <select
                className="select"
                value={preferences.nodeSize}
                onChange={(e) => updatePreferences({ nodeSize: e.target.value as any })}
              >
                <option value="small">Small</option>
                <option value="medium">Medium</option>
                <option value="large">Large</option>
              </select>
            </div>

            <div className="flex items-center justify-between">
              <div>
                <label className="label mb-0">Show Labels</label>
                <p className="text-sm text-gray-600 dark:text-gray-400">
                  Display labels on network nodes
                </p>
              </div>
              <button
                onClick={() => updatePreferences({ showLabels: !preferences.showLabels })}
                className={cn(
                  'w-12 h-6 rounded-full transition-colors',
                  preferences.showLabels
                    ? 'bg-primary-600'
                    : 'bg-gray-300 dark:bg-gray-600'
                )}
              >
                <div
                  className={cn(
                    'w-5 h-5 bg-white rounded-full shadow-sm transform transition-transform',
                    preferences.showLabels ? 'translate-x-6' : 'translate-x-1'
                  )}
                  style={{ marginTop: '2px' }}
                />
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Display Preferences */}
      <div className="card">
        <h3 className="text-lg font-semibold text-gray-900 dark:text-gray-100 mb-6">Display</h3>

        {/* Default Page Size */}
        <div className="py-4 border-b border-gray-200 dark:border-gray-700">
          <div>
            <label className="label">Items per page</label>
            <select
              className="select"
              value={preferences.defaultPageSize}
              onChange={(e) => updatePreferences({ defaultPageSize: Number(e.target.value) as any })}
            >
              <option value={10}>10 items</option>
              <option value={20}>20 items</option>
              <option value={50}>50 items</option>
              <option value={100}>100 items</option>
            </select>
          </div>
        </div>

        {/* Auto Refresh */}
        <div className="flex items-center justify-between py-4">
          <div>
            <label className="label mb-0">Auto-refresh</label>
            <p className="text-sm text-gray-600 dark:text-gray-400">
              Automatically refresh data every {preferences.refreshInterval / 1000} seconds
            </p>
          </div>
          <button
            onClick={() => updatePreferences({ autoRefresh: !preferences.autoRefresh })}
            className={cn(
              'w-12 h-6 rounded-full transition-colors',
              preferences.autoRefresh
                ? 'bg-primary-600'
                : 'bg-gray-300 dark:bg-gray-600'
            )}
          >
            <div
              className={cn(
                'w-5 h-5 bg-white rounded-full shadow-sm transform transition-transform',
                preferences.autoRefresh ? 'translate-x-6' : 'translate-x-1'
              )}
              style={{ marginTop: '2px' }}
            />
          </button>
        </div>

        {/* Refresh Interval (shown when auto-refresh is enabled) */}
        {preferences.autoRefresh && (
          <div className="py-4">
            <label className="label">Refresh interval</label>
            <select
              className="select"
              value={preferences.refreshInterval}
              onChange={(e) => updatePreferences({ refreshInterval: Number(e.target.value) as any })}
            >
              <option value={10000}>10 seconds</option>
              <option value={30000}>30 seconds</option>
              <option value={60000}>1 minute</option>
              <option value={300000}>5 minutes</option>
            </select>
          </div>
        )}
      </div>

      {/* Filtering Defaults */}
      <div className="card">
        <h3 className="text-lg font-semibold text-gray-900 dark:text-gray-100 mb-6">Default Filters</h3>

        <div className="space-y-4">
          <div>
            <label className="label">Default Risk Filter</label>
            <select
              className="select"
              value={preferences.defaultRiskFilter}
              onChange={(e) => updatePreferences({ defaultRiskFilter: e.target.value as any })}
            >
              <option value="">All Risk Levels</option>
              <option value="LOW">Low Risk</option>
              <option value="MEDIUM">Medium Risk</option>
              <option value="HIGH">High Risk</option>
            </select>
          </div>

          <div>
            <label className="label">Default Status Filter</label>
            <select
              className="select"
              value={preferences.defaultStatusFilter}
              onChange={(e) => updatePreferences({ defaultStatusFilter: e.target.value as any })}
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
            <label className="label">Default Sort By</label>
            <select
              className="select"
              value={preferences.claimsSortBy}
              onChange={(e) => updatePreferences({ claimsSortBy: e.target.value as any })}
            >
              <option value="claim_date">Claim Date</option>
              <option value="amount">Amount</option>
              <option value="risk_level">Risk Level</option>
              <option value="status">Status</option>
            </select>
          </div>
        </div>
      </div>

      {/* Notifications */}
      <div className="card">
        <h3 className="text-lg font-semibold text-gray-900 dark:text-gray-100 mb-6">Notifications</h3>

        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <label className="label mb-0">Email Notifications</label>
              <p className="text-sm text-gray-600 dark:text-gray-400">
                Receive email updates for important events
              </p>
            </div>
            <button
              onClick={() => updatePreferences({ emailNotifications: !preferences.emailNotifications })}
              className={cn(
                'w-12 h-6 rounded-full transition-colors',
                preferences.emailNotifications
                  ? 'bg-primary-600'
                  : 'bg-gray-300 dark:bg-gray-600'
              )}
            >
              <div
                className={cn(
                  'w-5 h-5 bg-white rounded-full shadow-sm transform transition-transform',
                  preferences.emailNotifications ? 'translate-x-6' : 'translate-x-1'
                )}
                style={{ marginTop: '2px' }}
              />
            </button>
          </div>

          <div className="flex items-center justify-between">
            <div>
              <label className="label mb-0">High Risk Alerts</label>
              <p className="text-sm text-gray-600 dark:text-gray-400">
                Get notified when high-risk claims are detected
              </p>
            </div>
            <button
              onClick={() => updatePreferences({ highRiskAlerts: !preferences.highRiskAlerts })}
              className={cn(
                'w-12 h-6 rounded-full transition-colors',
                preferences.highRiskAlerts
                  ? 'bg-primary-600'
                  : 'bg-gray-300 dark:bg-gray-600'
              )}
            >
              <div
                className={cn(
                  'w-5 h-5 bg-white rounded-full shadow-sm transform transition-transform',
                  preferences.highRiskAlerts ? 'translate-x-6' : 'translate-x-1'
                )}
                style={{ marginTop: '2px' }}
              />
            </button>
          </div>
        </div>
      </div>

      {/* Actions */}
      <div className="flex justify-between items-center">
        <button
          onClick={handleReset}
          className="btn btn-outline gap-2"
        >
          <RotateCcw className="w-4 h-4" />
          Reset to Defaults
        </button>

        <button
          onClick={handleSave}
          disabled={isSaving}
          className="btn btn-primary gap-2"
        >
          {isSaving ? (
            'Saving...'
          ) : (
            <>
              <Save className="w-4 h-4" />
              Save Settings
            </>
          )}
        </button>
      </div>
    </div>
  )
}

function cn(...classes: (string | undefined | null | false)[]) {
  return classes.filter(Boolean).join(' ')
}
