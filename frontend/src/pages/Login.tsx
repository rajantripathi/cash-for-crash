import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { Navigate, useNavigate } from 'react-router-dom'
import { AlertTriangle, Loader2 } from 'lucide-react'
import { authApi, handleApiError } from '@/services/api'

const hasToken = () =>
  Boolean(sessionStorage.getItem('auth_token') || localStorage.getItem('auth_token'))

export default function Login() {
  const navigate = useNavigate()
  const [username, setUsername] = useState('networkdemo')
  const [password, setPassword] = useState('TestPass123!')
  const [error, setError] = useState<string | null>(null)

  const loginMutation = useMutation({
    mutationFn: () => authApi.login(username, password),
    onSuccess: (result) => {
      localStorage.setItem('auth_token', result.access_token)
      localStorage.setItem('refresh_token', result.refresh_token)
      setError(null)
      navigate('/dashboard', { replace: true })
    },
    onError: (err) => setError(handleApiError(err)),
  })

  if (hasToken()) {
    return <Navigate to="/dashboard" replace />
  }

  return (
    <div className="min-h-screen bg-gray-50 flex items-center justify-center px-4">
      <div className="w-full max-w-md card">
        <div className="flex items-center gap-3 mb-6">
          <div className="w-10 h-10 bg-primary-600 rounded-lg flex items-center justify-center">
            <AlertTriangle className="w-6 h-6 text-white" />
          </div>
          <div>
            <h1 className="text-xl font-bold text-gray-900">Ghost Network</h1>
            <p className="text-sm text-gray-600">Sign in to access claims and graph views</p>
          </div>
        </div>

        {error && (
          <div className="mb-4 rounded-md border border-danger-200 bg-danger-50 px-4 py-3 text-sm text-danger-900">
            {error}
          </div>
        )}

        <form
          className="space-y-4"
          onSubmit={(e) => {
            e.preventDefault()
            loginMutation.mutate()
          }}
        >
          <div>
            <label className="label">Username</label>
            <input
              className="input"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              autoComplete="username"
            />
          </div>
          <div>
            <label className="label">Password</label>
            <input
              type="password"
              className="input"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              autoComplete="current-password"
            />
          </div>
          <button
            type="submit"
            disabled={loginMutation.isPending}
            className="btn btn-primary w-full justify-center gap-2"
          >
            {loginMutation.isPending ? <Loader2 className="w-4 h-4 animate-spin" /> : null}
            Sign In
          </button>
        </form>
      </div>
    </div>
  )
}
