import { Routes, Route, Navigate, Outlet } from 'react-router-dom'
import Layout from './components/Layout'
import Dashboard from './pages/Dashboard'
import ClaimSubmit from './pages/ClaimSubmit'
import NetworkViz from './pages/NetworkViz'
import InvestigationReport from './pages/InvestigationReport'
import ClaimList from './pages/ClaimList'
import UserSettings from './pages/UserSettings'
import Login from './pages/Login'

function RequireAuth() {
  const token = sessionStorage.getItem('auth_token') || localStorage.getItem('auth_token')
  if (!token) {
    return <Navigate to="/login" replace />
  }
  return <Outlet />
}

function App() {
  return (
    <Routes>
      <Route path="/login" element={<Login />} />
      <Route element={<RequireAuth />}>
        <Route path="/" element={<Layout />}>
          <Route index element={<Navigate to="/dashboard" replace />} />
          <Route path="dashboard" element={<Dashboard />} />
          <Route path="submit" element={<ClaimSubmit />} />
          <Route path="claims" element={<ClaimList />} />
          <Route path="network/:claimId" element={<NetworkViz />} />
          <Route path="investigation/:claimId" element={<InvestigationReport />} />
          <Route path="settings" element={<UserSettings />} />
        </Route>
      </Route>
      <Route path="*" element={<Navigate to="/dashboard" replace />} />
    </Routes>
  )
}

export default App
