import React, { useEffect, useState } from 'react'

const API_BASE = import.meta.env.VITE_API_BASE_URL || ''

async function apiFetch(path, options = {}, token = '') {
  const headers = { ...(options.headers || {}) }
  if (token) headers['Authorization'] = `Bearer ${token}`
  if (options.body && !(options.body instanceof FormData)) {
    headers['Content-Type'] = 'application/json'
  }
  const resp = await fetch(`${API_BASE}${path}`, { ...options, headers })
  if (!resp.ok) {
    const errText = await resp.text()
    throw new Error(errText || `HTTP ${resp.status}`)
  }
  return resp.json()
}

function StatusBadge({ value }) {
  const v = String(value || 'UNAVAILABLE').toUpperCase()
  let cls = 'muted'
  if (['OK', 'ONLINE', 'CONNECTED', 'LOADED', 'CONFIGURED', 'ACTIVE'].includes(v)) cls = 'ok'
  else if (['DEGRADED', 'WARNING', 'REGISTERED', 'LOCAL_DETERMINISTIC_ONLY'].includes(v)) cls = 'warn'
  else if (['UNAVAILABLE', 'CRITICAL', 'DISCONNECTED', 'FAILED'].includes(v)) cls = 'danger'
  return <span className={`badge ${cls}`}>{v}</span>
}

export default function App() {
  const [tab, setTab] = useState('overview')
  const [token, setToken] = useState(() => localStorage.getItem('wt_token') || '')
  const [userInfo, setUserInfo] = useState(() => localStorage.getItem('wt_user') || '')
  const [loginOpen, setLoginOpen] = useState(false)
  const [loginForm, setLoginForm] = useState({ username: '', password: '' })
  const [errorBanner, setErrorBanner] = useState('')

  const [overview, setOverview] = useState(null)
  const [monitoring, setMonitoring] = useState(null)
  const [inspections, setInspections] = useState([])
  const [selectedSession, setSelectedSession] = useState(null)
  const [analytics, setAnalytics] = useState(null)
  const [models, setModels] = useState([])
  const [filters, setFilters] = useState({ turbine_id: '', category: '', severity: '' })
  const [newSess, setNewSess] = useState({ turbine_id: 'WTG-01', blade_id: 'BLADE-A', inspector_notes: '' })

  const [chatInput, setChatInput] = useState('')
  const [chatHistory, setChatHistory] = useState([])
  const [chatBusy, setChatBusy] = useState(false)
  const [frameBusy, setFrameBusy] = useState(false)
  const [frameResult, setFrameResult] = useState(null)

  const refreshAll = async () => {
    try {
      setErrorBanner('')
      const [ov, mon, ins, ana, mod] = await Promise.all([
        apiFetch('/api/v1/overview'),
        apiFetch('/api/v1/system/monitoring'),
        apiFetch('/api/v1/inspections'),
        apiFetch('/api/v1/analytics'),
        apiFetch('/api/v1/models'),
      ])
      setOverview(ov)
      setMonitoring(mon)
      setInspections(ins.inspections || [])
      setAnalytics(ana)
      setModels(mod.models || [])
    } catch (e) {
      setErrorBanner(`Backend API unavailable: ${e.message}`)
    }
  }

  useEffect(() => {
    refreshAll()
    const timer = setInterval(refreshAll, 10000)
    return () => clearInterval(timer)
  }, [])

  const handleLogin = async (e) => {
    e.preventDefault()
    try {
      const res = await apiFetch('/api/v1/auth/login', {
        method: 'POST',
        body: JSON.stringify(loginForm),
      })
      setToken(res.access_token)
      setUserInfo(`${res.username} (${res.role})`)
      localStorage.setItem('wt_token', res.access_token)
      localStorage.setItem('wt_user', `${res.username} (${res.role})`)
      setLoginOpen(false)
      setErrorBanner('')
    } catch (err) {
      setErrorBanner(`Login failed: ${err.message}`)
    }
  }

  const handleLogout = () => {
    setToken('')
    setUserInfo('')
    localStorage.removeItem('wt_token')
    localStorage.removeItem('wt_user')
  }

  const handleCreateSession = async () => {
    try {
      const res = await apiFetch('/api/v1/inspections', {
        method: 'POST',
        body: JSON.stringify(newSess),
      }, token)
      await refreshAll()
      const detail = await apiFetch(`/api/v1/inspections/${res.session_code}`)
      setSelectedSession(detail)
    } catch (err) {
      setErrorBanner(err.message)
    }
  }

  const handleRoverDrive = async (dir) => {
    try {
      await apiFetch('/api/v1/rover/drive/start', { method: 'POST', body: JSON.stringify({ dir }) }, token)
    } catch (err) {
      setErrorBanner(err.message)
    }
  }

  const handleRoverStop = async () => {
    try {
      await apiFetch('/api/v1/rover/drive/stop', { method: 'POST' }, token)
    } catch (err) {
      setErrorBanner(err.message)
    }
  }

  const handleGimbal = async (dir) => {
    try {
      await apiFetch('/api/v1/rover/gimbal/move', { method: 'POST', body: JSON.stringify({ dir }) }, token)
    } catch (err) {
      setErrorBanner(err.message)
    }
  }

  const handleGeneratePdf = async (sessionCode) => {
    try {
      const res = await apiFetch(`/api/v1/reports/${sessionCode}/generate`, { method: 'POST' }, token)
      window.open(`${API_BASE}${res.download_url}`, '_blank')
    } catch (err) {
      setErrorBanner(err.message)
    }
  }

  const handleAnalyzeFrame = async (e) => {
    const file = e.target.files?.[0]
    if (!file || !selectedSession) return
    setFrameBusy(true)
    try {
      const fd = new FormData()
      fd.append('file', file)
      const res = await apiFetch(`/api/v1/inspections/${selectedSession.session_code}/analyze-frame`, {
        method: 'POST',
        body: fd,
      }, token)
      setFrameResult(res)
      const detail = await apiFetch(`/api/v1/inspections/${selectedSession.session_code}`)
      setSelectedSession(detail)
      await refreshAll()
    } catch (err) {
      setErrorBanner(err.message)
    } finally {
      setFrameBusy(false)
    }
  }

  const handleAskNlp = async (qOverride = null) => {
    const q = (qOverride ?? chatInput).trim()
    if (!q) return
    setChatBusy(true)
    setChatHistory((h) => [...h, { role: 'user', content: q, citations: [] }])
    if (!qOverride) setChatInput('')
    try {
      const res = await apiFetch('/api/v1/nlp/ask', {
        method: 'POST',
        body: JSON.stringify({ question: q, conversation_key: 'dashboard' }),
      })
      setChatHistory((h) => [
        ...h,
        { role: 'assistant', content: res.answer, citations: res.citations || [], meta: res },
      ])
    } catch (err) {
      setChatHistory((h) => [...h, { role: 'assistant', content: `Error: ${err.message}`, citations: [] }])
    } finally {
      setChatBusy(false)
    }
  }

  const filteredInspections = inspections.filter((s) => {
    if (filters.turbine_id && !s.turbine_id.toLowerCase().includes(filters.turbine_id.toLowerCase())) return false
    return true
  })

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">
          <h1>WINDGUARD AI</h1>
          <p>Blade Inspection System</p>
        </div>

        <nav className="nav">
          {[
            ['overview', 'Overview'],
            ['live', 'Live Inspection'],
            ['history', 'Inspection History'],
            ['analytics', 'Analytics'],
            ['models', 'AI Models'],
            ['nlp', 'NLP Assistant'],
            ['monitoring', 'System Monitoring'],
          ].map(([id, label]) => (
            <button key={id} className={tab === id ? 'active' : ''} onClick={() => setTab(id)}>
              {label}
            </button>
          ))}
        </nav>

        <div className="card" style={{ marginTop: 'auto', fontSize: 12 }}>
          <div className="kpi-label">Operator Auth</div>
          <div style={{ marginTop: 6 }}>{userInfo || 'Guest (Read-Only)'}</div>
          <div style={{ marginTop: 10 }}>
            {token ? (
              <button className="btn" onClick={handleLogout}>Sign Out</button>
            ) : (
              <button className="btn primary" onClick={() => setLoginOpen(true)}>Operator Sign In</button>
            )}
          </div>
        </div>
      </aside>

      <main className="main">
        <div className="topbar">
          <div>
            <h2 style={{ fontSize: 19, letterSpacing: 1 }}>INDUSTRIAL WIND TURBINE BLADE INSPECTION</h2>
            <p style={{ fontSize: 12, color: 'var(--muted)', marginTop: 4 }}>
              Live Rover Telemetry · Custom PyTorch Vision · Grounded RAG Intelligence
            </p>
          </div>
          <div style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
            <button className="btn" onClick={refreshAll}>Refresh Telemetry</button>
          </div>
        </div>

        {errorBanner && (
          <div className="card" style={{ borderColor: 'var(--danger)', marginBottom: 16, color: '#ff9aa8' }}>
            {errorBanner}
          </div>
        )}

        {loginOpen && (
          <div className="card" style={{ marginBottom: 18, maxWidth: 420 }}>
            <h3 style={{ marginBottom: 10 }}>Operator Authentication</h3>
            <form onSubmit={handleLogin} style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <input
                placeholder="Username"
                value={loginForm.username}
                onChange={(e) => setLoginForm({ ...loginForm, username: e.target.value })}
              />
              <input
                type="password"
                placeholder="Password"
                value={loginForm.password}
                onChange={(e) => setLoginForm({ ...loginForm, password: e.target.value })}
              />
              <div style={{ display: 'flex', gap: 8 }}>
                <button className="btn primary" type="submit">Authenticate</button>
                <button className="btn" type="button" onClick={() => setLoginOpen(false)}>Cancel</button>
              </div>
            </form>
          </div>
        )}

        {tab === 'overview' && (
          <>
            <div className="kpi-grid">
              <div className="card"><div className="kpi-label">Total Inspections</div><div className="kpi-value">{overview ? overview.total_inspections : '—'}</div></div>
              <div className="card"><div className="kpi-label">Total Defects</div><div className="kpi-value">{overview ? overview.total_detected_defects : '—'}</div></div>
              <div className="card"><div className="kpi-label">Cracks</div><div className="kpi-value">{overview ? overview.crack_count : '—'}</div></div>
              <div className="card"><div className="kpi-label">Delamination</div><div className="kpi-value">{overview ? overview.delamination_count : '—'}</div></div>
              <div className="card"><div className="kpi-label">Leading-Edge Erosion</div><div className="kpi-value">{overview ? overview.erosion_count : '—'}</div></div>
              <div className="card"><div className="kpi-label">Other Damage</div><div className="kpi-value">{overview ? overview.other_damage_count : '—'}</div></div>
              <div className="card"><div className="kpi-label">Healthy Surface</div><div className="kpi-value">{overview ? overview.healthy_surface_count : '—'}</div></div>
            </div>

            <div className="grid-2">
              <div className="card">
                <h3 style={{ marginBottom: 12 }}>Subsystem Status</h3>
                <table>
                  <tbody>
                    <tr><td>Camera Feed</td><td><StatusBadge value={overview?.camera_status} /></td></tr>
                    <tr><td>Rover Network</td><td><StatusBadge value={overview?.rover_network_status} /></td></tr>
                    <tr><td>AI Model Status</td><td><StatusBadge value={overview?.model_status} /></td></tr>
                    <tr><td>Compute Backend</td><td><StatusBadge value={overview?.gpu_status} /></td></tr>
                    <tr><td>Active Model Version</td><td>{overview?.active_model_version || 'UNAVAILABLE'}</td></tr>
                  </tbody>
                </table>
              </div>

              <div className="card">
                <h3 style={{ marginBottom: 12 }}>Preliminary Severity Distribution</h3>
                {overview ? (
                  Object.entries(overview.severity_distribution).map(([k, v]) => (
                    <div key={k} className="bar-row">
                      <span style={{ width: 70 }}>{k}</span>
                      <div className="bar-track">
                        <div className="bar-fill" style={{ width: `${Math.min(100, v * 15)}%` }} />
                      </div>
                      <span>{v}</span>
                    </div>
                  ))
                ) : (
                  <p style={{ color: 'var(--muted)' }}>Loading...</p>
                )}
              </div>
            </div>
          </>
        )}

        {tab === 'live' && (
          <>
            <div className="card" style={{ marginBottom: 16, display: 'flex', flexWrap: 'wrap', gap: 10, alignItems: 'center' }}>
              <input placeholder="Turbine ID" value={newSess.turbine_id} onChange={(e) => setNewSess({ ...newSess, turbine_id: e.target.value })} />
              <input placeholder="Blade ID" value={newSess.blade_id} onChange={(e) => setNewSess({ ...newSess, blade_id: e.target.value })} />
              <input placeholder="Notes" value={newSess.inspector_notes} onChange={(e) => setNewSess({ ...newSess, inspector_notes: e.target.value })} />
              <button className="btn primary" onClick={handleCreateSession}>Start Inspection Session</button>
              <span style={{ marginLeft: 'auto', fontSize: 12, color: 'var(--muted)' }}>
                Inference FPS: {monitoring?.inference_service?.telemetry?.fps ?? 'UNAVAILABLE'} | Latency: {monitoring?.inference_service?.telemetry?.inference_latency_ms ?? 'UNAVAILABLE'} ms
              </span>
            </div>

            <div className="grid-2">
              <div className="card">
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 8 }}>
                  <strong>Original Rover Camera Feed</strong>
                  <StatusBadge value={overview?.camera_status} />
                </div>
                <div className="feed-box">
                  {overview?.stream_urls?.rover_original ? (
                    <img src={overview.stream_urls.rover_original} alt="Original Rover Feed" />
                  ) : (
                    <span>Rover stream URL unavailable or not configured in .env</span>
                  )}
                </div>
              </div>

              <div className="card">
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 8 }}>
                  <strong>AI-Processed Detection &amp; Segmentation Feed</strong>
                  <StatusBadge value={monitoring?.inference_service?.status} />
                </div>
                <div className="feed-box">
                  {overview?.stream_urls?.inference_annotated ? (
                    <img src={overview.stream_urls.inference_annotated} alt="AI Processed Feed" />
                  ) : (
                    <span>External GPU inference stream unavailable</span>
                  )}
                </div>
              </div>
            </div>

            <div className="grid-2">
              <div className="card">
                <h3 style={{ marginBottom: 10 }}>Rover Drive Control (Authenticated)</h3>
                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                  {['w', 'a', 's', 'd', 'q', 'e'].map((k) => (
                    <button key={k} className="btn" onClick={() => handleRoverDrive(k)}>{k.toUpperCase()}</button>
                  ))}
                  <button className="btn danger" onClick={handleRoverStop}>EMERGENCY STOP</button>
                </div>
              </div>
              <div className="card">
                <h3 style={{ marginBottom: 10 }}>Camera Gimbal Control</h3>
                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                  {['tilt_up', 'pan_left', 'center', 'pan_right', 'tilt_down'].map((d) => (
                    <button key={d} className="btn" onClick={() => handleGimbal(d)}>{d}</button>
                  ))}
                </div>
              </div>
            </div>

            <div className="card" style={{ marginTop: 16 }}>
              <h3 style={{ marginBottom: 10 }}>Frame-Level AI Crack Inspection ({selectedSession ? `Active: ${selectedSession.session_code}` : 'Start/Select a Session First'})</h3>
              <div style={{ display: 'flex', gap: 12, alignItems: 'center', flexWrap: 'wrap' }}>
                <input type="file" accept="image/*" disabled={!selectedSession || frameBusy || !token} onChange={handleAnalyzeFrame} />
                {frameBusy && <span style={{ fontSize: 12, color: 'var(--accent)' }}>Running model inference...</span>}
                {frameResult && (
                  <span style={{ fontSize: 12 }}>
                    Saved {frameResult.detections_saved} detection(s) in {frameResult.inference_latency_ms} ms ({frameResult.model_version})
                  </span>
                )}
              </div>
            </div>
          </>
        )}

        {tab === 'history' && (
          <div className="card">
            <div style={{ display: 'flex', gap: 10, marginBottom: 14 }}>
              <input
                placeholder="Filter by Turbine ID..."
                value={filters.turbine_id}
                onChange={(e) => setFilters({ ...filters, turbine_id: e.target.value })}
              />
            </div>
            <table>
              <thead>
                <tr>
                  <th>Session ID</th><th>Turbine / Blade</th><th>Started</th><th>Model</th><th>Defects</th><th>Review</th><th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {filteredInspections.length === 0 ? (
                  <tr><td colSpan="7" style={{ color: 'var(--muted)' }}>No inspection sessions recorded yet.</td></tr>
                ) : (
                  filteredInspections.map((s) => (
                    <tr key={s.session_code}>
                      <td>{s.session_code}</td>
                      <td>{s.turbine_id} / {s.blade_id}</td>
                      <td>{new Date(s.started_at).toLocaleString()}</td>
                      <td>{s.model_version}</td>
                      <td>{s.defect_count}</td>
                      <td><StatusBadge value={s.review_status} /></td>
                      <td style={{ display: 'flex', gap: 6 }}>
                        <button className="btn" onClick={async () => setSelectedSession(await apiFetch(`/api/v1/inspections/${s.session_code}`))}>Details</button>
                        <button className="btn primary" onClick={() => handleGeneratePdf(s.session_code)}>PDF Report</button>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>

            {selectedSession && (
              <div className="card" style={{ marginTop: 16, background: '#0c1420' }}>
                <h4>Session {selectedSession.session_code} — {selectedSession.defects.length} Defect(s)</h4>
                <p style={{ fontSize: 12, color: 'var(--muted)', margin: '6px 0 12px' }}>Notes: {selectedSession.inspector_notes || 'None'}</p>
                <table>
                  <thead><tr><th>Tracking ID</th><th>Category</th><th>Confidence</th><th>Prelim. Severity</th><th>Obs.</th></tr></thead>
                  <tbody>
                    {selectedSession.defects.map((d) => (
                      <tr key={d.id}>
                        <td>{d.tracking_id}</td>
                        <td>{d.category}</td>
                        <td>{d.confidence.toFixed(2)}</td>
                        <td>{d.preliminary_severity}</td>
                        <td>{d.observation_count}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}

        {tab === 'analytics' && (
          <div className="grid-2">
            <div className="card">
              <h3 style={{ marginBottom: 12 }}>Class-Wise Defect Distribution</h3>
              {analytics && Object.keys(analytics.class_distribution).length > 0 ? (
                Object.entries(analytics.class_distribution).map(([k, v]) => (
                  <div key={k} className="bar-row">
                    <span style={{ width: 150 }}>{k}</span>
                    <div className="bar-track"><div className="bar-fill" style={{ width: `${Math.min(100, v * 12)}%` }} /></div>
                    <span>{v}</span>
                  </div>
                ))
              ) : (
                <p style={{ color: 'var(--muted)' }}>No defect records available yet.</p>
              )}
            </div>
            <div className="card">
              <h3 style={{ marginBottom: 12 }}>Model Performance History</h3>
              {analytics?.model_performance_history?.length ? (
                <table>
                  <thead><tr><th>Version</th><th>Arch</th><th>mAP50</th><th>F1</th></tr></thead>
                  <tbody>
                    {analytics.model_performance_history.map((m) => (
                      <tr key={m.version}>
                        <td>{m.version}</td>
                        <td>{m.architecture}</td>
                        <td>{m.metrics?.mAP50 ?? 'N/A'}</td>
                        <td>{m.metrics?.f1_score ?? 'N/A'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : (
                <p style={{ color: 'var(--muted)' }}>No evaluated model versions registered yet.</p>
              )}
            </div>
          </div>
        )}

        {tab === 'models' && (
          <div className="card">
            <h3 style={{ marginBottom: 12 }}>Registered AI Models (Trained From Scratch)</h3>
            <table>
              <thead><tr><th>Version</th><th>Architecture</th><th>Dataset</th><th>Status</th><th>mAP50</th><th>FPS</th></tr></thead>
              <tbody>
                {models.length === 0 ? (
                  <tr><td colSpan="6" style={{ color: 'var(--muted)' }}>No model versions registered in database.</td></tr>
                ) : (
                  models.map((m) => (
                    <tr key={m.version}>
                      <td>{m.version}</td>
                      <td>{m.architecture}</td>
                      <td>{m.dataset_version}</td>
                      <td><StatusBadge value={m.is_active ? 'ACTIVE' : m.deployment_status} /></td>
                      <td>{m.metrics?.mAP50 ?? 'N/A'}</td>
                      <td>{m.metrics?.fps ?? 'N/A'}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        )}

        {tab === 'nlp' && (
          <div className="card">
            <h3 style={{ marginBottom: 10 }}>Grounded Inspection NLP &amp; RAG Assistant</h3>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginBottom: 12 }}>
              {[
                'Summarize the current inspection.',
                'Explain the difference between cracking and delamination.',
                'Show all high-severity suspected defects.',
                'Identify inspection sessions requiring expert review.',
              ].map((prompt) => (
                <button key={prompt} className="btn" onClick={() => handleAskNlp(prompt)}>{prompt}</button>
              ))}
            </div>
            <div className="chat-log">
              {chatHistory.map((m, idx) => (
                <div key={idx} className={`chat-msg ${m.role}`}>
                  <div>{m.content}</div>
                  {m.citations?.length > 0 && (
                    <div style={{ marginTop: 8, fontSize: 11, color: 'var(--accent)' }}>
                      Sources: {m.citations.map((c) => `${c.chunk_id} (${c.score})`).join(' · ')}
                    </div>
                  )}
                </div>
              ))}
            </div>
            <div style={{ display: 'flex', gap: 8 }}>
              <input
                style={{ flex: 1 }}
                placeholder="Ask about inspections, cracks, severity, or maintenance procedures..."
                value={chatInput}
                onChange={(e) => setChatInput(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && handleAskNlp()}
              />
              <button className="btn primary" disabled={chatBusy} onClick={() => handleAskNlp()}>
                {chatBusy ? 'Thinking...' : 'Ask'}
              </button>
            </div>
          </div>
        )}

        {tab === 'monitoring' && (
          <div className="grid-2">
            <div className="card">
              <h3 style={{ marginBottom: 10 }}>Edge &amp; Compute Nodes</h3>
              <table>
                <tbody>
                  <tr><td>Raspberry Pi Rover</td><td><StatusBadge value={monitoring?.raspberry_pi?.status} /></td></tr>
                  <tr><td>Camera Connection</td><td><StatusBadge value={monitoring?.raspberry_pi?.camera?.available ? 'ONLINE' : 'UNAVAILABLE'} /></td></tr>
                  <tr><td>ESP32 Motor Link</td><td><StatusBadge value={monitoring?.raspberry_pi?.esp32?.reachable ? 'ONLINE' : 'UNAVAILABLE'} /></td></tr>
                  <tr><td>External Inference Service</td><td><StatusBadge value={monitoring?.inference_service?.status} /></td></tr>
                  <tr><td>NLP / RAG Service</td><td><StatusBadge value={monitoring?.nlp_service?.status} /></td></tr>
                  <tr><td>Database Connectivity</td><td><StatusBadge value={monitoring?.database?.connected ? 'OK' : 'CRITICAL'} /></td></tr>
                </tbody>
              </table>
            </div>
            <div className="card">
              <h3 style={{ marginBottom: 10 }}>Host &amp; 512 GB SSD Storage</h3>
              <table>
                <tbody>
                  <tr><td>Storage Status</td><td><StatusBadge value={monitoring?.storage?.status} /></td></tr>
                  <tr><td>Storage Root</td><td style={{ fontSize: 11 }}>{monitoring?.storage?.root || 'UNAVAILABLE'}</td></tr>
                  <tr><td>SSD Free Space</td><td>{monitoring?.storage ? `${monitoring.storage.free_gb} GB` : 'UNAVAILABLE'}</td></tr>
                  <tr><td>Control Host CPU</td><td>{monitoring?.host_machine ? `${monitoring.host_machine.cpu_usage_pct}%` : 'UNAVAILABLE'}</td></tr>
                  <tr><td>Control Host RAM</td><td>{monitoring?.host_machine ? `${monitoring.host_machine.ram_usage_pct}% of ${monitoring.host_machine.ram_total_gb} GB` : 'UNAVAILABLE'}</td></tr>
                  <tr><td>Local GPU VRAM</td><td>{monitoring?.gpu_host?.vram_total_gb ? `${monitoring.gpu_host.vram_total_gb} GB` : 'UNAVAILABLE (CPU Host)'}</td></tr>
                </tbody>
              </table>
            </div>
          </div>
        )}
      </main>
    </div>
  )
}
