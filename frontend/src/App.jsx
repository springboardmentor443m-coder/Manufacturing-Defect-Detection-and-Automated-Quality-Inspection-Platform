import { useEffect, useState } from 'react'

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8001'

async function responseData(response) {
  const data = await response.json().catch(() => ({}))
  if (!response.ok) {
    throw new Error(data.detail || `Request failed (${response.status})`)
  }
  return data
}

function App() {
  const [isLogin, setIsLogin] = useState(true)
  const [form, setForm] = useState({ full_name: '', email: '', password: '' })
  const [token, setToken] = useState(localStorage.getItem('token') || '')
  const [dashboard, setDashboard] = useState(null)
  const [inspections, setInspections] = useState([])
  const [products, setProducts] = useState([])
  const [selectedProduct, setSelectedProduct] = useState('')
  const [selectedFile, setSelectedFile] = useState(null)
  const [result, setResult] = useState(null)
  const [message, setMessage] = useState('')
  const [busy, setBusy] = useState(false)

  const handleChange = (event) => {
    setForm({ ...form, [event.target.name]: event.target.value })
  }

  const clearSession = () => {
    setToken('')
    localStorage.removeItem('token')
    setDashboard(null)
    setInspections([])
    setProducts([])
    setResult(null)
  }

  const loadDashboard = async (authToken) => {
    const headers = { Authorization: `Bearer ${authToken}` }
    const [dashboardResponse, inspectionsResponse, productsResponse] = await Promise.all([
      fetch(`${API_URL}/dashboard`, { headers }),
      fetch(`${API_URL}/inspections`, { headers }),
      fetch(`${API_URL}/products`, { headers }),
    ])

    if ([dashboardResponse, inspectionsResponse, productsResponse].some((item) => item.status === 401)) {
      clearSession()
      setMessage('Your session expired. Please log in again.')
      return
    }

    const [dashboardData, inspectionData, productData] = await Promise.all([
      responseData(dashboardResponse),
      responseData(inspectionsResponse),
      responseData(productsResponse),
    ])
    setDashboard(dashboardData)
    setInspections(Array.isArray(inspectionData) ? inspectionData : [])
    setProducts(Array.isArray(productData) ? productData : [])
  }

  useEffect(() => {
    if (!token) return
    loadDashboard(token).catch((error) => setMessage(error.message))
  }, [token])

  const handleAuth = async (event) => {
    event.preventDefault()
    setBusy(true)
    setMessage('')
    try {
      const endpoint = isLogin ? '/login' : '/register'
      const options = isLogin
        ? {
            method: 'POST',
            headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
            body: new URLSearchParams({ username: form.email, password: form.password }),
          }
        : {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              full_name: form.full_name,
              email: form.email,
              password: form.password,
            }),
          }
      const data = await responseData(await fetch(`${API_URL}${endpoint}`, options))
      localStorage.setItem('token', data.access_token)
      setToken(data.access_token)
      setMessage('Authentication successful')
    } catch (error) {
      setMessage(error.message || 'Authentication failed')
    } finally {
      setBusy(false)
    }
  }

  const handleUpload = async (event) => {
    event.preventDefault()
    if (!selectedFile || !token) {
      setMessage('Select an image and log in before running an inspection.')
      return
    }

    setBusy(true)
    setMessage('')
    setResult(null)
    try {
      const formData = new FormData()
      formData.append('file', selectedFile)
      if (selectedProduct) formData.append('product', selectedProduct)

      const uploadData = await responseData(await fetch(`${API_URL}/upload-image`, {
        method: 'POST',
        headers: { Authorization: `Bearer ${token}` },
        body: formData,
      }))
      const predictData = await responseData(await fetch(
        `${API_URL}/predict/${uploadData.inspection_id}`,
        { method: 'POST', headers: { Authorization: `Bearer ${token}` } },
      ))

      setResult(predictData)
      setMessage('Inspection complete')
      await loadDashboard(token)
    } catch (error) {
      setMessage(error.message || 'Inspection failed')
      loadDashboard(token).catch((loadError) => setMessage(loadError.message))
    } finally {
      setBusy(false)
    }
  }

  const handleReinspect = async (inspectionId) => {
    setBusy(true)
    setMessage('')
    try {
      const prediction = await responseData(await fetch(
        `${API_URL}/predict/${inspectionId}`,
        { method: 'POST', headers: { Authorization: `Bearer ${token}` } },
      ))
      setResult(prediction)
      setMessage(`Inspection ${inspectionId} updated`)
      await loadDashboard(token)
    } catch (error) {
      setMessage(error.message || 'Reinspection failed')
    } finally {
      setBusy(false)
    }
  }

  const logout = () => {
    clearSession()
    setMessage('Logged out')
  }

  const percent = (value) => (
    Number.isFinite(value) ? `${value.toFixed(2)}%` : '—'
  )

  return (
    <div className="app-shell">
      <header className="topbar">
        <div>
          <h1>VisionInspect AI</h1>
          <p>Manufacturing Defect Detection Platform</p>
        </div>
        {token && <button className="secondary" onClick={logout}>Logout</button>}
      </header>

      {!token ? (
        <section className="card auth-card">
          <div className="toggle-row">
            <button className={isLogin ? 'active' : ''} onClick={() => setIsLogin(true)}>Login</button>
            <button className={!isLogin ? 'active' : ''} onClick={() => setIsLogin(false)}>Register</button>
          </div>

          <form onSubmit={handleAuth} className="form-grid">
            {!isLogin && (
              <input
                name="full_name"
                placeholder="Full name"
                value={form.full_name}
                onChange={handleChange}
                required
              />
            )}
            <input
              name="email"
              type="email"
              placeholder="Email"
              value={form.email}
              onChange={handleChange}
              required
            />
            <input
              name="password"
              type="password"
              placeholder="Password (at least 8 characters)"
              value={form.password}
              onChange={handleChange}
              minLength={8}
              required
            />
            <button type="submit" className="primary-btn" disabled={busy}>
              {busy ? 'Please wait…' : isLogin ? 'Login' : 'Create Account'}
            </button>
          </form>
        </section>
      ) : (
        <>
          <section className="stats-grid">
            <div className="stat-card">
              <span>Total Inspections</span>
              <strong>{dashboard?.total_inspections ?? 0}</strong>
            </div>
            <div className="stat-card warn">
              <span>Defective</span>
              <strong>{dashboard?.defective_count ?? 0}</strong>
            </div>
            <div className="stat-card ok">
              <span>Normal</span>
              <strong>{dashboard?.normal_count ?? 0}</strong>
            </div>
            <div className="stat-card warn">
              <span>Needs Review</span>
              <strong>{dashboard?.needs_review_count ?? 0}</strong>
            </div>
            <div className="stat-card">
              <span>Defect Rate</span>
              <strong>{percent(dashboard?.defect_rate_pct ?? 0)}</strong>
            </div>
          </section>

          <section className="card upload-card">
            <h2>Inspect Product Image</h2>
            <form onSubmit={handleUpload} className="upload-form">
              <label htmlFor="product">Product category</label>
              <select
                id="product"
                value={selectedProduct}
                onChange={(event) => setSelectedProduct(event.target.value)}
              >
                <option value="">Auto-detect product</option>
                {products.map((item) => (
                  <option key={item.product} value={item.product}>
                    {item.product.replaceAll('_', ' ')}{item.model_status === 'HOLD' ? ' (manual review model)' : ''}
                  </option>
                ))}
              </select>
              <label htmlFor="image">Product image (up to 20 MB)</label>
              <input
                id="image"
                type="file"
                accept="image/*"
                onChange={(event) => setSelectedFile(event.target.files?.[0] || null)}
                required
              />
              <button type="submit" className="primary-btn" disabled={busy}>
                {busy ? 'Inspecting…' : 'Run Inspection'}
              </button>
            </form>
          </section>

          {result && (
            <section className="card result-card">
              <h2>Inspection Result</h2>
              <div className="result-grid">
                <div className="result-row">
                  <span>Classification</span>
                  <strong>{result.product.replaceAll('_', ' ')}</strong>
                </div>
                <div className="result-row">
                  <span>Defect status</span>
                  <strong>{result.is_defective ? 'Defective' : result.status.replaceAll('_', ' ')}</strong>
                </div>
                <div className="result-row">
                  <span>Predicted defect type</span>
                  <strong>{result.defect_type || 'None detected'}</strong>
                </div>
                <div className="result-row">
                  <span>Segmented anomaly area</span>
                  <strong>{percent(result.defect_area_pct)}</strong>
                </div>
                <div className="result-row">
                  <span>Anomaly score / threshold</span>
                  <strong>{result.score} / {result.threshold}</strong>
                </div>
                <div className="result-row">
                  <span>Detection basis</span>
                  <strong>{result.decision_basis === 'segmentation_mask' ? 'Segmented region' : result.decision_basis === 'image_score' ? 'Image anomaly score' : 'No anomaly'}</strong>
                </div>
                <div className="result-row">
                  <span>Type confidence</span>
                  <strong>{result.type_confidence == null ? '—' : percent(result.type_confidence * 100)}</strong>
                </div>
                <div className="result-row">
                  <span>Type review</span>
                  <strong>{result.type_review_required ? 'Required: low confidence' : result.type_confidence == null ? '—' : 'Not required'}</strong>
                </div>
                <div className="result-row">
                  <span>Severity</span>
                  <strong>{result.severity_level || '—'}{result.severity == null ? '' : ` (${result.severity}/100)`}</strong>
                </div>
                <div className="result-row">
                  <span>Recommended action</span>
                  <strong>{result.action || '—'}</strong>
                </div>
                <div className="result-row">
                  <span>Product match similarity</span>
                  <strong>{result.classification_score}</strong>
                </div>
                <div className="result-row">
                  <span>Segmentation regions</span>
                  <strong>{result.regions?.length ?? 0}</strong>
                </div>
              </div>
              {(result.needs_review || result.type_review_required) && (
                <p className="review-note">
                  {result.review_reason && `${result.review_reason} `}
                  {result.type_review_required && 'The predicted defect type is below the 70% confidence threshold. Verify it manually.'}
                </p>
              )}
              {result.base64_heatmap && (
                <div className="segmentation-previews">
                  {result.base64_segmentation && (
                    <figure className="segmentation-preview">
                      <img
                        src={`data:image/png;base64,${result.base64_segmentation}`}
                        alt="Predicted defect segmentation mask overlaid in red on the original image"
                      />
                      <figcaption>Predicted segmentation mask (red); outlined boundaries mark detected regions.</figcaption>
                    </figure>
                  )}
                  <figure className="segmentation-preview">
                    <img
                      src={`data:image/png;base64,${result.base64_heatmap}`}
                      alt="Anomaly heatmap overlay showing pixel-level defect scores"
                    />
                    <figcaption>Anomaly heatmap; brighter colors indicate higher anomaly scores.</figcaption>
                  </figure>
                </div>
              )}
            </section>
          )}

          <section className="card table-card">
            <h2>Inspection History</h2>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>File</th>
                    <th>Product</th>
                    <th>Status</th>
                    <th>Defect type</th>
                    <th>Type confidence</th>
                    <th>Type review</th>
                    <th>Segmented area</th>
                    <th>Action</th>
                    <th>Refresh result</th>
                  </tr>
                </thead>
                <tbody>
                  {inspections.map((item) => (
                    <tr key={item.id}>
                      <td>{item.id}</td>
                      <td>{item.file_name}</td>
                      <td>{item.product?.replaceAll('_', ' ') || '—'}</td>
                      <td>{item.status.replaceAll('_', ' ')}</td>
                      <td>{item.defect_type || '—'}</td>
                      <td>{item.type_confidence == null ? '—' : percent(item.type_confidence * 100)}</td>
                      <td>{item.type_review_required ? 'Required' : item.type_confidence == null ? '—' : 'No'}</td>
                      <td>{item.defect_area_pct == null ? '—' : percent(item.defect_area_pct)}</td>
                      <td>{item.action || '—'}</td>
                      <td>
                        <button
                          className="secondary"
                          disabled={busy}
                          onClick={() => handleReinspect(item.id)}
                        >
                          Re-run
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}

      {message && <div className="message" role="status">{message}</div>}
    </div>
  )
}

export default App
