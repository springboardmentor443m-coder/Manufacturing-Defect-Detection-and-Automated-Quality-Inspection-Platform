import { useEffect, useRef, useState } from 'react'

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8001'

async function responseData(response) {
  const data = await response.json().catch(() => ({}))
  if (!response.ok) {
    throw new Error(data.detail || `Request failed (${response.status})`)
  }
  return data
}

function getSavedUser() {
  const savedUser = localStorage.getItem('user')
  if (!savedUser) return null

  try {
    const user = JSON.parse(savedUser)
    return user && typeof user.full_name === 'string' ? user : null
  } catch (error) {
    if (error instanceof SyntaxError) return null
    throw error
  }
}

function App() {
  const [isLogin, setIsLogin] = useState(true)
  const [form, setForm] = useState({ full_name: '', email: '', password: '' })
  const [token, setToken] = useState(localStorage.getItem('token') || '')
  const [user, setUser] = useState(getSavedUser)
  const [dashboard, setDashboard] = useState(null)
  const [inspections, setInspections] = useState([])
  const [products, setProducts] = useState([])
  const [selectedProduct, setSelectedProduct] = useState('')
  const [selectedFile, setSelectedFile] = useState(null)
  const [inspectionNotice, setInspectionNotice] = useState(null)
  const [result, setResult] = useState(null)
  const [selectedInspection, setSelectedInspection] = useState(null)
  const [detailLoading, setDetailLoading] = useState(false)
  const [detailError, setDetailError] = useState('')
  const [message, setMessage] = useState('')
  const [busy, setBusy] = useState(false)
  const [activeSection, setActiveSection] = useState('overview')
  const imageInputRef = useRef(null)
  const dialogCloseRef = useRef(null)

  const handleChange = (event) => {
    setForm({ ...form, [event.target.name]: event.target.value })
  }

  const clearSession = () => {
    setToken('')
    setUser(null)
    setSelectedInspection(null)
    localStorage.removeItem('token')
    localStorage.removeItem('user')
    setDashboard(null)
    setInspections([])
    setProducts([])
    setResult(null)
    setInspectionNotice(null)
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
    if (dashboardData.full_name) {
      const profile = { full_name: dashboardData.full_name, email: dashboardData.user }
      setUser(profile)
      localStorage.setItem('user', JSON.stringify(profile))
    }
    setDashboard(dashboardData)
    setInspections(Array.isArray(inspectionData) ? inspectionData : [])
    setProducts(Array.isArray(productData) ? productData : [])
  }

  useEffect(() => {
    if (!token) return
    loadDashboard(token).catch((error) => setMessage(error.message))
  }, [token])

  useEffect(() => {
    if (!selectedInspection) return
    const previousOverflow = document.body.style.overflow
    const closeOnEscape = (event) => {
      if (event.key === 'Escape') closeInspectionDetails()
    }
    document.body.style.overflow = 'hidden'
    window.addEventListener('keydown', closeOnEscape)
    dialogCloseRef.current?.focus()
    return () => {
      document.body.style.overflow = previousOverflow
      window.removeEventListener('keydown', closeOnEscape)
    }
  }, [selectedInspection?.id])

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
      setUser(data.user)
      localStorage.setItem('user', JSON.stringify(data.user))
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
    setInspectionNotice(null)
    try {
      const classificationForm = new FormData()
      classificationForm.append('file', selectedFile)
      const classification = await responseData(await fetch(`${API_URL}/classify`, {
        method: 'POST',
        headers: { Authorization: `Bearer ${token}` },
        body: classificationForm,
      }))
      const supportedProducts = products.map((item) => item.product.replaceAll('_', ' '))
      const suggestedProduct = classification.product.replaceAll('_', ' ')

      if (!classification.recognized && !selectedProduct) {
        setInspectionNotice({
          kind: 'unsupported',
          title: 'This image may be outside the model’s training scope',
          body: `We couldn’t confidently match this image to a supported product. It may be an unsupported product, or the photo may be unclear. The closest match is ${suggestedProduct} (${classification.classification_score}; required ${classification.minimum_score}). No inspection was run. Try a clear photo of a supported product, or choose its category manually if you know it.`,
          supportedProducts,
        })
        return
      }

      if (selectedProduct && (
        !classification.recognized || classification.product !== selectedProduct
      )) {
        setInspectionNotice({
          kind: 'manual',
          title: 'Manual product selection may be unreliable',
          body: `The automatic classifier suggests ${suggestedProduct} (${classification.classification_score}${classification.recognized ? '' : `; below the ${classification.minimum_score} minimum`}). You selected ${selectedProduct.replaceAll('_', ' ')}; its model will run, but results may be unreliable if the image is not that product.`,
          supportedProducts: [],
        })
      }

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
      if (selectedInspection?.id === inspectionId) {
        const detail = await responseData(await fetch(
          `${API_URL}/inspections/${inspectionId}`,
          { headers: { Authorization: `Bearer ${token}` } },
        ))
        setSelectedInspection(detail)
      }
    } catch (error) {
      setMessage(error.message || 'Reinspection failed')
    } finally {
      setBusy(false)
    }
  }

  const handleViewInspection = async (inspection) => {
    setSelectedInspection(inspection)
    setDetailError('')
    setDetailLoading(true)
    try {
      const response = await fetch(`${API_URL}/inspections/${inspection.id}`, {
        headers: { Authorization: `Bearer ${token}` },
      })
      if (response.status === 401) {
        clearSession()
        setMessage('Your session expired. Please log in again.')
        return
      }
      setSelectedInspection(await responseData(response))
    } catch (error) {
      setDetailError(error.message || 'Could not load inspection details')
    } finally {
      setDetailLoading(false)
    }
  }

  const closeInspectionDetails = () => {
    setSelectedInspection(null)
    setDetailError('')
  }

  const logout = () => {
    clearSession()
    setMessage('Logged out')
  }

  const startNewInspection = () => {
    setSelectedFile(null)
    setSelectedProduct('')
    setInspectionNotice(null)
    setResult(null)
    if (imageInputRef.current) imageInputRef.current.value = ''
  }

  const percent = (value) => (
    Number.isFinite(value) ? `${value.toFixed(2)}%` : '—'
  )
  const fullName = user?.full_name || dashboard?.full_name || ''
  const accountEmail = user?.email || dashboard?.user || ''
  const welcomeName = fullName.trim().split(/\s+/)[0] || accountEmail.split('@')[0] || 'there'
  const avatarInitials = (fullName || accountEmail || 'QA')
    .trim()
    .split(/\s+/)
    .slice(0, 2)
    .map((part) => part[0]?.toUpperCase() || '')
    .join('')
  const detailAnalysis = selectedInspection?.analysis || {}
  const hasSavedVisuals = Boolean(detailAnalysis.base64_segmentation || detailAnalysis.base64_heatmap)
  const detailMetrics = selectedInspection ? [
    ['Inspection status', selectedInspection.status?.replaceAll('_', ' ') || '—'],
    ['Product', selectedInspection.product?.replaceAll('_', ' ') || '—'],
    ['Detected defect', selectedInspection.defect_type || 'None detected'],
    ['Anomaly score / threshold', `${selectedInspection.score ?? '—'} / ${selectedInspection.threshold ?? '—'}`],
    ['Segmented area', selectedInspection.defect_area_pct == null ? '—' : percent(selectedInspection.defect_area_pct)],
    ['Type confidence', selectedInspection.type_confidence == null ? '—' : percent(selectedInspection.type_confidence * 100)],
    ['Type review', selectedInspection.type_review_required ? 'Required' : selectedInspection.type_confidence == null ? '—' : 'Not required'],
    ['Severity', selectedInspection.severity || detailAnalysis.level || '—'],
    ['Severity score', selectedInspection.severity_score ?? detailAnalysis.severity ?? '—'],
    ['Recommended action', selectedInspection.action || detailAnalysis.action || '—'],
    ['Product match similarity', selectedInspection.classification_score ?? detailAnalysis.classification_score ?? '—'],
    ['Detection basis', detailAnalysis.decision_basis?.replaceAll('_', ' ') || '—'],
    ['Segmentation regions', selectedInspection.regions?.length ?? detailAnalysis.regions?.length ?? 0],
    ['Model status', selectedInspection.model_status || detailAnalysis.model_status || '—'],
    ['Recorded at', selectedInspection.created_at ? new Date(selectedInspection.created_at).toLocaleString() : '—'],
  ] : []

  const reportStatuses = [
    { label: 'Defective', count: inspections.filter((item) => item.status === 'defective').length, color: '#e58a39' },
    { label: 'Normal', count: inspections.filter((item) => item.status === 'normal').length, color: '#20a47c' },
    { label: 'Needs review', count: inspections.filter((item) => item.status === 'needs_review').length, color: '#e8b44d' },
    {
      label: 'Other / pending',
      count: inspections.filter((item) => !['defective', 'normal', 'needs_review'].includes(item.status)).length,
      color: '#a2afc1',
    },
  ]
  const reportStatusTotal = reportStatuses.reduce((total, item) => total + item.count, 0)
  let segmentStart = 0
  const statusChartStops = reportStatuses
    .filter((item) => item.count > 0)
    .map((item) => {
      const start = segmentStart
      segmentStart += item.count / reportStatusTotal * 100
      return `${item.color} ${start}% ${segmentStart}%`
    })
  const statusChartStyle = {
    background: reportStatusTotal
      ? `conic-gradient(${statusChartStops.join(', ')})`
      : '#e8eef5',
  }
  const productSummary = Object.entries(inspections.reduce((summary, item) => {
    const product = item.product || 'Unclassified'
    summary[product] = (summary[product] || 0) + 1
    return summary
  }, {})).sort((first, second) => second[1] - first[1])
  const defectSummary = Object.entries(inspections.reduce((summary, item) => {
    if (item.defect_type) summary[item.defect_type] = (summary[item.defect_type] || 0) + 1
    return summary
  }, {})).sort((first, second) => second[1] - first[1])
  const maxProductCount = Math.max(1, ...productSummary.map(([, count]) => count))
  const maxDefectCount = Math.max(1, ...defectSummary.map(([, count]) => count))

  const exportReport = () => {
    const columns = [
      'Inspection ID', 'File name', 'Product', 'Status', 'Defect type',
      'Type confidence', 'Anomaly score', 'Threshold', 'Defect area (%)', 'Recommended action',
    ]
    const csvCell = (value) => {
      const text = String(value ?? '')
      const safeText = /^[\t\r ]*[=+\-@]/.test(text) ? `'${text}` : text
      return `"${safeText.replaceAll('"', '""')}"`
    }
    const rows = inspections.map((item) => [
      item.id, item.file_name, item.product, item.status, item.defect_type,
      item.type_confidence, item.score, item.threshold, item.defect_area_pct, item.action,
    ])
    const csv = [columns, ...rows].map((row) => row.map(csvCell).join(',')).join('\r\n')
    const file = new Blob([`\uFEFF${csv}`], { type: 'text/csv;charset=utf-8' })
    const url = URL.createObjectURL(file)
    const link = document.createElement('a')
    link.href = url
    link.download = 'visioninspect-report.csv'
    document.body.appendChild(link)
    link.click()
    link.remove()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <a className="brand" href="/" aria-label="VisionInspect AI home">
            <span className="brand-mark" aria-hidden="true">
              <svg viewBox="0 0 32 32" fill="none">
                <path d="M4 16s4.4-8 12-8 12 8 12 8-4.4 8-12 8S4 16 4 16Z" />
                <circle cx="16" cy="16" r="4" />
                <path d="m14.5 16 1 1 2-2" />
              </svg>
            </span>
            <span className="brand-copy">
              <strong>VisionInspect<span> AI</span></strong>
              <small>QUALITY INTELLIGENCE</small>
            </span>
          </a>
          <div className="header-actions">
            <span className="platform-label">
              <span className="status-dot" />
              {token ? `Welcome, ${welcomeName}` : 'AI inspection platform'}
            </span>
            {token && <button className="secondary" onClick={logout}>Logout</button>}
          </div>
        </div>
      </header>

      {!token ? (
        <main className="main-content auth-layout">
          <section className="auth-intro">
            <span className="eyebrow">SMARTER QUALITY CONTROL</span>
            <h1>See defects sooner.<br /><span>Ship with confidence.</span></h1>
            <p>AI-powered visual inspection helps your team identify product anomalies and make confident quality decisions.</p>
            <div className="auth-feature">
              <span className="feature-icon" aria-hidden="true">◎</span>
              <span><strong>Computer vision, built for manufacturing</strong><small>Product classification, defect detection, and visual review in one workspace.</small></span>
            </div>
          </section>
          <section className="card auth-card">
            <div className="auth-card-heading">
              <span className="eyebrow">{isLogin ? 'WELCOME BACK' : 'GET STARTED'}</span>
              <h2>{isLogin ? 'Sign in to your workspace' : 'Create your account'}</h2>
              <p>{isLogin ? 'Enter your details to continue inspecting.' : 'Set up your QA workspace in a few moments.'}</p>
            </div>
            <div className="toggle-row" role="group" aria-label="Account access">
              <button type="button" aria-pressed={isLogin} className={isLogin ? 'active' : ''} onClick={() => setIsLogin(true)}>Login</button>
              <button type="button" aria-pressed={!isLogin} className={!isLogin ? 'active' : ''} onClick={() => setIsLogin(false)}>Register</button>
            </div>

            <form onSubmit={handleAuth} className="form-grid">
              {!isLogin && (
                <label className="field">
                  <span>Full name</span>
                  <input
                    name="full_name"
                    placeholder="Your name"
                    value={form.full_name}
                    onChange={handleChange}
                    required
                  />
                </label>
              )}
              <label className="field">
                <span>Email address</span>
                <input
                  name="email"
                  type="email"
                  placeholder="you@company.com"
                  value={form.email}
                  onChange={handleChange}
                  required
                />
              </label>
              <label className="field">
                <span>Password</span>
                <input
                  name="password"
                  type="password"
                  placeholder="At least 8 characters"
                  value={form.password}
                  onChange={handleChange}
                  minLength={8}
                  required
                />
              </label>
              <button type="submit" className="primary-btn" disabled={busy}>
                {busy ? 'Please wait…' : isLogin ? 'Sign in' : 'Create account'}
                {!busy && <span aria-hidden="true">→</span>}
              </button>
            </form>
          </section>
        </main>
      ) : (
        <main className="main-content workspace-layout">
          <aside className="sidebar">
            <span className="sidebar-label">WORKSPACE</span>
            <nav className="sidebar-nav" aria-label="Workspace navigation">
              <a
                className={activeSection === 'overview' ? 'active' : ''}
                href="#overview"
                onClick={() => setActiveSection('overview')}
              >
                <span aria-hidden="true">▦</span> Overview
              </a>
              <a
                className={activeSection === 'inspect' ? 'active' : ''}
                href="#inspect"
                onClick={() => {
                  startNewInspection()
                  setActiveSection('inspect')
                }}
              >
                <span aria-hidden="true">＋</span> New inspection
              </a>
              <a
                className={activeSection === 'reports' ? 'active' : ''}
                href="#reports"
                onClick={() => setActiveSection('reports')}
              >
                <span aria-hidden="true">◒</span> Reports
              </a>
              <a
                className={activeSection === 'history' ? 'active' : ''}
                href="#history"
                onClick={() => setActiveSection('history')}
              >
                <span aria-hidden="true">▤</span> Inspection history
              </a>
            </nav>
            <div className="sidebar-note">
              <span className="sidebar-note-icon" aria-hidden="true">↗</span>
              <strong>Quality at a glance</strong>
              <p>Review trends and product outcomes in your reports.</p>
            </div>
            <div className="sidebar-user">
              <span className="user-avatar" aria-hidden="true">{avatarInitials || 'QA'}</span>
              <span className="sidebar-user-copy">
                <small>Signed in as</small>
                <strong>{fullName || welcomeName}</strong>
                {accountEmail && <small className="sidebar-user-email">{accountEmail}</small>}
              </span>
            </div>
          </aside>

          <div className="workspace-content">
          <section className="page-intro" id="overview">
            <div>
              <span className="eyebrow">WELCOME BACK, {welcomeName.toUpperCase()}</span>
              <h1>Inspection overview</h1>
              <p>Track product quality, inspect new images, and review recent results.</p>
            </div>
            <a className="text-link" href="#inspect" onClick={() => {
              startNewInspection()
              setActiveSection('inspect')
            }}>
              New inspection <span aria-hidden="true">↓</span>
            </a>
          </section>

          <section className="stats-grid" aria-label="Inspection statistics">
            <div className="stat-card">
              <span>Total inspections</span>
              <strong>{dashboard?.total_inspections ?? 0}</strong>
              <small>All processed images</small>
            </div>
            <div className="stat-card warn">
              <span>Defective</span>
              <strong>{dashboard?.defective_count ?? 0}</strong>
              <small>Flagged for action</small>
            </div>
            <div className="stat-card ok">
              <span>Normal</span>
              <strong>{dashboard?.normal_count ?? 0}</strong>
              <small>Passed inspection</small>
            </div>
            <div className="stat-card review">
              <span>Needs review</span>
              <strong>{dashboard?.needs_review_count ?? 0}</strong>
              <small>Manual check suggested</small>
            </div>
            <div className="stat-card rate">
              <span>Defect rate</span>
              <strong>{percent(dashboard?.defect_rate_pct ?? 0)}</strong>
              <small>Of reviewed inspections</small>
            </div>
          </section>

          <section className="reports-section" id="reports">
            <div className="section-heading reports-heading">
              <div>
                <span className="eyebrow">QUALITY REPORTS</span>
                <h2>Inspection analytics</h2>
                <p>Visual breakdown of {inspections.length} saved inspection{inspections.length === 1 ? '' : 's'}.</p>
              </div>
              <button
                type="button"
                className="secondary export-btn"
                onClick={exportReport}
                disabled={inspections.length === 0}
              >
                <span aria-hidden="true">↓</span> Export CSV
              </button>
            </div>

            <div className="reports-grid">
              <article className="card report-card status-report">
                <div className="report-card-heading">
                  <h3>Inspection outcomes</h3>
                  <span>All saved records</span>
                </div>
                <div className="status-report-content">
                  <div
                    className="status-donut"
                    role="img"
                    aria-label={`${reportStatusTotal} inspections: ${reportStatuses.map((item) => `${item.count} ${item.label.toLowerCase()}`).join(', ')}`}
                    style={statusChartStyle}
                  >
                    <div className="status-donut-center">
                      <strong>{reportStatusTotal}</strong>
                      <span>inspections</span>
                    </div>
                  </div>
                  <ul className="chart-legend">
                    {reportStatuses.map((item) => (
                      <li key={item.label}>
                        <span className="legend-name">
                          <span className="legend-dot" style={{ backgroundColor: item.color }} />
                          {item.label}
                        </span>
                        <strong>{item.count}</strong>
                      </li>
                    ))}
                  </ul>
                </div>
              </article>

              <article className="card report-card">
                <div className="report-card-heading">
                  <h3>Inspections by product</h3>
                  <span>All inspected products</span>
                </div>
                {productSummary.length ? (
                  <div className="bar-chart">
                    {productSummary.map(([product, count]) => (
                      <div className="bar-row" key={product}>
                        <div className="bar-label">
                          <span>{product.replaceAll('_', ' ')}</span>
                          <strong>{count}</strong>
                        </div>
                        <div className="bar-track">
                          <span style={{ width: `${count / maxProductCount * 100}%` }} />
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="report-empty">Product breakdown will appear after your first inspection.</p>
                )}
              </article>

              <article className="card report-card">
                <div className="report-card-heading">
                  <h3>Detected defect types</h3>
                  <span>From inspection results</span>
                </div>
                {defectSummary.length ? (
                  <div className="bar-chart defect-chart">
                    {defectSummary.slice(0, 6).map(([defectType, count]) => (
                      <div className="bar-row" key={defectType}>
                        <div className="bar-label">
                          <span>{defectType.replaceAll('_', ' ')}</span>
                          <strong>{count}</strong>
                        </div>
                        <div className="bar-track">
                          <span style={{ width: `${count / maxDefectCount * 100}%` }} />
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="report-empty">Detected defect types will appear after an inspection finds a defect.</p>
                )}
              </article>
            </div>
          </section>

          <section className="card upload-card" id="inspect">
            <div className="section-heading">
              <div>
                <span className="eyebrow">START AN INSPECTION</span>
                <h2>Inspect a product image</h2>
                <p>Upload a clear product image to classify it and check for anomalies.</p>
              </div>
              <span className="upload-badge" aria-hidden="true">01</span>
            </div>
            {inspectionNotice && (
              <div
                className={`scope-notice ${inspectionNotice.kind}`}
                role={inspectionNotice.kind === 'unsupported' ? 'alert' : 'status'}
              >
                <div className="scope-notice-icon" aria-hidden="true">!</div>
                <div>
                  <strong>{inspectionNotice.title}</strong>
                  <p>{inspectionNotice.body}</p>
                  {inspectionNotice.supportedProducts.length > 0 && (
                    <div className="scope-product-list">
                      <span>Supported categories</span>
                      <p>{inspectionNotice.supportedProducts.join(' · ')}</p>
                    </div>
                  )}
                </div>
              </div>
            )}
            <form onSubmit={handleUpload} className="upload-form">
              <label className="field" htmlFor="product">
                <span>Product category</span>
                <select
                  id="product"
                  value={selectedProduct}
                  onChange={(event) => {
                    setSelectedProduct(event.target.value)
                    setInspectionNotice(null)
                  }}
                >
                  <option value="">Auto-detect product</option>
                  {products.map((item) => (
                    <option key={item.product} value={item.product}>
                      {item.product.replaceAll('_', ' ')}{item.model_status === 'HOLD' ? ' (manual review model)' : ''}
                    </option>
                  ))}
                </select>
              </label>
              <label className="field" htmlFor="image">
                <span>Product image <small>PNG, JPG, or other image format · up to 20 MB</small></span>
                <input
                  id="image"
                  ref={imageInputRef}
                  type="file"
                  accept="image/*"
                  onChange={(event) => {
                    setSelectedFile(event.target.files?.[0] || null)
                    setInspectionNotice(null)
                  }}
                  required
                />
              </label>
              <button type="submit" className="primary-btn" disabled={busy}>
                {busy ? 'Inspecting…' : 'Run inspection'}
                {!busy && <span aria-hidden="true">→</span>}
              </button>
            </form>
          </section>

          {result && (
            <section className="card result-card">
              <div className="section-heading">
                <div>
                  <span className="eyebrow">ANALYSIS COMPLETE</span>
                  <h2>Inspection result</h2>
                </div>
                <span className={`result-status ${result.is_defective ? 'defective' : 'passed'}`}>
                  {result.is_defective ? 'Defect detected' : result.status.replaceAll('_', ' ')}
                </span>
              </div>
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

          <section className="card table-card" id="history">
            <div className="section-heading">
              <div>
                <span className="eyebrow">RECENT ACTIVITY</span>
                <h2>Inspection history</h2>
                <p>Select any row to view its saved result and inspection details.</p>
              </div>
              <span className="history-count">{inspections.length} records</span>
            </div>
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
                    <tr
                      key={item.id}
                      className="clickable-row"
                      tabIndex={0}
                      aria-label={`View saved results for inspection ${item.id}`}
                      aria-haspopup="dialog"
                      onClick={(event) => {
                        if (event.target.closest('button')) return
                        handleViewInspection(item)
                      }}
                      onKeyDown={(event) => {
                        if (event.target !== event.currentTarget) return
                        if (event.key === 'Enter' || event.key === ' ') {
                          event.preventDefault()
                          handleViewInspection(item)
                        }
                      }}
                    >
                      <td>{item.id}</td>
                      <td>{item.file_name}</td>
                      <td>{item.product?.replaceAll('_', ' ') || '—'}</td>
                      <td><span className={`table-status ${item.status}`}>{item.status.replaceAll('_', ' ')}</span></td>
                      <td>{item.defect_type || '—'}</td>
                      <td>{item.type_confidence == null ? '—' : percent(item.type_confidence * 100)}</td>
                      <td>{item.type_review_required ? 'Required' : item.type_confidence == null ? '—' : 'No'}</td>
                      <td>{item.defect_area_pct == null ? '—' : percent(item.defect_area_pct)}</td>
                      <td>{item.action || '—'}</td>
                      <td>
                        <button
                          className="secondary"
                          disabled={busy}
                          onClick={(event) => {
                            event.stopPropagation()
                            handleReinspect(item.id)
                          }}
                        >
                          Re-run
                        </button>
                      </td>
                    </tr>
                  ))}
                  {inspections.length === 0 && (
                    <tr>
                      <td className="empty-state" colSpan="10">No inspections yet. Upload a product image above to get started.</td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>
            </div>
        </main>
      )}

      {selectedInspection && (
        <div
          className="detail-backdrop"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) closeInspectionDetails()
          }}
        >
          <section
            className="inspection-dialog"
            role="dialog"
            aria-modal="true"
            aria-labelledby="inspection-detail-title"
          >
            <header className="detail-header">
              <div>
                <span className="eyebrow">INSPECTION #{selectedInspection.id}</span>
                <h2 id="inspection-detail-title">{selectedInspection.file_name}</h2>
                <p>{selectedInspection.product?.replaceAll('_', ' ') || 'Product not classified'}</p>
              </div>
              <button
                ref={dialogCloseRef}
                type="button"
                className="dialog-close"
                aria-label="Close inspection details"
                onClick={closeInspectionDetails}
              >
                ×
              </button>
            </header>

            {detailLoading ? (
              <p className="detail-message">Loading saved inspection results…</p>
            ) : detailError ? (
              <p className="detail-error" role="alert">{detailError}</p>
            ) : (
              <>
                <div className="detail-status-line">
                  <span className={`result-status ${selectedInspection.status}`}>
                    {selectedInspection.status?.replaceAll('_', ' ') || 'Unknown status'}
                  </span>
                  {selectedInspection.created_at && (
                    <span>{new Date(selectedInspection.created_at).toLocaleString()}</span>
                  )}
                </div>
                {!hasSavedVisuals && (
                  <div className="detail-legacy-note">
                    <p>This older inspection has no saved visual output. Re-run it to generate and store the complete result.</p>
                    <button
                      type="button"
                      className="secondary"
                      disabled={busy}
                      onClick={() => handleReinspect(selectedInspection.id)}
                    >
                      {busy ? 'Re-running…' : 'Re-run and save result'}
                    </button>
                  </div>
                )}
                <div className="detail-metrics">
                  {detailMetrics.map(([label, value]) => (
                    <div className="detail-metric" key={label}>
                      <span>{label}</span>
                      <strong>{value}</strong>
                    </div>
                  ))}
                </div>

                {(selectedInspection.notes || detailAnalysis.review_reason) && (
                  <p className="review-note">
                    {selectedInspection.notes || detailAnalysis.review_reason}
                  </p>
                )}

                {hasSavedVisuals && (
                  <div className="segmentation-previews detail-previews">
                    {detailAnalysis.base64_segmentation && (
                      <figure className="segmentation-preview">
                        <img
                          src={`data:image/png;base64,${detailAnalysis.base64_segmentation}`}
                          alt="Saved segmentation mask overlaid on the original inspection image"
                        />
                        <figcaption>Saved predicted segmentation mask.</figcaption>
                      </figure>
                    )}
                    {detailAnalysis.base64_heatmap && (
                      <figure className="segmentation-preview">
                        <img
                          src={`data:image/png;base64,${detailAnalysis.base64_heatmap}`}
                          alt="Saved anomaly heatmap from this inspection"
                        />
                        <figcaption>Saved anomaly heatmap from this inspection.</figcaption>
                      </figure>
                    )}
                  </div>
                )}
              </>
            )}
          </section>
        </div>
      )}

      <footer className="site-footer">
        <div className="footer-inner">
          <span className="footer-brand">VisionInspect AI</span>
          <span>Visual quality inspection, made clearer.</span>
          <span className="footer-meta">Manufacturing quality workspace</span>
        </div>
      </footer>

      {message && <div className="message" role="status">{message}</div>}
    </div>
  )
}

export default App
