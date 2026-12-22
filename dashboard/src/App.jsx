
import { useCallback, useEffect, useState } from 'react'
import './App.css'
import { MapContainer, TileLayer, CircleMarker, Popup } from 'react-leaflet'
import 'leaflet/dist/leaflet.css'

const API = 'http://127.0.0.1:8000'

const navigation = [
  { icon: '▦', label: 'Overview' },
  { icon: '◈', label: 'Fraud Analytics' },
  { icon: '⇄', label: 'Transactions' },
  { icon: '⌕', label: 'Investigations' },
  { icon: '◉', label: 'Model Performance' },
  { icon: '🌡', label: 'Cold-Chain Monitoring' },
  { icon: '◷', label: 'Recent Shipment Activity' },
    { icon: '⚡', label: 'Live Prediction' },
]

async function apiRequest(path) {
  const response = await fetch(`${API}${path}`)
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    throw new Error(body.detail || `API request failed (${response.status})`)
  }
  return response.json()
}

function number(value) {
  return Number(value || 0).toLocaleString('en-IN')
}

function percent(value) {
  return `${Number(value || 0).toFixed(2)}%`
}

function Panel({ title, subtitle, children, action }) {
  return (
    <section className="panel">
      <div className="panel-heading">
        <div>
          <h3>{title}</h3>
          {subtitle && <p>{subtitle}</p>}
        </div>
        {action}
      </div>
      {children}
    </section>
  )
}

function Loading() {
  return <div className="state-message">Loading data from PharmaGuard API...</div>
}

function ErrorMessage({ message, retry }) {
  return (
    <div className="error-message">
      <strong>Unable to load data</strong>
      <p>{message}</p>
      {retry && <button className="secondary-button" onClick={retry}>Retry</button>}
    </div>
  )
}

function MetricCard({ label, value, note, icon, color }) {
  return (
    <article className="metric-card">
      <div className="metric-top">
        <span>{label}</span>
        <div className={`metric-icon ${color}`}>{icon}</div>
      </div>
      <h2>{value}</h2>
      <p>{note}</p>
    </article>
  )
}


function Overview({ metrics, analytics }) {
  const [selectedMatrixCell, setSelectedMatrixCell] = useState(null)

  if (!metrics || !analytics) return <Loading />

  const test = metrics.test_performance
  const matrix = metrics.confusion_matrix
  const model = metrics.model

  const performance = [
    { label: 'PR-AUC', value: test.pr_auc, display: Number(test.pr_auc).toFixed(4) },
    { label: 'ROC-AUC', value: test.roc_auc, display: Number(test.roc_auc).toFixed(4) },
    { label: 'F1 Score', value: test.f1_score, display: Number(test.f1_score).toFixed(4) },
    { label: 'Recall', value: test.recall / 100, display: percent(test.recall) },
    { label: 'Precision', value: test.precision / 100, display: percent(test.precision) },
  ]

  const fraudRate = analytics.total_records
    ? analytics.fraudulent_records / analytics.total_records * 100
    : 0
const fraudTypes = Array.isArray(analytics.fraud_types)
  ? analytics.fraud_types.map(item => ({
      name: item.fraud_type ?? item.name ?? item.type ?? 'Unknown',
      count: Number(item.count ?? item.total ?? item.value ?? 0)
    }))
  : Object.entries(analytics.fraud_types || {}).map(([name, count]) => ({
      name,
      count: Number(count)
    }))

const maxFraudCount = Math.max(1, ...fraudTypes.map(item => item.count))
  const insights = [
    {
      title: 'Dataset coverage',
      detail: `${number(analytics.total_records)} benchmark transactions are included in the analysis.`
    },
    {
      title: 'Fraud prevalence',
      detail: `${fraudRate.toFixed(2)}% of the benchmark records are labelled fraudulent.`
    },
    {
      title: 'Detection performance',
      detail: `The model detected ${number(matrix.true_positive)} fraudulent test records, with a recall of ${percent(test.recall)}.`
    },
    {
      title: 'Missed fraud cases',
      detail: `${number(matrix.false_negative)} fraudulent test records were not detected at the selected threshold.`
    }
  ]

  return (
    <div className="overview-dashboard">

      <section className="overview-kpis">
        <MetricCard
          label="Dataset Transactions"
          value={number(analytics.total_records)}
          note="Total benchmark records"
          icon="▤"
          color="blue"
        />
        <MetricCard
          label="Fraudulent Records"
          value={number(analytics.fraudulent_records)}
          note={`${fraudRate.toFixed(2)}% of dataset`}
          icon="⚠"
          color="red"
        />
        <MetricCard
          label="Test Fraud Detected"
          value={number(matrix.true_positive)}
          note={`${percent(test.recall)} test recall`}
          icon="⌁"
          color="orange"
        />
        <MetricCard
          label="Model Precision"
          value={percent(test.precision)}
          note="Held-out test evaluation"
          icon="◉"
          color="green"
        />
      </section>

      <section className="overview-main-grid">

        <Panel
          title="Fraud Type Distribution"
          subtitle="Breakdown of fraudulent records by category"
          action={<span className="model-badge">DATASET ANALYSIS</span>}
        >
          <div className="overview-performance">
  {fraudTypes.map(item => (
    <div className="overview-performance-item" key={item.name}>
      <div className="overview-chart-label">
        <span>{item.name}</span>
        <strong>{number(item.count)}</strong>
      </div>
      <div className="overview-track">
        <div
          className="overview-fill"
          style={{
            width: `${(item.count / maxFraudCount) * 100}%`
          }}
        />
      </div>
    </div>
  ))}
  {fraudTypes.length === 0 && <p>No fraud type data available.</p>}
</div>
        </Panel>

        <Panel
          title="Model Performance"
          subtitle="Independent held-out test evaluation"
          action={<span className="model-badge">GBT MODEL</span>}
        >
          <div className="overview-model-info">
            <div>
              <span>Algorithm</span>
              <strong>{model.name}</strong>
            </div>
            <div>
              <span>Threshold</span>
              <strong>{model.threshold}</strong>
            </div>
            <div>
              <span>Features</span>
              <strong>{model.feature_count}</strong>
            </div>
          </div>
<div className="overview-metric-chart">
  {performance.map(item => (
    <div className="metric-chart-column" key={item.label}>
      <strong className="metric-chart-value">
        {item.display}
      </strong>

      <div className="metric-chart-track">
        <div
          className="metric-chart-bar"
          style={{
            height: `${Math.min(100, Math.max(0, item.value * 100))}%`
          }}
        />
      </div>

      <span className="metric-chart-label">
        {item.label}
      </span>
    </div>
  ))}
</div>
          
        </Panel>

      </section>

      <section className="overview-bottom-grid">

        <Panel
          title="Confusion Matrix"
          subtitle={`Final test set · Threshold ${model.threshold}`}
        >
          <div className="matrix">
  <button
    type="button"
    className={`matrix-cell true-negative ${selectedMatrixCell === 'tn' ? 'selected' : ''}`}
    onClick={() => setSelectedMatrixCell(selectedMatrixCell === 'tn' ? null : 'tn')}
    aria-pressed={selectedMatrixCell === 'tn'}
  >
    <strong>{number(matrix.true_negative)}</strong>
    <span>True Negative</span>
  </button>

  <button
    type="button"
    className={`matrix-cell false-positive ${selectedMatrixCell === 'fp' ? 'selected' : ''}`}
    onClick={() => setSelectedMatrixCell(selectedMatrixCell === 'fp' ? null : 'fp')}
    aria-pressed={selectedMatrixCell === 'fp'}
  >
    <strong>{number(matrix.false_positive)}</strong>
    <span>False Positive</span>
  </button>

  <button
    type="button"
    className={`matrix-cell false-negative ${selectedMatrixCell === 'fn' ? 'selected' : ''}`}
    onClick={() => setSelectedMatrixCell(selectedMatrixCell === 'fn' ? null : 'fn')}
    aria-pressed={selectedMatrixCell === 'fn'}
  >
    <strong>{number(matrix.false_negative)}</strong>
    <span>False Negative</span>
  </button>

  <button
    type="button"
    className={`matrix-cell true-positive ${selectedMatrixCell === 'tp' ? 'selected' : ''}`}
    onClick={() => setSelectedMatrixCell(selectedMatrixCell === 'tp' ? null : 'tp')}
    aria-pressed={selectedMatrixCell === 'tp'}
  >
    <strong>{number(matrix.true_positive)}</strong>
    <span>True Positive</span>
  </button>
</div>
{selectedMatrixCell && (
  <div className="matrix-explanation">
    {selectedMatrixCell === 'tn' && (
      <>
        <strong>True Negative</strong>
        <p>The model correctly identified legitimate transactions as legitimate.</p>
      </>
    )}

    {selectedMatrixCell === 'fp' && (
      <>
        <strong>False Positive</strong>
        <p>The model incorrectly flagged legitimate transactions as fraudulent.</p>
      </>
    )}

    {selectedMatrixCell === 'fn' && (
      <>
        <strong>False Negative</strong>
        <p>The model failed to detect transactions that were actually fraudulent.</p>
      </>
    )}

    {selectedMatrixCell === 'tp' && (
      <>
        <strong>True Positive</strong>
        <p>The model correctly identified transactions that were actually fraudulent.</p>
      </>
    )}
  </div>
)}
        </Panel>

        <Panel
          title="Insight Summary"
          subtitle="Key observations from the current evaluation"
        >
          <div className="overview-insights">
            {insights.map((item, index) => (
              <div className="overview-insight" key={item.title}>
                <span className="overview-insight-number">
                  0{index + 1}
                </span>
                <div>
                  <strong>{item.title}</strong>
                  <p>{item.detail}</p>
                </div>
              </div>
            ))}
          </div>
        </Panel>

      </section>

    </div>
  )
}

function FraudAnalytics({ analytics, metrics }) {
  const [recentRecords, setRecentRecords] = useState([])
const [activityRecords, setActivityRecords] = useState([])
const [originRecords, setOriginRecords] = useState([])
const [recentLoading, setRecentLoading] = useState(true)

useEffect(() => {
  let active = true

  Promise.all([
    apiRequest('/api/investigations?page=1&limit=5'),
    apiRequest('/api/investigations?page=1&limit=100'),
    apiRequest('/api/shipment-activity?limit=50')
  ])
    .then(([recent, origins, activity]) => {
      if (!active) return

      setRecentRecords(recent.investigations || [])
      setOriginRecords(origins.investigations || [])
      setActivityRecords(activity.activities || [])
    })
    .catch(err => console.error('Fraud analytics data:', err))
    .finally(() => {
      if (active) setRecentLoading(false)
    })

  return () => {
    active = false
  }
}, [])

  useEffect(() => {
    let active = true

    apiRequest('/api/investigations?page=1&limit=5')
      .then(data => {
        if (active) setRecentRecords(data.investigations || [])
      })
      .catch(err => console.error('Recent investigations:', err))
      .finally(() => {
        if (active) setRecentLoading(false)
      })

    return () => { active = false }
  }, [])

  if (!analytics || !metrics) return <Loading />

  const test = metrics.test_performance
  const matrix = metrics.confusion_matrix
  const model = metrics.model

  const total = Number(analytics.total_records || 0)
  const fraud = Number(analytics.fraudulent_records || 0)
  const legitimate = Number(analytics.legitimate_records || 0)
  const fraudRate = total ? fraud / total * 100 : 0

  const fraudTypes = analytics.fraud_types || []
  const maxFraud = Math.max(
    1,
    ...fraudTypes.map(item => Number(item.count || 0))
  )
const timelineCounts = Object.entries(
  activityRecords.reduce((counts, item) => {
    const date = new Date(item.timestamp)

    if (!Number.isNaN(date.getTime())) {
      const key = date.toISOString().slice(0, 10)
      counts[key] = (counts[key] || 0) + 1
    }

    return counts
  }, {})
)
  .sort(([a], [b]) => a.localeCompare(b))
  .slice(-7)

const maxTimelineCount = Math.max(
  1,
  ...timelineCounts.map(([, count]) => count)
)

const countryCounts = Object.entries(
  originRecords.reduce((counts, item) => {
    const country = item.country || 'Unknown'
    counts[country] = (counts[country] || 0) + 1
    return counts
  }, {})
)
  .map(([country, count]) => ({ country, count }))
  .sort((a, b) => b.count - a.count)
  .slice(0, 6)

const maxCountryCount = Math.max(
  1,
  ...countryCounts.map(item => item.count)
)
  const outcomes = [
    { label: 'True Positive', value: matrix.true_positive, color: 'tp' },
    { label: 'False Negative', value: matrix.false_negative, color: 'fn' },
    { label: 'False Positive', value: matrix.false_positive, color: 'fp' },
    { label: 'True Negative', value: matrix.true_negative, color: 'tn' }
  ]

  const modelScores = [
    { label: 'Precision', value: test.precision, display: percent(test.precision) },
    { label: 'Recall', value: test.recall, display: percent(test.recall) },
    { label: 'F1 Score', value: test.f1_score * 100, display: Number(test.f1_score).toFixed(4) },
    { label: 'ROC-AUC', value: test.roc_auc * 100, display: Number(test.roc_auc).toFixed(4) },
    { label: 'PR-AUC', value: test.pr_auc * 100, display: Number(test.pr_auc).toFixed(4) }
  ]

  return (
    <div className="fa-dashboard">

      <section className="fa-kpis">
        <MetricCard label="Total Transactions"
          value={number(total)}
          note="Complete benchmark dataset"
          icon="▤" color="blue" />

        <MetricCard label="Fraudulent Records"
          value={number(fraud)}
          note={`${fraudRate.toFixed(2)}% of dataset`}
          icon="⚠" color="red" />

        <MetricCard label="Fraud Rate"
          value={`${fraudRate.toFixed(2)}%`}
          note="Ground-truth dataset labels"
          icon="◉" color="orange" />

        <MetricCard label="Model Precision"
          value={percent(test.precision)}
          note="Independent test evaluation"
          icon="✓" color="green" />

        <MetricCard label="Model Recall"
          value={percent(test.recall)}
          note="Independent test evaluation"
          icon="⌁" color="blue" />
      </section>

      <section className="fa-middle-grid">

        <Panel
          title="Fraud Detection Outcomes"
          subtitle="Confusion matrix · Independent test set"
          action={<span className="model-badge">GBT MODEL</span>}
        >
          <div className="fa-outcomes">
            {outcomes.map(item => (
              <div className="fa-outcome" key={item.label}>
                <div className="fa-outcome-label">
                  <span>{item.label}</span>
                  <strong>{number(item.value)}</strong>
                </div>
                <div className="fa-track">
                  <div
                    className={`fa-fill ${item.color}`}
                    style={{
                      width: `${Number(item.value) /
                        Math.max(1, Number(test.total_records)) * 100}%`
                    }}
                  />
                </div>
              </div>
            ))}
          </div>
          <p className="fa-footnote">
            {number(test.total_records)} records in the held-out test set
          </p>
        </Panel>

        <Panel
          title="Model Health"
          subtitle="Tuned Gradient Boosted Trees · Test metrics"
          action={<span className="fa-status">EVALUATED</span>}
        >
          <div className="fa-model-info">
            <div>
              <span>Algorithm</span>
              <strong>{model.name}</strong>
            </div>
            <div>
              <span>Threshold</span>
              <strong>{model.threshold}</strong>
            </div>
            <div>
              <span>Features</span>
              <strong>{model.feature_count}</strong>
            </div>
          </div>

          <div className="fa-model-scores">
            {modelScores.map(item => (
              <div className="fa-score" key={item.label}>
                <div>
                  <span>{item.label}</span>
                  <strong>{item.display}</strong>
                </div>
                <div className="fa-track">
                  <div
                    className="fa-fill score-fill"
                    style={{
                      width: `${Math.min(100, Math.max(0, item.value))}%`
                    }}
                  />
                </div>
              </div>
            ))}
          </div>
        </Panel>

      </section>

<section className="fa-origin-grid">

  <Panel
    title="Detection Timeline"
    subtitle="Recorded shipment events grouped by date"
    action={<span className="model-badge">LATEST 50 EVENTS</span>}
  >
    <div className="fa-timeline">
      {timelineCounts.map(([date, count]) => (
        <div className="fa-timeline-item" key={date}>
          <div className="fa-timeline-value">{count}</div>
          <div className="fa-timeline-bar-area">
            <div
              className="fa-timeline-bar"
              style={{
                height: `${Math.max(5, count / maxTimelineCount * 100)}%`
              }}
            />
          </div>
          <span>
            {new Date(`${date}T00:00:00`).toLocaleDateString(
              'en-IN',
              { day: '2-digit', month: 'short' }
            )}
          </span>
        </div>
      ))}
      {timelineCounts.length === 0 && (
        <p className="fa-footnote">No timestamped shipment events available.</p>
      )}
    </div>
    <p className="fa-footnote">
      Event volume, not confirmed fraud detections.
    </p>
  </Panel>

  <Panel
    title="Country Origins"
subtitle="Flagged records by country"
action={<span className="model-badge">SAMPLE</span>}
  >
    <div className="fa-origin-list">
      {countryCounts.map(item => (
        <div className="fa-origin-item" key={item.country}>
          <div className="fa-origin-heading">
            <span>{item.country}</span>
            <strong>{number(item.count)}</strong>
          </div>
          <div className="fa-track">
            <div
              className="fa-fill fa-origin-fill"
              style={{
                width: `${item.count / maxCountryCount * 100}%`
              }}
            />
          </div>
        </div>
      ))}
      {countryCounts.length === 0 && (
        <p className="fa-footnote">No country data available.</p>
      )}
    </div>
    <p className="fa-footnote">
      Counts describe this sample, not country-level fraud risk.
    </p>
  </Panel>

</section>


      <section className="fa-bottom-grid">

        <Panel
          title="Fraud by Pattern"
          subtitle="Distribution of ground-truth fraud categories"
          action={<span className="model-badge">{fraudTypes.length} CATEGORIES</span>}
        >
          <div className="fa-patterns">
            {fraudTypes.map(item => (
              <div className="fa-pattern" key={item.type}>
                <div className="fa-pattern-heading">
                  <span>{item.type}</span>
                  <strong>{number(item.count)}</strong>
                </div>
                <div className="fa-track">
                  <div
                    className="fa-fill pattern-fill"
                    style={{
                      width: `${Number(item.count) / maxFraud * 100}%`
                    }}
                  />
                </div>
              </div>
            ))}
            {fraudTypes.length === 0 && (
              <p>No fraud category data available.</p>
            )}
          </div>
        </Panel>

        <Panel
          title="Dataset Summary"
          subtitle="Benchmark record composition"
        >
          <div className="fa-summary">
            <div>
              <span className="fa-dot legitimate-dot" />
              <span>Legitimate records</span>
              <strong>{number(legitimate)}</strong>
            </div>
            <div>
              <span className="fa-dot fraud-dot" />
              <span>Fraudulent records</span>
              <strong>{number(fraud)}</strong>
            </div>
            <div className="fa-summary-total">
              <span>Total records</span>
              <strong>{number(total)}</strong>
            </div>
          </div>
          <div className="fa-composition">
            <div style={{ width: `${total ? legitimate / total * 100 : 0}%` }} />
            <div style={{ width: `${fraudRate}%` }} />
          </div>
          <p className="fa-footnote">
            Dataset labels are separate from model predictions.
          </p>
        </Panel>

      </section>

      <Panel
        title="Recent Flagged Records"
        subtitle="Latest records returned by the dataset investigations endpoint"
        action={<span className="model-badge">DATASET FLAGS</span>}
      >
        {recentLoading ? (
          <Loading />
        ) : recentRecords.length === 0 ? (
          <p className="fa-footnote">No investigation records available.</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Batch ID</th>
                  <th>Country</th>
                  <th>Event Type</th>
                  <th>Fraud Type</th>
                  <th>Timestamp</th>
                </tr>
              </thead>
              <tbody>
                {recentRecords.map((item, index) => (
                  <tr key={`${item.batch_id}-${item.timestamp}-${index}`}>
                    <td>{item.batch_id || '—'}</td>
                    <td>{item.country || '—'}</td>
                    <td>{item.event_type || '—'}</td>
                    <td>{item.fraud_type || '—'}</td>
                    <td>{item.timestamp || '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <p className="fa-footnote">
          These are dataset investigation flags, not live model-generated blocks.
        </p>
      </Panel>

    </div>
  )
}

function TransactionTable({ rows, kind }) {
  if (!rows?.length) {
    return <div className="state-message">No records found for these filters.</div>
  }

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Batch ID</th><th>Country</th><th>Event</th><th>Actor</th>
            <th>Temperature</th><th>QR Verified</th><th>Fraud Label</th><th>Fraud Type</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => {
            const fraud = Number(row.is_fraud_ground_truth) === 1
            return (
              <tr key={`${row.batch_id}-${row.timestamp}-${index}`}>
                <td>{row.batch_id}</td>
                <td>{row.country}</td>
                <td>{row.event_type}</td>
                <td>{row.actor_type}</td>
                <td>{row.temperature ?? '—'}</td>
                <td>{String(row.qr_verified ?? '—')}</td>
                <td><span className={`pill ${fraud ? 'danger' : 'safe'}`}>
                  {fraud ? 'Fraud' : 'Legitimate'}
                </span></td>
                <td>{row.fraud_type || '—'}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

function DataWorkspace({ kind, eventTypes }) {
  const investigations = kind === 'Investigations'
  const endpoint = investigations ? '/api/investigations' : '/api/transactions'
  const [rows, setRows] = useState([])
  const [search, setSearch] = useState('')
  const [appliedSearch, setAppliedSearch] = useState('')
  const [eventType, setEventType] = useState('')
  const [fraudOnly, setFraudOnly] = useState(false)
  const [page, setPage] = useState(1)
  const [total, setTotal] = useState(0)
  const [totalPages, setTotalPages] = useState(1)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const loadRows = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      const params = new URLSearchParams({ page: String(page), limit: '20' })
      if (appliedSearch) params.set('search', appliedSearch)
      if (!investigations && eventType) params.set('event_type', eventType)
      if (!investigations && fraudOnly) params.set('fraud_only', 'true')

      const data = await apiRequest(`${endpoint}?${params.toString()}`)
      setRows(investigations ? data.investigations : data.transactions)
      setTotal(data.total)
      setTotalPages(data.total_pages)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }, [endpoint, investigations, page, appliedSearch, eventType, fraudOnly])

  useEffect(() => { loadRows() }, [loadRows])

  function applySearch(event) {
    event.preventDefault()
    setPage(1)
    setAppliedSearch(search.trim())
  }

  function resetFilters() {
    setSearch('')
    setAppliedSearch('')
    setEventType('')
    setFraudOnly(false)
    setPage(1)
  }

  return (
    <Panel
      title={investigations ? 'Investigation Records' : 'Supply Chain Transactions'}
      subtitle={investigations
        ? 'Records marked as detected by the dataset regulator/interception field'
        : 'Browse and filter the pharmaceutical supply-chain event dataset'}
      action={<span className="record-count">{number(total)} records</span>}
    >
      {investigations && (
        <div className="info-note">
          These are dataset regulator-detected records, not predictions from the GBT model.
        </div>
      )}

      <form className="filter-bar" onSubmit={applySearch}>
        <input value={search} onChange={(e) => setSearch(e.target.value)}
          placeholder="Search batch, actor, event or country..." />
        {!investigations && (
          <>
            <select value={eventType} onChange={(e) => { setEventType(e.target.value); setPage(1) }}>
              <option value="">All event types</option>
              {eventTypes.map((type) => <option key={type} value={type}>{type}</option>)}
            </select>
            <label className="check-filter">
              <input type="checkbox" checked={fraudOnly}
                onChange={(e) => { setFraudOnly(e.target.checked); setPage(1) }} />
              Fraud only
            </label>
          </>
        )}
        <button className="primary-button" type="submit">Search</button>
        <button className="secondary-button" type="button" onClick={resetFilters}>Reset</button>
      </form>

      {loading ? <Loading /> : error ? <ErrorMessage message={error} retry={loadRows} /> : (
        <>
          <TransactionTable rows={rows} kind={kind} />
          <div className="pagination">
            <span>Page {page} of {totalPages} · {number(total)} records</span>
            <div>
              <button className="secondary-button" disabled={page <= 1}
                onClick={() => setPage((p) => p - 1)}>Previous</button>
              <button className="secondary-button" disabled={page >= totalPages}
                onClick={() => setPage((p) => p + 1)}>Next</button>
            </div>
          </div>
        </>
      )}
    </Panel>
  )
}

function ModelPerformance({ data }) {
  if (!data) return <Loading />
  const [hoveredMetric, setHoveredMetric] = useState(null)

  const p = data.test_performance
  const m = data.confusion_matrix
  const model = data.model

  const metrics = [
    {
      label: 'Accuracy',
      value: Number(p.accuracy),
      display: percent(p.accuracy),
      description: 'Overall correct predictions'
    },
    {
      label: 'Precision',
      value: Number(p.precision),
      display: percent(p.precision),
      description: 'Reliability of fraud alerts'
    },
    {
      label: 'Recall',
      value: Number(p.recall),
      display: percent(p.recall),
      description: 'Fraud cases successfully detected'
    },
    {
      label: 'F1 Score',
      value: Number(p.f1_score) * 100,
      display: Number(p.f1_score).toFixed(4),
      description: 'Balance between precision and recall'
    },
    {
      label: 'ROC-AUC',
      value: Number(p.roc_auc) * 100,
      display: Number(p.roc_auc).toFixed(4),
      description: 'Overall ranking discrimination'
    },
    {
      label: 'PR-AUC',
      value: Number(p.pr_auc) * 100,
      display: Number(p.pr_auc).toFixed(4),
      description: 'Precision-recall performance'
    }
  ]

  const missedRate = 100 - Number(p.recall)
  const falseDiscoveryRate = 100 - Number(p.precision)

  return (
    <div className="mp-dashboard">

      <section className="mp-header">
        <div>
          <span className="mp-eyebrow">MODEL EVALUATION</span>
          <h2>Model Performance</h2>
          <p>
            Independent evaluation of the trained fraud detection model
          </p>
        </div>
        <span className="mp-badge">HELD-OUT TEST SET</span>
      </section>

      

<Panel
  title="Model Evaluation Scatter Plot"
  subtitle="Independent held-out test set · Hover over each point for metric details"
>
  <div className="mp-scatter-container">
    <svg
      className="mp-scatter-svg"
      viewBox="0 0 760 390"
      role="img"
      aria-label="Scatter plot comparing six model evaluation metrics"
    >
      {/* Horizontal grid lines and Y-axis labels */}
      {[0, 25, 50, 75, 100].map(tick => {
        const y = 320 - tick * 2.6

        return (
          <g key={tick}>
            <line
              x1="75"
              y1={y}
              x2="735"
              y2={y}
              className="mp-scatter-grid"
            />
            <text
              x="60"
              y={y + 5}
              textAnchor="end"
              className="mp-scatter-axis-label"
            >
              {tick}%
            </text>
          </g>
        )
      })}

      {/* Metric points */}
      {metrics.map((item, index) => {
        const x = 120 + index * 118
        const y = 320 - item.value * 2.6

        return (
          <g
  key={item.label}
  className="mp-scatter-point"
  onMouseEnter={() => setHoveredMetric(item)}
  onMouseLeave={() => setHoveredMetric(null)}
  onFocus={() => setHoveredMetric(item)}
  onBlur={() => setHoveredMetric(null)}
>
            <line
              x1={x}
              y1="320"
              x2={x}
              y2={y}
              className="mp-scatter-stem"
            />

            <circle
              cx={x}
              cy={y}
              r="9"
              className="mp-scatter-dot"
              tabIndex={0}
            >
              
            </circle>

            <text
              x={x}
              y={y - 19}
              textAnchor="middle"
              className="mp-scatter-value"
            >
              {item.display}
            </text>

            <text
              x={x}
              y="350"
              textAnchor="middle"
              className="mp-scatter-axis-label"
            >
              {item.label}
            </text>
            {hoveredMetric?.label === item.label && (
  <g className="mp-scatter-tooltip">
    <rect
      x={Math.min(535, Math.max(75, x - 105))}
      y={Math.max(8, y - 100)}
      width="210"
      height="76"
      rx="9"
      className="mp-scatter-tooltip-bg"
    />

    <text
      x={Math.min(535, Math.max(75, x - 105)) + 12}
      y={Math.max(8, y - 100) + 21}
      className="mp-scatter-tooltip-title"
    >
      {item.label}: {item.display}
    </text>

    <text
      x={Math.min(535, Math.max(75, x - 105)) + 12}
      y={Math.max(8, y - 100) + 43}
      className="mp-scatter-tooltip-description"
    >
      {item.description}
    </text>
  </g>
)}
          </g>
        )
      })}

      <text
        x="405"
        y="382"
        textAnchor="middle"
        className="mp-scatter-axis-title"
      >
        Evaluation Metrics
      </text>
    </svg>
  </div>
</Panel>


      <section className="mp-main-grid">

        <Panel
          title="Model Configuration"
          subtitle="Training and evaluation information"
          action={<span className="model-badge">GBT MODEL</span>}
        >
          <div className="mp-config-grid">
            <div>
              <span>Algorithm</span>
              <strong>{model.name}</strong>
            </div>
            <div>
              <span>Decision Threshold</span>
              <strong>{model.threshold}</strong>
            </div>
            <div>
              <span>Feature Dimensions</span>
              <strong>{model.feature_count}</strong>
            </div>
            <div>
              <span>Test Records</span>
              <strong>{number(p.total_records)}</strong>
            </div>
          </div>

          <div className="mp-evaluation-method">
            <span>Evaluation Method</span>
            <strong>{data.evaluation_method}</strong>
          </div>
        </Panel>

        <Panel
          title="Confusion Matrix"
          subtitle="Actual labels compared with model predictions"
        >
          <div className="mp-matrix">
            <div className="mp-matrix-heading">
              <span>ACTUAL / PREDICTED</span>
              <div>
                <span>Predicted Negative</span>
                <span>Predicted Positive</span>
              </div>
            </div>

            <div className="mp-matrix-row">
              <span className="mp-row-label">Actual Negative</span>
              <div className="mp-matrix-cell mp-tn">
                <strong>{number(m.true_negative)}</strong>
                <span>True Negative</span>
              </div>
              <div className="mp-matrix-cell mp-fp">
                <strong>{number(m.false_positive)}</strong>
                <span>False Positive</span>
              </div>
            </div>

            <div className="mp-matrix-row">
              <span className="mp-row-label">Actual Positive</span>
              <div className="mp-matrix-cell mp-fn">
                <strong>{number(m.false_negative)}</strong>
                <span>False Negative</span>
              </div>
              <div className="mp-matrix-cell mp-tp">
                <strong>{number(m.true_positive)}</strong>
                <span>True Positive</span>
              </div>
            </div>
          </div>
        </Panel>

      </section>

      <section className="mp-insights-grid">

        <Panel
          title="Detection Effectiveness"
          subtitle="Understanding the model's fraud detection results"
        >
          <div className="mp-insight-row">
            <div>
              <span>Fraud detection recall</span>
              <strong>{percent(p.recall)}</strong>
            </div>
            <p>Share of actual fraudulent test records detected.</p>
          </div>

          <div className="mp-insight-row">
            <div>
              <span>Missed fraud rate</span>
              <strong className="mp-warning">
                {missedRate.toFixed(2)}%
              </strong>
            </div>
            <p>Share of actual fraudulent test records not detected.</p>
          </div>

          <div className="mp-insight-row">
            <div>
              <span>False discovery rate</span>
              <strong>{falseDiscoveryRate.toFixed(2)}%</strong>
            </div>
            <p>Share of positive model alerts that were false positives.</p>
          </div>
        </Panel>

        <Panel
          title="Evaluation Summary"
          subtitle="Key observations from the held-out test set"
        >
          <div className="mp-summary-item">
            <span className="mp-summary-number">01</span>
            <div>
              <strong>Strong overall accuracy</strong>
              <p>
                The model achieved {percent(p.accuracy)} accuracy on
                the independent test set.
              </p>
            </div>
          </div>

          <div className="mp-summary-item">
            <span className="mp-summary-number">02</span>
            <div>
              <strong>Moderate fraud detection recall</strong>
              <p>
                The model detected {percent(p.recall)} of actual
                fraudulent test records.
              </p>
            </div>
          </div>

          <div className="mp-summary-item">
            <span className="mp-summary-number">03</span>
            <div>
              <strong>Precision of fraud alerts</strong>
              <p>
                {percent(p.precision)} of positive model predictions
                were correct.
              </p>
            </div>
          </div>

          <div className="mp-summary-item">
            <span className="mp-summary-number">04</span>
            <div>
              <strong>Further improvement opportunity</strong>
              <p>
                Recall can be improved to reduce missed fraudulent
                transactions, while monitoring false positives.
              </p>
            </div>
          </div>
        </Panel>

      </section>

      <p className="mp-disclaimer">
        All metrics represent the independent held-out test evaluation.
        They are not live production monitoring statistics.
      </p>

    </div>
  )
}



function LivePrediction() {
  const [payload, setPayload] = useState(JSON.stringify({
    country: "PK",
    event_type: "manufacturing",
    actor_type: "manufacturer",
    actor_country: "PK",
    leg: 1,
    timestamp: "2024-01-01T06:05:04",
    temperature: 8.31,
    humidity: 45,
    gps_lat: 24.8607,
    gps_lng: 67.0011,
    weight: 100,
    battery_level: 95,
    gps_deviation_km: 0,
    batch_tx_index: 1,
    rolling_excursion_rate: 0,
    is_cross_border: false,
    customs_event: false,
    qr_verified: true,
    rfid_scanned: true,
    seal_intact: true,
    door_open: false
  }, null, 2))

  const [result, setResult] = useState(null)
  const [history, setHistory] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  async function predict() {
    setLoading(true)
    setError('')
    setResult(null)

    try {
      const transaction = JSON.parse(payload)
      const response = await fetch(`${API}/api/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(transaction)
      })

      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.detail || 'Prediction failed')
      }

      setResult(data)
      setHistory((previous) => [
  {
    id: Date.now(),
    probability: data.fraud_probability_percent,
    risk: data.risk_level,
    decision: data.decision
  },
  ...previous
])
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <Panel title="Live Fraud Prediction"
      subtitle="Submit transaction data to the trained Scala Spark GBT model">
      <div className="filter-bar">
        <span>Transaction JSON</span>
        <button className="primary-button"
          onClick={predict} disabled={loading}>
          {loading ? 'Analysing...' : 'Analyse Transaction'}
        </button>
      </div>

      <textarea
        value={payload}
        onChange={(e) => setPayload(e.target.value)}
        rows={20}
        style={{ width: '100%', fontFamily: 'monospace', padding: '14px' }}
      />

      {error && <div className="error-message">{error}</div>}

      
{result && (
  <div className="prediction-result">
    <div className="prediction-header">
      <h3>Prediction Summary</h3>
      <span className={`risk-badge risk-${String(result.risk_level).toLowerCase()}`}>
        {result.risk_level} RISK
      </span>
    </div>

    <div className="probability-section">
      <div className="probability-heading">
        <span>Fraud Probability</span>
        <strong>{Number(result.fraud_probability_percent).toFixed(2)}%</strong>
      </div>

      <div className="probability-track">
        <div
          className="probability-fill"
          style={{
            width: `${Math.min(100, Math.max(0, Number(result.fraud_probability_percent)))}%`
          }}
        />
      </div>
    </div>

    <div className="prediction-stats">
      <div>
        <span>Decision</span>
        <strong>{result.decision}</strong>
      </div>
      <div>
        <span>Decision Threshold</span>
        <strong>{(result.threshold * 100).toFixed(0)}%</strong>
      </div>
    </div>

    <p className="prediction-explanation">
      {result.prediction === 1
        ? 'This transaction has crossed the model decision threshold and has been flagged for review.'
        : 'This transaction is below the model decision threshold and has not been flagged.'}
    </p>
  </div>
)}

<Panel title="Prediction History" subtitle="Previously analysed transactions">
  {history.length === 0 ? (
    <p className="state-message">No predictions yet. Analyse a transaction to begin.</p>
  ) : (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Time</th>
            <th>Fraud Probability</th>
            <th>Risk Level</th>
            <th>Decision</th>
          </tr>
        </thead>
        <tbody>
          {history.map((item) => (
            <tr key={item.id}>
              <td>{new Date(item.id).toLocaleTimeString()}</td>
              <td>{Number(item.probability).toFixed(2)}%</td>
              <td>{item.risk}</td>
              <td>{item.decision}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )}
</Panel>


    </Panel>
  )
}

function ColdChainMonitoring() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [minTemp, setMinTemp] = useState('2')
  const [maxTemp, setMaxTemp] = useState('8')

  const loadColdChain = useCallback(async () => {
    setLoading(true)
    setError('')

    try {
      const params = new URLSearchParams({
        min_temperature: minTemp,
        max_temperature: maxTemp,
        limit: '100'
      })

      const result = await apiRequest(`/api/cold-chain?${params}`)
      setData(result)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }, [minTemp, maxTemp])

  useEffect(() => {
    loadColdChain()
  }, [loadColdChain])

  const summary = data?.summary
  const readings = data?.readings || []

  return (
    <>
      <Panel
        title="Cold-Chain Environmental Overview"
        subtitle="Temperature and humidity readings from recorded shipment events"
        action={<span className="model-badge">DATASET MONITORING</span>}
      >
        <form
          className="filter-bar"
          onSubmit={(e) => {
            e.preventDefault()
            loadColdChain()
          }}
        >
          <label>
            Minimum °C
            <input
              type="number"
              step="0.1"
              value={minTemp}
              onChange={(e) => setMinTemp(e.target.value)}
            />
          </label>

          <label>
            Maximum °C
            <input
              type="number"
              step="0.1"
              value={maxTemp}
              onChange={(e) => setMaxTemp(e.target.value)}
            />
          </label>

          <button className="primary-button" type="submit">
            Apply Range
          </button>
        </form>

        {loading ? <Loading /> : error ? (
          <ErrorMessage message={error} retry={loadColdChain} />
        ) : summary && (
          <>
            <section className="metrics-grid">
              <MetricCard
                label="Total Readings"
                value={number(summary.total_readings)}
                note="Dataset temperature records"
                icon="▤"
                color="blue"
              />
              <MetricCard
                label="Average Temperature"
                value={`${summary.average_temperature}°C`}
                note="Across all recorded readings"
                icon="🌡"
                color="orange"
              />
              <MetricCard
                label="Temperature Excursions"
                value={number(summary.temperature_excursions)}
                note={`Outside ${minTemp}°C to ${maxTemp}°C`}
                icon="⚠"
                color="red"
              />
              <MetricCard
                label="Average Humidity"
                value={`${summary.average_humidity}%`}
                note="Across all recorded readings"
                icon="◉"
                color="green"
              />
            </section>

            <section className="content-grid">
              <Panel
                title="Temperature Range"
                subtitle="Observed minimum and maximum dataset temperatures"
              >
                <div className="model-details">
                  <div>
                    <span>Minimum Recorded</span>
                    <strong>{summary.minimum_temperature}°C</strong>
                  </div>
                  <div>
                    <span>Maximum Recorded</span>
                    <strong>{summary.maximum_temperature}°C</strong>
                  </div>
                  <div>
                    <span>Reference Range</span>
                    <strong>{minTemp}°C – {maxTemp}°C</strong>
                  </div>
                </div>
                <div className="info-note">
                  The reference range is configurable for demonstration.
                  It is not a universal pharmaceutical storage standard.
                </div>
              </Panel>

              <Panel
                title="Recent Environmental Readings"
                subtitle="Latest 100 available dataset records"
              >
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Batch</th>
                        <th>Temperature</th>
                        <th>Humidity</th>
                        <th>Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {readings.slice(0, 10).map((item, index) => (
                        <tr key={`${item.batch_id}-${item.timestamp}-${index}`}>
                          <td>{item.batch_id}</td>
                          <td>{item.temperature}°C</td>
                          <td>{item.humidity ?? '—'}%</td>
                          <td>
                            <span className={`pill ${
                              item.status === 'EXCURSION' ? 'danger' : 'safe'
                            }`}>
                              {item.status}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Panel>
            </section>
          </>
        )}
      </Panel>
    </>
  )
}

function RecentShipmentActivity() {
  const [activities, setActivities] = useState([])
  const validLocations = activities.filter(
  (item) =>
    Number.isFinite(Number(item.latitude)) &&
    Number.isFinite(Number(item.longitude)) &&
    item.latitude !== null &&
    item.longitude !== null &&
    Math.abs(Number(item.latitude)) <= 90 &&
    Math.abs(Number(item.longitude)) <= 180
)

const mapCenter = validLocations.length
  ? [Number(validLocations[0].latitude), Number(validLocations[0].longitude)]
  : [20, 0]
  const eventTypeCounts = Object.entries(
  activities.reduce((counts, item) => {
    const type = item.event_type || 'Unknown'
    counts[type] = (counts[type] || 0) + 1
    return counts
  }, {})
).map(([name, count]) => ({ name, count }))

const countryCounts = Object.entries(
  activities.reduce((counts, item) => {
    const country = item.country || 'Unknown'
    counts[country] = (counts[country] || 0) + 1
    return counts
  }, {})
)
  .map(([name, count]) => ({ name, count }))
  .sort((a, b) => b.count - a.count)
  .slice(0, 8)

const maxEventCount = Math.max(
  1,
  ...eventTypeCounts.map(item => item.count)
)

const maxCountryCount = Math.max(
  1,
  ...countryCounts.map(item => item.count)
)
  const [search, setSearch] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const loadActivities = async (searchTerm = '') => {
    setLoading(true)
    setError('')

    try {
      const params = new URLSearchParams({ limit: '50' })
      if (searchTerm.trim()) {
        params.set('search', searchTerm.trim())
      }

      const result = await apiRequest(
        `/api/shipment-activity?${params}`
      )
      setActivities(result.activities || [])
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadActivities()
  }, [])

  return (
    <Panel
      title="Recent Shipment Activity"
      subtitle="Chronological view of recorded pharmaceutical shipment events"
    >
      <form
        className="filter-bar"
        onSubmit={(e) => {
          e.preventDefault()
          loadActivities(search)
        }}
      >
        <input
          type="text"
          placeholder="Search batch ID, country or actor..."
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
        <button className="primary-button" type="submit">
          Search
        </button>
        <button
          className="secondary-button"
          type="button"
          onClick={() => {
            setSearch('')
            loadActivities('')
          }}
        >
          Reset
        </button>
      </form>

      {loading ? (
        <Loading />
      ) : error ? (
        <ErrorMessage message={error} retry={() => loadActivities(search)} />
      ) : (
        <>
          <div className="section-heading">
            <div className="shipment-map-section">
  <div className="section-heading">
    <h3>Global Shipment Locations</h3>
    <span>{validLocations.length} mapped events</span>
  </div>

  {validLocations.length > 0 ? (
    <MapContainer
      center={mapCenter}
      zoom={3}
      scrollWheelZoom={true}
      style={{ height: '380px', width: '100%', borderRadius: '12px' }}
    >
      <TileLayer
        attribution='&copy; OpenStreetMap contributors'
        url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
      />

      {validLocations.map((item, index) => (
        <CircleMarker
          key={`${item.batch_id}-${item.timestamp}-${index}`}
          center={[Number(item.latitude), Number(item.longitude)]}
          radius={7}
          pathOptions={{
            color: '#27d6b0',
            fillColor: '#438bff',
            fillOpacity: 0.85
          }}
        >
          <Popup>
            <strong>Batch: {item.batch_id}</strong>
            <br />
            Country: {item.country}
            <br />
            Event: {item.event_type}
            <br />
            Time: {item.timestamp}
          </Popup>
        </CircleMarker>
      ))}
    </MapContainer>
  ) : (
    <p>No valid GPS coordinates are available in these records.</p>
  )}
</div>
<div className="shipment-charts-grid">

  <div className="shipment-chart-card">
    <h3>Shipment Events by Type</h3>
    <p>Distribution of recorded shipment events</p>

    {eventTypeCounts.map(item => (
      <div className="chart-bar-item" key={item.name}>
        <div className="chart-bar-label">
          <span>{item.name}</span>
          <strong>{item.count}</strong>
        </div>

        <div className="chart-bar-track">
          <div
            className="chart-bar-fill"
            style={{
              width: `${(item.count / maxEventCount) * 100}%`
            }}
          />
        </div>
      </div>
    ))}
  </div>

  <div className="shipment-chart-card">
    <h3>Shipment Activity by Country</h3>
    <p>Top 8 countries in the loaded records</p>

    {countryCounts.map(item => (
      <div className="chart-bar-item" key={item.name}>
        <div className="chart-bar-label">
          <span>{item.name}</span>
          <strong>{item.count}</strong>
        </div>

        <div className="chart-bar-track">
          <div
            className="chart-bar-fill country-bar"
            style={{
              width: `${(item.count / maxCountryCount) * 100}%`
            }}
          />
        </div>
      </div>
    ))}
  </div>

</div>
            <h3>Shipment Event Timeline</h3>
            <span>{activities.length} recent events</span>
          </div>

          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Batch ID</th>
                  <th>Event Type</th>
                  <th>Country</th>
                  <th>Actor</th>
                  <th>Timestamp</th>
                  <th>Temperature</th>
                  <th>Humidity</th>
                </tr>
              </thead>
              <tbody>
                {activities.map((item, index) => (
                  <tr key={`${item.batch_id}-${item.timestamp}-${index}`}>
                    <td>{item.batch_id}</td>
                    <td>{item.event_type?.replaceAll('_', ' ')}</td>
                    <td>{item.country}</td>
                    <td>{item.actor_type}</td>
                    <td>{item.timestamp}</td>
                    <td>
                      {item.temperature == null
                        ? '—'
                        : `${item.temperature}°C`}
                    </td>
                    <td>
                      {item.humidity == null
                        ? '—'
                        : `${item.humidity}%`}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {activities.length === 0 && (
            <p>No shipment activities found.</p>
          )}
        </>
      )}
    </Panel>
  )
}



function App() {
  const [activePage, setActivePage] = useState('Overview')
  const [theme, setTheme] = useState(
  () => localStorage.getItem('pharmaguard-theme') || 'dark'
)

useEffect(() => {
  localStorage.setItem('pharmaguard-theme', theme)
}, [theme])
  const [metrics, setMetrics] = useState(null)
  const [analytics, setAnalytics] = useState(null)
  const [modelPerformance, setModelPerformance] = useState(null)
  const [eventTypes, setEventTypes] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const loadDashboard = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      const [metricData, analyticsData, performanceData, eventData] = await Promise.all([
        apiRequest('/api/metrics'),
        apiRequest('/api/fraud-analytics'),
        apiRequest('/api/model-performance'),
        apiRequest('/api/event-types'),
      ])
      setMetrics(metricData)
      setAnalytics(analyticsData)
      setModelPerformance(performanceData)
      setEventTypes(eventData.event_types || [])
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { loadDashboard() }, [loadDashboard])

  const pageDescriptions = {
    Overview: 'Monitor pharmaceutical supply-chain activity and model-based fraud detection.',
    'Fraud Analytics': 'Explore the distribution of fraudulent records in the benchmark dataset.',
    Transactions: 'Search and inspect pharmaceutical supply-chain event records.',
    Investigations: 'Review records marked as detected by the dataset regulator/interception field.',
    'Model Performance': 'Review the tuned GBT model using the independent chronological test set.',
    'Cold-Chain Monitoring': 'Monitor pharmaceutical shipment temperature and humidity conditions.',
    'Recent Shipment Activity': 'Track recorded pharmaceutical shipment events, batches and environmental readings.',
  }

  return (
    <div className={`app-shell ${theme}-theme`}>
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">P</div>
          <div><h2>PharmaGuard</h2><span>SUPPLY CHAIN INTELLIGENCE</span></div>
        </div>

        <div className="sidebar-section">WORKSPACE</div>
        <nav className="navigation">
          {navigation.map((item) => (
            <button key={item.label}
              className={`nav-item ${activePage === item.label ? 'active' : ''}`}
              onClick={() => setActivePage(item.label)}>
              <span className="nav-icon">{item.icon}</span>{item.label}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="system-status">
            <span className="status-dot" />
            <div><strong>API Connected</strong><small>Local environment</small></div>
          </div>
          <div className="profile">
            <div className="avatar">PG</div>
            <div><strong>Administrator</strong><small>Project Workspace</small></div>
          </div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb">Workspace <span>/</span> {activePage}</div>
          <div className="topbar-right">
  <span className="environment-label">LOCAL ENVIRONMENT</span>

  <button
    className="theme-toggle"
    onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
  >
    {theme === 'dark' ? '☀ Light Mode' : '☾ Dark Mode'}
  </button>

  <button className="refresh-button" onClick={loadDashboard}>
    ↻ Refresh
  </button>
</div>
        </header>

        <div className="page-content">
          <section className="welcome-section">
            <div>
              <div className="eyebrow">PHARMACEUTICAL FRAUD INTELLIGENCE</div>
              <h1>{activePage}</h1>
              <p>{pageDescriptions[activePage]}</p>
            </div>
            <div className="date-label">TRACE-X-Bench Dataset</div>
          </section>

          {error && <ErrorMessage message={error} retry={loadDashboard} />}

          {!error && loading && <Loading />}

          {!error && !loading && activePage === 'Overview' && (
            <Overview metrics={metrics} analytics={analytics} />
          )}

          {!error && !loading && activePage === 'Fraud Analytics' && (
            <FraudAnalytics
  analytics={analytics}
  metrics={metrics}
/>
          )}

          {!error && !loading && (activePage === 'Transactions' || activePage === 'Investigations') && (
            <DataWorkspace kind={activePage} eventTypes={eventTypes} />
          )}

          {!error && !loading && activePage === 'Model Performance' && (
            <ModelPerformance data={modelPerformance} />
          )}
          {!error && !loading && activePage === 'Cold-Chain Monitoring' && (
  <ColdChainMonitoring />
)}
{!error && !loading && activePage === 'Recent Shipment Activity' && (
  <RecentShipmentActivity />
)}
          {!error && !loading && activePage === 'Live Prediction' && (
  <LivePrediction />
)}

          <footer className="footer">
            <span>PharmaGuard · Pharmaceutical Supply Chain Fraud Detection</span>
            <span>Scala · Apache Spark · FastAPI · React</span>
          </footer>
        </div>
      </main>
    </div>
  )
}

export default App
