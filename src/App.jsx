import { useEffect, useMemo, useRef, useState } from 'react'
import HeartViewer from './components/HeartViewer.jsx'
import HW4Performance, { PredictionExamples } from './components/HW4Performance.jsx'
import SignalPlot from './components/SignalPlot.jsx'
import { findActivationFrame, loadActivationModel, loadHW4Report, predictActivation } from './activationModel.js'
import { loadCardiacCase, signalAt, traceFor } from './data.js'

const DEFAULT_FILTERS = { region: 'all', pointType: 'all', component: 'all' }
const LABELS = ['Normal', 'Abnormal', 'Landmark']
const REGION_LABELS = {
  0: 'Myocardial interior',
  1: 'Outer surface',
  2: 'LV endocardium',
  3: 'RV endocardium',
}
const POINT_TYPE_LABELS = {
  1: 'Interior sample',
  2: 'Endocardial surface',
  3: 'Epicardial surface',
  4: 'Full-boundary sample',
}
const COMPONENT_LABELS = { 1: 'Main connected component' }

function nearestPoint(points, x, y, z) {
  let pointIndex = 0
  let squaredDistance = Infinity
  for (let index = 0; index < points.length / 3; index += 1) {
    const dx = points[index * 3] - x
    const dy = points[index * 3 + 1] - y
    const dz = points[index * 3 + 2] - z
    const candidate = dx * dx + dy * dy + dz * dz
    if (candidate < squaredDistance) {
      pointIndex = index
      squaredDistance = candidate
    }
  }
  return { pointIndex, distance: Math.sqrt(squaredDistance) }
}

function nearestFrame(time, requestedTime) {
  let frame = 0
  let distance = Infinity
  for (let index = 0; index < time.length; index += 1) {
    const candidate = Math.abs(time[index] - requestedTime)
    if (candidate < distance) {
      frame = index
      distance = candidate
    }
  }
  return frame
}

function FilterSelect({ label, value, values, labels, onChange }) {
  const options = Array.isArray(values) ? values : [values]
  return (
    <label className="field">
      <span>{label}</span>
      <select value={value} onChange={(event) => onChange(event.target.value)}>
        <option value="all">All</option>
        {options.map((item) => <option key={item} value={item}>{item} — {labels[item] || `Group ${item}`}</option>)}
      </select>
    </label>
  )
}

function App() {
  const [caseId, setCaseId] = useState('case_0006')
  const [modelId, setModelId] = useState('cnn')
  const [report, setReport] = useState(null)
  const [reportError, setReportError] = useState('')
  const [data, setData] = useState(null)
  const [status, setStatus] = useState({ loading: true, error: '' })
  const [frame, setFrame] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [colorMode, setColorMode] = useState('adaptive')
  const [selected, setSelected] = useState(0)
  const [filters, setFilters] = useState(DEFAULT_FILTERS)
  const [resetVersion, setResetVersion] = useState(0)
  const [label, setLabel] = useState('Landmark')
  const [note, setNote] = useState('')
  const [model, setModel] = useState(null)
  const [modelError, setModelError] = useState('')
  const [prediction, setPrediction] = useState(null)
  const [predictionInput, setPredictionInput] = useState({ x: '', y: '', z: '', time: '' })
  const importRef = useRef()
  const predictionRef = useRef()
  const [annotationsByCase, setAnnotationsByCase] = useState(() => {
    try {
      const stored = JSON.parse(localStorage.getItem('cardiac-annotations-by-case') || 'null')
      return stored || { case_0004: JSON.parse(localStorage.getItem('cardiac-annotations') || '[]') }
    } catch { return {} }
  })
  const annotations = annotationsByCase[caseId] || []
  const setAnnotations = (update) => setAnnotationsByCase(all => ({ ...all, [caseId]: typeof update === 'function' ? update(all[caseId] || []) : update }))

  useEffect(() => {
    let active = true
    setStatus({ loading: true, error: '' })
    setData(null)
    setPlaying(false)
    setSelected(0)
    setFrame(39)
    setFilters(DEFAULT_FILTERS)
    setNote('')
    setPrediction(null)
    loadCardiacCase(caseId).then(loaded => {
      if (active) { setData(loaded); setStatus({ loading: false, error: '' }) }
    }).catch(error => { if (active) setStatus({ loading: false, error: error.message }) })
    return () => { active = false }
  }, [caseId])

  useEffect(() => {
    let active = true
    setModel(null)
    setModelError('')
    setPrediction(null)
    loadActivationModel(modelId).then(loaded => { if (active) setModel(loaded) })
      .catch(error => { if (active) setModelError(error.message) })
    return () => { active = false }
  }, [modelId])

  useEffect(() => {
    loadHW4Report().then(setReport).catch(error => setReportError(error.message))
  }, [])

  useEffect(() => {
    localStorage.setItem('cardiac-annotations-by-case', JSON.stringify(annotationsByCase))
  }, [annotationsByCase])

  useEffect(() => {
    if (!playing || !data) return undefined
    const timer = window.setInterval(() => {
      setFrame((current) => (current + 1) % data.metadata.timeCount)
    }, Math.max(20, 90 / speed))
    return () => window.clearInterval(timer)
  }, [playing, speed, data])

  const selectedTrace = useMemo(() => (data && selected !== null ? traceFor(data, selected) : null), [data, selected])
  const selectedActivationFrame = useMemo(() => findActivationFrame(selectedTrace), [selectedTrace])
  const currentValue = data && selected !== null ? signalAt(data, selected, frame) : null
  const currentAnnotation = annotations.find((item) => item.pointIndex === selected)
  const colorRange = useMemo(() => {
    if (!data || colorMode === 'fixed') return data ? [data.metadata.signalMin, data.metadata.signalMax] : [0, 1]
    const values = new Array(data.metadata.pointCount)
    for (let index = 0; index < values.length; index += 1) values[index] = signalAt(data, index, frame)
    values.sort((a, b) => a - b)
    const low = values[Math.floor((values.length - 1) * 0.02)]
    const high = values[Math.ceil((values.length - 1) * 0.98)]
    return high - low > 0.015 ? [low, high] : [data.metadata.signalMin, data.metadata.signalMax]
  }, [data, frame, colorMode])

  useEffect(() => {
    if (!data || selected === null) return
    setPredictionInput({
      x: data.points[selected * 3].toFixed(2),
      y: data.points[selected * 3 + 1].toFixed(2),
      z: data.points[selected * 3 + 2].toFixed(2),
      time: data.metadata.time[frame].toFixed(1),
    })
  }, [data, selected, frame])

  useEffect(() => {
    setPrediction((current) => (
      current?.pointIndex === selected && current?.frame === frame ? current : null
    ))
  }, [selected, frame])

  const editPredictionInput = (field, value) => {
    setPrediction(null)
    setPredictionInput((current) => ({ ...current, [field]: value }))
  }

  const predictAt = (pointIndex, targetFrame, distance = 0) => {
    setPlaying(false)
    setSelected(pointIndex)
    setFrame(targetFrame)
    setFilters(DEFAULT_FILTERS)
    try {
      setPrediction({ ...predictActivation(model, data, pointIndex, targetFrame), pointIndex, frame: targetFrame, matchedDistance: distance })
    } catch (error) { setPrediction({ error: error.message, pointIndex, frame: targetFrame }) }
  }

  const runPrediction = () => {
    if (!model || !data) return
    const requested = {
      x: Number(predictionInput.x),
      y: Number(predictionInput.y),
      z: Number(predictionInput.z),
      time: Number(predictionInput.time),
    }
    if (Object.values(predictionInput).some(value => String(value).trim() === '') || !Object.values(requested).every(Number.isFinite)) {
      setPrediction({ error: 'Enter numeric X, Y, Z, and simulation time values.' })
      return
    }
    const minTime = data.metadata.time[39]
    const maxTime = data.metadata.time[data.metadata.timeCount - 21]
    if (requested.time < minTime - 1e-5 || requested.time > maxTime + 1e-5) {
      setPrediction({ error: `Enter a time from ${minTime.toFixed(1)} to ${maxTime.toFixed(1)}.` })
      return
    }
    const match = nearestPoint(data.points, requested.x, requested.y, requested.z)
    predictAt(match.pointIndex, nearestFrame(data.metadata.time, requested.time), match.distance)
  }

  const saveAnnotation = () => {
    if (selected === null) return
    const next = {
      pointIndex: selected,
      originalPointIndex: data.originalIndices[selected],
      label,
      note: note.trim(),
    }
    setAnnotations((items) => [...items.filter((item) => item.pointIndex !== selected), next])
    setNote('')
  }

  const exportAnnotations = () => {
    const payload = JSON.stringify({ caseId: data.metadata.caseId, annotations }, null, 2)
    const url = URL.createObjectURL(new Blob([payload], { type: 'application/json' }))
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = `${data.metadata.caseId}-annotations.json`
    anchor.click()
    URL.revokeObjectURL(url)
  }

  const importAnnotations = async (event) => {
    const file = event.target.files?.[0]
    if (!file) return
    try {
      const payload = JSON.parse(await file.text())
      if (payload.caseId !== caseId) throw new Error('This annotation file belongs to a different case')
      if (!Array.isArray(payload.annotations) || !payload.annotations.every(item => Number.isInteger(item.pointIndex) && item.pointIndex >= 0 && item.pointIndex < data.metadata.pointCount && item.originalPointIndex === data.originalIndices[item.pointIndex] && LABELS.includes(item.label) && typeof item.note === 'string')) throw new Error('Invalid annotation entries')
      setAnnotations(payload.annotations)
    } catch (error) {
      window.alert(`Could not import annotations: ${error.message}`)
    } finally {
      event.target.value = ''
    }
  }

  if (status.loading) {
    return <main className="state-screen"><div className="pulse" /><h1>Loading cardiac case…</h1><p>Preparing geometry and 801 signal frames.</p></main>
  }

  if (status.error) {
    return <main className="state-screen error"><h1>Dataset could not be loaded</h1><p>{status.error}</p><button onClick={() => window.location.reload()}>Retry</button><button onClick={() => setCaseId(caseId === 'case_0006' ? 'case_0004' : 'case_0006')}>Try another case</button></main>
  }

  const metadata = data.metadata
  const filteredCount = Array.from({ length: metadata.pointCount }, (_, index) => index).filter((index) =>
    (filters.region === 'all' || data.regions[index] === Number(filters.region)) &&
    (filters.pointType === 'all' || data.pointTypes[index] === Number(filters.pointType)) &&
    (filters.component === 'all' || data.components[index] === Number(filters.component))
  ).length

  return (
    <main className="app-shell">
      <header className="topbar">
        <div>
          <div className="eyebrow">DS7400 · HW4</div>
          <h1>Cardiac Spatiotemporal Explorer</h1>
        </div>
        <div className="case-picker"><label className="field"><span>Dataset</span><select aria-label="Dataset" value={caseId} onChange={event => setCaseId(event.target.value)}><option value="case_0006">case_0006 · test demonstration</option><option value="case_0004">case_0004 · previous demonstration</option></select></label><div className="case-badge"><span className="live-dot" />{metadata.caseId}<small>{metadata.pointCount.toLocaleString()} sampled points</small></div></div>
      </header>

      <section className="workspace">
        <aside className="control-panel panel">
          <div className="panel-heading"><span>01</span><h2>Explore</h2></div>
          <div className="summary-grid">
            <div><strong>{metadata.originalPointCount.toLocaleString()}</strong><span>source points</span></div>
            <div><strong>{metadata.timeCount}</strong><span>time frames</span></div>
          </div>

          <div className="control-group">
            <h3>Point filters</h3>
            <FilterSelect label="Surface region" value={filters.region} values={metadata.regions} labels={REGION_LABELS} onChange={(region) => setFilters({ ...filters, region })} />
            <FilterSelect label="Point type" value={filters.pointType} values={metadata.pointTypes} labels={POINT_TYPE_LABELS} onChange={(pointType) => setFilters({ ...filters, pointType })} />
            <FilterSelect label="Graph component" value={filters.component} values={metadata.components} labels={COMPONENT_LABELS} onChange={(component) => setFilters({ ...filters, component })} />
            <button className="text-button" onClick={() => setFilters(DEFAULT_FILTERS)}>Clear filters</button>
            <p className="muted">Showing {filteredCount.toLocaleString()} of {metadata.pointCount.toLocaleString()} sampled points</p>
            <div className="filter-key">
              <strong>Label key</strong>
              <p><b>Point type:</b> 1 interior; 2 endocardial; 3 epicardial; 4 full boundary.</p>
              <p><b>Surface region:</b> 0 interior; 1 outer surface; 2 LV endocardium; 3 RV endocardium.</p>
              <p><b>Graph component:</b> connected groups in the k-NN graph. This case has one main component.</p>
            </div>
          </div>

          <div className="control-group annotation-group">
            <h3>Point annotation</h3>
            <label className="field"><span>Label</span><select value={label} onChange={(event) => setLabel(event.target.value)}>{LABELS.map((item) => <option key={item}>{item}</option>)}</select></label>
            <label className="field"><span>Note</span><textarea value={note} onChange={(event) => setNote(event.target.value)} placeholder="Optional observation" rows="2" /></label>
            <button className="primary-button" onClick={saveAnnotation}>Save marker</button>
            <div className="button-row">
              <button onClick={exportAnnotations} disabled={!annotations.length}>Export</button>
              <button onClick={() => importRef.current?.click()}>Import</button>
              <input ref={importRef} type="file" accept="application/json" hidden onChange={importAnnotations} />
            </div>
            <div className="annotation-list-heading">
              <span>Saved annotations</span>
              <strong>{annotations.length}</strong>
            </div>
            {annotations.length ? (
              <div className="annotation-list">
                {annotations.map((annotation) => (
                  <div
                    className={`annotation-row ${selected === annotation.pointIndex ? 'active' : ''}`}
                    key={annotation.pointIndex}
                  >
                    <button
                      className="annotation-target"
                      onClick={() => setSelected(annotation.pointIndex)}
                      title="Select this point in the 3D viewer"
                    >
                      <i className={`annotation-dot ${annotation.label.toLowerCase()}`} />
                      <span className="annotation-copy">
                        <span><b>#{annotation.originalPointIndex}</b><em>{annotation.label}</em></span>
                        <small>{annotation.note || 'No note'}</small>
                      </span>
                    </button>
                    <button
                      className="annotation-delete"
                      aria-label={`Delete annotation for point ${annotation.originalPointIndex}`}
                      title="Delete annotation"
                      onClick={() => setAnnotations((items) => items.filter((item) => item.pointIndex !== annotation.pointIndex))}
                    >
                      ×
                    </button>
                  </div>
                ))}
              </div>
            ) : <p className="muted annotation-empty">No saved annotations yet.</p>}
          </div>
        </aside>

        <section className="visual-panel panel">
          <div className="viewer-toolbar">
            <div><span className="toolbar-label">Electrical signal</span><strong>U<sub>heart</sub> · simulation time = {metadata.time[frame].toFixed(1)}</strong></div>
            <div className="viewer-actions">
              <label><span>Color contrast</span><select value={colorMode} onChange={(event) => setColorMode(event.target.value)}><option value="adaptive">Adaptive per frame</option><option value="fixed">Fixed full case</option></select></label>
              <button onClick={() => setResetVersion((value) => value + 1)}>Reset view</button>
            </div>
          </div>
          <div className="heart-canvas">
            <HeartViewer
              data={data}
              frame={frame}
              filters={filters}
              selected={selected}
              onSelect={setSelected}
              annotations={annotations}
              resetVersion={resetVersion}
              colorRange={colorRange}
            />
            <div className="viewer-hint">Drag to rotate · Scroll to zoom · Click a point to inspect</div>
            <div className="color-legend"><span>{colorRange[0].toFixed(2)}</span><i /><span>{colorRange[1].toFixed(2)}</span></div>
          </div>
          <div className="timeline">
            <button className="play-button" onClick={() => setPlaying((value) => !value)} aria-label={playing ? 'Pause animation' : 'Play animation'}>{playing ? 'Ⅱ' : '▶'}</button>
            <input type="range" min="0" max={metadata.timeCount - 1} value={frame} onChange={(event) => setFrame(Number(event.target.value))} aria-label="Time frame" />
            <output>{frame + 1} / {metadata.timeCount}</output>
            <label className="speed"><span>Speed</span><select value={speed} onChange={(event) => setSpeed(Number(event.target.value))}><option value="0.5">0.5×</option><option value="1">1×</option><option value="2">2×</option><option value="4">4×</option></select></label>
          </div>
        </section>

        <aside className="detail-panel panel">
          <div className="panel-heading"><span>02</span><h2>Point inspector</h2></div>
          <p className="inspector-help">Each 3D point has its own 801-frame electrical signal. Click a point to highlight it and inspect that signal below.</p>
          {selected !== null ? (
            <>
              <div className="point-id">#{data.originalIndices[selected]}</div>
              <dl className="point-details">
                <div><dt>Sample index</dt><dd>{selected}</dd></div>
                <div><dt>Surface region</dt><dd>{data.regions[selected]} · {REGION_LABELS[data.regions[selected]]}</dd></div>
                <div><dt>Point type</dt><dd>{data.pointTypes[selected]} · {POINT_TYPE_LABELS[data.pointTypes[selected]]}</dd></div>
                <div><dt>Graph component</dt><dd>{data.components[selected]} · {COMPONENT_LABELS[data.components[selected]] || 'Connected group'}</dd></div>
                <div><dt>X</dt><dd>{data.points[selected * 3].toFixed(2)}</dd></div>
                <div><dt>Y</dt><dd>{data.points[selected * 3 + 1].toFixed(2)}</dd></div>
                <div><dt>Z</dt><dd>{data.points[selected * 3 + 2].toFixed(2)}</dd></div>
              </dl>
              <div className="potential-card"><span>Current signal value</span><strong>{currentValue.toFixed(4)}</strong><small>U<sub>heart</sub> at simulation time {metadata.time[frame].toFixed(1)}</small></div>
              <div className="prediction-card" ref={predictionRef}>
                <div className="prediction-title"><span>AI prediction</span>{model?.prototype && <em>Prototype</em>}</div>
                <label className="field"><span>Prediction model</span><select aria-label="Prediction model" value={modelId} onChange={event => { setPrediction(null); setModelId(event.target.value) }}><option value="cnn">Final CNN · dilated + temporal bins</option><option value="mlp">MLP · comparison</option></select></label>
                <h3>Activation in the next 20 frames?</h3>
                <p>Enter a coordinate and time. The nearest sampled point supplies the previous 40 signal frames.</p>
                <div className="prediction-inputs">
                  {['x', 'y', 'z'].map((axis) => (
                    <label key={axis}>
                      <span>{axis.toUpperCase()}</span>
                      <input
                        type="number"
                        aria-label={axis.toUpperCase()}
                        step="any"
                        value={predictionInput[axis]}
                        onChange={(event) => editPredictionInput(axis, event.target.value)}
                      />
                    </label>
                  ))}
                  <label>
                    <span>Time</span>
                    <input
                      type="number"
                      aria-label="Prediction time"
                      step="0.1"
                      value={predictionInput.time}
                      onChange={(event) => editPredictionInput('time', event.target.value)}
                    />
                  </label>
                </div>
                {modelError && <div className="prediction-message error">{modelError}</div>}
                {!model && !modelError && <div className="prediction-message">Loading trained model…</div>}
                {model && <div className="prediction-message">Valid time: {metadata.time[model.input.historyFrames - 1].toFixed(1)}–{metadata.time[metadata.timeCount - model.input.horizonFrames - 1].toFixed(1)}</div>}
                <button
                  className="prediction-button"
                  onClick={runPrediction}
                  disabled={!model}
                >
                  Predict activation
                </button>
                {prediction?.error && <div className="prediction-message error">{prediction.error}</div>}
                {prediction && !prediction.error && (
                  <div className={`prediction-result ${prediction.predicted ? 'yes' : 'no'}`}>
                    <div><span>Prediction</span><strong>{prediction.predicted ? 'YES' : 'NO'}</strong></div>
                    <div><span>YES score</span><strong>{(prediction.probabilityYes * 100).toFixed(1)}%</strong></div>
                    <div><span>Ground truth</span><strong>{prediction.actual ? 'YES' : 'NO'}</strong></div>
                    <p>Matched sample #{prediction.pointIndex} · distance {prediction.matchedDistance.toFixed(2)}</p>
                    <small className={prediction.correct ? 'correct' : 'incorrect'}>{prediction.correct ? 'Correct prediction' : 'Incorrect prediction'}</small>
                  </div>
                )}
              </div>
              {currentAnnotation && <div className={`annotation-chip ${currentAnnotation.label.toLowerCase()}`}><strong>{currentAnnotation.label}</strong><span>{currentAnnotation.note || 'No note'}</span><button onClick={() => setAnnotations((items) => items.filter((item) => item.pointIndex !== selected))}>Remove</button></div>}
            </>
          ) : <p className="empty-copy">Select a point in the 3D view.</p>}
        </aside>
      </section>

      <section className="signal-panel panel">
        <div className="signal-heading"><div><span className="eyebrow">Linked signal</span><h2>Electrical signal U<sub>heart</sub> over simulation time</h2></div><p>The signal is hidden while choosing a time. Click Predict to reveal the complete signal and ground truth.</p></div>
        <SignalPlot
          trace={selectedTrace}
          time={metadata.time}
          frame={frame}
          onFrameChange={setFrame}
          historyFrames={model?.input.historyFrames ?? 40}
          horizonFrames={model?.input.horizonFrames ?? 20}
          activationFrame={selectedActivationFrame}
          showPredictionWindow={Boolean(prediction && !prediction.error)}
        />
      </section>

      <PredictionExamples data={data} modelId={modelId} disabled={!model} selected={selected} frame={frame} onSelect={item => { predictAt(item.pointIndex, item.frame); predictionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'center' }) }} />
      {reportError && <p role="alert">{reportError}</p>}
      <HW4Performance report={report} modelId={modelId} data={data} />
    </main>
  )
}

export default App
