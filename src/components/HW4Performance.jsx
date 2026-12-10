import { useState } from 'react'
import { LossChart } from './ModelPerformance.jsx'
import InteractiveTraining from './InteractiveTraining.jsx'

const names = { mlp: 'MLP', cnn_dilated_position: 'Final CNN', gru: 'GRU', transformer: 'Tiny Transformer' }
const pct = v => `${(v * 100).toFixed(2)}%`
const kinds = { truePositive: 'Correct YES', trueNegative: 'Correct NO', falsePositive: 'False alarm', falseNegative: 'Missed activation' }

export function PredictionExamples({ data, modelId, disabled, selected, frame, onSelect }) {
  const [kind, setKind] = useState('falsePositive')
  const groups = data.examples?.[modelId]
  return <section className="panel hw4-examples">
    <div className="model-panel-heading"><div><span className="eyebrow">Inspect predictions</span><h2>Correct and incorrect examples</h2></div>
      <label className="field"><span>Example type</span><select aria-label="Example type" value={kind} onChange={e => setKind(e.target.value)}>{Object.entries(kinds).map(([key, label]) => <option key={key} value={key}>{label}</option>)}</select></label></div>
    {!groups ? <p className="muted">Switch to case_0006 to inspect examples from the test evaluation.</p> : <>
      <p className="muted">{modelId === 'cnn' ? 'Final CNN' : 'MLP'} · case_0006 · click an example to select its point and time, run prediction, and reveal the full signal. These are the first six matching examples in the 2,000-point display sample.</p>
      <div className="example-grid">{groups[kind].map(item => <button aria-pressed={selected === item.pointIndex && frame === item.frame} className={`example-card ${kind.startsWith('false') ? 'example-error' : ''} ${selected === item.pointIndex && frame === item.frame ? 'selected-example' : ''}`} key={`${item.pointIndex}-${item.frame}`} disabled={disabled} onClick={() => onSelect(item)}>
        <strong>Point #{item.originalPointIndex}</strong><span>Time {data.metadata.time[item.frame].toFixed(1)} · frame {item.frame}</span><span>Predicted YES score {pct(item.probability)}</span><span>Ground truth: {item.label ? 'YES' : 'NO'}</span><b>Inspect {kinds[kind].toLowerCase()} →</b>
      </button>)}</div>
      {!groups[kind].length && <p>No examples in this display sample.</p>}
    </>}
  </section>
}

function AccuracyChart({ history }) {
  const points = split => history.map((entry, i) => `${25 + i / (history.length - 1) * 470},${145 - entry[split].accuracy * 120}`).join(' ')
  return <div className="loss-chart-wrap"><h3>Recorded accuracy · all epochs</h3><svg className="loss-chart" viewBox="0 0 520 170" role="img" aria-label="Training and validation accuracy by epoch"><line x1="25" x2="495" y1="25" y2="25"/><line x1="25" x2="495" y1="145" y2="145"/><text x="0" y="29" fill="#86a1ad" fontSize="11">1.0</text><text x="0" y="149" fill="#86a1ad" fontSize="11">0.0</text><polyline className="loss-train" points={points('training')}/><polyline className="loss-validation" points={points('validation')}/></svg><div className="chart-legend"><span><i className="train"/>Training</span><span><i className="validation"/>Validation</span><b>Epoch 1–{history.length}</b></div></div>
}

export default function HW4Performance({ report, modelId, data }) {
  if (!report) return <section className="panel hw4-examples"><p>Loading HW4 experiment results…</p></section>
  const details = report.details[modelId]
  const history = report.histories[modelId]
  const matrix = details.metrics.confusionMatrix
  const training = { trainLoss: history.map(e => e.training.loss), validationLoss: history.map(e => e.validation.loss), bestEpoch: details.bestEpoch }
  return <section className="model-panel panel">
    <div className="model-panel-heading"><div><span className="eyebrow">HW4 · frozen HPC experiments</span><h2>Four-model comparison</h2></div><p>40 history frames + XYZ + normalized time → activation within 20 frames</p></div>
    <div className="case-split"><span><b>Training</b>case_0001, 0002, 0003</span><span><b>Validation</b>case_0005</span><span><b>Test</b>case_0006</span></div>
    <p className="hw4-protocol">The table uses all 11,000 test points and 418,000 windows (one every 20 frames), not just the display sample. Only {pct(report.data.positiveFraction)} are YES; always predicting NO gives {pct(report.data.negativeOnlyAccuracy)} accuracy. Compare F1 and average precision (AP) as well as accuracy. Threshold = 0.5 for every model; one seed (7400).</p>
    <div className="split-metrics-scroll"><table className="split-metrics-table hw4-table"><thead><tr><th>Model</th><th>Parameters</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>AP</th><th>AUROC</th></tr></thead><tbody>{report.comparison.map(row => <tr key={row.model} className={row.model === details.model ? 'active-model-row' : ''}><th>{names[row.model]}</th><td>{row.parameters.toLocaleString()}</td><td>{pct(row.accuracy)}</td><td>{pct(row.precision)}</td><td>{pct(row.recall)}</td><td>{pct(row.f1)}</td><td>{row.averagePrecision.toFixed(4)}</td><td>{row.auroc.toFixed(4)}</td></tr>)}</tbody></table></div>
    <p className="muted">CNN: three kernel-5 convolutions, dilation 1/2/4, four ordered temporal bins, then a 32-feature signal embedding. MLP: 40 → 32 signal embedding. Both use the same context branch and gated classifier. GRU and Transformer are compared in the table; interactive inference is available for CNN and MLP.</p>
    <div className="model-panel-heading"><h3>{modelId === 'cnn' ? 'Final CNN' : 'MLP'} · training and test details</h3><p>Learning rate 0.0003 · 60 epochs · saved epoch {details.bestEpoch}</p></div>
    <p className="muted">The selected prediction model controls these charts and the confusion matrix. Curves are recorded HPC history, not live training. Training loss/accuracy use balanced samples with context dropout; validation uses natural windows without dropout, so the two curves measure different conditions.</p>
    <div className="model-report-grid"><LossChart key={modelId} training={training}/><AccuracyChart history={history}/><div className="confusion-card"><span>Test confusion matrix</span><div className="confusion-axis">Predicted</div><div className="confusion-grid"><i/><b>No</b><b>Yes</b><b>No</b><strong>{matrix[0][0].toLocaleString()}</strong><strong>{matrix[0][1].toLocaleString()}</strong><b>Yes</b><strong>{matrix[1][0].toLocaleString()}</strong><strong>{matrix[1][1].toLocaleString()}</strong></div><small>Rows: actual. Columns: predicted. Full case_0006 test evaluation.</small></div></div>
    <p className="hw4-protocol">Activation means the frame with the largest positive signal change. Only the current and previous signal frames enter the model; the full signal supplies the evaluation label. {report.note}</p>
    <details className="sandbox-disclosure"><summary>Optional browser training sandbox</summary><p className="muted">This separate experiment uses the selected display case. Training here does not change the frozen models or comparison above.</p><InteractiveTraining key={data.metadata.caseId} data={data}/></details>
  </section>
}
