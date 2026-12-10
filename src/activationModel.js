import { inferHW4 } from './hw4Inference.js'
const MODEL_ROOT = `${import.meta.env.BASE_URL}model`

export async function loadActivationModel(id = 'cnn') {
  const response = await fetch(`${MODEL_ROOT}/hw4_${id}.json`)
  if (!response.ok) throw new Error('Activation model could not be loaded')
  return response.json()
}

export function findActivationFrame(trace) {
  if (!trace || trace.length < 2) return null
  let bestFrame = 1
  let bestRise = -Infinity
  for (let frame = 1; frame < trace.length; frame += 1) {
    const rise = trace[frame] - trace[frame - 1]
    if (rise > bestRise) {
      bestRise = rise
      bestFrame = frame
    }
  }
  return bestFrame
}

export function predictActivation(model, data, pointIndex, frame) {
  const { historyFrames, horizonFrames } = model.input
  if (frame < historyFrames - 1) throw new Error(`At least ${historyFrames} observed frames are required`)
  if (frame + horizonFrames >= data.metadata.timeCount) throw new Error(`At least ${horizonFrames} future frames are required for evaluation`)

  const traceStart = pointIndex * data.metadata.timeCount
  const historyStart = traceStart + frame - historyFrames + 1
  const features = []
  for (let offset = 0; offset < historyFrames; offset += 1) {
    features.push(data.signals[historyStart + offset])
  }
  features.push(
    data.points[pointIndex * 3],
    data.points[pointIndex * 3 + 1],
    data.points[pointIndex * 3 + 2],
    frame / (data.metadata.timeCount - 1),
  )
  const probabilityYes = inferHW4(model, features)
  const probabilities = [1 - probabilityYes, probabilityYes]
  const predicted = probabilities[1] >= 0.5
  const trace = data.signals.subarray(traceStart, traceStart + data.metadata.timeCount)
  const activationFrame = findActivationFrame(trace)
  const actual = activationFrame > frame && activationFrame <= frame + horizonFrames
  return {
    predicted,
    confidence: probabilities[predicted ? 1 : 0],
    probabilityYes: probabilities[1],
    actual,
    correct: predicted === actual,
    activationFrame,
    historyStart: frame - historyFrames + 1,
    horizonEnd: frame + horizonFrames,
  }
}

export async function loadHW4Report() {
  const response = await fetch(`${MODEL_ROOT}/hw4_report.json`)
  if (!response.ok) throw new Error('HW4 experiment report could not be loaded')
  return response.json()
}
