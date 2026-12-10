const DATA_ROOT = `${import.meta.env.BASE_URL}data`

async function fetchBuffer(root, path) {
  const response = await fetch(`${root}/${path}`)
  if (!response.ok) throw new Error(`Unable to load ${path}`)
  return response.arrayBuffer()
}

export async function loadCardiacCase(caseId = 'case_0006') {
  const root = `${DATA_ROOT}/${caseId}`
  const metadataResponse = await fetch(`${root}/metadata.json`)
  if (!metadataResponse.ok) throw new Error('Unable to load metadata.json')
  const metadata = await metadataResponse.json()

  const [points, signals, components, pointTypes, regions, originalIndices] = await Promise.all([
    fetchBuffer(root, 'points.f32'),
    fetchBuffer(root, 'signals.f32'),
    fetchBuffer(root, 'components.i16'),
    fetchBuffer(root, 'point_types.i16'),
    fetchBuffer(root, 'regions.i16'),
    fetchBuffer(root, 'original_indices.u32'),
  ])

  const data = {
    metadata,
    points: new Float32Array(points),
    signals: new Float32Array(signals),
    components: new Int16Array(components),
    pointTypes: new Int16Array(pointTypes),
    regions: new Int16Array(regions),
    originalIndices: new Uint32Array(originalIndices),
  }

  const expectedPoints = metadata.pointCount
  if (data.points.length !== expectedPoints * 3) throw new Error('Point data size is inconsistent')
  if (data.signals.length !== expectedPoints * metadata.timeCount) throw new Error('Signal data size is inconsistent')
  for (const key of ['components', 'pointTypes', 'regions', 'originalIndices']) {
    if (data[key].length !== expectedPoints) throw new Error(`${key} data size is inconsistent`)
  }
  if (caseId === 'case_0006') {
    const response = await fetch(`${root}/examples.json`)
    if (!response.ok) throw new Error('Test examples could not be loaded')
    data.examples = await response.json()
  }
  return data
}

export function signalAt(data, pointIndex, frameIndex) {
  return data.signals[pointIndex * data.metadata.timeCount + frameIndex]
}

export function traceFor(data, pointIndex) {
  const start = pointIndex * data.metadata.timeCount
  return data.signals.subarray(start, start + data.metadata.timeCount)
}
