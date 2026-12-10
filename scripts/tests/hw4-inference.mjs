import assert from 'node:assert/strict'
import fs from 'node:fs'
import { inferHW4 } from '../../src/hw4Inference.js'
const json = path => JSON.parse(fs.readFileSync(new URL(`../../${path}`, import.meta.url)))
const models = Object.fromEntries(['cnn', 'mlp'].map(id => [id, json(`public/model/hw4_${id}.json`)]))
const fixtures = json('public/model/hw4_parity.json')
let maxError = 0
for (const fixture of fixtures) {
  const actual = inferHW4(models[fixture.model], fixture.features)
  const error = Math.abs(actual - fixture.probability)
  assert.ok(error < 2e-5, `${fixture.model}: ${actual} vs ${fixture.probability}`)
  maxError = Math.max(maxError, error)
}
// Rebuild actual web inputs from shipped binaries, checking point/frame mapping too.
const floats = path => {
  const buffer = fs.readFileSync(new URL(`../../public/data/case_0006/${path}`, import.meta.url))
  return new Float32Array(buffer.buffer, buffer.byteOffset, buffer.length / 4)
}
const signals = floats('signals.f32'), points = floats('points.f32')
const examples = json('public/data/case_0006/examples.json')
for (const [id, groups] of Object.entries(examples)) {
  for (const [kind, entries] of Object.entries(groups)) for (const item of entries) {
    const p = item.pointIndex, f = item.frame
    const x = [...signals.slice(p * 801 + f - 39, p * 801 + f + 1), ...points.slice(p * 3, p * 3 + 3), f / 800]
    const probability = inferHW4(models[id], x)
    assert.ok(Math.abs(probability - item.probability) < 2e-5)
    const trace = signals.subarray(p * 801, (p + 1) * 801)
    let activation = 1
    for (let t = 2; t < 801; t++) if (trace[t] - trace[t-1] > trace[activation] - trace[activation-1]) activation = t
    const actual = activation > f && activation <= f + 20
    assert.equal(actual, Boolean(item.label))
    assert.equal((probability >= .5) === actual, kind.startsWith('true'))
  }
}
console.log(`Passed ${fixtures.length} PyTorch parity checks; max probability error ${maxError}; all shipped examples have consistent labels and classifications.`)
