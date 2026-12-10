// CPU inference for the frozen PyTorch HW4 encoders and shared gated head.
// Tensor layout follows torch Conv1d: output channel, input channel, kernel.
function linear(x, weights, bias, relu = false) {
  return bias.map((b, o) => {
    let value = b
    for (let i = 0; i < x.length; i++) value += x[i] * weights[o][i]
    return relu ? Math.max(0, value) : value
  })
}
function conv(x, weights, bias, dilation) {
  const length = x[0].length
  const padding = (weights[0][0].length - 1) * dilation / 2
  return weights.map((channels, o) => Array.from({ length }, (_, t) => {
    let value = bias[o]
    for (let c = 0; c < channels.length; c++) {
      for (let k = 0; k < channels[c].length; k++) {
        const j = t + k * dilation - padding
        if (j >= 0 && j < length) value += channels[c][k] * x[c][j]
      }
    }
    return Math.max(0, value)
  }))
}
export function inferHW4(model, features) {
  const x = features.map((v, i) => (v - model.input.featureMean[i]) / model.input.featureStd[i])
  const w = model.weights
  const dense = (input, key, relu = false) => linear(input, w[`${key}.weight`], w[`${key}.bias`], relu)
  let signal
  if (model.id === 'mlp') signal = dense(x.slice(0, 40), 'signal.0', true)
  else {
    let channels = [x.slice(0, 40)]
    for (const [layer, dilation] of [[0, 1], [2, 2], [4, 4]]) {
      channels = conv(channels, w[`signal.layers.${layer}.weight`], w[`signal.layers.${layer}.bias`], dilation)
    }
    const pooled = channels.flatMap(channel => Array.from({ length: 4 }, (_, bin) => channel.slice(bin * 10, bin * 10 + 10).reduce((a, b) => a + b, 0) / 10))
    signal = dense(pooled, 'signal.readout.2', true)
  }
  const context = dense(x.slice(40), 'context.0', true)
  const gate = dense([...signal, ...context], 'gate').map(v => 1 / (1 + Math.exp(-v)))
  const merged = [...signal.map((v, i) => 2 * gate[i] * v), ...context.map((v, i) => 2 * (1 - gate[i]) * v)]
  const logits = dense(dense(merged, 'classifier.0', true), 'classifier.2')
  return 1 / (1 + Math.exp(logits[0] - logits[1]))
}
