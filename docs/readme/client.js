// One job at a time. Closing a job invalidates even a queued late reply.
const button = document.getElementById('run')
const reset = document.getElementById('reset')
const controls = document.getElementById('controls')
const statusLine = document.getElementById('status')
const photo = document.getElementById('sample')
const reading = document.getElementById('reading')
const truth = document.getElementById('source').textContent
const choices = document.querySelectorAll('[name=paper]')
let active, assets, selected = 0

function stop() {
  if (active) {
    active.terminate()
    active = null
  }
  button.textContent = 'Run OCR'
  button.setAttribute('aria-busy', 'false')
}
function restore() {
  stop()
  reading.textContent = selected ? 'Ready to read' : truth
  statusLine.textContent = selected ? 'Run OCR to compare this print with the original.' : 'Native example · run OCR to try WebAssembly'
  statusLine.dataset.state = 'idle'
  photo.src = assets.samples[selected].preview
  photo.alt = choices[selected].value + ' print of the ticket line'
}
function fallback() {
  stop()
  controls.hidden = true
  document.getElementById('actions').hidden = true
  photo.src = assets.samples[0].preview
  photo.alt = 'Original print of the ticket line'
  reading.textContent = truth
  statusLine.dataset.state = 'error'
  statusLine.textContent = 'Native example only. Live OCR needs WebAssembly SIMD and worker support.'
}

// @big_o {"function":"client.unpack","id":"readme_unpack","n":"base64 characters","work":"decoded bytes","model":"O(n)"}
function unpack(encoded) {
  return Uint8Array.from(atob(encoded), c => c.charCodeAt(0))
}
function start() {
  if (active) {
    stop()
    reading.textContent = 'Canceled'
    statusLine.textContent = 'Run OCR to try again.'
    return
  }
  try {
    const url = URL.createObjectURL(new Blob([document.getElementById('worker').textContent], {type:'text/javascript'}))
    try { active = new Worker(url) } finally { URL.revokeObjectURL(url) }
    const job = active
    button.textContent = 'Cancel'
    button.setAttribute('aria-busy','true')
    reading.textContent = 'Reading…'
    statusLine.dataset.state = 'idle'
    statusLine.textContent = 'Processing the selected crop locally.'
    job.onerror = () => { if (active === job) fallback() }
    job.onmessage = ({data}) => {
      if (active !== job) return
      if (data.error) return fallback()
      stop()
      reading.textContent = data.text || '(No text detected)'
      const match = data.text === truth
      statusLine.dataset.state = match ? 'match' : 'different'
      statusLine.textContent = match ? 'Exact match · WebAssembly' : 'Different from the original · WebAssembly'
    }
    const wasm = unpack(assets.wasm), model = unpack(assets.model), image = unpack(assets.samples[selected].pgm)
    job.postMessage({wasm, model, image}, [wasm.buffer, model.buffer, image.buffer])
  } catch { fallback() }
}

assets = JSON.parse(document.getElementById('assets').textContent)
if (typeof Worker === 'undefined' || typeof WebAssembly === 'undefined') {
  fallback()
} else {
  choices.forEach((choice, i) => choice.onchange = () => { selected = i; restore() })
  button.onclick = start
  reset.onclick = () => { selected = 0; choices[0].checked = true; restore() }
  controls.hidden = false
  document.getElementById('actions').hidden = false
  restore()
}
