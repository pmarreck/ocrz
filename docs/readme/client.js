// One file handle and one cancellable job. Elm owns selection, progress,
// page traversal, validation of incoming messages and the entire view.
const assets = JSON.parse(document.getElementById('assets').textContent)
const app = Elm.Main.init({node:document.getElementById('app'),
  flags:{truth:document.getElementById('source').textContent, hash:location.hash}})
const send = app.ports.response.send
let active, pending, held
const listeners = new AbortController()
const capture = {capture:true,signal:listeners.signal}
document.addEventListener('change', event => {
  if (event.target.id === 'file') {
    pending = event.target.files[0]
    event.target.value = ''
  }
},capture)
document.addEventListener('drop', event => {
  if (event.target.closest('#workspace')) {
    const files = event.dataTransfer.files
    pending = files.length === 1 ? files[0] : null
  }
},capture)
window.addEventListener('hashchange', () => send({route:location.hash}),capture)

// @big_o {"function":"client.unpack","id":"readme_unpack","n":"base64 characters","work":"decoded bytes","model":"O(n)"}
function unpack(encoded) {
  const prefix = /^data:[a-z0-9+./-]+;base64,/.exec(encoded)
  if (!prefix) throw Error('Missing or invalid embedded file.')
  encoded = encoded.slice(prefix[0].length)
  if (typeof Uint8Array.fromBase64 === 'function') return Uint8Array.fromBase64(encoded)
  return Uint8Array.from(atob(encoded), c => c.charCodeAt(0))
}

function stop() {
  if (!active) return
  const job = active
  active = null
  clearTimeout(job.timer)
  job.controller.abort()
  job.worker?.terminate()
}

function exportText({kind,id,text}) {
  if (kind === 'copy') {
    const answer = ok => send({kind:'clipboard',id,ok})
    if (!navigator.clipboard) return answer(false)
    navigator.clipboard.writeText(text).then(() => answer(true), () => answer(false))
  } else {
    const link = document.createElement('a')
    link.href = URL.createObjectURL(new Blob([text],{type:'text/plain;charset=utf-8'}))
    link.download = 'ocrz.txt'
    link.click()
    setTimeout(() => URL.revokeObjectURL(link.href),1000)
  }
}

function inputFor({source, fresh}) {
  if (fresh) {
    held = null
    if (source === 'upload') held = pending
    else {
      const sample = Object.hasOwn(assets.samples,source) && assets.samples[source]
      if (!sample) throw Error('Unknown sample.')
      held = new File([unpack(sample.data)],sample.name,{type:sample.type})
    }
    pending = null
    if (location.hash && location.hash !== '#' + source && document.getElementById('workspace') && !['#command','#limits','#top'].includes(location.hash))
      history.replaceState(null,'','#demo')
  }
  return held
}

async function start(message) {
  stop()
  const {id,page,line} = message
  const controller = new AbortController()
  const job = {controller, signal:controller.signal, fail:message => {
    if (active !== job) return
    stop()
    send({id,kind:'error',message})
  }}
  active = job
  job.timer = setTimeout(() => job.fail('Processing exceeded the two-minute limit for one page.'),120000)
  try {
    if (typeof Worker === 'undefined' || typeof WebAssembly === 'undefined')
      throw Error('Live OCR needs WebAssembly SIMD and Web Workers. See the native example below.')
    if (!Number.isInteger(id) || !Number.isInteger(page) || page < 1 || page > 10000 || typeof line !== 'boolean' || typeof message.fresh !== 'boolean')
      throw Error('Invalid page request.')
    const file = inputFor(message)
    const {image,pages,url} = await raster(file,page,job)
    if (active !== job) return
    send({kind:'preview',id,name:file.name,image:url,pages})
    const workerUrl = scriptUrl(document.getElementById('worker').textContent)
    try { job.worker = new Worker(workerUrl) } finally { URL.revokeObjectURL(workerUrl) }
    job.worker.onerror = () => job.fail('Could not run the OCR worker.')
    job.worker.onmessageerror = () => job.fail('Invalid OCR worker response.')
    job.worker.onmessage = ({data}) => {
      if (active !== job) return
      if (typeof data?.text !== 'string') return job.fail(data?.error || 'Invalid OCR output.')
      stop()
      send({kind:'text',id,text:data.text.trimEnd()})
    }
    const wasm = unpack(assets.wasm), model = unpack(assets.model), lm = unpack(assets.lm)
    job.worker.postMessage({wasm, model, lm, image, line},[wasm.buffer,model.buffer,lm.buffer,image.buffer])
  } catch (error) {
    job.fail(error.name === 'InvalidPDFException' ? 'Invalid PDF.' : error.message || 'Cannot render this file.')
  }
}

const handle = message => {
  switch (message.kind) {
    case 'cancel': return stop()
    case 'open': return start(message)
    case 'download': case 'copy': return exportText(message)
    default: send({kind:'error',id:message.id,message:'Unknown request.'})
  }
}
app.ports.request.subscribe(handle)
window.addEventListener('pagehide', event => {
  if (event.persisted) return
  stop()
  listeners.abort()
  app.ports.request.unsubscribe(handle)
  held = pending = null
},capture)
