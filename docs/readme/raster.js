// Platform adapter. A File and the sample bytes both enter as a local Blob.
// Only the bounded raster and page count leave the renderer.
const limitPixels = 32_000_000
const checkSize = (width, height) => {
  if (!width || !height || width * height > limitPixels || Math.max(width,height) > 32768)
    throw Error('Choose an image up to 32 megapixels.')
}

// Check dimensions before asking the browser to decompress an image.
// @big_o {"function":"raster.dimensions","id":"readme_header","n":"JPEG header bytes","work":"marker reads","model":"O(n)"}
function dimensions(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  if (bytes.length >= 24 && view.getUint32(0) === 0x89504e47 && view.getUint32(4) === 0x0d0a1a0a && view.getUint32(12) === 0x49484452) {
    return [view.getUint32(16), view.getUint32(20)]
  }
  if (bytes[0] === 255 && bytes[1] === 216) {
    let p = 2
    while (p + 9 <= bytes.length && bytes[p++] === 255) {
      if (bytes[p] === 255) continue
      const marker = bytes[p++], size = view.getUint16(p)
      if (size < 2 || p + size > bytes.length || marker === 218) break
      if (marker >= 192 && marker <= 195 && size >= 8)
        return [view.getUint16(p + 5), view.getUint16(p + 3)]
      p += size
    }
  }
  throw Error('Choose a valid PDF, PNG or JPEG.')
}

// @big_o {"function":"raster.pgm","id":"readme_pixels","n":"pixels","work":"RGB component reads","model":"O(n)"}
function pgm(width, height, pixels) {
  const header = new TextEncoder().encode('P5\n' + width + ' ' + height + '\n255\n')
  const data = new Uint8Array(header.length + width * height)
  data.set(header)
  for (let i = 0, j = header.length; i < pixels.length; i += 4)
    data[j++] = (77 * pixels[i] + 150 * pixels[i+1] + 29 * pixels[i+2] + 128) >> 8
  return data
}

const fit = (canvas, w, h, upscale) => {
  const scale = Math.min(upscale, 1900 / Math.max(w, h))
  canvas.width = Math.round(w * scale)
  canvas.height = Math.round(h * scale)
  checkSize(canvas.width, canvas.height)
  return scale
}

const scriptUrl = bytes => URL.createObjectURL(new Blob([bytes], {type:'text/javascript'}))
let pdfModule
const loadPdf = async () => {
  const url = scriptUrl(unpack(assets.pdf))
  try { return await import(url) } finally { URL.revokeObjectURL(url) }
}
const renderPdf = async (canvas, context, bytes, page, job) => {
  const api = await (pdfModule ??= loadPdf())
  job.signal.throwIfAborted()
  // A module worker cannot load a blob:null URL directly from a saved
  // file in Chromium. Import the unmodified module inside a classic worker.
  const boot = scriptUrl(`
    self.onmessage = async ({data}) => {
      self.onmessage = null
      const module = URL.createObjectURL(new Blob([data],{type:'text/javascript'}))
      try { await import(module); postMessage('loaded') }
      catch { postMessage('failed') }
      finally { URL.revokeObjectURL(module) }
    }`)
  let port, worker, task, painting
  const cancel = () => {
    painting?.cancel()
    task?.destroy().catch(() => {})
    worker?.destroy()
    port?.terminate()
    URL.revokeObjectURL(boot)
  }
  job.signal.addEventListener('abort', cancel, {once:true})
  try {
    port = new Worker(boot)
    const bundle = unpack(assets.pdfWorker)
    port.postMessage(bundle,[bundle.buffer])
    await new Promise((resolve,reject) => {
      const fail = () => reject(Error('Could not load the PDF renderer.'))
      port.onerror = fail
      port.onmessage = ({data}) => {
        if (data === 'loaded') resolve()
        if (data === 'failed') fail()
      }
      job.signal.addEventListener('abort',fail,{once:true})
    })
    port.onmessage = null
    worker = api.PDFWorker.create({port})
    task = api.getDocument({data:bytes, worker, useWorkerFetch:false, useWasm:false,
      stopAtErrors:true, isEvalSupported:false, maxImageSize:limitPixels,
      canvasMaxAreaInBytes:limitPixels * 4, enableXfa:false})
    task.onPassword = () => job.fail('Password-protected PDFs are not supported.')
    port.onerror = () => job.fail('PDF rendering is unavailable in this browser.')
    const doc = await task.promise
    if (doc.numPages > 10000) throw Error('Choose a PDF with at most 10,000 pages.')
    const sheet = await doc.getPage(page)
    const {width,height} = sheet.getViewport({scale:1})
    const scale = fit(canvas, width, height, Infinity)
    painting = sheet.render({canvasContext:context, viewport:sheet.getViewport({scale}), background:'#fff'})
    await painting.promise
    return doc.numPages
  } finally {
    job.signal.removeEventListener('abort',cancel)
    if (!job.signal.aborted) {
      if (task) await task.destroy().catch(() => {})
      worker?.destroy()
      port?.terminate()
      URL.revokeObjectURL(boot)
    }
  }
}

const raster = async (file, page, job) => {
  if (!file || file.size === 0 || file.size > 20_000_000)
    throw Error('Choose one nonempty file up to 20 MB.')
  const bytes = new Uint8Array(await file.arrayBuffer())
  job.signal.throwIfAborted()
  const canvas = document.createElement('canvas')
  const context = canvas.getContext('2d', {alpha:false,willReadFrequently:true})
  let pages = 1
  if (new TextDecoder().decode(bytes.subarray(0,5)) === '%PDF-') {
    pages = await renderPdf(canvas,context,bytes,page,job)
  } else {
    checkSize(...dimensions(bytes))
    const bitmap = await createImageBitmap(file)
    try {
      job.signal.throwIfAborted()
      fit(canvas,bitmap.width,bitmap.height,1)
      context.fillStyle = 'white'
      context.fillRect(0,0,canvas.width,canvas.height)
      context.drawImage(bitmap,0,0,canvas.width,canvas.height)
    } finally { bitmap.close() }
  }
  job.signal.throwIfAborted()
  const {width,height} = canvas
  const image = pgm(width,height,context.getImageData(0,0,width,height).data)
  return {image,pages,url:canvas.toDataURL('image/png')}
}
