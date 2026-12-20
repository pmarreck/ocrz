// One instance per request. The host terminates the worker on completion,
// cancellation or error, releasing all memory, including partial allocations.
// @big_o {"function":"worker.copyIn","id":"readme_copy","n":"input bytes","work":"bytes transferred to linear memory","model":"O(n)"}
function copyIn(x, bytes) {
  const p = x.ocrz_alloc(bytes.length)
  if (!p) throw Error('Insufficient memory.')
  new Uint8Array(x.memory.buffer, p, bytes.length).set(bytes)
  return p
}

// The browser passes only a bounded grayscale image, never PDF text or a key.
self.onmessage = async ({data: {wasm, model, image, line}}) => {
  try {
    const {instance} = await WebAssembly.instantiate(wasm, {})
    const x = instance.exports
    const slot = x.ocrz_alloc(24)
    if (!slot) throw Error('Insufficient memory.')
    // Rebuild views after allocations and exported calls can grow memory.
    const read = offset => new DataView(x.memory.buffer).getUint32(slot + offset, true)
    if (x.ocrz_model_load(copyIn(x, model), model.length, slot)) throw Error('Cannot load the model.')
    if (x.ocrz_image_decode_pnm(copyIn(x, image), image.length, slot + 4)) throw Error('Invalid image.')
    const width = read(4), height = read(8)
    if (typeof line !== 'boolean' || !width || !height || width > 2200 || height > 2200)
      throw Error('Invalid image or reading mode.')
    const readText = line ? x.ocrz_read_line : x.ocrz_read_page
    if (readText(read(0), read(12), width, height, width, slot + 16, slot + 20))
      throw Error('The reader could not process this image.')
    const text = new TextDecoder('utf-8', {fatal: true}).decode(new Uint8Array(x.memory.buffer, read(16), read(20)))
    self.postMessage({text})
  } catch (error) {
    self.postMessage({error: error.message})
  }
}
