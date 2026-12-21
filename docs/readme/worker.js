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
self.onmessage = async ({data: {wasm, model, lm, image, line}}) => {
  try {
    const {instance} = await WebAssembly.instantiate(wasm, {})
    const x = instance.exports
    // Separate output slots for model, decoded image, text and LM handle.
    const slot = x.ocrz_alloc(28)
    if (!slot) throw Error('Insufficient memory.')
    // Rebuild views after allocations and exported calls can grow memory.
    const read = offset => new DataView(x.memory.buffer).getUint32(slot + offset, true)
    const load = (bytes, fn, offset, name) => {
      if (!bytes?.length) throw Error('Missing ' + name + '.')
      const source = copyIn(x, bytes)
      const status = fn(source, bytes.length, slot + offset)
      x.ocrz_free(source, bytes.length)
      if (status) throw Error('Cannot load the ' + name + '.')
    }
    load(model, x.ocrz_model_load, 0, 'model')
    load(lm, x.ocrz_lm_load, 24, 'language model')
    const options = x.ocrz_alloc(x.ocrz_read_options_size())
    if (!options) throw Error('Insufficient memory.')
    x.ocrz_read_options_default(options)
    // The first field of ocrz_read_options is the wasm32 LM pointer.
    new DataView(x.memory.buffer).setUint32(options, read(24), true)
    if (x.ocrz_image_decode_pnm(copyIn(x, image), image.length, slot + 4)) throw Error('Invalid image.')
    const width = read(4), height = read(8)
    if (typeof line !== 'boolean' || !width || !height || width > 2200 || height > 2200)
      throw Error('Invalid image or reading mode.')
    const readText = line ? x.ocrz_read_line_with : x.ocrz_read_page_with
    if (readText(read(0), read(12), width, height, width, options, slot + 16, slot + 20))
      throw Error('The reader could not process this image.')
    const text = new TextDecoder('utf-8', {fatal: true}).decode(new Uint8Array(x.memory.buffer, read(16), read(20)))
    self.postMessage({text})
  } catch (error) {
    self.postMessage({error: error.message})
  }
}
