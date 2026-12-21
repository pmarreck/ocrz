// Compare the actual demo worker with independent native CLI output. The
// existing WASM test supplies a seeded model, never a developer's weights.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { runInNewContext } from 'node:vm'

const [wasm, model, pgm, native, page, lm] = process.argv.slice(2)
const md = readFileSync('README.md', 'utf8')
assert.match(md, /\x60\x60\x60console\n\$ .*read-line .*ticket\.pgm\nThe last train leaves at nine\.\n/, 'show the ticket and native output in the opening')
const worker = readFileSync('docs/readme/worker.js', 'utf8')
const data = { wasm: readFileSync(wasm), model: readFileSync(model), lm: readFileSync(lm), image: readFileSync(pgm), line: true }
const replies = []
const self = { postMessage: message => replies.push(message) }
runInNewContext(worker, { self, TextDecoder, WebAssembly })
await self.onmessage({ data })
assert.deepEqual(replies.map(r => r.text), [readFileSync(native, 'utf8').replace(/\n$/, '')])
await self.onmessage({ data: { ...data, image: Uint8Array.of(1, 2) } })
assert.match(replies[1].error, /image/i)
await self.onmessage({ data: { ...data, model: Uint8Array.of(1, 2) } })
assert.match(replies[2].error, /model/i)
await self.onmessage({ data: { ...data, line: false } })
assert.equal(replies[3].text.trimEnd(), readFileSync(page, 'utf8').trimEnd())
await self.onmessage({ data: { ...data, line: 'true' } })
assert.match(replies[4].error, /mode/i)
for (const bad of [undefined, Uint8Array.of(1, 2)]) {
  await self.onmessage({ data: { ...data, lm: bad } })
  assert.match(replies.at(-1).error, /language model/i)
}
console.log('README worker matches native OCR with the language model and rejects invalid input')
