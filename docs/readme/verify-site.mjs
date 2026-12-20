// Run from the assembled site. Verify embedded binary assets independently
// of the generator and reject a preview or an unapproved set of weights.
import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { execFileSync } from 'node:child_process'
import assert from 'node:assert/strict'
import { Script } from 'node:vm'

const html = readFileSync('README.html','utf8')
const scripts = [...html.matchAll(/<script([^>]*)>([\s\S]*?)<\/script>/gi)]
const block = id => {
  const matches = scripts.filter(([,attrs]) => attrs.includes('id="'+id+'"'))
  assert.equal(matches.length,1)
  return matches[0][2]
}
const meta = JSON.parse(block('frontmatter'))
const assets = JSON.parse(block('assets'))
assert.match(meta.commit || '',/^[0-9a-f]{40}$/)
assert.match(meta.revision,new RegExp('^r[0-9]+-'+meta.commit.slice(0,6)+'$'))
assert.equal(meta.track,'public')
assert.equal(meta.modelSHA256,'1774129df3893608621c441ca1aab1939276bc706c80c4e1865a9815e0b88398')
assert.equal(createHash('sha256').update(Buffer.from(assets.model,'base64')).digest('hex'),meta.modelSHA256)
const wasm = new WebAssembly.Module(Buffer.from(assets.wasm,'base64'))
assert.deepEqual(WebAssembly.Module.imports(wasm),[])
for(const name of ['ocrz_read_page','ocrz_read_line'])
  assert(WebAssembly.Module.exports(wasm).some(e=>e.name===name))
for (const key of ['brown','miranda']) {
  const input = Buffer.from(assets.samples[key].data,'base64')
  assert.match(execFileSync('pdfinfo',['-'],{input,encoding:'utf8'}),/^Pages:\s+2$/m)
  assert.equal(execFileSync('pdftotext',['-','-'],{input,encoding:'utf8'}).trim(),'')
}
assert.equal(scripts.length,5)
for (const [,attrs,code] of scripts) if (!attrs.includes('application/json')) new Script(code)
assert(!html.match(/@@[A-Z_]+@@|\/home\/|\/Users\/|\/nix\/store\//))
assert(html.includes("connect-src 'none'"))
assert(html.includes('ocrz Noncommercial License 1.0'))
assert(readFileSync('index.html','utf8').includes('href="README.html"'))
console.log('Verified release',meta.commit)
