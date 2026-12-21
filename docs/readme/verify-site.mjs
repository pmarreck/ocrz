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
const unpack = (data,type) => {
  const prefix = 'data:' + type + ';base64,'
  assert(data.startsWith(prefix), 'Expected ' + type)
  return Buffer.from(data.slice(prefix.length),'base64')
}
assert.match(meta.commit || '',/^[0-9a-f]{40}$/)
assert.match(meta.revision,new RegExp('^r[0-9]+-'+meta.commit.slice(0,6)+'$'))
assert.equal(meta.track,'public')
for (const [key, name, hash] of [
  ['model','full-a13r','d80df54a972b3e3b1db641587f19636914942749b7a127bcfdbd2d12235f2ef1'],
  ['lm','o7m10q4l16','4257c6cdcd9cd2e11cf006c964a35e8afe46e586330440352f9f18b2a92bc323']
]) {
  const bytes = unpack(assets[key],'application/octet-stream')
  assert.equal(meta[key],name)
  assert.equal(meta[key+'Bytes'],bytes.length)
  assert.equal(meta[key+'SHA256'],hash)
  assert.equal(createHash('sha256').update(bytes).digest('hex'),hash)
}
for (const credit of ['GT4HistOCR','Springmann','Reul','Dipper','Baiter','10.5281/zenodo.1344132',
  'creativecommons.org/licenses/by-sa/4.0/','creativecommons.org/licenses/by/4.0/','Project Gutenberg'])
  assert(html.includes(credit), 'Missing credit ' + credit)
const wasm = new WebAssembly.Module(unpack(assets.wasm,'application/wasm'))
assert.deepEqual(WebAssembly.Module.imports(wasm),[])
for(const name of ['ocrz_read_page','ocrz_read_line','ocrz_lm_load','ocrz_read_options_default',
  'ocrz_read_options_size','ocrz_read_page_with','ocrz_read_line_with'])
  assert(WebAssembly.Module.exports(wasm).some(e=>e.name===name))
for (const key of ['brown','miranda']) {
  const input = unpack(assets.samples[key].data,'application/pdf')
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
