// Run from the checkout root. Keep model data outside Git and Nix inputs.
import { readFileSync, mkdirSync, writeFileSync, renameSync, mkdtempSync, rmdirSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { execFileSync } from 'node:child_process'
import { escape, render } from './package.mjs'

const dir = 'docs/private'
const path = 'corpus/cache/models/run6b.ocrz'
const digest = '1774129df3893608621c441ca1aab1939276bc706c80c4e1865a9815e0b88398'
const model = readFileSync(path)
if (createHash('sha256').update(model).digest('hex') !== digest)
  throw Error('Expected the original run6b model. Refusing to embed other weights.')
const wasm = readFileSync('result-readme-wasm/ocrz.wasm')
const module = new WebAssembly.Module(wasm)
if (WebAssembly.Module.imports(module).length) throw Error('Expected a standalone module')
const md = readFileSync('README.md', 'utf8')
const lead = md.split('\n\n').find(block => /^[A-Z]/.test(block))
const evidence = md.split('## Evidence and limits\n\n')[1].split('\n\n')[0]
const example = md.split('```console\n')[1].split('\n```')[0]
const [command, source] = example.split('\n')
if (!lead || !evidence || !source || !/^[-A-Za-z .]+$/.test(source) || !process.env.OCRZ_TEST_FONT_DIR)
  throw Error('Check README and enter nix develop')
const font = process.env.OCRZ_TEST_FONT_DIR + '/LiberationSerif-Regular.ttf'
const ticket = execFileSync('magick', ['-size', '840x94', 'xc:white', '-font', font,
  '-pointsize', '64', '-fill', '#151515', '-gravity', 'center', '-annotate', '+0+0', source,
  '-trim', '+repage', '-bordercolor', 'white', '-border', '6x5', '-depth', '8', '-colorspace', 'gray', 'pgm:-'])
const samples = []
for (const options of [[], ['-resize','30%', '-resize','725x55!', '-level','-35%,100%'],
  ['-resize','13%', '-resize','725x55!', '-threshold','76%']]) {
  const image = execFileSync('magick', ['pgm:-', ...options, '-depth','8','pgm:-'], {input:ticket})
  const png = execFileSync('magick', ['pgm:-','-strip','png:-'], {input:image})
  const text = execFileSync('result-ocrz/bin/ocrz', ['read-line','--model',path,'-'], {input:image,encoding:'utf8'}).trimEnd()
  console.log('Native sample', samples.length + 1, JSON.stringify(text))
  if (!samples.length && text !== source) throw Error('Clean ticket disagrees with the README example')
  samples.push({preview:'data:image/png;base64,' + png.toString('base64'), pgm:image.toString('base64')})
}
const metadata = {schema:1, kind:'guide', title:'ocrz', language:'en', model:'run6b',
  modelBytes:model.length, wasmBytes:wasm.length, modelSHA256:digest}
const html = render(readFileSync('docs/readme/page.html','utf8'), {
  META:JSON.stringify(metadata).replaceAll('<','\\u003c'), LEAD:escape(lead), SOURCE:escape(source),
  COMMAND:escape(command.slice(2)), EVIDENCE:escape(evidence), IMAGE:samples[0].preview,
  MODEL_SIZE:(model.length / 1e6).toFixed(2), WASM_SIZE:Math.ceil(wasm.length / 1000),
  LICENSE:escape(readFileSync('LICENSE','utf8')), STYLE:readFileSync('docs/readme/style.css','utf8'),
  WORKER:readFileSync('docs/readme/worker.js','utf8'), CLIENT:readFileSync('docs/readme/client.js','utf8'),
  ASSETS:JSON.stringify({samples, model:model.toString('base64'), wasm:wasm.toString('base64')}).replaceAll('<','\\u003c')
})
mkdirSync(dir, {recursive:true})
const staging = mkdtempSync(dir + '/.ticket-')
for (const [name, data] of [['ticket.pgm',ticket], ['README.html',html]]) {
  writeFileSync(staging + '/' + name, data, {mode:0o600})
  renameSync(staging + '/' + name, dir + '/' + name)
}
rmdirSync(staging)
console.log('Open docs/private/README.html locally. It contains unpublished model weights.')
