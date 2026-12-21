// Release packaging only. Run from a checkout with Nix outputs result-ocrz
// and result-demo. Both files read from the corpus are pinned below.
import { readFileSync, mkdirSync, writeFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { execFileSync } from 'node:child_process'
import { escape, render } from './package.mjs'

const digest = 'd80df54a972b3e3b1db641587f19636914942749b7a127bcfdbd2d12235f2ef1'
const lmDigest = '4257c6cdcd9cd2e11cf006c964a35e8afe46e586330440352f9f18b2a92bc323'
const path = 'corpus/cache/models/exp/full-a13r.ocrz'
const lmPath = 'corpus/cache/lm/o7m10q4l16.lm'
const pinned = (file, hash) => {
  const bytes = readFileSync(file)
  if (createHash('sha256').update(bytes).digest('hex') !== hash)
    throw Error('Refusing to embed unexpected weights from ' + file)
  return bytes
}
const model = pinned(path, digest)
const lm = pinned(lmPath, lmDigest)
const demo = name => readFileSync('result-demo/' + name)
const sourceFile = name => readFileSync('docs/readme/' + name,'utf8')
const wasm = demo('ocrz.wasm')
const module = new WebAssembly.Module(wasm)
if (WebAssembly.Module.imports(module).length) throw Error('Expected a standalone module')
const git = (...args) => execFileSync('git',args,{encoding:'utf8'}).trim()
const commit = git('rev-parse','HEAD')
const dirty = git('status','--porcelain')
const revision = dirty ? 'local preview' : 'r' + git('rev-list','--count',commit) + '-' + commit.slice(0,6)
if (process.argv.includes('--publish') && (dirty || git('branch','--show-current') !== 'yolo'))
  throw Error('Publish only a clean yolo checkout')

const md = readFileSync('README.md', 'utf8')
const lead = md.split('\n\n').find(block => /^[A-Z]/.test(block))
const evidence = md.split('## Evidence and limits\n\n')[1].split('\n\n')[0]
const example = md.split('\x60\x60\x60console\n')[1].split('\n\x60\x60\x60')[0]
const [command, source] = example.split('\n')
if (!lead || !evidence || !source || !/^[-A-Za-z .]+$/.test(source) || !process.env.OCRZ_TEST_FONT_DIR)
  throw Error('Check README and enter nix develop')
const font = process.env.OCRZ_TEST_FONT_DIR + '/LiberationSerif-Regular.ttf'
const magick = (args,input) => execFileSync('magick',args,{input})
const ticket = magick(['-size', '840x94', 'xc:white', '-font', font,
  '-pointsize', '64', '-fill', '#151515', '-gravity', 'center', '-annotate', '+0+0', source,
  '-trim', '+repage', '-bordercolor', 'white', '-border', '6x5', '-depth', '8', '-colorspace', 'gray', 'pgm:-'])
const samples = {}
// Self-describing data URLs keep binary payloads distinct from page text.
const embed = (type, bytes) => 'data:' + type + ';base64,' + bytes.toString('base64')
for (const [key, name] of [['brown','Brown v. Board · 1954'],['miranda','Miranda v. Arizona · 1966']]) {
  samples[key] = {name, type:'application/pdf', data:embed('application/pdf',demo(key+'.pdf'))}
}
for (const [key, ...options] of [['ticket'], ['faded','-resize','30%', '-resize','725x55!', '-level','-35%,100%'],
  ['small','-resize','13%', '-resize','725x55!', '-threshold','76%']]) {
  const image = magick(['pgm:-', ...options, '-depth','8','pgm:-'], ticket)
  const png = magick(['pgm:-','-strip','png:-'], image)
  const text = execFileSync('result-ocrz/bin/ocrz', ['read-line','--model',path,'--lm',lmPath,'-'], {input:image,encoding:'utf8'}).trimEnd()
  console.log('Native sample',key,JSON.stringify(text))
  if (key === 'ticket' && text !== source) throw Error('Clean ticket disagrees with the README example')
  samples[key] = {name:'Night Rail ticket',type:'image/png',data:embed('image/png',png)}
}
const icon = magick(['-size','180x180','xc:#103d34','-fill','none','-stroke','#fff3ce','-strokewidth','13',
  '-draw','path \'M31,69 V31 H69 M111,31 H149 V69 M149,111 V149 H111 M69,149 H31 V111\'',
  '-stroke','#fd916c','-draw','line 18,90 162,90','-strip','png:-'])
const preview = magick(['-size','1200x630','xc:#103d34','-font',font,'-pointsize','74','-fill','#ffc69e',
  '-annotate','+85+125','ocrz','-pointsize','144','-fill','#fbf5dd','-annotate','+78+301','Scan to text.',
  '-pointsize','48','-annotate','+85+404','Read scanned documents in your browser.',
  '-fill','#ffc69e','-draw','rectangle 85,490 1100,495','-strip','png:-'])
const metadata = {schema:1, kind:'guide', title:'ocrz', language:'en', model:'full-a13r',track:'public',
  lm:'o7m10q4l16', lmBytes:lm.length, lmSHA256:lmDigest,
  modelBytes:model.length, wasmBytes:wasm.length, modelSHA256:digest, revision, commit:dirty ? null : commit}
const json = value => JSON.stringify(value).replaceAll('<','\\u003c')
const html = render(sourceFile('page.html'), {
  BASE:'https://pmarreck.github.io/ocrz/', ICON:embed('image/png',icon),
  SUMMARY:'Read a scanned PDF or image with ocrz, entirely on your device. Try two Supreme Court decisions or a railway ticket.',
  ALT:'ocrz · Scan to text. Read scanned documents in your browser.',
  META:json(metadata), REVISION:revision, LEAD:escape(lead), SOURCE:escape(source),
  COMMAND:escape(command.slice(2)), EVIDENCE:escape(evidence), IMAGE:samples.ticket.data,
  PGM:embed('image/x-portable-graymap',ticket),
  BROWN:samples.brown.data, MIRANDA:samples.miranda.data,
  MODEL_SIZE:(model.length / 1e6).toFixed(2), LM_SIZE:(lm.length / 1e6).toFixed(2), WASM_SIZE:Math.ceil(wasm.length / 1000),
  LICENSE:escape([readFileSync('LICENSE','utf8'),'Elm packages',demo('elm-notices'),
    'PDF.js 6.5.438 · Mozilla Foundation',demo('pdfjs-license')].join('\n\n')),
  STYLE:sourceFile('style.css'), WORKER:sourceFile('worker.js'), CLIENT:sourceFile('client.js'),
  ELM:demo('elm.min.js').toString().replace(/<\/script/gi,'<\\/script'), RASTER:sourceFile('raster.js'),
  ASSETS:json({samples,model:embed('application/octet-stream',model),lm:embed('application/octet-stream',lm),
    wasm:embed('application/wasm',wasm),pdf:embed('text/javascript',demo('pdf.min.mjs')),
    pdfWorker:embed('text/javascript',demo('pdf.worker.min.mjs'))})
})
const publishing = process.argv.includes('--publish')
const dir = publishing ? 'docs/private/gh-pages' : 'docs/private/site'
if (publishing && (git('-C',dir,'branch','--show-current') !== 'gh-pages' ||
    git('-C',dir,'status','--porcelain') || git('rev-parse','--is-shallow-repository') !== 'false'))
  throw Error('Use a clean gh-pages worktree and a full source history.')
mkdirSync(dir,{recursive:true})
for (const [name, data] of Object.entries({'README.html':html,'preview.png':preview,'icon.png':icon,
  'index.html':'<!doctype html><html lang="en"><meta charset="utf-8"><title>ocrz</title><meta http-equiv="refresh" content="0;url=README.html"><a href="README.html">Read a scanned document</a></html>'}))
  writeFileSync(dir+'/'+name,data,{mode:0o600})
if (publishing) {
  writeFileSync(dir+'/.nojekyll','')
  writeFileSync(dir+'/.push-checks','checks.x86_64-linux.site\n')
  writeFileSync(dir+'/flake.nix',sourceFile('publication.nix'))
  writeFileSync(dir+'/flake.lock',readFileSync('flake.lock'))
  writeFileSync(dir+'/LICENSE',readFileSync('LICENSE'))
  writeFileSync(dir+'/verify-site.mjs',sourceFile('verify-site.mjs'))
  writeFileSync(dir+'/test','#!/usr/bin/env bash\nset -eu\nnix build --no-link ".#checks.$(nix eval --impure --raw --expr builtins.currentSystem).site"\n',{mode:0o755})
}
console.log(revision,dir+'/README.html')
