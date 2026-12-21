// Release check for an assembled README. Use the same test for file: and
// the live URL. Only synthetic inputs and public-domain scans are opened.
import { spawn, execFileSync } from 'node:child_process'
import fs from 'node:fs'
import assert from 'node:assert/strict'
import path from 'node:path'
import { pathToFileURL } from 'node:url'
import { tmpdir } from 'node:os'

const url = process.argv[2] || pathToFileURL(path.resolve('docs/private/site/README.html')).href
const dir = fs.mkdtempSync('docs/private/browser-') + '/'
const profile = fs.mkdtempSync(path.join(tmpdir(),'ocrz-browser-'))
const p = spawn('chromium',['--headless','--disable-gpu','--no-first-run','--disable-background-networking',
  '--disable-extensions','--remote-debugging-pipe','--user-data-dir='+profile,'about:blank'],
  {stdio:['ignore','ignore','inherit','pipe','pipe']})
let id = 0, buf = '', loaded
const callbacks = new Map(), requests = [], errors = []
p.stdio[4].setEncoding('utf8').on('data',data=>{
  buf += data
  while(buf.includes('\0')){
    const end = buf.indexOf('\0'), msg = JSON.parse(buf.slice(0,end))
    buf = buf.slice(end+1)
    if (msg.method === 'Page.loadEventFired') loaded?.()
    if(msg.method === 'Network.requestWillBeSent' && /^https?:/.test(msg.params.request.url))
      requests.push(msg.params.request.url)
    if(msg.method === 'Runtime.exceptionThrown') errors.push(msg.params.exceptionDetails.text)
    if(msg.method === 'Runtime.consoleAPICalled' && msg.params.type === 'error') errors.push(msg.params.args[0].value)
    if(callbacks.has(msg.id)){ callbacks.get(msg.id)(msg); callbacks.delete(msg.id) }
  }
})
const send = (method,params={},sessionId) => new Promise((resolve,reject)=>{
  const current = ++id
  callbacks.set(current,m => m.error ? reject(Error(m.error.message)) : resolve(m.result))
  p.stdio[3].write(JSON.stringify({id:current,method,params,sessionId})+'\0')
})
const magick = (args,input) => execFileSync('magick',args,{input,maxBuffer:12e6})
const native = (mode,png,withLM=true) => execFileSync('result-ocrz/bin/ocrz',
  [mode,'--model','corpus/cache/models/exp/full-a13r.ocrz',
    ...(withLM ? ['--lm','corpus/cache/lm/o7m10q4l16.lm'] : []),'-'],
  {input:magick(['png:-','-depth','8','pgm:-'],png),encoding:'utf8'}).trimEnd()
console.log('Evidence',dir)
try {
  const {targetId} = await send('Target.createTarget',{url:'about:blank'})
  const {sessionId} = await send('Target.attachToTarget',{targetId,flatten:true})
  const dom = (m,a) => send(m,a,sessionId)
  const js = async expression => {
    const r = await dom('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true})
    if(r.exceptionDetails) throw Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text)
    return r.result.value
  }
  for(const key of ['Page','Network','Runtime']) await dom(key+'.enable')
  const wait = async condition => {
    const until = Date.now()+135000
    while (Date.now() < until) {
      if (errors.length) throw Error(JSON.stringify(errors))
      if(await js('Boolean('+condition+')')) return
      await js('new Promise(r=>requestAnimationFrame(()=>r(true)))')
    }
    throw Error('Waiting for '+condition+' '+await js('document.body.innerText.slice(0,520)'))
  }
  const navigate = async (target,reload=false) => {
    const complete = new Promise(resolve=>{loaded=resolve})
    if(reload) await dom('Page.reload',{ignoreCache:true})
    else await dom('Page.navigate',{url:target})
    await complete
    await wait('location.href === '+JSON.stringify(target)+' && document.readyState === "complete"')
  }
  const sample = 'document.getElementById("sample")'
  const text = 'document.getElementById("reading")'
  const alert = 'document.querySelector(".notice")'
  const read = async () => {
    await wait(text+' || '+alert)
    if(await js('!!'+alert)) throw Error(await js(alert+'.textContent'))
    return js(text+'.textContent')
  }
  const click = async selector => {
    await js('document.querySelector('+JSON.stringify(selector)+').click()')
    await js('new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r(true))))')
  }
  const viewport = async (width,height) => {
    await dom('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:1,mobile:width<600})
    await dom('Emulation.setTouchEmulationEnabled',{enabled:width<600})
  }
  const file = async filename => {
    const {root} = await dom('DOM.getDocument',{depth:1})
    const {nodeId} = await dom('DOM.querySelector',{nodeId:root.nodeId,selector:'#file'})
    await dom('DOM.setFileInputFiles',{nodeId,files:[path.resolve(filename)]})
  }
  const pixels = async () => {
    await js(sample+'.decode()')
    return Buffer.from((await js(sample+'.src')).split(',')[1],'base64')
  }
  await viewport(1440,965)
  await navigate(url)
  const first = await read()
  assert.match(first,/MIRANDA/i)
  const scan = await pixels()
  assert.equal(first,native('read-page',scan))
  assert.notEqual(first,native('read-page',scan,false),'Miranda must exercise language decoding')
  console.log('Miranda',first.slice(0,110))
  const metadata = await js('JSON.parse(document.getElementById("frontmatter").textContent)')
  assert.equal(metadata.model,'full-a13r')
  assert.equal(metadata.modelBytes,8831464)
  assert.equal(metadata.lm,'o7m10q4l16')
  assert.equal(metadata.lmBytes,10848896)
  assert.equal(metadata.track,'public')
  if(process.argv[3]) assert.equal(metadata.commit,process.argv[3])
  assert.equal(await js('document.querySelectorAll("#frontmatter").length'),1)
  await send('Browser.grantPermissions',{permissions:['clipboardReadWrite','clipboardSanitizedWrite']})
  await send('Browser.setDownloadBehavior',{behavior:'allow',downloadPath:path.resolve(dir)})
  await click('#copy')
  await wait('document.querySelector("#status").textContent.includes("Copied")')
  assert.equal(await js('navigator.clipboard.readText()'),first)
  await click('#download')
  const savedBy = Date.now()+15000
  while(!fs.existsSync(dir+'ocrz.txt') && Date.now()<savedBy)
    await js('new Promise(r=>requestAnimationFrame(()=>r(true)))')
  assert.equal(fs.readFileSync(dir+'ocrz.txt','utf8'),first)
  await dom('Network.emulateNetworkConditions',{offline:true,latency:0,downloadThroughput:-1,uploadThroughput:-1})
  for(const [width,height] of [[1440,965],[3440,1440],[1280,800],[390,844],[320,850]]) {
    await viewport(width,height)
    assert.equal(await js('document.documentElement.scrollWidth<=innerWidth'),true,'overflow at '+width)
    assert.deepEqual(await js('[...document.querySelectorAll("a,button:enabled,summary,label,input")].filter(x=>getComputedStyle(x).cursor!=="pointer").map(x=>x.innerText)'),[])
    fs.writeFileSync(dir+width+'.png',Buffer.from((await dom('Page.captureScreenshot',{captureBeyondViewport:true,
      clip:{x:0,y:0,width,height:width<600?1720:height,scale:1}})).data,'base64'))
  }
  const tap = await js('(()=>{const b=document.querySelector("#larger").getBoundingClientRect();return {x:b.x+8,y:b.y+8}})()')
  await dom('Input.dispatchTouchEvent',{type:'touchStart',touchPoints:[tap]})
  await dom('Input.dispatchTouchEvent',{type:'touchEnd',touchPoints:[]})
  await wait(sample+'.style.width === "120%"')
  await viewport(1440,965)
  await js('document.querySelector("details:last-of-type summary").focus()')
  assert.equal(await js('document.activeElement.tagName'),'SUMMARY')
  const enter = {key:'Enter',code:'Enter',windowsVirtualKeyCode:13,nativeVirtualKeyCode:13}
  await dom('Input.dispatchKeyEvent',{type:'keyDown',...enter,text:'\r',unmodifiedText:'\r'})
  await dom('Input.dispatchKeyEvent',{type:'keyUp',...enter})
  assert.equal(await js('document.querySelector("details:last-of-type").open'),true)
  await click('#next')
  const second = await read()
  assert.notEqual(first,second)
  await click('#all')
  await wait('document.querySelector("#status")?.textContent.includes("All 2 pages") || '+alert)
  assert.equal(await read(),'Page 1\n\n'+first+'\n\nPage 2\n\n'+second)
  await click('[href="#brown"]')
  await wait('document.querySelector(".scan h2")?.textContent.includes("Brown") || '+alert)
  const brown = await read()
  assert.match(brown,/BROWN/i)
  assert.equal(brown,native('read-page',await pixels()))
  for (const key of ['ticket','faded','small']) {
    await click('[href="#'+key+'"]')
    const result = await read()
    assert.equal(result,native('read-line',await pixels()))
    assert.equal(result===await js('document.getElementById("source").textContent'),key!=='small')
  }
  await js('history.back()')
  await wait('location.hash === "#faded" && document.querySelector(".qualities .chosen")?.textContent === "Faded"')
  await read()
  await js('history.forward()')
  await wait('location.hash === "#small" && document.querySelector(".qualities .chosen")?.textContent === "Low resolution"')
  await read()
  fs.writeFileSync(dir+'invalid.pdf','%PDF-broken')
  await file(dir+'invalid.pdf')
  await wait(alert)
  assert.equal(await js('!!'+text),false)
  const novel = magick(['-size','910x110','xc:white','-font',process.env.OCRZ_TEST_FONT_DIR+'/LiberationSerif-Regular.ttf',
    '-pointsize','62','-fill','black','-gravity','center','-annotate','+0+0','A green boat on the river.','-colorspace','gray','-depth','8','png:-'])
  fs.writeFileSync(dir+'novel.png',novel)
  await file(dir+'novel.png')
  await wait(sample+' || '+alert)
  await click('#line')
  const line = await read()
  assert.match(line,/boat/)
  assert.equal(line,native('read-line',novel))
  console.log('Custom input',line)
  fs.writeFileSync(dir+'photo.jpg',magick(['png:-','jpeg:-'],novel))
  await file(dir+'photo.jpg')
  await wait('document.querySelector(".scan h2")?.textContent === "photo.jpg"')
  await click('#line')
  assert.match(await read(),/boat/)
  await file('result-demo/brown.pdf')
  await wait('document.querySelector(".scan h2")?.textContent === "brown.pdf"')
  assert.equal(await read(),brown)
  await click('#run')
  await click('#cancel')
  await wait(alert)
  assert.match(await js(alert+'.textContent'),/canceled/)
  await click('#reset')
  assert.equal(await read(),first)
  assert.equal(await js('document.querySelector("#file").value'),'')
  assert.deepEqual(requests,url.startsWith('https:')?[url]:[])
  await dom('Network.emulateNetworkConditions',{offline:false,latency:0,downloadThroughput:-1,uploadThroughput:-1})
  await navigate(url+'?deep#brown')
  assert.equal(await read(),brown)
  await navigate(url+'?deep#brown',true)
  assert.equal(await read(),brown)
  await dom('Page.addScriptToEvaluateOnNewDocument',{source:'window.WebAssembly=undefined'})
  await navigate(url+'?fallback#demo')
  await wait(alert)
  assert.match(await js(alert+'.textContent'),/WebAssembly/)
  await viewport(320,850)
  await dom('Emulation.setScriptExecutionDisabled',{value:true})
  await navigate(url+'?noscript')
  await dom('Emulation.setScriptExecutionDisabled',{value:false})
  assert.equal(await js('!!document.querySelector(".fallback") && !document.querySelector("#workspace")'),true)
  await js('document.querySelector("figure img").decode()')
  assert.equal(await js('document.documentElement.scrollWidth<=innerWidth'),true)
  assert.deepEqual(errors,[])
  console.log('PASS',metadata.revision,'native parity, offline PDF, PNG and JPEG, layouts, touch, errors, history, reset and fallback')
} finally {
  await send('Browser.close')
  await new Promise(r=>p.exitCode===null?p.once('exit',r):r())
  fs.rmSync(profile,{recursive:true,force:true})
}
