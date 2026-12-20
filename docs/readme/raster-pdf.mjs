// Build two-page PDFs entirely from grayscale pixels. No source PDF
// objects, text layers, links or forms enter either sample.
import { readFileSync } from 'node:fs'
import { deflateSync } from 'node:zlib'

const pages = process.argv.slice(2)
if (pages.length !== 2) throw Error('Expected two image files')
const offsets = [0]
let bytes = 0
function write(chunk) {
  bytes += Buffer.byteLength(chunk)
  process.stdout.write(chunk)
}
function object(dictionary, stream) {
  offsets.push(bytes)
  write((offsets.length - 1) + ' 0 obj\n<<' + dictionary)
  if (stream) {
    write(' /Length ' + stream.length + '>>\nstream\n')
    write(stream)
    write('\nendstream\n')
  } else write('>>\n')
  write('endobj\n')
}

write('%PDF-1.4\n')
object('/Type /Catalog /Pages 2 0 R')
object('/Type /Pages /Count 2 /Kids [3 0 R 6 0 R]')
for (const file of pages) {
  const pgm = readFileSync(file)
  const [header, width, height] = /^P5\n(\d+) (\d+)\n255\n/.exec(pgm.toString('ascii',0,48)) || []
  if (!header || pgm.length !== header.length + width * height) throw Error('Invalid grayscale page')
  const ref = offsets.length
  object('/Type /Page /Parent 2 0 R /MediaBox [0 0 '+width+' '+height+'] /Resources << /XObject << /Scan '+(ref+1)+' 0 R >> >> /Contents '+(ref+2)+' 0 R')
  object('/Type /XObject /Subtype /Image /Width '+width+' /Height '+height+' /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode', deflateSync(pgm.subarray(header.length)))
  object('', Buffer.from('q '+width+' 0 0 '+height+' 0 0 cm /Scan Do Q'))
}
const table = bytes
write('xref\n0 ' + offsets.length + '\n0000000000 65535 f \n')
for (const offset of offsets.slice(1)) write(String(offset).padStart(10,'0') + ' 00000 n \n')
write('trailer\n<< /Size '+offsets.length+' /Root 1 0 R >>\nstartxref\n'+table+'\n%%EOF\n')
