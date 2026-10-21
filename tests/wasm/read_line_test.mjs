// Differential WASM test: ocrz_read_line in the zero-import module must return
// exactly what the native CLI prints for the same model and image.
// Usage: node read_line_test.mjs WASM MODEL IMAGE_PGM EXPECTED_TEXT_FILE
import { readFileSync } from "node:fs";

const [wasmPath, modelPath, imagePath, expectedPath] = process.argv.slice(2);
const { instance, module } = await WebAssembly.instantiate(readFileSync(wasmPath), {});
const x = instance.exports;
let failures = 0;
const check = (name, ok, detail = "") => { if (!ok) { failures++; console.error(`FAIL: ${name} ${detail}`); } };
check("module needs no imports", WebAssembly.Module.imports(module).length === 0);

function copyIn(bytes) {
	const ptr = x.ocrz_alloc(bytes.length);
	new Uint8Array(x.memory.buffer, ptr, bytes.length).set(bytes);
	return ptr;
}

const modelBytes = readFileSync(modelPath);
const modelPtr = copyIn(modelBytes);
const handleSlot = x.ocrz_alloc(4);
let status = x.ocrz_model_load(modelPtr, modelBytes.length, handleSlot);
check("model load", status === 0, `status ${status}`);
const handle = new DataView(x.memory.buffer).getUint32(handleSlot, true);
x.ocrz_free(modelPtr, modelBytes.length);

const imageBytes = readFileSync(imagePath);
const imagePtr = copyIn(imageBytes);
const imageSlot = x.ocrz_alloc(12); // ocrz_image { u32 width, u32 height, u8 *pixels }
status = x.ocrz_image_decode_pnm(imagePtr, imageBytes.length, imageSlot);
check("image decode", status === 0, `status ${status}`);
let view = new DataView(x.memory.buffer);
const width = view.getUint32(imageSlot, true);
const height = view.getUint32(imageSlot + 4, true);
const pixels = view.getUint32(imageSlot + 8, true);

const textSlot = x.ocrz_alloc(4);
const lenSlot = x.ocrz_alloc(4);
status = x.ocrz_read_line(handle, pixels, width, height, width, textSlot, lenSlot);
check("read line", status === 0, `status ${status}`);
view = new DataView(x.memory.buffer);
const textPtr = view.getUint32(textSlot, true);
const textLen = view.getUint32(lenSlot, true);
const text = new TextDecoder().decode(new Uint8Array(x.memory.buffer, textPtr, textLen));
const expected = readFileSync(expectedPath, "utf8").replace(/\n$/, "");
check("WASM text equals native text", text === expected, JSON.stringify({ text, expected }));
x.ocrz_text_free(textPtr, textLen);
x.ocrz_image_free(imageSlot);
x.ocrz_model_free(handle);

console.log(`wasm read-line: ${failures === 0 ? "passed" : "FAILED"}`);
process.exit(failures ? 1 : 0);
