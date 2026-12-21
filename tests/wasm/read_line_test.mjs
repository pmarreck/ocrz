// Differential WASM test: ocrz_read_line in the zero-import module must return
// exactly what the native CLI prints for the same model and image.
// Usage: node read_line_test.mjs WASM MODEL IMAGE_PGM EXPECTED_TEXT_FILE [LM EXPECTED_LM_TEXT_FILE [PLAIN_PAGE]]
import { readFileSync } from "node:fs";

const [wasmPath, modelPath, imagePath, expectedPath, lmPath, lmExpectedPath, plainPage] = process.argv.slice(2);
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

// Preserve plain-page coverage now that the browser always supplies an LM.
if (plainPage) {
	status = x.ocrz_read_page(handle, pixels, width, height, width, textSlot, lenSlot);
	check("read plain page", status === 0, `status ${status}`);
	if (status === 0) {
		view = new DataView(x.memory.buffer);
		const ptr = view.getUint32(textSlot, true);
		const len = view.getUint32(lenSlot, true);
		const page = new TextDecoder().decode(new Uint8Array(x.memory.buffer, ptr, len));
		check("WASM page equals native page", page.trimEnd() === readFileSync(plainPage, "utf8").trimEnd());
		x.ocrz_text_free(ptr, len);
	}
}

// Word layer: the same read with a language model must equal native --lm.
if (lmPath) {
	const garbage = copyIn(new TextEncoder().encode("not a language model"));
	const lmSlot = x.ocrz_alloc(4);
	check("garbage LM is rejected", x.ocrz_lm_load(garbage, 20, lmSlot) === 6);
	const lmBytes = readFileSync(lmPath);
	const lmPtr = copyIn(lmBytes);
	status = x.ocrz_lm_load(lmPtr, lmBytes.length, lmSlot);
	check("LM load", status === 0, `status ${status}`);
	const lm = new DataView(x.memory.buffer).getUint32(lmSlot, true);
	// The LM copies its bytes: clobber and free the buffer before reading.
	new Uint8Array(x.memory.buffer, lmPtr, lmBytes.length).fill(0);
	x.ocrz_free(lmPtr, lmBytes.length);
	const optionsSize = x.ocrz_read_options_size();
	check("ocrz_read_options is 14 four-byte fields on wasm32", optionsSize === 56, `size ${optionsSize}`);
	const options = x.ocrz_alloc(optionsSize);
	x.ocrz_read_options_default(options);
	view = new DataView(x.memory.buffer);
	check("default beam width", view.getUint32(options + 4, true) === 16);
	check("default lattice beam", view.getFloat32(options + 28, true) === 5);
	check("default line confidence floor", view.getFloat32(options + 52, true) === Math.fround(0.7));
	view.setUint32(options, lm, true);
	status = x.ocrz_read_line_with(handle, pixels, width, height, width, options, textSlot, lenSlot);
	check("read line with LM", status === 0, `status ${status}`);
	view = new DataView(x.memory.buffer);
	const lmTextPtr = view.getUint32(textSlot, true);
	const lmTextLen = view.getUint32(lenSlot, true);
	const lmText = new TextDecoder().decode(new Uint8Array(x.memory.buffer, lmTextPtr, lmTextLen));
	const lmExpected = readFileSync(lmExpectedPath, "utf8").replace(/\n$/, "");
	check("WASM LM text equals native --lm text", lmText === lmExpected, JSON.stringify({ lmText, lmExpected }));
	x.ocrz_text_free(lmTextPtr, lmTextLen);
	view.setUint32(options + 4, 0, true); // beam width 0 is out of range
	check("invalid options rejected", x.ocrz_read_line_with(handle, pixels, width, height, width, options, textSlot, lenSlot) === 1);
	x.ocrz_lm_free(lm);
}
x.ocrz_image_free(imageSlot);
x.ocrz_model_free(handle);

console.log(`wasm read-line: ${failures === 0 ? "passed" : "FAILED"}`);
process.exit(failures ? 1 : 0);
