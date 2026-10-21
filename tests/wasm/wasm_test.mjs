// WASM contract test: loads zig-out/wasm/ocrz.wasm with no imports and scores
// text through its exported allocator and linear memory.
import { readFileSync } from "node:fs";

const path = process.argv[2];
let passes = 0;
let failures = 0;
const check = (name, ok, detail = "") => {
	if (ok) passes++;
	else { failures++; console.error(`FAIL: ${name} ${detail}`); }
};

const { instance, module } = await WebAssembly.instantiate(readFileSync(path), {});
check("module needs no imports", WebAssembly.Module.imports(module).length === 0,
	JSON.stringify(WebAssembly.Module.imports(module)));
const x = instance.exports;
const encoder = new TextEncoder();

function put(text) {
	const bytes = encoder.encode(text);
	const ptr = bytes.length ? x.ocrz_alloc(bytes.length) : 0;
	if (bytes.length) new Uint8Array(x.memory.buffer, ptr, bytes.length).set(bytes);
	return [ptr, bytes.length];
}

function score(fn, ref, hyp) {
	const [rp, rl] = put(ref);
	const [hp, hl] = put(hyp);
	const out = x.ocrz_alloc(16);
	const status = fn(rp, rl, hp, hl, out);
	const view = new DataView(x.memory.buffer, out, 16);
	const result = { status, edits: Number(view.getBigUint64(0, true)), reference_length: Number(view.getBigUint64(8, true)) };
	x.ocrz_free(out, 16);
	if (rl) x.ocrz_free(rp, rl);
	if (hl) x.ocrz_free(hp, hl);
	return result;
}

const version = (() => {
	const p = x.ocrz_version();
	const mem = new Uint8Array(x.memory.buffer);
	let end = p;
	while (mem[end] !== 0) end++;
	return new TextDecoder().decode(mem.subarray(p, end));
})();
check("version is semver", /^\d+\.\d+\.\d+$/.test(version), version);

let r = score(x.ocrz_character_score, "café", "cafe");
check("character score", r.status === 0 && r.edits === 1 && r.reference_length === 4, JSON.stringify(r));
r = score(x.ocrz_word_score, "the quick fox", "the quack fox");
check("word score", r.status === 0 && r.edits === 1 && r.reference_length === 3, JSON.stringify(r));
r = score(x.ocrz_character_score, "", "");
check("empty inputs", r.status === 0 && r.edits === 0 && r.reference_length === 0, JSON.stringify(r));

const [bp, bl] = (() => { const p = x.ocrz_alloc(1); new Uint8Array(x.memory.buffer, p, 1)[0] = 0xff; return [p, 1]; })();
const out = x.ocrz_alloc(16);
check("invalid UTF-8 status", x.ocrz_character_score(bp, bl, 0, 0, out) === 2);

console.log(`wasm: ${passes} passed, ${failures} failed`);
process.exit(failures ? 1 : 0);
