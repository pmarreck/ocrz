/* ocrz command-line interface. Performs all I/O and calls the core only
 * through include/ocrz.h, so the C ABI is exercised by a real consumer. */
#include <errno.h>
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "ocrz.h"

#if defined(__APPLE__)
#define OCRZ_OS "macos"
#elif defined(_WIN32)
#define OCRZ_OS "windows"
#elif defined(__linux__)
#define OCRZ_OS "linux"
#else
#define OCRZ_OS "unknown"
#endif

#if defined(__x86_64__) || defined(_M_X64)
#define OCRZ_ARCH "x86_64"
#elif defined(__aarch64__) || defined(_M_ARM64)
#define OCRZ_ARCH "aarch64"
#else
#define OCRZ_ARCH "unknown"
#endif

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

enum { EXIT_RUNTIME = 1, EXIT_USAGE = 2 };

static const char USAGE[] =
	"Usage: ocrz [options] <command> [arguments]\n"
	"\n"
	"Optical character recognition engine (in development).\n"
	"\n"
	"Commands:\n"
	"  score REFERENCE HYPOTHESIS   Character and word error counts of HYPOTHESIS\n"
	"                               against REFERENCE (UTF-8 text files; - or\n"
	"                               @stdin reads one of them from stdin)\n"
	"  read-line IMAGE              Recognize one text line in a PGM/PPM image\n"
	"                               (- or @stdin reads it from stdin); needs --model\n"
	"  read-page IMAGE              Find and recognize every text line on a page,\n"
	"                               one output line each, in reading order; needs --model\n"
	"  read-settings                The reading settings the options give, defaults\n"
	"                               filled in, as one JSON object (version, model,\n"
	"                               partners, lm and every read option), without\n"
	"                               reading: a record of what a run reads with\n"
	"\n"
	"Options:\n"
	"  --model FILE Recognition model (.ocrz) for read-line and read-page\n"
	"  --partner FILE  Another model of --model's architecture that read-page\n"
	"               reads every line with too, averaging the two models' per-frame\n"
	"               probabilities (an ensemble; repeatable, up to 8; each costs its\n"
	"               own recognition time)\n"
	"  --no-partners  Drop the --partner models given before it (default: none)\n"
	"  --lm FILE    Language model file for read-line and read-page: decode\n"
	"               with a character n-gram model and lexicon (word layer)\n"
	"               instead of the best path\n"
	"  --no-lm      Decode by best path, without a language model (default)\n"
	"  --lm-weight W  Weight of the language model's score with --lm (default 0.12)\n"
	"  --lm-bonus B   Per-character insertion bonus with --lm (default 0.25)\n"
	"  --lattice-beam N  Characters kept in the lattice with --lm: those within\n"
	"               N nats of each frame's best (default 5; 0 or more)\n"
	"  --min-confidence C  read-page drops lines read less confidently than C\n"
	"               (the mean probability of the most likely character over\n"
	"               the line; default 0.7, 0 keeps every line; 0 to 1)\n"
	"  --threads N  Threads reading a page with read-page (default 0: one per\n"
	"               CPU core, at most 16; the text is the same for any count)\n"
	"  --small-caps MODE  Small capitals in read-line and read-page: keep\n"
	"               (as read, in capitals; default), lower (\"Charles Booth\", as\n"
	"               answer keys often transcribe them) or tag (\"<sc>Charles\n"
	"               Booth</sc>\", with & < > escaped as &amp; &lt; &gt;)\n"
	"  --long-s MODE  Long s (ſ) in read-line and read-page: keep (as printed;\n"
	"               default) or fold (written as s)\n"
	"  --json       Machine-readable output (score)\n"
	"  --no-json    Human-readable output (default)\n"
	"  --fold-quotes     Score typographic and straight quotation marks as\n"
	"                    equal (score; for answer keys that mix them)\n"
	"  --no-fold-quotes  Score quotation marks as printed (default)\n"
	"  --wildcard C  Score as the ISRI/UNLV accuracy tool: each C in REFERENCE\n"
	"               (UNLV ground truth uses ~) matches any one character or\n"
	"               none and is not counted (score; character counts only)\n"
	"  --no-wildcard  Every reference character counts (default)\n"
	"  -h, --help   Show this help\n"
	"  --about      Print a one-line description, version and platform\n"
	"  --           Treat every later argument as a path\n";

typedef struct {
	unsigned char *data;
	size_t length;
} buffer;

static int is_flag(const char *arg, const char *unix_form, const char *windows_form) {
	return strcmp(arg, unix_form) == 0 || (windows_form && strcmp(arg, windows_form) == 0);
}

static int is_stdin_path(const char *path) {
	return strcmp(path, "-") == 0 || strcmp(path, "@stdin") == 0;
}

/* Read an entire stream into a heap buffer; returns 0 on success. */
static int read_stream(FILE *stream, buffer *out) {
	size_t capacity = 4096, length = 0;
	unsigned char *data = malloc(capacity);
	if (!data) return -1;
	for (;;) {
		if (length == capacity) {
			unsigned char *grown = realloc(data, capacity * 2);
			if (!grown) { free(data); return -1; }
			data = grown;
			capacity *= 2;
		}
		size_t n = fread(data + length, 1, capacity - length, stream);
		length += n;
		if (n == 0) break;
	}
	if (ferror(stream)) { free(data); return -1; }
	out->data = data;
	out->length = length;
	return 0;
}

static int read_input(const char *path, buffer *out) {
	if (is_stdin_path(path)) {
#ifdef _WIN32
		_setmode(_fileno(stdin), _O_BINARY);
#endif
		if (read_stream(stdin, out) != 0) {
			fprintf(stderr, "ocrz: cannot read stdin\n");
			return -1;
		}
		return 0;
	}
	FILE *f = fopen(path, "rb");
	if (!f) {
		fprintf(stderr, "ocrz: cannot open %s: %s\n", path, strerror(errno));
		return -1;
	}
	int rc = read_stream(f, out);
	fclose(f);
	if (rc != 0) fprintf(stderr, "ocrz: cannot read %s\n", path);
	return rc;
}

static const char *status_message(ocrz_status status) {
	switch (status) {
	case OCRZ_OK: return "ok";
	case OCRZ_ERR_INVALID_ARGUMENT: return "invalid argument";
	case OCRZ_ERR_INVALID_UTF8: return "invalid UTF-8 in input";
	case OCRZ_ERR_OUT_OF_MEMORY: return "out of memory";
	case OCRZ_ERR_INVALID_MODEL: return "invalid model";
	case OCRZ_ERR_INVALID_IMAGE: return "invalid image";
	case OCRZ_ERR_INVALID_LM: return "invalid language model";
	}
	return "unknown error";
}

static void print_rate_json(const ocrz_score *s) {
	if (s->reference_length == 0) {
		fputs("null", stdout);
	} else {
		printf("%.6g", (double)s->edits / (double)s->reference_length);
	}
}

static void print_score_json(const char *name, const ocrz_score *s) {
	printf("\"%s\":{\"edits\":%llu,\"reference_length\":%llu,\"rate\":", name,
		(unsigned long long)s->edits, (unsigned long long)s->reference_length);
	print_rate_json(s);
	putchar('}');
}

static void print_score_human(const char *name, const ocrz_score *s) {
	printf("%s: %llu/%llu edits", name, (unsigned long long)s->edits, (unsigned long long)s->reference_length);
	if (s->reference_length == 0) {
		puts(" (no reference text)");
	} else {
		printf(" (%.2f%%)\n", 100.0 * (double)s->edits / (double)s->reference_length);
	}
}

/* A text file's final line terminator (LF or CRLF) ends the text and is not
 * part of it, so "abc" and "abc\n" score as equal. */
static void drop_final_line_end(buffer *b) {
	if (b->length > 0 && b->data[b->length - 1] == '\n') {
		b->length--;
		if (b->length > 0 && b->data[b->length - 1] == '\r') b->length--;
	}
}

/* The single Unicode scalar value `text` encodes in UTF-8, or -1 when it is
 * empty, malformed (overlong, surrogate, out of range) or longer than one. */
static long single_scalar(const char *text) {
	const unsigned char *p = (const unsigned char *)text;
	int length = p[0] < 0x80 ? 1 : (p[0] & 0xE0) == 0xC0 ? 2 : (p[0] & 0xF0) == 0xE0 ? 3 : (p[0] & 0xF8) == 0xF0 ? 4 : 0;
	if (p[0] == 0 || length == 0) return -1;
	long value = length == 1 ? p[0] : p[0] & (0x7F >> length);
	for (int k = 1; k < length; k++) {
		if ((p[k] & 0xC0) != 0x80) return -1;
		value = (value << 6) | (p[k] & 0x3F);
	}
	static const long minimum[] = { 0, 0, 0x80, 0x800, 0x10000 };
	if (p[length] != 0 || value < minimum[length] || value > 0x10FFFF || (value >= 0xD800 && value <= 0xDFFF)) return -1;
	return value;
}

/* wildcard < 0: no wildcard. */
static int command_score(const char *reference_path, const char *hypothesis_path, int json, int fold_quotes, long wildcard) {
	if (is_stdin_path(reference_path) && is_stdin_path(hypothesis_path)) {
		fprintf(stderr, "ocrz: score: only one of REFERENCE and HYPOTHESIS can be stdin\n");
		return EXIT_USAGE;
	}
	buffer reference = {0}, hypothesis = {0};
	int exit_code = EXIT_RUNTIME;
	if (read_input(reference_path, &reference) != 0) goto done;
	if (read_input(hypothesis_path, &hypothesis) != 0) goto done;
	drop_final_line_end(&reference);
	drop_final_line_end(&hypothesis);

	ocrz_score characters, words;
	ocrz_status (*character_score)(const uint8_t *, size_t, const uint8_t *, size_t, ocrz_score *) = fold_quotes ? ocrz_character_score_folded : ocrz_character_score;
	ocrz_status (*word_score)(const uint8_t *, size_t, const uint8_t *, size_t, ocrz_score *) = fold_quotes ? ocrz_word_score_folded : ocrz_word_score;
	ocrz_status status = wildcard >= 0
		? ocrz_character_score_wildcard(reference.data, reference.length, hypothesis.data, hypothesis.length, (uint32_t)wildcard, &characters)
		: character_score(reference.data, reference.length, hypothesis.data, hypothesis.length, &characters);
	if (status == OCRZ_OK) status = word_score(reference.data, reference.length, hypothesis.data, hypothesis.length, &words);
	if (status != OCRZ_OK) {
		fprintf(stderr, "ocrz: score: %s\n", status_message(status));
		goto done;
	}
	if (json) {
		putchar('{');
		print_score_json("characters", &characters);
		putchar(',');
		print_score_json("words", &words);
		puts("}");
	} else {
		print_score_human("characters", &characters);
		print_score_human("words", &words);
	}
	exit_code = 0;
done:
	free(reference.data);
	free(hypothesis.data);
	return exit_code;
}

/* Read a line or a page; with lm_path, decode through the word layer
 * (language model loaded from that file, default decoding options). */
/* Settings given on the command line; NAN (threads: -1) keeps the default. */
typedef struct {
	float lm_weight;
	float insertion_bonus;
	float lattice_beam;
	long threads; /* -1: the library default (one per CPU core) */
	long small_caps; /* -1: the library default (OCRZ_SMALL_CAPS_KEEP) */
	long long_s; /* -1: the library default (OCRZ_LONG_S_KEEP) */
	float min_confidence; /* NAN: the library default (0.7) */
} decode_overrides;

/* Most --partner models read-page takes. */
#define MAX_PARTNERS 8

/* The read options the command line gives: the library defaults with each
 * override applied. read-page and read-settings both use this, so the
 * settings read-settings reports are the ones a read uses. */
static void read_options_from(decode_overrides overrides, ocrz_read_options *options) {
	ocrz_read_options_default(options);
	if (!isnan(overrides.lm_weight)) options->lm_weight = overrides.lm_weight;
	if (!isnan(overrides.insertion_bonus)) options->insertion_bonus = overrides.insertion_bonus;
	if (!isnan(overrides.lattice_beam)) options->lattice_beam = overrides.lattice_beam;
	if (overrides.threads >= 0) options->threads = (uint32_t)overrides.threads;
	if (overrides.small_caps >= 0) options->small_caps = (uint32_t)overrides.small_caps;
	if (overrides.long_s >= 0) options->long_s = (uint32_t)overrides.long_s;
	if (!isnan(overrides.min_confidence)) options->min_line_confidence = overrides.min_confidence;
}

/* A JSON string: quote, backslash and control bytes escaped, other bytes as given. */
static void put_json_string(const char *s) {
	if (!s) { fputs("null", stdout); return; }
	putchar('"');
	for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
		if (*p == '"' || *p == '\\') printf("\\%c", *p);
		else if (*p < 0x20) printf("\\u%04x", *p);
		else putchar(*p);
	}
	putchar('"');
}

/* The shortest decimal that reads back as exactly this float (JSON null if not finite). */
static void put_json_float(float v) {
	if (!isfinite(v)) { fputs("null", stdout); return; }
	char text[32];
	for (int digits = 1; digits <= 9; digits++) {
		snprintf(text, sizeof text, "%.*g", digits, (double)v);
		if (strtof(text, NULL) == v) break;
	}
	fputs(text, stdout);
}

static int command_settings(const char *model_path, const char *const *partner_paths, int partner_count, const char *lm_path, decode_overrides overrides) {
	ocrz_read_options o;
	read_options_from(overrides, &o);
	fputs("{\"version\":", stdout);
	put_json_string(ocrz_version());
	fputs(",\"model\":", stdout);
	put_json_string(model_path);
	fputs(",\"partners\":[", stdout);
	for (int k = 0; k < partner_count; k++) {
		if (k) putchar(',');
		put_json_string(partner_paths[k]);
	}
	fputs("],\"lm\":", stdout);
	put_json_string(lm_path);
	printf(",\"settings\":{\"beam_width\":%u,\"lm_weight\":", (unsigned)o.beam_width);
	put_json_float(o.lm_weight);
	fputs(",\"insertion_bonus\":", stdout);
	put_json_float(o.insertion_bonus);
	fputs(",\"word_bonus\":", stdout);
	put_json_float(o.word_bonus);
	fputs(",\"unknown_penalty\":", stdout);
	put_json_float(o.unknown_penalty);
	printf(",\"min_word_length\":%u,\"lattice_beam\":", (unsigned)o.min_word_length);
	put_json_float(o.lattice_beam);
	printf(",\"threads\":%u,\"small_caps\":%u,\"long_s\":%u,\"min_line_confidence\":",
		(unsigned)o.threads, (unsigned)o.small_caps, (unsigned)o.long_s);
	put_json_float(o.min_line_confidence);
	fputs("}}\n", stdout);
	return fflush(stdout) == 0 && !ferror(stdout) ? 0 : EXIT_RUNTIME;
}

static int command_read(const char *model_path, const char *const *partner_paths, int partner_count, const char *lm_path, decode_overrides overrides, const char *image_path, int whole_page) {
	buffer model_bytes = {0}, image_bytes = {0}, lm_bytes = {0};
	buffer partner_bytes[MAX_PARTNERS] = {{0}};
	ocrz_model *partners[MAX_PARTNERS] = {0};
	ocrz_model *model = NULL;
	ocrz_lm *lm = NULL;
	ocrz_image image = {0};
	uint8_t *text = NULL;
	size_t text_length = 0;
	int exit_code = EXIT_RUNTIME;
	if (read_input(model_path, &model_bytes) != 0) goto done;
	if (lm_path && read_input(lm_path, &lm_bytes) != 0) goto done;
	if (read_input(image_path, &image_bytes) != 0) goto done;
	ocrz_status status = ocrz_model_load(model_bytes.data, model_bytes.length, &model);
	if (status != OCRZ_OK) {
		fprintf(stderr, "ocrz: %s: %s\n", model_path, status_message(status));
		goto done;
	}
	for (int k = 0; k < partner_count; k++) {
		if (read_input(partner_paths[k], &partner_bytes[k]) != 0) goto done;
		status = ocrz_model_load(partner_bytes[k].data, partner_bytes[k].length, &partners[k]);
		if (status != OCRZ_OK) {
			fprintf(stderr, "ocrz: %s: %s\n", partner_paths[k], status_message(status));
			goto done;
		}
	}
	if (lm_path) {
		status = ocrz_lm_load(lm_bytes.data, lm_bytes.length, &lm);
		if (status != OCRZ_OK) {
			fprintf(stderr, "ocrz: %s: %s\n", lm_path, status_message(status));
			goto done;
		}
	}
	status = ocrz_image_decode_pnm(image_bytes.data, image_bytes.length, &image);
	if (status != OCRZ_OK) {
		fprintf(stderr, "ocrz: %s: %s\n", image_path, status_message(status));
		goto done;
	}
	ocrz_read_options options;
	read_options_from(overrides, &options);
	options.lm = lm;
	options.partners = (const ocrz_model *const *)partners;
	options.partner_count = (size_t)partner_count;
	status = whole_page
		? ocrz_read_page_with(model, image.pixels, image.width, image.height, image.width, &options, &text, &text_length)
		: ocrz_read_line_with(model, image.pixels, image.width, image.height, image.width, &options, &text, &text_length);
	if (status != OCRZ_OK) {
		fprintf(stderr, "ocrz: %s: %s\n", whole_page ? "read-page" : "read-line", status_message(status));
		goto done;
	}
	fwrite(text, 1, text_length, stdout);
	putchar('\n');
	exit_code = 0;
done:
	ocrz_text_free(text, text_length);
	ocrz_image_free(&image);
	ocrz_model_free(model);
	for (int k = 0; k < partner_count; k++) {
		ocrz_model_free(partners[k]);
		free(partner_bytes[k].data);
	}
	ocrz_lm_free(lm);
	free(model_bytes.data);
	free(lm_bytes.data);
	free(image_bytes.data);
	return exit_code;
}

int main(int argc, char **argv) {
#ifdef OCRZ_DEBUG_BUILD
	if (!getenv("MUTE_DEBUG_STATUS")) fputs("\033[33mDEBUG BUILD!\033[0m\n", stderr);
#endif
	if (argc < 2) {
		fputs(USAGE, stderr);
		return EXIT_USAGE;
	}
	enum { ACTION_NONE, ACTION_HELP, ACTION_ABOUT } action = ACTION_NONE;
	int json = 0, fold_quotes = 0, only_positionals = 0;
	long wildcard = -1;
	const char *model_path = NULL;
	const char *partner_paths[MAX_PARTNERS];
	int partner_count = 0;
	const char *lm_path = NULL;
	decode_overrides overrides = { NAN, NAN, NAN, -1, -1, -1, NAN };
	const char *positionals[3];
	int positional_count = 0;
	for (int i = 1; i < argc; i++) {
		const char *arg = argv[i];
		int is_option = !only_positionals && arg[0] == '-' && arg[1] != '\0';
		if (!only_positionals && strcmp(arg, "--") == 0) {
			only_positionals = 1;
		} else if (is_option && (is_flag(arg, "-h", NULL) || is_flag(arg, "--help", NULL))) {
			action = ACTION_HELP;
		} else if (!only_positionals && (is_flag(arg, "/?", "/help"))) {
			action = ACTION_HELP;
		} else if (!only_positionals && is_flag(arg, "--about", "/about")) {
			action = ACTION_ABOUT;
		} else if (!only_positionals && is_flag(arg, "--json", "/json")) {
			json = 1;
		} else if (!only_positionals && is_flag(arg, "--no-json", "/no-json")) {
			json = 0;
		} else if (!only_positionals && is_flag(arg, "--fold-quotes", "/fold-quotes")) {
			fold_quotes = 1;
		} else if (!only_positionals && is_flag(arg, "--no-fold-quotes", "/no-fold-quotes")) {
			fold_quotes = 0;
		} else if (!only_positionals && is_flag(arg, "--wildcard", "/wildcard")) {
			wildcard = i + 1 < argc ? single_scalar(argv[i + 1]) : -1;
			if (wildcard < 0) {
				fprintf(stderr, "ocrz: --wildcard needs one character\n");
				return EXIT_USAGE;
			}
			i++;
		} else if (!only_positionals && is_flag(arg, "--no-wildcard", "/no-wildcard")) {
			wildcard = -1;
		} else if (!only_positionals && is_flag(arg, "--model", "/model")) {
			if (i + 1 >= argc) {
				fprintf(stderr, "ocrz: --model needs a file path\n");
				return EXIT_USAGE;
			}
			model_path = argv[++i];
		} else if (!only_positionals && is_flag(arg, "--partner", "/partner")) {
			if (i + 1 >= argc) {
				fprintf(stderr, "ocrz: --partner needs a file path\n");
				return EXIT_USAGE;
			}
			if (partner_count == MAX_PARTNERS) {
				fprintf(stderr, "ocrz: at most %d --partner models\n", MAX_PARTNERS);
				return EXIT_USAGE;
			}
			partner_paths[partner_count++] = argv[++i];
		} else if (!only_positionals && is_flag(arg, "--no-partners", "/no-partners")) {
			partner_count = 0;
		} else if (!only_positionals && is_flag(arg, "--lm", "/lm")) {
			if (i + 1 >= argc) {
				fprintf(stderr, "ocrz: --lm needs a file path\n");
				return EXIT_USAGE;
			}
			lm_path = argv[++i];
		} else if (!only_positionals && (is_flag(arg, "--lm-weight", "/lm-weight") || is_flag(arg, "--lm-bonus", "/lm-bonus"))) {
			int is_weight = is_flag(arg, "--lm-weight", "/lm-weight");
			const char *name = is_weight ? "--lm-weight" : "--lm-bonus";
			char *end = NULL;
			float value = i + 1 < argc ? strtof(argv[i + 1], &end) : NAN;
			if (i + 1 >= argc || end == argv[i + 1] || *end != '\0' || !isfinite(value)) {
				fprintf(stderr, "ocrz: %s needs a number\n", name);
				return EXIT_USAGE;
			}
			i++;
			if (is_weight) overrides.lm_weight = value; else overrides.insertion_bonus = value;
		} else if (!only_positionals && is_flag(arg, "--lattice-beam", "/lattice-beam")) {
			char *end = NULL;
			float value = i + 1 < argc ? strtof(argv[i + 1], &end) : NAN;
			if (i + 1 >= argc || end == argv[i + 1] || *end != '\0' || !isfinite(value) || value < 0) {
				fprintf(stderr, "ocrz: --lattice-beam needs a number of nats, 0 or more\n");
				return EXIT_USAGE;
			}
			i++;
			overrides.lattice_beam = value;
		} else if (!only_positionals && is_flag(arg, "--min-confidence", "/min-confidence")) {
			char *end = NULL;
			float value = i + 1 < argc ? strtof(argv[i + 1], &end) : NAN;
			if (i + 1 >= argc || end == argv[i + 1] || *end != '\0' || !(value >= 0 && value <= 1)) {
				fprintf(stderr, "ocrz: --min-confidence needs a number from 0 to 1\n");
				return EXIT_USAGE;
			}
			i++;
			overrides.min_confidence = value;
		} else if (!only_positionals && is_flag(arg, "--threads", "/threads")) {
			char *end = NULL;
			long value = -1;
			if (i + 1 < argc && argv[i + 1][0] >= '0' && argv[i + 1][0] <= '9') value = strtol(argv[i + 1], &end, 10);
			if (value < 0 || *end != '\0' || value > 4096) {
				fprintf(stderr, "ocrz: --threads needs a whole number (0 to 4096)\n");
				return EXIT_USAGE;
			}
			i++;
			overrides.threads = value;
		} else if (!only_positionals && is_flag(arg, "--long-s", "/long-s")) {
			const char *mode = i + 1 < argc ? argv[i + 1] : "";
			if (strcmp(mode, "keep") == 0) overrides.long_s = OCRZ_LONG_S_KEEP;
			else if (strcmp(mode, "fold") == 0) overrides.long_s = OCRZ_LONG_S_FOLD;
			else {
				fprintf(stderr, "ocrz: --long-s needs keep or fold\n");
				return EXIT_USAGE;
			}
			i++;
		} else if (!only_positionals && is_flag(arg, "--small-caps", "/small-caps")) {
			const char *mode = i + 1 < argc ? argv[i + 1] : "";
			if (strcmp(mode, "keep") == 0) overrides.small_caps = OCRZ_SMALL_CAPS_KEEP;
			else if (strcmp(mode, "lower") == 0) overrides.small_caps = OCRZ_SMALL_CAPS_LOWER;
			else if (strcmp(mode, "tag") == 0) overrides.small_caps = OCRZ_SMALL_CAPS_TAG;
			else {
				fprintf(stderr, "ocrz: --small-caps needs keep, lower or tag\n");
				return EXIT_USAGE;
			}
			i++;
		} else if (!only_positionals && is_flag(arg, "--no-lm", "/no-lm")) {
			lm_path = NULL;
		} else if (is_option) {
			fprintf(stderr, "ocrz: unknown argument: %s\n", arg);
			return EXIT_USAGE;
		} else {
			if (positional_count == 3) {
				fprintf(stderr, "ocrz: too many arguments\n");
				return EXIT_USAGE;
			}
			positionals[positional_count++] = arg;
		}
	}
	if (action == ACTION_HELP) {
		fputs(USAGE, stdout);
		return 0;
	}
	if (action == ACTION_ABOUT) {
		printf("ocrz %s optical character recognition engine (" OCRZ_OS " " OCRZ_ARCH ")\n", ocrz_version());
		return 0;
	}
	if (positional_count == 0) {
		fputs(USAGE, stderr);
		return EXIT_USAGE;
	}
	if (strcmp(positionals[0], "score") == 0) {
		if (positional_count != 3) {
			fprintf(stderr, "ocrz: score needs REFERENCE and HYPOTHESIS\n");
			return EXIT_USAGE;
		}
		if (wildcard >= 0 && fold_quotes) {
			fprintf(stderr, "ocrz: score: --wildcard and --fold-quotes cannot be combined\n");
			return EXIT_USAGE;
		}
		return command_score(positionals[1], positionals[2], json, fold_quotes, wildcard);
	}
	if (strcmp(positionals[0], "read-settings") == 0) {
		if (positional_count != 1) {
			fprintf(stderr, "ocrz: read-settings takes no arguments\n");
			return EXIT_USAGE;
		}
		return command_settings(model_path, partner_paths, partner_count, lm_path, overrides);
	}
	int is_line = strcmp(positionals[0], "read-line") == 0;
	if (is_line || strcmp(positionals[0], "read-page") == 0) {
		if (positional_count != 2) {
			fprintf(stderr, "ocrz: %s needs one IMAGE\n", positionals[0]);
			return EXIT_USAGE;
		}
		if (!model_path) {
			fprintf(stderr, "ocrz: %s needs --model FILE\n", positionals[0]);
			return EXIT_USAGE;
		}
		if (is_line && partner_count > 0) {
			fprintf(stderr, "ocrz: --partner applies to read-page only\n");
			return EXIT_USAGE;
		}
		return command_read(model_path, partner_paths, partner_count, lm_path, overrides, positionals[1], !is_line);
	}
	fprintf(stderr, "ocrz: unknown command: %s\n", positionals[0]);
	return EXIT_USAGE;
}
