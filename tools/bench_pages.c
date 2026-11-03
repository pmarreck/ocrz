/*
 * Developer tool (not shipped): time page reading in one warm process through
 * the C API, the path the ocrz CLI takes. Loads the model (and LM) once, then
 * reads every page --repeat times, so startup and model loading are measured
 * apart from reading. Prints JSON lines on stdout:
 *   {"event":"ready","load_wall_ns":N,"load_cpu_ns":N}
 *   {"repeat":R,"page":"PATH","decode_wall_ns":N,"read_wall_ns":N,"read_cpu_ns":N,"text_bytes":N}
 * Wall time is CLOCK_MONOTONIC; CPU time is CLOCK_PROCESS_CPUTIME_ID, summed
 * over all threads. --text-dir DIR writes each page's text (last repeat) to
 * DIR/<page name without extension>.txt for scoring.
 * --partner FILE (repeatable, up to 8) reads every line with that model too,
 * as `ocrz read-page --partner` does; partners load in the load phase.
 * Usage: ocrz-bench-pages --model FILE [--lm FILE] [--threads N]
 *          [--small-caps keep|lower|tag] [--repeat N] [--text-dir DIR]
 *          [--partner FILE]... PAGE...
 */
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "ocrz.h"

enum { EXIT_RUNTIME = 1, EXIT_USAGE = 2 };

static void usage(void) {
	fputs("usage: ocrz-bench-pages --model FILE [--lm FILE] [--threads N] [--small-caps keep|lower|tag] [--repeat N] [--text-dir DIR] [--partner FILE]... PAGE...\n", stderr);
	exit(EXIT_USAGE);
}

static int64_t now_ns(clockid_t clock) {
	struct timespec t;
	clock_gettime(clock, &t);
	return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

/* Whole file into *data (malloc'd); 0 on success. */
static int read_file(const char *path, uint8_t **data, size_t *length) {
	FILE *f = fopen(path, "rb");
	if (!f) {
		fprintf(stderr, "ocrz-bench-pages: %s: %s\n", path, strerror(errno));
		return -1;
	}
	size_t capacity = 1 << 16, used = 0;
	uint8_t *buffer = malloc(capacity);
	for (;;) {
		if (!buffer) break;
		used += fread(buffer + used, 1, capacity - used, f);
		if (used < capacity) break;
		capacity *= 2;
		uint8_t *grown = realloc(buffer, capacity);
		if (!grown) {
			free(buffer);
			buffer = NULL;
		}
		buffer = grown;
	}
	int failed = ferror(f) || !buffer;
	fclose(f);
	if (failed) {
		fprintf(stderr, "ocrz-bench-pages: %s: read failed\n", path);
		free(buffer);
		return -1;
	}
	*data = buffer;
	*length = used;
	return 0;
}

/* JSON string body for a path (quotes, backslashes and control bytes escaped). */
static void print_json_string(const char *s) {
	putchar('"');
	for (; *s; s++) {
		unsigned char c = (unsigned char)*s;
		if (c == '"' || c == '\\') printf("\\%c", c);
		else if (c < 0x20) printf("\\u%04x", c);
		else putchar(c);
	}
	putchar('"');
}

/* DIR/<base name of page without extension>.txt */
static int write_text(const char *dir, const char *page, const uint8_t *text, size_t length) {
	const char *base = strrchr(page, '/');
	base = base ? base + 1 : page;
	const char *dot = strrchr(base, '.');
	size_t stem = dot ? (size_t)(dot - base) : strlen(base);
	size_t size = strlen(dir) + 1 + stem + 5;
	char *path = malloc(size);
	if (!path) return -1;
	snprintf(path, size, "%s/%.*s.txt", dir, (int)stem, base);
	FILE *f = fopen(path, "wb");
	int failed = !f || fwrite(text, 1, length, f) != length;
	if (f && fclose(f) != 0) failed = 1;
	if (failed) fprintf(stderr, "ocrz-bench-pages: %s: write failed\n", path);
	free(path);
	return failed ? -1 : 0;
}

int main(int argc, char **argv) {
	const char *model_path = NULL, *lm_path = NULL, *text_dir = NULL;
	long threads = -1, repeat = 1, small_caps = -1;
	enum { MAX_PARTNERS = 8 };
	const char *partner_paths[MAX_PARTNERS];
	size_t partner_count = 0;
	int first_page = argc;
	for (int i = 1; i < argc; i++) {
		const char *a = argv[i];
		if (a[0] != '-') {
			first_page = i;
			break;
		}
		if (i + 1 >= argc) usage();
		const char *v = argv[++i];
		char *end = NULL;
		if (!strcmp(a, "--model")) model_path = v;
		else if (!strcmp(a, "--lm")) lm_path = v;
		else if (!strcmp(a, "--text-dir")) text_dir = v;
		else if (!strcmp(a, "--partner")) {
			if (partner_count == MAX_PARTNERS) usage();
			partner_paths[partner_count++] = v;
		}
		else if (!strcmp(a, "--threads")) {
			threads = strtol(v, &end, 10);
			if (*end || threads < 0) usage();
		} else if (!strcmp(a, "--repeat")) {
			repeat = strtol(v, &end, 10);
			if (*end || repeat < 1) usage();
		} else if (!strcmp(a, "--small-caps")) {
			if (!strcmp(v, "keep")) small_caps = OCRZ_SMALL_CAPS_KEEP;
			else if (!strcmp(v, "lower")) small_caps = OCRZ_SMALL_CAPS_LOWER;
			else if (!strcmp(v, "tag")) small_caps = OCRZ_SMALL_CAPS_TAG;
			else usage();
		} else usage();
	}
	if (!model_path || first_page >= argc) usage();
	if (text_dir && mkdir(text_dir, 0777) != 0 && errno != EEXIST) {
		fprintf(stderr, "ocrz-bench-pages: %s: %s\n", text_dir, strerror(errno));
		return EXIT_RUNTIME;
	}

	/* Load phase: file reads and model/LM parsing, up to the ready point. */
	int64_t load_wall = now_ns(CLOCK_MONOTONIC), load_cpu = now_ns(CLOCK_PROCESS_CPUTIME_ID);
	uint8_t *bytes = NULL;
	size_t length = 0;
	ocrz_model *model = NULL;
	ocrz_lm *lm = NULL;
	if (read_file(model_path, &bytes, &length) != 0) return EXIT_RUNTIME;
	ocrz_status status = ocrz_model_load(bytes, length, &model);
	free(bytes);
	if (status != OCRZ_OK) {
		fprintf(stderr, "ocrz-bench-pages: %s: not a model (status %d)\n", model_path, status);
		return EXIT_RUNTIME;
	}
	ocrz_model *partners[MAX_PARTNERS];
	for (size_t p = 0; p < partner_count; p++) {
		if (read_file(partner_paths[p], &bytes, &length) != 0) return EXIT_RUNTIME;
		status = ocrz_model_load(bytes, length, &partners[p]);
		free(bytes);
		if (status != OCRZ_OK) {
			fprintf(stderr, "ocrz-bench-pages: %s: not a model (status %d)\n", partner_paths[p], status);
			return EXIT_RUNTIME;
		}
	}
	if (lm_path) {
		if (read_file(lm_path, &bytes, &length) != 0) return EXIT_RUNTIME;
		status = ocrz_lm_load(bytes, length, &lm);
		free(bytes);
		if (status != OCRZ_OK) {
			fprintf(stderr, "ocrz-bench-pages: %s: not a language model (status %d)\n", lm_path, status);
			return EXIT_RUNTIME;
		}
	}
	ocrz_read_options options;
	ocrz_read_options_default(&options);
	options.lm = lm;
	if (threads >= 0) options.threads = (uint32_t)threads;
	if (small_caps >= 0) options.small_caps = (uint32_t)small_caps;
	options.partners = (const ocrz_model *const *)partners;
	options.partner_count = partner_count;
	printf("{\"event\":\"ready\",\"load_wall_ns\":%lld,\"load_cpu_ns\":%lld}\n",
		(long long)(now_ns(CLOCK_MONOTONIC) - load_wall), (long long)(now_ns(CLOCK_PROCESS_CPUTIME_ID) - load_cpu));
	fflush(stdout);

	int exit_code = 0;
	for (long r = 0; r < repeat && exit_code == 0; r++) {
		for (int i = first_page; i < argc; i++) {
			const char *page = argv[i];
			int64_t decode_start = now_ns(CLOCK_MONOTONIC);
			ocrz_image image = {0};
			if (read_file(page, &bytes, &length) != 0) {
				exit_code = EXIT_RUNTIME;
				break;
			}
			status = ocrz_image_decode_pnm(bytes, length, &image);
			free(bytes);
			if (status != OCRZ_OK) {
				fprintf(stderr, "ocrz-bench-pages: %s: not a PGM/PPM image (status %d)\n", page, status);
				exit_code = EXIT_RUNTIME;
				break;
			}
			int64_t read_wall = now_ns(CLOCK_MONOTONIC), read_cpu = now_ns(CLOCK_PROCESS_CPUTIME_ID);
			uint8_t *text = NULL;
			size_t text_length = 0;
			status = ocrz_read_page_with(model, image.pixels, image.width, image.height, image.width, &options, &text, &text_length);
			int64_t done_wall = now_ns(CLOCK_MONOTONIC), done_cpu = now_ns(CLOCK_PROCESS_CPUTIME_ID);
			ocrz_image_free(&image);
			if (status != OCRZ_OK) {
				fprintf(stderr, "ocrz-bench-pages: %s: reading failed (status %d)\n", page, status);
				exit_code = EXIT_RUNTIME;
				break;
			}
			printf("{\"repeat\":%ld,\"page\":", r);
			print_json_string(page);
			printf(",\"decode_wall_ns\":%lld,\"read_wall_ns\":%lld,\"read_cpu_ns\":%lld,\"text_bytes\":%zu}\n",
				(long long)(read_wall - decode_start), (long long)(done_wall - read_wall), (long long)(done_cpu - read_cpu), text_length);
			if (text_dir && r == repeat - 1 && write_text(text_dir, page, text, text_length) != 0) exit_code = EXIT_RUNTIME;
			ocrz_text_free(text, text_length);
			if (exit_code) break;
		}
	}
	if (lm) ocrz_lm_free(lm);
	for (size_t p = 0; p < partner_count; p++) ocrz_model_free(partners[p]);
	ocrz_model_free(model);
	return exit_code;
}
