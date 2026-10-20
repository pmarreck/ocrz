/* ocrz command-line interface. Performs all I/O and calls the core only
 * through include/ocrz.h, so the C ABI is exercised by a real consumer. */
#include <stdio.h>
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

enum { EXIT_USAGE = 2 };

static const char USAGE[] =
	"Usage: ocrz [options]\n"
	"\n"
	"Optical character recognition engine (in development).\n"
	"\n"
	"Options:\n"
	"  -h, --help   Show this help\n"
	"  --about      Print a one-line description, version and platform\n";

static int is_flag(const char *arg, const char *unix_form, const char *windows_form) {
	return strcmp(arg, unix_form) == 0 || (windows_form && strcmp(arg, windows_form) == 0);
}

int main(int argc, char **argv) {
#ifdef OCRZ_DEBUG_BUILD
	if (!getenv("MUTE_DEBUG_STATUS")) fputs("\033[33mDEBUG BUILD!\033[0m\n", stderr);
#endif
	if (argc < 2) {
		fputs(USAGE, stderr);
		return EXIT_USAGE;
	}
	const char *action = NULL;
	for (int i = 1; i < argc; i++) {
		const char *arg = argv[i];
		if (is_flag(arg, "-h", "/?") || is_flag(arg, "--help", "/help")) {
			action = "help";
		} else if (is_flag(arg, "--about", "/about")) {
			action = "about";
		} else {
			fprintf(stderr, "ocrz: unknown argument: %s\n", arg);
			return EXIT_USAGE;
		}
	}
	if (strcmp(action, "help") == 0) {
		fputs(USAGE, stdout);
	} else {
		printf("ocrz %s optical character recognition engine (" OCRZ_OS " " OCRZ_ARCH ")\n", ocrz_version());
	}
	return 0;
}
