#ifndef OCRZ_H
#define OCRZ_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes returned by every fallible ocrz_* function. */
typedef enum {
	OCRZ_OK = 0,
	OCRZ_ERR_INVALID_ARGUMENT = 1, /* NULL output, or NULL buffer with nonzero length */
	OCRZ_ERR_INVALID_UTF8 = 2,
	OCRZ_ERR_OUT_OF_MEMORY = 3
} ocrz_status;

/* Edit count against a reference. Corpus rate = sum(edits) / sum(reference_length). */
typedef struct {
	uint64_t edits;
	uint64_t reference_length;
} ocrz_score;

/* Library version, a static NUL-terminated string owned by the library. */
const char *ocrz_version(void);

/*
 * Character and word error counts. Inputs are UTF-8 byte buffers given as
 * pointer plus byte length; embedded NUL is ordinary data. A NULL pointer is
 * allowed only with length 0. Buffers are read only during the call.
 * Characters are Unicode scalar values; words are split on ASCII whitespace.
 */
ocrz_status ocrz_character_score(const uint8_t *reference, size_t reference_length,
	const uint8_t *hypothesis, size_t hypothesis_length, ocrz_score *out);
ocrz_status ocrz_word_score(const uint8_t *reference, size_t reference_length,
	const uint8_t *hypothesis, size_t hypothesis_length, ocrz_score *out);

#ifdef __cplusplus
}
#endif

#endif
