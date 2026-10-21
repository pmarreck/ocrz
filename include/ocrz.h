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
	OCRZ_ERR_OUT_OF_MEMORY = 3,
	OCRZ_ERR_INVALID_MODEL = 4,
	OCRZ_ERR_INVALID_IMAGE = 5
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

/*
 * The same scores after folding quotation marks on both sides, for answer
 * keys that mix quote styles: ‘ ’ ‚ ‛ ′ become ', “ ” „ ‟ ″ become ".
 * Guillemets are kept. Same buffer contract as above.
 */
ocrz_status ocrz_character_score_folded(const uint8_t *reference, size_t reference_length,
	const uint8_t *hypothesis, size_t hypothesis_length, ocrz_score *out);
ocrz_status ocrz_word_score_folded(const uint8_t *reference, size_t reference_length,
	const uint8_t *hypothesis, size_t hypothesis_length, ocrz_score *out);

/* A loaded recognition model. Opaque; create with ocrz_model_load. */
typedef struct ocrz_model ocrz_model;

/*
 * Load a model from the bytes of an .ocrz file. The bytes are copied, so the
 * buffer may be freed after the call. Free the model with ocrz_model_free.
 */
ocrz_status ocrz_model_load(const uint8_t *bytes, size_t length, ocrz_model **out);
void ocrz_model_free(ocrz_model *model);

/* An 8-bit grayscale image (0 = black), rows of `width` bytes. */
typedef struct {
	uint32_t width;
	uint32_t height;
	uint8_t *pixels;
} ocrz_image;

/* Decode binary PGM or PPM (P5/P6) bytes. Free with ocrz_image_free. */
ocrz_status ocrz_image_decode_pnm(const uint8_t *bytes, size_t length, ocrz_image *out);
void ocrz_image_free(ocrz_image *image);

/*
 * Recognize one text line in a grayscale image of `width` x `height` pixels
 * whose rows start `stride` bytes apart (stride >= width). On success *text
 * receives library-owned UTF-8 (not NUL-terminated) of *text_length bytes;
 * free it with ocrz_text_free.
 */
ocrz_status ocrz_read_line(const ocrz_model *model, const uint8_t *pixels, uint32_t width, uint32_t height,
	size_t stride, uint8_t **text, size_t *text_length);
void ocrz_text_free(uint8_t *text, size_t text_length);

/*
 * Recognize every text line on a page image (same pixel and text conventions as
 * ocrz_read_line). Lines are found by layout analysis and returned in reading
 * order (columns left to right, top to bottom), separated by '\n'.
 */
ocrz_status ocrz_read_page(const ocrz_model *model, const uint8_t *pixels, uint32_t width, uint32_t height,
	size_t stride, uint8_t **text, size_t *text_length);

#ifdef __cplusplus
}
#endif

#endif
