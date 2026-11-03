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
	OCRZ_ERR_INVALID_IMAGE = 5,
	OCRZ_ERR_INVALID_LM = 6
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

/*
 * Character errors as the ISRI/UNLV accuracy tool scores its ground truth:
 * each `wildcard` code point in the reference (the toolkit uses '~' for an
 * unreadable character) matches any one hypothesis character or none at no
 * cost and is not counted in reference_length. A wildcard in the hypothesis
 * is an ordinary character. `wildcard` must be a Unicode scalar value, else
 * OCRZ_ERR_INVALID_ARGUMENT. Same buffer contract as above.
 */
ocrz_status ocrz_character_score_wildcard(const uint8_t *reference, size_t reference_length,
	const uint8_t *hypothesis, size_t hypothesis_length, uint32_t wildcard, ocrz_score *out);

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

/*
 * A loaded language model for the word layer (character n-gram model plus
 * lexicon, a compact LM file as written by the ocrz-lm-build or ocrz-lm-eval
 * developer tools). Opaque; create with ocrz_lm_load.
 */
typedef struct ocrz_lm ocrz_lm;

/*
 * Load a language model from the bytes of an LM file. The bytes are copied
 * and every structural invariant is checked, so the buffer may be freed after
 * the call and any model that loads is safe to query. A file that is
 * malformed, truncated, of another version or built for a different alphabet
 * gives OCRZ_ERR_INVALID_LM. A NULL pointer is allowed only with length 0.
 * Free with ocrz_lm_free. A loaded model is read-only: one ocrz_lm may serve
 * concurrent reads from several threads.
 */
ocrz_status ocrz_lm_load(const uint8_t *bytes, size_t length, ocrz_lm **out);
void ocrz_lm_free(ocrz_lm *lm);

/*
 * Decoding options for ocrz_read_line_with and ocrz_read_page_with. Fill with
 * ocrz_read_options_default, then change fields. With lm NULL the line is read
 * by best path and the other decoding fields are ignored. With an lm, the recognizer's
 * output becomes a pruned character lattice that a beam search decodes,
 * scoring each reading as
 *   log P(recognizer) + lm_weight * log P(lm) + insertion_bonus * characters
 *   + word_bonus * letters of known words - unknown_penalty * letters of
 *   unknown words (words shorter than min_word_length score nothing).
 * The defaults are the best settings measured on the BnL validation lines.
 * The struct and the lm must stay valid for the duration of the call only.
 */
typedef struct {
	const ocrz_lm *lm;        /* default NULL (no word layer) */
	uint32_t beam_width;      /* default 16; 1..1024 */
	float lm_weight;          /* default 0.12; finite */
	float insertion_bonus;    /* default 0.25 per character; finite */
	float word_bonus;         /* default 0.2 per letter of a known word; finite */
	float unknown_penalty;    /* default 0.1 per letter of an unknown word; finite */
	uint32_t min_word_length; /* default 3 letters */
	float lattice_beam;       /* default 5 nats kept below each frame's best; finite, >= 0 */
	uint32_t threads;         /* default 0: one per CPU core, at most 16; read_page only, with or
	                             without an lm; the text is the same for any count */
	uint32_t small_caps;      /* default 0 (OCRZ_SMALL_CAPS_KEEP); one of OCRZ_SMALL_CAPS_* */
	uint32_t long_s;          /* default 0 (OCRZ_LONG_S_KEEP); one of OCRZ_LONG_S_* */
	/* default NULL, 0: more models of the page model's architecture that read every
	   line too, their per-frame log-probabilities averaged with the model's before
	   decoding (an ensemble; each costs its own recognition time); read_page only.
	   A NULL entry, a NULL array with a nonzero count, or a model of another
	   architecture is OCRZ_INVALID_ARGUMENT. The models must stay valid for the call. */
	const ocrz_model *const *partners;
	size_t partner_count;
	/* default 0.7: read_page drops a line whose confidence (the mean probability of
	   the most likely class over its non-blank frames) is below this; 0 keeps every
	   line that reads as text; finite, 0..1 */
	float min_line_confidence;
} ocrz_read_options;

/*
 * How small capitals (names and headings cut to about x-height after a full
 * capital) reach the text, judged from each letter's ink height:
 * KEEP  as read, in capitals: "CHARLES BOOTH"
 * LOWER lowercased after each word's full capital: "Charles Booth"
 * TAG   as LOWER inside <sc>...</sc>: "<sc>Charles Booth</sc>"; inside, capitals
 *       are full capitals and lowercase letters small capitals (as CSS
 *       font-variant: small-caps draws them), and the whole text has &, < and >
 *       escaped as &amp; &lt; &gt; so the markup parses.
 */
#define OCRZ_SMALL_CAPS_KEEP 0
#define OCRZ_SMALL_CAPS_LOWER 1
#define OCRZ_SMALL_CAPS_TAG 2

/*
 * Long s (ſ, U+017F), the form of s early print set inside words:
 * KEEP as printed: "Wachſtube"
 * FOLD as s: "Wachstube"
 */
#define OCRZ_LONG_S_KEEP 0
#define OCRZ_LONG_S_FOLD 1

/* Write the defaults above into *options (no-op for NULL). */
void ocrz_read_options_default(ocrz_read_options *options);

/*
 * ocrz_read_line and ocrz_read_page with decoding options (NULL options read
 * exactly like the plain functions). A field out of its range, when lm is
 * set, gives OCRZ_ERR_INVALID_ARGUMENT.
 */
ocrz_status ocrz_read_line_with(const ocrz_model *model, const uint8_t *pixels, uint32_t width, uint32_t height,
	size_t stride, const ocrz_read_options *options, uint8_t **text, size_t *text_length);
ocrz_status ocrz_read_page_with(const ocrz_model *model, const uint8_t *pixels, uint32_t width, uint32_t height,
	size_t stride, const ocrz_read_options *options, uint8_t **text, size_t *text_length);

#ifdef __cplusplus
}
#endif

#endif
