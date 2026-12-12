#ifndef TR_VR_NORMALIZER_HPP
#define TR_VR_NORMALIZER_HPP

#include <string>

namespace tr_vr {

/**
 * Expand a non-negative Turkish integer (0..9999) into words.
 */
std::string turkish_int_to_words(int value);

/**
 * Normalize UTF-8 Turkish text:
 * - Correctly maps 'İ' -> 'i', 'I' -> 'ı', 'Ç'->'ç', 'Ğ'->'ğ', 'Ö'->'ö', 'Ş'->'ş', 'Ü'->'ü'
 * - Lowercases ASCII A-Z
 * - Expands integer numbers (0..9999) into Turkish words
 * - Strips punctuation and collapses whitespace
 */
std::string normalize_turkish_utf8(const std::string &input);

} /* namespace tr_vr */

#endif /* TR_VR_NORMALIZER_HPP */
