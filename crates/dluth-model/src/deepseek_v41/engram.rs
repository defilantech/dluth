//! Pure-Rust compressed token map for DeepSeek-V4.1 Engram hashing.
//!
//! Matches `build_compressed_token_map` in `DeepSeek-V4.1-Flash-1214/inference/engram.py`:
//! every token id `0..len(tokenizer)` is decoded, normalized (`NFKC -> NFD -> StripAccents
//! -> Lowercase -> collapse [ \t\r\n]+ -> preserve single space -> Strip`), and mapped onto
//! a compact sequential id space (`99_092` entries on the released 129,280-token checkpoint).

use crate::error::ModelError;
use crate::tokenizer::Tokenizer;
use std::collections::HashMap;
use unicode_normalization::{char::is_combining_mark, UnicodeNormalization};

/// Normalizes a decoded token string using the exact sequence in `engram.py:29-40`.
fn normalize_engram_token(text: &str) -> String {
    // 1. NFKC -> NFD -> StripAccents (nonspacing marks) -> Lowercase.
    let lowered: String =
        text.nfkc().collect::<String>().nfd().filter(|&c| !is_combining_mark(c)).flat_map(char::to_lowercase).collect();

    // 2. Replace `[ \t\r\n]+` with a single ASCII space.
    let mut collapsed = String::with_capacity(lowered.len());
    let mut in_ws = false;
    for c in lowered.chars() {
        if matches!(c, ' ' | '\t' | '\r' | '\n') {
            if !in_ws {
                collapsed.push(' ');
                in_ws = true;
            }
        } else {
            in_ws = false;
            collapsed.push(c);
        }
    }

    // 3. Preserve a single-space token (engram.py uses `\uE000` sentinel before Strip()),
    //    strip Unicode whitespace from all other tokens.
    if collapsed == " " {
        return collapsed;
    }
    let stripped = collapsed.trim();
    if stripped.is_empty() {
        text.to_string()
    } else {
        stripped.to_string()
    }
}

/// Builds `(token_map, compressed_vocab_size)` from `tokenizer`, asserting that
/// `compressed_vocab_size == expected_compressed_vocab_size` when `expected > 0`.
pub fn build_compressed_token_map(
    tokenizer: &Tokenizer,
    expected_compressed_vocab_size: usize,
) -> Result<(Vec<i64>, usize), ModelError> {
    let n = tokenizer.vocab_len();
    let mut key_to_new: HashMap<String, i64> = HashMap::with_capacity(n);
    let mut lookup = vec![0i64; n];

    for (tid, slot) in lookup.iter_mut().enumerate() {
        let id = tid as u32;
        let text = tokenizer.decode(&[id]);
        let key = if text.contains('\u{FFFD}') {
            tokenizer.id_to_token(id).unwrap_or("").to_string()
        } else {
            normalize_engram_token(&text)
        };
        let next = key_to_new.len() as i64;
        *slot = *key_to_new.entry(key).or_insert(next);
    }

    let compressed_size = key_to_new.len();
    if expected_compressed_vocab_size > 0 && compressed_size != expected_compressed_vocab_size {
        return Err(ModelError::Format(format!(
            "engram compressed vocab size is {compressed_size}, expected {expected_compressed_vocab_size}"
        )));
    }
    Ok((lookup, compressed_size))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizer_collapses_case_accents_and_outer_whitespace_but_keeps_single_space() {
        assert_eq!(normalize_engram_token(" The"), "the");
        assert_eq!(normalize_engram_token("THE"), "the");
        assert_eq!(normalize_engram_token("caf\u{00E9}"), "cafe");
        assert_eq!(normalize_engram_token(" "), " ");
        assert_eq!(normalize_engram_token("\t\n"), " ");
        assert_eq!(normalize_engram_token("a\t\n b"), "a b");
    }

    #[test]
    fn matches_tiny_fixture_compressed_vocab_size() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-deepseek-v41");
        let tok = Tokenizer::from_dir(&dir).unwrap();
        let cfg = crate::deepseek_v41::load_config(&dir).unwrap();
        let (map, size) = build_compressed_token_map(&tok, cfg.engram_compressed_vocab_size).unwrap();
        assert_eq!(map.len(), tok.vocab_len());
        assert_eq!(size, cfg.engram_compressed_vocab_size);
    }
}
