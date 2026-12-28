//! Pure-Rust Mistral Tekken v15 byte-level BPE tokenizer (`tekken.json`).
//!
//! Matches `mistral-common`'s `Tekkenizer` (tiktoken-style byte-pair merge over UTF-8 byte
//! spans split by the file's regex `pattern`, with special tokens occupying token IDs
//! `0..num_special_tokens` and vocabulary ranks shifted by `+num_special_tokens`).
//!
//! No external base64 crate is required: `token_bytes` entries are decoded with a small
//! strict RFC 4648 decoder in this module.

use crate::error::ModelError;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Policy for handling special tokens during `decode` and `id_to_byte_piece`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecialTokenPolicy {
    /// Skip special tokens in the decoded output (matches `mistral-common` default).
    Ignore,
    /// Render special tokens using their `token_str` representation.
    Keep,
    /// Return `ModelError::Format` if any special token ID is encountered.
    Raise,
}

/// One registered special token from `tekken.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecialTokenInfo {
    pub rank: u32,
    pub token_str: String,
    pub is_control: bool,
}

/// Optional multimodal image section in `tekken.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TekkenImageConfig {
    pub image_patch_size: usize,
    pub max_image_size: usize,
    pub spatial_merge_size: usize,
}

/// Optional `model_settings_builder` section in `tekken.json` (v15+).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TekkenModelSettings {
    pub reasoning_effort_values: Vec<String>,
    pub reasoning_effort_default: Option<String>,
    pub reasoning_effort_accepts_none: bool,
    pub supports_json_schema: bool,
}

/// Pure-Rust Mistral Tekken tokenizer loaded from `tekken.json`.
pub struct TekkenTokenizer {
    version: String,
    vocab_size: usize,
    num_special_tokens: u32,
    pattern: fancy_regex::Regex,
    /// Raw byte sequence -> unshifted mergeable rank (`0..inner_vocab_size`).
    encoder: HashMap<Vec<u8>, u32>,
    /// Unshifted mergeable rank -> raw byte sequence.
    decoder: Vec<Vec<u8>>,
    /// Special tokens indexed by ID `0..num_special_tokens`.
    special_tokens: Vec<SpecialTokenInfo>,
    /// Special token string -> token ID (`0..num_special_tokens`).
    special_by_str: HashMap<String, u32>,
    /// Special token strings sorted longest-first for `encode_with_special`.
    special_sorted: Vec<(String, u32)>,
    image: Option<TekkenImageConfig>,
    model_settings: Option<TekkenModelSettings>,
}

#[derive(Deserialize)]
struct RawTekkenConfig {
    pattern: String,
    num_vocab_tokens: usize,
    default_vocab_size: usize,
    default_num_special_tokens: usize,
    version: String,
}

#[derive(Deserialize)]
struct RawTokenInfo {
    rank: usize,
    token_bytes: String,
}

#[derive(Deserialize)]
struct RawSpecialTokenInfo {
    rank: usize,
    token_str: String,
    is_control: bool,
}

#[derive(Deserialize)]
struct RawImageConfig {
    image_patch_size: usize,
    max_image_size: usize,
    spatial_merge_size: usize,
}

#[derive(Deserialize)]
struct RawReasoningEffortBuilder {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    accepts_none: bool,
    #[serde(default)]
    default: Option<String>,
    values: Vec<String>,
}

#[derive(Deserialize)]
struct RawModelSettingsBuilder {
    #[serde(default)]
    reasoning_effort: Option<RawReasoningEffortBuilder>,
    #[serde(default)]
    json_schema: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct RawTekkenFile {
    config: RawTekkenConfig,
    vocab: Vec<RawTokenInfo>,
    special_tokens: Option<Vec<RawSpecialTokenInfo>>,
    #[serde(default)]
    image: Option<RawImageConfig>,
    #[serde(default)]
    model_settings_builder: Option<RawModelSettingsBuilder>,
}

fn format_err(msg: impl Into<String>) -> ModelError {
    ModelError::Format(format!("tekken.json: {}", msg.into()))
}

fn unsupported(msg: impl Into<String>) -> ModelError {
    ModelError::Unsupported(format!("tekken.json: {}", msg.into()))
}

/// Strict RFC 4648 standard base64 decoder (with `=` padding, ignoring ASCII whitespace).
pub(crate) fn decode_base64(input: &str) -> Result<Vec<u8>, ModelError> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }

    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !clean.len().is_multiple_of(4) {
        return Err(format_err(format!("invalid base64 length {} for {input:?}", clean.len())));
    }
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    let (chunks, _) = clean.as_chunks::<4>();
    for (chunk_idx, chunk) in chunks.iter().enumerate() {
        let is_last = (chunk_idx + 1) * 4 == clean.len();
        let a = val(chunk[0]).ok_or_else(|| format_err(format!("invalid base64 byte in {input:?}")))?;
        let b = val(chunk[1]).ok_or_else(|| format_err(format!("invalid base64 byte in {input:?}")))?;
        match (chunk[2], chunk[3]) {
            (b'=', b'=') => {
                if !is_last {
                    return Err(format_err(format!("base64 padding before end in {input:?}")));
                }
                if b & 0x0F != 0 {
                    return Err(format_err(format!("non-zero trailing base64 bits in {input:?}")));
                }
                out.push((a << 2) | (b >> 4));
            }
            (c_byte, b'=') => {
                if !is_last {
                    return Err(format_err(format!("base64 padding before end in {input:?}")));
                }
                let c = val(c_byte).ok_or_else(|| format_err(format!("invalid base64 byte in {input:?}")))?;
                if c & 0x03 != 0 {
                    return Err(format_err(format!("non-zero trailing base64 bits in {input:?}")));
                }
                out.push((a << 2) | (b >> 4));
                out.push((b << 4) | (c >> 2));
            }
            (c_byte, d_byte) => {
                let c = val(c_byte).ok_or_else(|| format_err(format!("invalid base64 byte in {input:?}")))?;
                let d = val(d_byte).ok_or_else(|| format_err(format!("invalid base64 byte in {input:?}")))?;
                out.push((a << 2) | (b >> 4));
                out.push((b << 4) | (c >> 2));
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}

impl TekkenTokenizer {
    /// Loads `tekken.json` from a model directory.
    pub fn from_dir(dir: &Path) -> Result<Self, ModelError> {
        Self::from_file(&dir.join("tekken.json"))
    }

    /// Loads a Tekken tokenizer from a JSON file.
    pub fn from_file(path: &Path) -> Result<Self, ModelError> {
        let bytes = std::fs::read(path).map_err(|e| ModelError::io(path, e))?;
        Self::from_slice(&bytes)
    }

    /// Parses a Tekken tokenizer from raw JSON bytes.
    pub fn from_slice(bytes: &[u8]) -> Result<Self, ModelError> {
        let raw: RawTekkenFile = serde_json::from_slice(bytes).map_err(|e| format_err(e.to_string()))?;

        if raw.config.version != "v15" {
            return Err(unsupported(format!("version is {:?}, only \"v15\" is supported", raw.config.version)));
        }
        let vocab_size = raw.config.default_vocab_size;
        let num_special = raw.config.default_num_special_tokens;
        if vocab_size == 0 || num_special == 0 || num_special >= vocab_size {
            return Err(format_err(format!(
                "invalid vocab/special counts: default_vocab_size={vocab_size}, default_num_special_tokens={num_special}"
            )));
        }
        if raw.config.num_vocab_tokens < vocab_size {
            return Err(format_err(format!(
                "num_vocab_tokens={} < default_vocab_size={vocab_size}",
                raw.config.num_vocab_tokens
            )));
        }
        let inner_vocab_size = vocab_size - num_special;
        if raw.vocab.len() < inner_vocab_size {
            return Err(format_err(format!("vocab has {} entries, need at least {inner_vocab_size}", raw.vocab.len())));
        }
        let pattern =
            fancy_regex::Regex::new(&raw.config.pattern).map_err(|e| format_err(format!("invalid pattern: {e}")))?;

        let raw_specials = raw.special_tokens.ok_or_else(|| format_err("special_tokens is required for Tekken v15"))?;
        if raw_specials.len() > num_special {
            return Err(format_err(format!(
                "special_tokens has {} entries, exceeds default_num_special_tokens={num_special}",
                raw_specials.len()
            )));
        }
        let mut special_tokens = Vec::with_capacity(num_special);
        let mut special_by_str = HashMap::with_capacity(num_special);
        for (i, s) in raw_specials.into_iter().enumerate() {
            if s.rank != i {
                return Err(format_err(format!("special_tokens[{i}] has rank {}, expected {i}", s.rank)));
            }
            if special_by_str.insert(s.token_str.clone(), i as u32).is_some() {
                return Err(format_err(format!("duplicate special token {:?}", s.token_str)));
            }
            special_tokens.push(SpecialTokenInfo { rank: i as u32, token_str: s.token_str, is_control: s.is_control });
        }
        for i in special_tokens.len()..num_special {
            let token_str = format!("<SPECIAL_{i}>");
            if special_by_str.insert(token_str.clone(), i as u32).is_some() {
                return Err(format_err(format!("duplicate filler special token {token_str:?}")));
            }
            special_tokens.push(SpecialTokenInfo { rank: i as u32, token_str, is_control: true });
        }

        let mut special_sorted: Vec<(String, u32)> =
            special_tokens.iter().map(|s| (s.token_str.clone(), s.rank)).collect();
        special_sorted.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let mut encoder = HashMap::with_capacity(inner_vocab_size);
        let mut decoder = Vec::with_capacity(inner_vocab_size);
        let mut seen_bytes = HashSet::with_capacity(256);
        for (i, entry) in raw.vocab.into_iter().take(inner_vocab_size).enumerate() {
            if entry.rank != i {
                return Err(format_err(format!("vocab[{i}] has rank {}, expected {i}", entry.rank)));
            }
            let raw_bytes = decode_base64(&entry.token_bytes)?;
            if raw_bytes.len() == 1 {
                seen_bytes.insert(raw_bytes[0]);
            }
            if encoder.insert(raw_bytes.clone(), i as u32).is_some() {
                return Err(format_err(format!("duplicate vocab byte sequence at rank {i}")));
            }
            decoder.push(raw_bytes);
        }
        if seen_bytes.len() != 256 {
            return Err(format_err(format!(
                "vocab covers only {} single-byte tokens, expected all 256",
                seen_bytes.len()
            )));
        }

        let image = raw.image.map(|im| TekkenImageConfig {
            image_patch_size: im.image_patch_size,
            max_image_size: im.max_image_size,
            spatial_merge_size: im.spatial_merge_size,
        });

        let model_settings = match raw.model_settings_builder {
            None => None,
            Some(msb) => {
                let (values, default, accepts_none) = match msb.reasoning_effort {
                    Some(re) => {
                        if re.kind != "enum" {
                            return Err(unsupported(format!(
                                "model_settings_builder.reasoning_effort.type is {:?}, expected \"enum\"",
                                re.kind
                            )));
                        }
                        (re.values, re.default, re.accepts_none)
                    }
                    None => (Vec::new(), None, true),
                };
                Some(TekkenModelSettings {
                    reasoning_effort_values: values,
                    reasoning_effort_default: default,
                    reasoning_effort_accepts_none: accepts_none,
                    supports_json_schema: msb.json_schema.is_some(),
                })
            }
        };

        Ok(Self {
            version: raw.config.version,
            vocab_size,
            num_special_tokens: num_special as u32,
            pattern,
            encoder,
            decoder,
            special_tokens,
            special_by_str,
            special_sorted,
            image,
            model_settings,
        })
    }

    pub fn version(&self) -> &str {
        &self.version
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn num_special_tokens(&self) -> u32 {
        self.num_special_tokens
    }

    pub fn image_config(&self) -> Option<TekkenImageConfig> {
        self.image
    }

    pub fn model_settings(&self) -> Option<&TekkenModelSettings> {
        self.model_settings.as_ref()
    }

    pub fn special_token_id(&self, token_str: &str) -> Option<u32> {
        self.special_by_str.get(token_str).copied()
    }

    pub fn require_special_token(&self, token_str: &str) -> Result<u32, ModelError> {
        self.special_token_id(token_str)
            .ok_or_else(|| format_err(format!("missing required special token {token_str:?}")))
    }

    pub fn bos_id(&self) -> Result<u32, ModelError> {
        self.require_special_token("<s>")
    }

    pub fn eos_id(&self) -> Result<u32, ModelError> {
        self.require_special_token("</s>")
    }

    pub fn pad_id(&self) -> Result<u32, ModelError> {
        self.require_special_token("<pad>")
    }

    pub fn is_special(&self, token_id: u32) -> bool {
        token_id < self.num_special_tokens
    }

    pub fn special_token(&self, token_id: u32) -> Option<&SpecialTokenInfo> {
        self.special_tokens.get(token_id as usize)
    }

    /// Exact tiktoken byte-pair merge over one regex-split byte span, appending shifted IDs
    /// (`rank + num_special_tokens`) to `out`.
    fn byte_pair_encode(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if let Some(&rank) = self.encoder.get(piece) {
            out.push(rank + self.num_special_tokens);
            return;
        }
        if piece.len() == 1 {
            let rank = self.encoder[piece];
            out.push(rank + self.num_special_tokens);
            return;
        }

        // `parts[i].0` is the start byte offset of segment `i`; `parts[i].1` is the mergeable
        // rank of concatenating segment `i` with segment `i + 1` (or `u32::MAX` if unmergeable).
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
        for i in 0..piece.len() {
            let rank = if i + 2 <= piece.len() {
                self.encoder.get(&piece[i..i + 2]).copied().unwrap_or(u32::MAX)
            } else {
                u32::MAX
            };
            parts.push((i, rank));
        }
        parts.push((piece.len(), u32::MAX));

        loop {
            let mut min_rank = u32::MAX;
            let mut min_idx = 0usize;
            for (i, &(_, rank)) in parts[..parts.len() - 2].iter().enumerate() {
                if rank < min_rank {
                    min_rank = rank;
                    min_idx = i;
                }
            }
            if min_rank == u32::MAX {
                break;
            }
            // Merge segment `min_idx` with `min_idx + 1` by dropping the boundary at `min_idx + 1`.
            parts.remove(min_idx + 1);
            parts[min_idx].1 = if min_idx + 2 < parts.len() {
                self.encoder.get(&piece[parts[min_idx].0..parts[min_idx + 2].0]).copied().unwrap_or(u32::MAX)
            } else {
                u32::MAX
            };
            if min_idx > 0 {
                parts[min_idx - 1].1 =
                    self.encoder.get(&piece[parts[min_idx - 1].0..parts[min_idx + 1].0]).copied().unwrap_or(u32::MAX);
            }
        }

        for w in parts.windows(2) {
            let rank = self.encoder[&piece[w[0].0..w[1].0]];
            out.push(rank + self.num_special_tokens);
        }
    }

    /// Encodes ordinary text without parsing special token strings (matches `Tekkenizer.encode(s, bos=False, eos=False)`).
    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>, ModelError> {
        let mut out = Vec::new();
        for mat in self.pattern.find_iter(text) {
            let mat = mat.map_err(|e| format_err(format!("regex error while tokenizing: {e}")))?;
            self.byte_pair_encode(mat.as_str().as_bytes(), &mut out);
        }
        Ok(out)
    }

    /// Encodes ordinary text, optionally prepending `<s>` (`bos`) and/or appending `</s>` (`eos`).
    pub fn encode(&self, text: &str, bos: bool, eos: bool) -> Result<Vec<u32>, ModelError> {
        let mut out = Vec::new();
        if bos {
            out.push(self.bos_id()?);
        }
        out.extend(self.encode_ordinary(text)?);
        if eos {
            out.push(self.eos_id()?);
        }
        Ok(out)
    }

    /// Encodes `text`, matching registered special token strings literally (longest first) and
    /// running ordinary Tekken BPE on the text between them.
    pub fn encode_with_special(&self, text: &str) -> Result<Vec<u32>, ModelError> {
        let mut out = Vec::new();
        let mut cursor = 0usize;
        let mut plain_start = 0usize;
        while cursor < text.len() {
            let rest = &text[cursor..];
            if let Some((tok_str, id)) = self.special_sorted.iter().find(|(s, _)| rest.starts_with(s.as_str())) {
                if plain_start < cursor {
                    out.extend(self.encode_ordinary(&text[plain_start..cursor])?);
                }
                out.push(*id);
                cursor += tok_str.len();
                plain_start = cursor;
            } else {
                let ch = rest.chars().next().expect("cursor < text.len()");
                cursor += ch.len_utf8();
            }
        }
        if plain_start < text.len() {
            out.extend(self.encode_ordinary(&text[plain_start..])?);
        }
        Ok(out)
    }

    /// Decodes a sequence of token IDs into a UTF-8 string using `policy` for special tokens.
    /// Contiguous non-special tokens are decoded together as one byte buffer so multi-token
    /// UTF-8 characters round-trip without splitting into replacement characters.
    pub fn decode(&self, tokens: &[u32], policy: SpecialTokenPolicy) -> Result<String, ModelError> {
        let mut out = String::new();
        let mut buf: Vec<u8> = Vec::new();

        let flush = |buf: &mut Vec<u8>, out: &mut String| {
            if !buf.is_empty() {
                out.push_str(&String::from_utf8_lossy(buf));
                buf.clear();
            }
        };

        for &id in tokens {
            if (id as usize) >= self.vocab_size {
                return Err(format_err(format!("token id {id} out of range 0..{}", self.vocab_size)));
            }
            if id < self.num_special_tokens {
                flush(&mut buf, &mut out);
                match policy {
                    SpecialTokenPolicy::Ignore => {}
                    SpecialTokenPolicy::Keep => out.push_str(&self.special_tokens[id as usize].token_str),
                    SpecialTokenPolicy::Raise => {
                        return Err(format_err(format!(
                            "cannot decode special token {id} ({:?}) under SpecialTokenPolicy::Raise",
                            self.special_tokens[id as usize].token_str
                        )));
                    }
                }
            } else {
                let inner = (id - self.num_special_tokens) as usize;
                buf.extend_from_slice(&self.decoder[inner]);
            }
        }
        flush(&mut buf, &mut out);
        Ok(out)
    }

    /// Decodes token IDs ignoring special tokens and replacing any out-of-range ID with `\u{FFFD}`.
    pub fn decode_lossy(&self, tokens: &[u32]) -> String {
        let mut out = String::new();
        let mut buf: Vec<u8> = Vec::new();
        let flush = |buf: &mut Vec<u8>, out: &mut String| {
            if !buf.is_empty() {
                out.push_str(&String::from_utf8_lossy(buf));
                buf.clear();
            }
        };
        for &id in tokens {
            if (id as usize) >= self.vocab_size {
                flush(&mut buf, &mut out);
                out.push('\u{FFFD}');
            } else if id < self.num_special_tokens {
                flush(&mut buf, &mut out);
            } else {
                buf.extend_from_slice(&self.decoder[(id - self.num_special_tokens) as usize]);
            }
        }
        flush(&mut buf, &mut out);
        out
    }

    /// Returns the raw byte piece of a single token ID under `policy`.
    pub fn id_to_byte_piece(&self, token_id: u32, policy: SpecialTokenPolicy) -> Result<&[u8], ModelError> {
        if (token_id as usize) >= self.vocab_size {
            return Err(format_err(format!("token id {token_id} out of range 0..{}", self.vocab_size)));
        }
        if token_id < self.num_special_tokens {
            match policy {
                SpecialTokenPolicy::Ignore => Ok(&[]),
                SpecialTokenPolicy::Keep => Ok(self.special_tokens[token_id as usize].token_str.as_bytes()),
                SpecialTokenPolicy::Raise => Err(format_err(format!("token id {token_id} is a special token"))),
            }
        } else {
            Ok(&self.decoder[(token_id - self.num_special_tokens) as usize])
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    /// Minimal base64 encoder for building synthetic `tekken.json` test fixtures.
    pub(crate) fn encode_base64(bytes: &[u8]) -> String {
        const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
            let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
            if chunk.len() > 1 {
                out.push(TABLE[((n >> 6) & 63) as usize] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(TABLE[(n & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    pub(crate) fn tiny_tekken_json() -> Vec<u8> {
        // 40 special tokens (0..39) matching the real NemoChonk IDs + 256 byte tokens + 5 merges.
        let mut specials = vec![
            (0, "<unk>", true),
            (1, "<s>", true),
            (2, "</s>", true),
            (3, "[INST]", true),
            (4, "[/INST]", true),
            (5, "[AVAILABLE_TOOLS]", true),
            (6, "[/AVAILABLE_TOOLS]", true),
            (7, "[TOOL_RESULTS]", true),
            (8, "[/TOOL_RESULTS]", true),
            (9, "[TOOL_CALLS]", true),
            (10, "[IMG]", true),
            (11, "<pad>", true),
            (12, "[IMG_BREAK]", true),
            (13, "[IMG_END]", true),
            (14, "[PREFIX]", true),
            (15, "[MIDDLE]", true),
            (16, "[SUFFIX]", true),
            (17, "[SYSTEM_PROMPT]", true),
            (18, "[/SYSTEM_PROMPT]", true),
            (19, "[TOOL_CONTENT]", true),
        ];
        for i in 20..32 {
            specials.push((i, "", true));
        }
        specials.push((32, "[ARGS]", true));
        specials.push((33, "[CALL_ID]", true));
        specials.push((34, "[THINK]", false));
        specials.push((35, "[/THINK]", false));
        specials.push((36, "[MODEL_SETTINGS]", true));
        specials.push((37, "[/MODEL_SETTINGS]", true));
        let special_json: Vec<serde_json::Value> = specials
            .into_iter()
            .map(|(r, s, ctrl)| {
                let name = if s.is_empty() { format!("<SPECIAL_{r}>") } else { s.to_string() };
                json!({ "rank": r, "token_str": name, "is_control": ctrl })
            })
            .collect();

        let mut vocab = Vec::new();
        for b in 0u8..=255 {
            vocab.push(json!({ "rank": b as usize, "token_bytes": encode_base64(&[b]) }));
        }
        // Add multi-byte merges with explicit priority:
        // rank 256: "he", rank 257: "ll", rank 258: "hel" (lower rank than "lo"!), rank 259: "lo", rank 260: "hello"
        for (idx, piece) in [b"he".as_slice(), b"ll", b"hel", b"lo", b"hello"].into_iter().enumerate() {
            vocab.push(json!({ "rank": 256 + idx, "token_bytes": encode_base64(piece) }));
        }

        let num_special = 40;
        let total_vocab = num_special + vocab.len();
        let file = json!({
            "config": {
                "pattern": r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                "num_vocab_tokens": total_vocab,
                "default_vocab_size": total_vocab,
                "default_num_special_tokens": num_special,
                "version": "v15"
            },
            "vocab": vocab,
            "special_tokens": special_json,
            "image": {
                "image_patch_size": 14,
                "max_image_size": 1540,
                "spatial_merge_size": 2
            },
            "model_settings_builder": {
                "reasoning_effort": {
                    "type": "enum",
                    "accepts_none": true,
                    "default": "high",
                    "values": ["low", "high", "max"]
                },
                "json_schema": { "type": "json_schema", "accepts_none": false, "default": null }
            }
        });
        serde_json::to_vec(&file).unwrap()
    }

    #[test]
    fn base64_decoder_round_trips_and_rejects_malformed() {
        for bytes in [b"".as_slice(), b"a", b"ab", b"abc", b"abcd", &[0, 1, 2, 254, 255]] {
            let enc = encode_base64(bytes);
            assert_eq!(decode_base64(&enc).unwrap(), bytes);
        }
        assert!(decode_base64("abc").is_err());
        assert!(decode_base64("!!!!").is_err());
        assert!(decode_base64("AB==").is_err()); // non-zero trailing bits
    }

    #[test]
    fn tekken_bpe_merges_by_rank_and_offsets_by_special_count() {
        let tok = TekkenTokenizer::from_slice(&tiny_tekken_json()).unwrap();
        assert_eq!(tok.vocab_size(), 40 + 261);
        assert_eq!(tok.num_special_tokens(), 40);
        // Filler special tokens 38..39 are generated automatically.
        assert_eq!(tok.special_token_id("<SPECIAL_39>"), Some(39));
        assert_eq!(tok.bos_id().unwrap(), 1);
        assert_eq!(tok.eos_id().unwrap(), 2);

        // Exact whole-piece hit: "hello" -> rank 260 -> id 300.
        assert_eq!(tok.encode_ordinary("hello").unwrap(), vec![40 + 260]);
        // Iterative merge: "hell!" splits into ["hell", "!"] -> "he"(256) + "ll"(257) -> [296, 297, 40+'!']
        assert_eq!(tok.encode_ordinary("hell!").unwrap(), vec![40 + 256, 40 + 257, 40 + b'!' as u32]);
        // Iterative rank order: "helo" -> "he"(256) merges before "lo"(259), then "hel"(258) merges before "lo"(259), leaving "hel" + "o"!
        assert_eq!(tok.encode_ordinary("helo").unwrap(), vec![40 + 258, 40 + b'o' as u32]);

        // BOS / EOS flags
        assert_eq!(tok.encode("hello", true, true).unwrap(), vec![1, 300, 2]);
        // Ordinary encoding does NOT interpret special token strings as control tokens.
        let lit = tok.encode_ordinary("[INST]").unwrap();
        assert!(lit.iter().all(|&id| id >= 40));
        assert_eq!(tok.decode(&lit, SpecialTokenPolicy::Raise).unwrap(), "[INST]");

        // Multi-byte UTF-8 (emoji + CJK) round-trips across consecutive byte tokens.
        let text = "Hello 1234567 世界 🚀!";
        let ids = tok.encode_ordinary(text).unwrap();
        assert_eq!(tok.decode(&ids, SpecialTokenPolicy::Ignore).unwrap(), text);
    }

    #[test]
    fn tekken_decode_respects_special_token_policy() {
        let tok = TekkenTokenizer::from_slice(&tiny_tekken_json()).unwrap();
        let ids = tok.encode_with_special("<s>[INST]hello[/INST]</s>").unwrap();
        assert_eq!(ids, vec![1, 3, 300, 4, 2]);
        assert_eq!(tok.decode(&ids, SpecialTokenPolicy::Ignore).unwrap(), "hello");
        assert_eq!(tok.decode(&ids, SpecialTokenPolicy::Keep).unwrap(), "<s>[INST]hello[/INST]</s>");
        assert!(tok.decode(&ids, SpecialTokenPolicy::Raise).is_err());
    }

    #[test]
    fn tekken_rejects_unsupported_version() {
        let mut v: serde_json::Value = serde_json::from_slice(&tiny_tekken_json()).unwrap();
        v["config"]["version"] = json!("v13");
        let err = TekkenTokenizer::from_slice(&serde_json::to_vec(&v).unwrap()).err().unwrap();
        assert!(matches!(err, ModelError::Unsupported(_)), "{err}");
    }
}
