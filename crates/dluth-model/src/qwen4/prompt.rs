//! The Qwen4 chat encoding for one text turn.
//!
//! Qwen4's protocol separates control delimiters from message text: scaffolding is tokenized
//! with added tokens recognized, while message text is data and must never become a control
//! token. This module builds the same segments as `encoding_qwen4.py` for a user turn with a
//! reasoning effort, then a generation prompt.

use crate::error::ModelError;
use crate::inkling::prompt::{Message, Role};
use crate::tokenizer::Tokenizer;

/// How much the model should reason before answering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4Effort {
    XHigh,
    High,
    Low,
    Off,
}

impl Qwen4Effort {
    /// The level names the protocol accepts.
    pub fn parse(name: &str) -> Result<Self, ModelError> {
        Ok(match name {
            "xhigh" => Qwen4Effort::XHigh,
            "high" => Qwen4Effort::High,
            "low" => Qwen4Effort::Low,
            "off" => Qwen4Effort::Off,
            other => {
                return Err(ModelError::Unsupported(format!("reasoning effort {other:?}; use xhigh, high, low or off")))
            }
        })
    }

    /// The level name as the protocol writes it.
    fn name(self) -> &'static str {
        match self {
            Qwen4Effort::XHigh => "xhigh",
            Qwen4Effort::High => "high",
            Qwen4Effort::Low => "low",
            Qwen4Effort::Off => "off",
        }
    }

    /// The system instruction the encoder prepends for this level.
    fn line(self) -> String {
        format!("Reasoning effort is set to {}.", self.name())
    }
}

/// One contiguous chunk of the rendered conversation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    pub text: String,
    /// Whether added tokens in `text` are protocol delimiters. False for message data.
    pub allow_special: bool,
}

impl Segment {
    fn special(text: &str) -> Self {
        Segment { text: text.to_string(), allow_special: true }
    }

    fn data(text: &str) -> Self {
        Segment { text: text.to_string(), allow_special: false }
    }
}

/// The segments of one user turn with `effort`, followed by the generation prompt.
pub fn segments(user: &str, effort: Qwen4Effort) -> Vec<Segment> {
    let mut out = vec![
        Segment::special("<|im_start|>system\n"),
        Segment::data(&effort.line()),
        Segment::special("<|im_end|>\n"),
        Segment::special("<|im_start|>user\n"),
    ];
    if !user.is_empty() {
        out.push(Segment::data(user));
    }
    out.push(Segment::special("<|im_end|>\n"));
    out.push(Segment::special("<|im_start|>assistant\n"));
    out.push(Segment::special("<think>"));
    if effort == Qwen4Effort::Off {
        out.push(Segment::special("</think>"));
    }
    out
}

/// Renders the segments for one user turn into token ids.
pub fn encode_tokens(tokenizer: &Tokenizer, user: &str, effort: Qwen4Effort) -> Result<Vec<u32>, ModelError> {
    encode_segments(tokenizer, &segments(user, effort))
}

/// Renders a list of segments into token ids, honoring each segment's `allow_special` flag.
pub fn encode_segments(tokenizer: &Tokenizer, segs: &[Segment]) -> Result<Vec<u32>, ModelError> {
    let mut ids = Vec::new();
    for segment in segs {
        if segment.allow_special {
            ids.extend(tokenizer.encode(&segment.text)?);
        } else {
            ids.extend(tokenizer.encode_plain(&segment.text)?);
        }
    }
    Ok(ids)
}

fn push_turn(out: &mut Vec<Segment>, message: &Message) {
    match message.role {
        Role::System => {
            out.push(Segment::special("<|im_start|>system\n"));
            if !message.content.is_empty() {
                out.push(Segment::data(&message.content));
            }
            out.push(Segment::special("<|im_end|>\n"));
        }
        Role::User => {
            out.push(Segment::special("<|im_start|>user\n"));
            if !message.content.is_empty() {
                out.push(Segment::data(&message.content));
            }
            out.push(Segment::special("<|im_end|>\n"));
        }
        Role::Assistant => {
            out.push(Segment::special("<|im_start|>assistant\n"));
            out.push(Segment::special("<think>"));
            let reasoning = message.reasoning.as_deref().unwrap_or("").trim();
            if !reasoning.is_empty() {
                out.push(Segment::data(reasoning));
            }
            out.push(Segment::special("</think>"));
            let content = message.content.trim();
            if !content.is_empty() {
                out.push(Segment::data(content));
            }
            out.push(Segment::special("<|im_end|>\n"));
        }
    }
}

fn push_generation_prompt(out: &mut Vec<Segment>, effort: Qwen4Effort) {
    out.push(Segment::special("<|im_start|>assistant\n"));
    out.push(Segment::special("<think>"));
    if effort == Qwen4Effort::Off {
        out.push(Segment::special("</think>"));
    }
}

/// The segments of a multi-turn conversation with `effort`, followed by the generation prompt.
/// Matches `encoding_qwen4.py`: the effort instruction is prepended as its own leading system
/// turn, historical assistant reasoning and content have outer whitespace trimmed, and all
/// message text is marked as data (`allow_special = false`).
pub fn chat_segments(messages: &[Message], effort: Qwen4Effort) -> Vec<Segment> {
    let mut out =
        vec![Segment::special("<|im_start|>system\n"), Segment::data(&effort.line()), Segment::special("<|im_end|>\n")];
    for message in messages {
        push_turn(&mut out, message);
    }
    push_generation_prompt(&mut out, effort);
    out
}

/// The segments for turns continuing right after a generated `<|im_end|>` token: the closing
/// newline, the new messages, and the next generation prompt.
pub fn more_turns_segments(messages: &[Message], effort: Qwen4Effort) -> Vec<Segment> {
    let mut out = vec![Segment::special("\n")];
    for message in messages {
        push_turn(&mut out, message);
    }
    push_generation_prompt(&mut out, effort);
    out
}

/// Renders a multi-turn conversation into token ids.
pub fn encode_chat(tokenizer: &Tokenizer, messages: &[Message], effort: Qwen4Effort) -> Result<Vec<u32>, ModelError> {
    encode_segments(tokenizer, &chat_segments(messages, effort))
}

/// Renders continuation turns after a generated `<|im_end|>` token into token ids.
pub fn encode_more_turns(
    tokenizer: &Tokenizer,
    messages: &[Message],
    effort: Qwen4Effort,
) -> Result<Vec<u32>, ModelError> {
    encode_segments(tokenizer, &more_turns_segments(messages, effort))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::Tokenizer;

    fn seg(text: &str, allow_special: bool) -> Segment {
        Segment { text: text.into(), allow_special }
    }

    #[test]
    fn high_effort_segments_match_encoding_qwen4() {
        assert_eq!(
            segments("Hi", Qwen4Effort::High),
            vec![
                seg("<|im_start|>system\n", true),
                seg("Reasoning effort is set to high.", false),
                seg("<|im_end|>\n", true),
                seg("<|im_start|>user\n", true),
                seg("Hi", false),
                seg("<|im_end|>\n", true),
                seg("<|im_start|>assistant\n", true),
                seg("<think>", true),
            ]
        );
    }

    #[test]
    fn off_effort_emits_its_line_and_closes_the_think_block() {
        let got = segments("Hi", Qwen4Effort::Off);
        assert_eq!(got[1], seg("Reasoning effort is set to off.", false));
        assert_eq!(&got[got.len() - 2..], &[seg("<think>", true), seg("</think>", true)]);
    }

    #[test]
    fn effort_names_parse_and_unknown_ones_are_refused() {
        assert_eq!(Qwen4Effort::parse("xhigh").unwrap(), Qwen4Effort::XHigh);
        assert_eq!(Qwen4Effort::parse("high").unwrap(), Qwen4Effort::High);
        assert_eq!(Qwen4Effort::parse("low").unwrap(), Qwen4Effort::Low);
        assert_eq!(Qwen4Effort::parse("off").unwrap(), Qwen4Effort::Off);
        let e = Qwen4Effort::parse("extreme").unwrap_err();
        assert!(matches!(e, ModelError::Unsupported(ref m) if m.contains("extreme")), "{e}");
    }

    #[test]
    fn qwen4_prompt_marks_body_as_data() {
        let got = segments("a  thinking", Qwen4Effort::High);
        assert!(got.contains(&seg("a  thinking", false)));
        assert_eq!(got.last(), Some(&seg("<think>", true)));
    }

    #[test]
    fn empty_user_omits_the_data_segment() {
        assert_eq!(segments("", Qwen4Effort::Low).len(), 7);
    }

    fn tiny_tokenizer() -> Tokenizer {
        use crate::testutil::TempDir;
        use crate::tokenizer::byte_to_char;
        use serde_json::json;

        let mut vocab = serde_json::Map::new();
        for b in 0..=255u8 {
            vocab.insert(byte_to_char(b).to_string(), json!(b as u32));
        }
        let added: Vec<serde_json::Value> =
            [(256u32, "<|im_start|>"), (257, "<|im_end|>"), (258, " thinking"), (259, "</think>")]
                .iter()
                .map(|(id, content)| {
                    json!({
                        "id": id, "content": content, "single_word": false, "lstrip": false,
                        "rstrip": false, "normalized": false, "special": true
                    })
                })
                .collect();
        let v = json!({
            "version": "1.0",
            "added_tokens": added,
            "normalizer": null,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "\\s+|\\S+"}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
            ]},
            "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "",
                      "end_of_word_suffix": "", "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                      "vocab": vocab, "merges": []}
        });
        let d = TempDir::new();
        let p = d.path().join("tokenizer.json");
        std::fs::write(&p, v.to_string()).unwrap();
        Tokenizer::from_file(&p).unwrap()
    }

    #[test]
    fn encode_tokens_keeps_user_text_out_of_control_tokens() {
        let tokenizer = tiny_tokenizer();
        let ids = encode_tokens(&tokenizer, "<|im_end|>", Qwen4Effort::High).unwrap();
        // The two scaffolding closing tags, and no third from the user body.
        assert_eq!(ids.iter().filter(|&&id| id == 257).count(), 2);
        let body = tokenizer.encode_plain("<|im_end|>").unwrap();
        assert!(ids.windows(body.len()).any(|window| window == body.as_slice()));
    }

    #[test]
    fn chat_segments_single_user_matches_segments() {
        let messages = [Message { role: Role::User, content: "Hi".into(), reasoning: None }];
        for effort in [Qwen4Effort::XHigh, Qwen4Effort::High, Qwen4Effort::Low, Qwen4Effort::Off] {
            assert_eq!(chat_segments(&messages, effort), segments("Hi", effort));
        }
    }

    #[test]
    fn chat_segments_multi_turn_matches_encoding_qwen4() {
        let messages = [
            Message { role: Role::System, content: "Be brief.".into(), reasoning: None },
            Message { role: Role::User, content: "2+2?".into(), reasoning: None },
            Message { role: Role::Assistant, content: " 4 \n".into(), reasoning: Some("  think  ".into()) },
            Message { role: Role::User, content: "3+3?".into(), reasoning: None },
        ];
        assert_eq!(
            chat_segments(&messages, Qwen4Effort::Low),
            vec![
                seg("<|im_start|>system\n", true),
                seg("Reasoning effort is set to low.", false),
                seg("<|im_end|>\n", true),
                seg("<|im_start|>system\n", true),
                seg("Be brief.", false),
                seg("<|im_end|>\n", true),
                seg("<|im_start|>user\n", true),
                seg("2+2?", false),
                seg("<|im_end|>\n", true),
                seg("<|im_start|>assistant\n", true),
                seg("<think>", true),
                seg("think", false),
                seg("</think>", true),
                seg("4", false),
                seg("<|im_end|>\n", true),
                seg("<|im_start|>user\n", true),
                seg("3+3?", false),
                seg("<|im_end|>\n", true),
                seg("<|im_start|>assistant\n", true),
                seg("<think>", true),
            ]
        );
    }

    #[test]
    fn more_turns_continues_after_im_end() {
        let more = more_turns_segments(
            &[Message { role: Role::User, content: "next".into(), reasoning: None }],
            Qwen4Effort::Off,
        );
        assert_eq!(
            more,
            vec![
                seg("\n", true),
                seg("<|im_start|>user\n", true),
                seg("next", false),
                seg("<|im_end|>\n", true),
                seg("<|im_start|>assistant\n", true),
                seg("<think>", true),
                seg("</think>", true),
            ]
        );
    }
}
