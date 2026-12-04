//! Qwen4's published tokenizer example, against the real tokenizer file.
//! Needs the model directory: set DLUTH_QWEN4_35B_A3B.

use dluth_model::qwen4::prompt::{encode_tokens, Qwen4Effort};
use dluth_model::tokenizer::Tokenizer;
use std::path::Path;

#[test]
fn qwen4_readme_prompt_matches_published_token_ids() {
    let Ok(dir) = std::env::var("DLUTH_QWEN4_35B_A3B") else {
        eprintln!("skip: DLUTH_QWEN4_35B_A3B not set");
        return;
    };
    let tokenizer = Tokenizer::from_dir(Path::new(&dir)).unwrap();
    // The user text ends with a literal `  <think>`: an ordinary `<`, `think` and `>`, not the added token.
    let user = concat!("Write a Python function to merge two sorted linked lists. ", "<think>");
    let ids = encode_tokens(&tokenizer, user, Qwen4Effort::High).unwrap();
    assert_eq!(
        ids,
        vec![
            248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 7734, 264,
            12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198,
            248068,
        ]
    );
}
