//! Compute kernels, each with a plain CPU reference that its tests check against.

pub mod blockfloat;
pub mod cpu;
pub mod deepseek_attn;
pub mod deepseek_engram;
pub mod deepseek_hc;
pub mod depthmix;
pub mod dflash2;
pub mod gdn;
pub mod hyperconn;
pub mod ling3;
pub mod moe;
pub mod nemochonk;
pub mod ple;
pub mod qsa;
pub mod router;
pub mod sconv;
pub mod sinkattn;
pub mod vision;

/// The committed PyTorch vectors for the Qwen4 reference kernels.
#[cfg(test)]
pub(crate) mod golden {
    use serde_json::Value;
    use std::sync::OnceLock;

    static DOC: OnceLock<Value> = OnceLock::new();

    pub fn doc() -> &'static Value {
        DOC.get_or_init(|| {
            serde_json::from_str(include_str!("../../../tests/fixtures/tiny-qwen4/golden.json"))
                .expect("tests/fixtures/tiny-qwen4/golden.json")
        })
    }

    pub fn f32s(v: &Value) -> Vec<f32> {
        v.as_array().expect("an array").iter().map(|x| x.as_f64().expect("a number") as f32).collect()
    }

    pub fn u32s(v: &Value) -> Vec<u32> {
        v.as_array().expect("an array").iter().map(|x| x.as_u64().expect("a number") as u32).collect()
    }

    pub fn usizes(v: &Value) -> Vec<usize> {
        v.as_array().expect("an array").iter().map(|x| x.as_u64().expect("a number") as usize).collect()
    }

    pub fn i64s(v: &Value) -> Vec<i64> {
        v.as_array().expect("an array").iter().map(|x| x.as_i64().expect("a number")).collect()
    }

    /// Asserts two slices agree within `tol` relative to the reference value.
    pub fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: {} values, expected {}", got.len(), want.len());
        for (i, (a, b)) in got.iter().zip(want).enumerate() {
            assert!((a - b).abs() <= tol * (1.0 + b.abs()), "{what}: index {i} is {a}, expected {b} (tolerance {tol})");
        }
    }
}
