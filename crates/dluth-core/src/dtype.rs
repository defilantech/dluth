//! Element types and bit-exact conversions between them and `f32`.

/// The element types Dlúth knows how to name. Not every type converts to `f32` yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    F16,
    BF16,
    F8E4M3,
    /// Power-of-two block scale stored as an unsigned 8-bit biased exponent (`2^(code - 127)`).
    F8E8M0,
    I32,
    /// 64-bit signed integers, used by safetensors files for index and offset metadata.
    I64,
    /// 8-bit signed integers, used by DeepSeek checkpoints to pack pairs of 4-bit E2M1 weights.
    I8,
    U8,
}

impl DType {
    /// Bytes per element.
    pub fn size_bytes(self) -> usize {
        match self {
            DType::F32 | DType::I32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::I64 => 8,
            DType::F8E4M3 | DType::F8E8M0 | DType::I8 | DType::U8 => 1,
        }
    }

    /// Maps a dtype name from a safetensors header. `None` for names Dlúth does not know.
    pub fn from_safetensors(s: &str) -> Option<DType> {
        Some(match s {
            "F32" => DType::F32,
            "F16" => DType::F16,
            "BF16" => DType::BF16,
            "F8_E4M3" => DType::F8E4M3,
            "F8_E8M0" => DType::F8E8M0,
            "I32" => DType::I32,
            "I64" => DType::I64,
            "I8" => DType::I8,
            "U8" => DType::U8,
            _ => return None,
        })
    }
}

/// bfloat16 is the top 16 bits of an `f32`, so widening is a shift and is exact.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Narrows to bfloat16, rounding to nearest with ties to even.
pub fn f32_to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        // Keep the sign and force a quiet NaN; rounding could otherwise turn a NaN into infinity.
        return ((b >> 16) as u16) | 0x0040;
    }
    // Add just under half of the dropped range, plus one more when the kept part is odd,
    // so an exact tie rounds toward the even neighbour. Overflow into the exponent is the
    // correct result (the next power of two, or infinity).
    let lsb = (b >> 16) & 1;
    ((b + 0x7FFF + lsb) >> 16) as u16
}

/// The eight magnitudes a 4-bit float (one sign bit, two exponent bits, one fraction bit)
/// can hold.
const E2M1_MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Decodes a 4-bit float held in the low four bits of `code`. The top bit of the four is
/// the sign. Every code is a number; there is no infinity and no not-a-number.
pub fn e2m1_to_f32(code: u8) -> f32 {
    let magnitude = E2M1_MAGNITUDES[(code & 7) as usize];
    if code & 8 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

/// Decodes an 8-bit float with one sign bit, four exponent bits and three fraction bits.
///
/// The exponent is stored with an offset of 7. An all-zero exponent holds the small values
/// (fraction / 8 times 2^-6). The format has no infinity: the top exponent holds ordinary
/// numbers up to 448, and only its very last code (0x7F, 0xFF) is not a number.
pub fn e4m3_to_f32(bits: u8) -> f32 {
    let exponent = ((bits >> 3) & 0xF) as i32;
    let fraction = (bits & 7) as f32 / 8.0;
    let magnitude = match (exponent, bits & 7) {
        (0xF, 7) => f32::NAN,
        (0, _) => fraction * 2.0f32.powi(-6),
        _ => (1.0 + fraction) * 2.0f32.powi(exponent - 7),
    };
    if bits & 0x80 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

/// Decodes a block scale stored as a bare exponent: 2 to the power (`code` - 127).
///
/// Code 255 comes out as infinity, because 2^128 does not fit an `f32`. That is what the
/// model's reference implementation computes for it, and this function matches the reference
/// on purpose. The microscaling formats themselves set a scale code aside for "not a number",
/// so do not read the infinity as a statement about the format. No scale in the Inkling 2 Mini
/// checkpoint uses code 255.
pub fn e8m0_to_f32(code: u8) -> f32 {
    match code {
        // 2^-127 is below the smallest ordinary f32 but still exactly representable.
        0 => f32::from_bits(1 << 22),
        255 => f32::INFINITY,
        // An f32 stores its exponent with the same offset of 127.
        _ => f32::from_bits((code as u32) << 23),
    }
}

/// Rounds a positive `f32` upward to the nearest power-of-two `E8M0` scale code (`ceil(log2(x)) + 127`).
///
/// Matches `fast_round_scale` in DeepSeek's reference kernels: values at or below `2^-127` clamp
/// to code `0` (`2^-127`), and finite values above `2^127` clamp to code `254` (`2^127`).
pub fn f32_to_ue8m0_ceil(x: f32) -> u8 {
    if !x.is_finite() || x <= 0.0 {
        return if x.is_infinite() && x.is_sign_positive() { 254 } else { 0 };
    }
    let bits = x.to_bits();
    let exp = (bits >> 23) & 0xFF;
    let man = bits & 0x7F_FFFF;
    if exp == 0 {
        // Subnormal f32: value is strictly below 2^-126. If <= 2^-127 (man <= 1 << 22),
        // ceil is 2^-127 (code 0); otherwise ceil is 2^-126 (code 1).
        return u8::from(man > (1 << 22));
    }
    let code = exp + u32::from(man != 0);
    code.min(254) as u8
}

/// Rounds an `f32` to the nearest `F8_E4M3` (E4M3FN) code, ties to even.
///
/// Finite values beyond `±448.0` saturate to `±448.0` (`0x7E` / `0xFE`). NaN maps to `0x7F`/`0xFF`.
pub fn f32_to_e4m3(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    if x.is_nan() {
        return sign | 0x7F;
    }
    let mag = x.abs();
    if mag >= 448.0 {
        return sign | 0x7E;
    }
    let mag_bits = mag.to_bits();
    let stored = ((mag_bits >> 23) & 0xFF) as i32;
    let fraction = mag_bits & 0x7F_FFFF;
    let exponent = stored - 127;
    // Keeps `kept` and rounds on the `dropped` low bits of `all`, ties to even.
    let round = |all: u32, dropped: u32| -> u32 {
        let (kept, rest, middle) = (all >> dropped, all & ((1 << dropped) - 1), 1 << (dropped - 1));
        kept + u32::from(rest > middle || (rest == middle && kept & 1 == 1))
    };
    let code = if exponent >= -6 {
        // Normal E4M3: 4-bit biased exponent (1..=15) and 3-bit mantissa.
        round((((exponent + 7) as u32) << 23) | fraction, 20)
    } else if exponent >= -10 {
        // Subnormal E4M3: units of 2^-9.
        round(fraction | 0x80_0000, (14 - exponent) as u32)
    } else {
        0
    };
    // Rounding up from 448's neighborhood can produce 0x7F (NaN code); saturate to 0x7E.
    sign | (code.min(0x7E) as u8)
}

/// Rounds an `f32` to the nearest 4-bit `E2M1` code (low 4 bits), ties to even.
///
/// Finite values beyond `±6.0` saturate to `±6.0` (`0x7` / `0xF`).
pub fn f32_to_e2m1(x: f32) -> u8 {
    let sign = u8::from(x.is_sign_negative()) << 3;
    let mag = x.abs();
    // Exact ties between consecutive codes sit at 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0.
    // Even codes (0, 2, 4, 6) win every exact tie.
    let code = if mag <= 0.25 {
        0
    } else if mag < 0.75 {
        1
    } else if mag <= 1.25 {
        2
    } else if mag < 1.75 {
        3
    } else if mag <= 2.5 {
        4
    } else if mag < 3.5 {
        5
    } else if mag <= 5.0 {
        6
    } else {
        7
    };
    sign | code
}

/// Widens an IEEE half-precision value. Every half is exactly representable as `f32`.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;
    match exp {
        0 => {
            // Zero or subnormal: the value is man * 2^-24.
            let magnitude = man as f32 * f32::from_bits(0x3380_0000);
            f32::from_bits(magnitude.to_bits() | sign)
        }
        0x1F => f32::from_bits(sign | 0x7F80_0000 | (man << 13)),
        _ => f32::from_bits(sign | ((exp + 112) << 23) | (man << 13)),
    }
}

/// Rounds to the nearest IEEE half-precision value, a tie going to the one whose last bit
/// is zero. A value beyond the largest half becomes infinity and one below half the
/// smallest becomes zero; the sign is kept either way.
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let fraction = bits & 0x7F_FFFF;
    let stored = ((bits >> 23) & 0xFF) as i32;
    if stored == 0xFF {
        return sign | 0x7C00 | if fraction != 0 { 0x200 } else { 0 };
    }
    // The value is 1.fraction times 2^exponent (an f32 too small for that form is far below
    // anything a half holds, and falls out as zero below).
    let exponent = stored - 127;
    if exponent > 15 {
        return sign | 0x7C00;
    }
    // Keeps `kept` and rounds on the `dropped` low bits of `all`.
    let round = |all: u32, dropped: u32| {
        let (kept, rest, middle) = (all >> dropped, all & ((1 << dropped) - 1), 1 << (dropped - 1));
        kept + u32::from(rest > middle || (rest == middle && kept & 1 == 1))
    };
    let magnitude = if exponent >= -14 {
        // An ordinary half: ten bits of fraction. Rounding up from all ones carries into the
        // exponent, and from the largest half into infinity, which is the right answer.
        round((((exponent + 15) as u32) << 23) | fraction, 13)
    } else if exponent >= -25 {
        // A tiny half counts in units of 2^-24.
        round(fraction | 0x80_0000, (-1 - exponent) as u32)
    } else {
        0
    };
    sign | magnitude as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_16_bit_float_survives_the_round_trip() {
        for h in 0..=u16::MAX {
            // A not-a-number comes back as one, not necessarily the same one.
            if (h >> 10) & 0x1F == 0x1F && h & 0x3FF != 0 {
                assert_eq!(f32_to_f16(f16_to_f32(h)) & 0x7C00, 0x7C00, "{h:#06x}");
                assert_ne!(f32_to_f16(f16_to_f32(h)) & 0x3FF, 0, "{h:#06x}");
            } else {
                assert_eq!(f32_to_f16(f16_to_f32(h)), h, "{h:#06x}");
            }
        }
    }

    #[test]
    fn a_float_between_two_16_bit_floats_goes_to_the_nearer_and_a_tie_to_the_even_one() {
        let up = |h: u16| f16_to_f32(h + 1);
        // Ordinary values, the largest, the smallest ordinary one, and the tiny ones below it.
        for h in [0x3C00u16, 0x3C01, 0x4248, 0x7BFE, 0x0400, 0x0401, 0x03FF, 0x0001, 0x0002, 0x0000] {
            let (low, high) = (f16_to_f32(h) as f64, up(h) as f64);
            let (quarter, middle, three) = (low + (high - low) / 4.0, (low + high) / 2.0, low + (high - low) * 0.75);
            assert_eq!(f32_to_f16(quarter as f32), h, "a quarter above {h:#06x}");
            assert_eq!(f32_to_f16(three as f32), h + 1, "three quarters above {h:#06x}");
            assert_eq!(f32_to_f16(middle as f32), if h & 1 == 0 { h } else { h + 1 }, "halfway above {h:#06x}");
            assert_eq!(f32_to_f16(-(middle as f32)), 0x8000 | if h & 1 == 0 { h } else { h + 1 }, "below -{h:#06x}");
        }
    }

    #[test]
    fn a_float_too_large_for_16_bits_becomes_infinity_and_one_too_small_becomes_zero() {
        assert_eq!(f32_to_f16(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16(65519.0), 0x7BFF);
        assert_eq!(f32_to_f16(65520.0), 0x7C00);
        // Twice the largest and a little more: infinity, not something that is no number.
        assert_eq!(f32_to_f16(100_000.0), 0x7C00);
        assert_eq!(f32_to_f16(-1.0e9), 0xFC00);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16(1.0e-9), 0x0000);
        assert_eq!(f32_to_f16(-1.0e-9), 0x8000);
        assert_eq!(f32_to_f16(f32::from_bits(1)), 0x0000);
    }

    #[test]
    fn e2m1_all_sixteen_codes() {
        let magnitudes = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        for (code, &m) in magnitudes.iter().enumerate() {
            assert_eq!(e2m1_to_f32(code as u8).to_bits(), f32::to_bits(m), "code {code}");
            // The top bit of the four is the sign, and zero keeps it.
            assert_eq!(e2m1_to_f32(code as u8 | 8).to_bits(), f32::to_bits(-m), "code {}", code | 8);
        }
        // Only the low four bits count.
        assert_eq!(e2m1_to_f32(0xF7), 6.0);
    }

    #[test]
    fn e4m3_known_values() {
        assert_eq!(e4m3_to_f32(0x00).to_bits(), 0.0f32.to_bits());
        assert_eq!(e4m3_to_f32(0x80).to_bits(), (-0.0f32).to_bits());
        // Smallest value: one eighth of 2^-6.
        assert_eq!(e4m3_to_f32(0x01), 0.001953125);
        // Largest value below the first full-precision one, then the first full-precision one.
        assert_eq!(e4m3_to_f32(0x07), 0.013671875);
        assert_eq!(e4m3_to_f32(0x08), 0.015625);
        assert_eq!(e4m3_to_f32(0x38), 1.0);
        assert_eq!(e4m3_to_f32(0x3C), 1.5);
        assert_eq!(e4m3_to_f32(0x40), 2.0);
        // The format has no infinity: the top exponent holds ordinary numbers up to 448.
        assert_eq!(e4m3_to_f32(0x78), 256.0);
        assert_eq!(e4m3_to_f32(0x7E), 448.0);
        assert_eq!(e4m3_to_f32(0xFE), -448.0);
        assert!(e4m3_to_f32(0x7F).is_nan() && e4m3_to_f32(0xFF).is_nan());
    }

    #[test]
    fn e8m0_scale_is_a_power_of_two() {
        assert_eq!(e8m0_to_f32(127), 1.0);
        assert_eq!(e8m0_to_f32(128), 2.0);
        assert_eq!(e8m0_to_f32(114), 2.0f32.powi(-13));
        assert_eq!(e8m0_to_f32(254), 2.0f32.powi(127));
        // Below the smallest ordinary f32 the powers of two are still exact.
        assert_eq!(e8m0_to_f32(0).to_bits(), 1 << 22);
        assert_eq!(e8m0_to_f32(1).to_bits(), 1 << 23);
        // 2^128 does not fit an f32.
        assert_eq!(e8m0_to_f32(255), f32::INFINITY);
    }

    #[test]
    fn bf16_known_values() {
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
        assert_eq!(bf16_to_f32(0xC000), -2.0);
        assert_eq!(bf16_to_f32(0x0000), 0.0);
        assert!(bf16_to_f32(0x7FC0).is_nan());
    }

    #[test]
    fn bf16_round_trip_rounds_to_nearest_even() {
        assert_eq!(f32_to_bf16(1.0), 0x3F80);
        // The low 16 bits are what narrowing drops; 0x8000 there is an exact tie.
        // 0x3F80 is even, so the tie stays; 0x3F81 is odd, so the tie rounds up to 0x3F82.
        assert_eq!(f32_to_bf16(f32::from_bits(0x3F80_8000)), 0x3F80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3F81_8000)), 0x3F82);
        // Just above a tie rounds up, just below rounds down.
        assert_eq!(f32_to_bf16(f32::from_bits(0x3F80_8001)), 0x3F81);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3F81_7FFF)), 0x3F81);
        assert_eq!(bf16_to_f32(f32_to_bf16(3.140625)), 3.140625);
    }

    #[test]
    fn bf16_from_f32_keeps_special_values() {
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
        assert_eq!(bf16_to_f32(f32_to_bf16(f32::INFINITY)), f32::INFINITY);
        assert_eq!(bf16_to_f32(f32_to_bf16(f32::NEG_INFINITY)), f32::NEG_INFINITY);
        // The largest f32 is closer to infinity than to the largest bf16.
        assert_eq!(bf16_to_f32(f32_to_bf16(f32::MAX)), f32::INFINITY);
        assert_eq!(f32_to_bf16(-0.0), 0x8000);
        // The largest finite bf16 survives a round trip, and the smallest tie rounds to (even) zero.
        assert_eq!(f32_to_bf16(bf16_to_f32(0x7F7F)), 0x7F7F);
        assert_eq!(f32_to_bf16(f32::from_bits(0x0000_8000)), 0x0000);
        assert_eq!(f32_to_bf16(f32::from_bits(0x0001_8000)), 0x0002);
    }

    #[test]
    fn f16_known_values() {
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24)); // smallest subnormal
        assert_eq!(f16_to_f32(0x8001), -(2f32.powi(-24)));
        assert_eq!(f16_to_f32(0x7BFF), 65504.0); // largest finite
        assert!(f16_to_f32(0x7C00).is_infinite());
        assert!(f16_to_f32(0x7E00).is_nan());
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
    }

    #[test]
    fn safetensors_names() {
        assert_eq!(DType::from_safetensors("BF16"), Some(DType::BF16));
        assert_eq!(DType::from_safetensors("F8_E4M3"), Some(DType::F8E4M3));
        assert_eq!(DType::from_safetensors("F8_E8M0"), Some(DType::F8E8M0));
        assert_eq!(DType::from_safetensors("I8"), Some(DType::I8));
        assert_eq!(DType::from_safetensors("I64"), Some(DType::I64));
        assert_eq!(DType::from_safetensors("Q4"), None);
        assert_eq!(DType::BF16.size_bytes(), 2);
        assert_eq!(DType::F32.size_bytes(), 4);
        assert_eq!(DType::F8E8M0.size_bytes(), 1);
        assert_eq!(DType::I8.size_bytes(), 1);
        assert_eq!(DType::U8.size_bytes(), 1);
    }

    #[test]
    fn every_e4m3_survives_the_round_trip_and_ties_go_to_even() {
        for b in 0..=u8::MAX {
            let v = e4m3_to_f32(b);
            if v.is_nan() {
                assert_eq!(f32_to_e4m3(v) & 0x7F, 0x7F, "{b:#04x}");
            } else {
                assert_eq!(f32_to_e4m3(v), b, "{b:#04x}");
            }
        }
        // Midpoints between adjacent positive E4M3 codes (normal and subnormal) round to even.
        for b in 0u8..0x7E {
            let (low, high) = (e4m3_to_f32(b), e4m3_to_f32(b + 1));
            let mid = 0.5 * (low + high);
            let want = if b & 1 == 0 { b } else { b + 1 };
            assert_eq!(f32_to_e4m3(mid), want, "mid above {b:#04x}");
            assert_eq!(f32_to_e4m3(-mid), 0x80 | want, "mid below -{b:#04x}");
        }
        // Saturation at ±448.0.
        assert_eq!(f32_to_e4m3(464.0), 0x7E);
        assert_eq!(f32_to_e4m3(-1000.0), 0xFE);
    }

    #[test]
    fn every_e2m1_survives_the_round_trip_and_ties_go_to_even() {
        for code in 0..16u8 {
            assert_eq!(f32_to_e2m1(e2m1_to_f32(code)), code, "code {code}");
        }
        // Exact midpoints round to the even code (0, 2, 4, 6).
        for (mid, want) in [(0.25, 0), (0.75, 2), (1.25, 2), (1.75, 4), (2.5, 4), (3.5, 6), (5.0, 6)] {
            assert_eq!(f32_to_e2m1(mid), want, "mid {mid}");
            assert_eq!(f32_to_e2m1(-mid), 8 | want, "mid -{mid}");
        }
        assert_eq!(f32_to_e2m1(5.01), 7);
        assert_eq!(f32_to_e2m1(100.0), 7);
        assert_eq!(f32_to_e2m1(-100.0), 15);
    }

    #[test]
    fn ue8m0_ceil_rounds_up_to_power_of_two() {
        assert_eq!(f32_to_ue8m0_ceil(1.0), 127);
        assert_eq!(f32_to_ue8m0_ceil(1.0001), 128);
        assert_eq!(f32_to_ue8m0_ceil(2.0), 128);
        assert_eq!(f32_to_ue8m0_ceil(0.5), 126);
        assert_eq!(f32_to_ue8m0_ceil(0.5001), 127);
        assert_eq!(f32_to_ue8m0_ceil(2.0f32.powi(-126)), 1);
        assert_eq!(f32_to_ue8m0_ceil(f32::from_bits(1 << 22)), 0);
        assert_eq!(f32_to_ue8m0_ceil(f32::from_bits((1 << 22) + 1)), 1);
        assert_eq!(f32_to_ue8m0_ceil(0.0), 0);
        assert_eq!(f32_to_ue8m0_ceil(f32::MAX), 254);
    }

    #[test]
    fn i64_safetensors_round_trip() {
        assert_eq!(DType::from_safetensors("I64"), Some(DType::I64));
        assert_eq!(DType::I64.size_bytes(), 8);
    }
}
