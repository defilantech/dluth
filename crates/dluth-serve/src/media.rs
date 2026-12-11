//! Pure-Rust base64 decoding, FIPS 180-4 SHA-256 hashing, and inline media
//! `data:image/...` / `data:video/...` URI validation for multimodal chat requests.
//!
//! The server makes no outgoing connections, so remote `http://` and `https://` URLs are
//! always refused with a client-facing error.

/// Computes the FIPS 180-4 SHA-256 digest of `data`.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
        0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
        0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
        0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] =
        [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];

    let compress = |h: &mut [u32; 8], block: &[u8; 64]| {
        let mut w = [0u32; 64];
        for (i, chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    };

    let (full_blocks, rem) = data.as_chunks::<64>();
    for block in full_blocks {
        compress(&mut h, block);
    }
    let mut tail = [0u8; 64];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    if rem.len() >= 56 {
        compress(&mut h, &tail);
        tail = [0u8; 64];
    }
    let bit_len = (data.len() as u64).wrapping_mul(8);
    tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut h, &tail);

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Decodes standard RFC 4648 base64 (ignoring ASCII whitespace) up to `max_decoded` bytes.
pub fn decode_base64(input: &str, max_decoded: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut quad = [0u8; 4];
    let mut qlen = 0usize;
    let mut saw_pad = false;

    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if saw_pad {
            return Err("invalid base64: non-whitespace bytes follow padding".into());
        }
        quad[qlen] = b;
        qlen += 1;
        if qlen == 4 {
            let v0 = b64_val(quad[0]).ok_or_else(|| "invalid base64 character".to_string())?;
            let v1 = b64_val(quad[1]).ok_or_else(|| "invalid base64 character".to_string())?;
            let add = if quad[2] == b'=' {
                if quad[3] != b'=' {
                    return Err("invalid base64 padding".into());
                }
                saw_pad = true;
                1
            } else if quad[3] == b'=' {
                saw_pad = true;
                2
            } else {
                3
            };
            if out.len() + add > max_decoded {
                return Err(format!("decoded payload exceeds maximum size of {max_decoded} bytes"));
            }
            out.push((v0 << 2) | (v1 >> 4));
            if add >= 2 {
                let v2 = b64_val(quad[2]).ok_or_else(|| "invalid base64 character".to_string())?;
                out.push((v1 << 4) | (v2 >> 2));
                if add == 3 {
                    let v3 = b64_val(quad[3]).ok_or_else(|| "invalid base64 character".to_string())?;
                    out.push((v2 << 6) | v3);
                }
            }
            qlen = 0;
        }
    }
    if qlen != 0 {
        return Err("invalid base64: truncated trailing group".into());
    }
    Ok(out)
}

/// Validates and decodes an inline `data:image/<subtype>;base64,<payload>` URI, refusing
/// remote URLs and non-image schemes. Returns the raw image bytes and their SHA-256 digest.
pub fn parse_image_data_uri(url: &str, max_bytes: usize) -> Result<(Vec<u8>, [u8; 32]), String> {
    let trimmed = url.trim();
    let lower_prefix: String = trimmed.chars().take(16).map(|c| c.to_ascii_lowercase()).collect();
    if lower_prefix.starts_with("http://") || lower_prefix.starts_with("https://") {
        return Err("remote image URLs are not supported; pass a base64 data:image/... URI".into());
    }
    let Some((meta, payload)) = trimmed.split_once(',') else {
        return Err("image URL must be a base64 data:image/... URI".into());
    };
    let meta_lower = meta.to_ascii_lowercase();
    if !meta_lower.starts_with("data:image/") {
        return Err("image URL must use the data:image/... scheme".into());
    }
    if !meta_lower.ends_with(";base64") {
        return Err("image data URI must be base64-encoded (`;base64,`)".into());
    }
    let bytes = decode_base64(payload, max_bytes)?;
    if bytes.is_empty() {
        return Err("image data URI has an empty payload".into());
    }
    let digest = sha256(&bytes);
    Ok((bytes, digest))
}

/// Validates and decodes an inline `data:video/<subtype>;base64,<payload>` URI, refusing
/// remote URLs and unsupported video MIME types. Returns `(bytes, container_extension, sha256)`.
pub fn parse_video_data_uri(url: &str, max_bytes: usize) -> Result<(Vec<u8>, String, [u8; 32]), String> {
    let trimmed = url.trim();
    let lower_prefix: String = trimmed.chars().take(16).map(|c| c.to_ascii_lowercase()).collect();
    if lower_prefix.starts_with("http://") || lower_prefix.starts_with("https://") {
        return Err("remote video URLs are not supported; pass a base64 data:video/... URI or frame array".into());
    }
    let Some((meta, payload)) = trimmed.split_once(',') else {
        return Err("video URL must be a base64 data:video/... URI".into());
    };
    let meta_lower = meta.to_ascii_lowercase();
    if !meta_lower.starts_with("data:video/") {
        return Err("video URL must use the data:video/... scheme".into());
    }
    if !meta_lower.ends_with(";base64") {
        return Err("video data URI must be base64-encoded (`;base64,`)".into());
    }
    let subtype_part = &meta_lower["data:video/".len()..meta_lower.len() - ";base64".len()];
    let subtype = subtype_part.split(';').next().unwrap_or("").trim();
    let extension = match subtype {
        "mp4" | "m4v" => "mp4",
        "webm" => "webm",
        "quicktime" | "mov" => "mov",
        "x-matroska" | "matroska" | "mkv" => "mkv",
        other => {
            return Err(format!("unsupported video MIME subtype `video/{other}`; use mp4, webm, quicktime or matroska"))
        }
    };
    let bytes = decode_base64(payload, max_bytes)?;
    if bytes.is_empty() {
        return Err("video data URI has an empty payload".into());
    }
    let digest = sha256(&bytes);
    Ok((bytes, extension.to_string(), digest))
}

/// Computes a content-addressed SHA-256 digest over an ordered video frame array and its
/// optional `fps` metadata so distinct clips or frame rates never collide in the prefix cache.
pub fn hash_video_frames(frames: &[Vec<u8>], fps_bits: Option<u64>) -> [u8; 32] {
    let mut buf = Vec::with_capacity(40 + frames.len() * 40);
    buf.extend_from_slice(b"dluth-video-frames-v1\0");
    match fps_bits {
        Some(bits) => {
            buf.push(1);
            buf.extend_from_slice(&bits.to_le_bytes());
        }
        None => buf.push(0),
    }
    buf.extend_from_slice(&(frames.len() as u64).to_le_bytes());
    for frame in frames {
        buf.extend_from_slice(&(frame.len() as u64).to_le_bytes());
        buf.extend_from_slice(&sha256(frame));
    }
    sha256(&buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn sha256_matches_nist_fips_180_4_vectors() {
        assert_eq!(hex(&sha256(b"")), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(hex(&sha256(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(
            hex(&sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // 56-byte boundary triggers the two-block padding path.
        assert_eq!(hex(&sha256(&[b'a'; 56])), "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a");
    }

    #[test]
    fn base64_decodes_rfc4648_vectors_and_rejects_bad_input() {
        assert_eq!(decode_base64("", 16).unwrap(), b"");
        assert_eq!(decode_base64("Zg==", 16).unwrap(), b"f");
        assert_eq!(decode_base64("Zm8=", 16).unwrap(), b"fo");
        assert_eq!(decode_base64("Zm9v", 16).unwrap(), b"foo");
        assert_eq!(decode_base64("Zm9v\nYmFy", 16).unwrap(), b"foobar");
        assert!(decode_base64("Zm9v", 2).is_err());
        assert!(decode_base64("Zm=", 16).is_err());
        assert!(decode_base64("Z!==", 16).is_err());
        assert!(decode_base64("Zg==AAAA", 16).is_err());
    }

    #[test]
    fn parse_image_data_uri_accepts_base64_and_refuses_remote_urls() {
        let (bytes, digest) = parse_image_data_uri("data:image/png;base64,Zm9v", 1024).unwrap();
        assert_eq!(bytes, b"foo");
        assert_eq!(digest, sha256(b"foo"));

        let err = parse_image_data_uri("https://example.com/a.png", 1024).unwrap_err();
        assert!(err.contains("remote image URLs"), "{err}");
        let err = parse_image_data_uri("http://127.0.0.1/a.png", 1024).unwrap_err();
        assert!(err.contains("remote image URLs"), "{err}");
        assert!(parse_image_data_uri("file:///etc/passwd", 1024).is_err());
        assert!(parse_image_data_uri("data:text/plain;base64,Zm9v", 1024).is_err());
        assert!(parse_image_data_uri("data:image/png,raw", 1024).is_err());
        assert!(parse_image_data_uri("data:image/png;base64,", 1024).is_err());
    }

    #[test]
    fn parse_video_data_uri_accepts_base64_and_refuses_remote_urls() {
        let (bytes, ext, digest) = parse_video_data_uri("data:video/mp4;base64,Zm9v", 1024).unwrap();
        assert_eq!((bytes.as_slice(), ext.as_str(), digest), (&b"foo"[..], "mp4", sha256(b"foo")));

        let (_, ext_qt, _) = parse_video_data_uri("data:video/quicktime;codecs=avc1;base64,Zm9v", 1024).unwrap();
        assert_eq!(ext_qt, "mov");
        let (_, ext_webm, _) = parse_video_data_uri("data:video/webm;base64,Zm9v", 1024).unwrap();
        assert_eq!(ext_webm, "webm");
        let (_, ext_mkv, _) = parse_video_data_uri("data:video/x-matroska;base64,Zm9v", 1024).unwrap();
        assert_eq!(ext_mkv, "mkv");

        let err = parse_video_data_uri("https://example.com/clip.mp4", 1024).unwrap_err();
        assert!(err.contains("remote video URLs"), "{err}");
        let err = parse_video_data_uri("http://127.0.0.1/clip.mp4", 1024).unwrap_err();
        assert!(err.contains("remote video URLs"), "{err}");
        assert!(parse_video_data_uri("file:///etc/passwd", 1024).is_err());
        assert!(parse_video_data_uri("data:image/png;base64,Zm9v", 1024).is_err());
        assert!(parse_video_data_uri("data:video/avi;base64,Zm9v", 1024).is_err());
        assert!(parse_video_data_uri("data:video/mp4,raw", 1024).is_err());
        assert!(parse_video_data_uri("data:video/mp4;base64,", 1024).is_err());
    }

    #[test]
    fn hash_video_frames_distinguishes_order_content_and_fps() {
        let a = vec![b"frame1".to_vec(), b"frame2".to_vec()];
        let b = vec![b"frame2".to_vec(), b"frame1".to_vec()];
        let c = vec![b"frame1".to_vec(), b"frame3".to_vec()];
        assert_ne!(hash_video_frames(&a, None), hash_video_frames(&b, None));
        assert_ne!(hash_video_frames(&a, None), hash_video_frames(&c, None));
        assert_ne!(hash_video_frames(&a, None), hash_video_frames(&a, Some(2.0_f64.to_bits())));
        assert_ne!(hash_video_frames(&a, Some(2.0_f64.to_bits())), hash_video_frames(&a, Some(4.0_f64.to_bits())));
        assert_eq!(hash_video_frames(&a, Some(2.0_f64.to_bits())), hash_video_frames(&a, Some(2.0_f64.to_bits())));
    }
}
