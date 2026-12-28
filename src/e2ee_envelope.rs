//! Recognition of end-to-end encrypted message envelopes delivered as plain chat text.
//!
//! Zalo hands linked devices the raw Signal protocol envelope (base64) in the ordinary
//! text field, with no flag marking it as encrypted. This client holds no E2EE device
//! keys, so the envelope can only be recognized, never decrypted. Stored text is left
//! untouched; only what is shown to the user goes through [`display_text`].

use base64::{
    engine::{general_purpose::GeneralPurposeConfig, DecodePaddingMode, GeneralPurpose},
    Engine,
};

/// Label shown wherever an encrypted envelope would otherwise appear as text.
pub const E2EE_PLACEHOLDER: &str = "Tin nhắn mã hóa đầu cuối, xem trên điện thoại";

/// Signal ciphertext type byte for a regular message.
const TYPE_WHISPER: u8 = 2;
/// Signal ciphertext type byte for a session-opening (pre-key) message.
const TYPE_PRE_KEY: u8 = 3;
/// Protocol version 3 in both nibbles.
const VERSION_3: u8 = 0x33;
/// Truncated HMAC appended after the protobuf body of a regular message.
const WHISPER_MAC_LEN: usize = 8;
/// Serialized Curve25519 public key: `0x05` type byte plus 32 key bytes.
const PUBLIC_KEY_LEN: usize = 33;

const BASE64_ANY_PADDING: GeneralPurpose = GeneralPurpose::new(
    &base64::alphabet::STANDARD,
    GeneralPurposeConfig::new().with_decode_padding_mode(DecodePaddingMode::Indifferent),
);

/// Return `true` when `text` is, in full, a base64 Signal protocol envelope.
///
/// The whole protobuf body must parse with the expected keys, so ordinary text or
/// unrelated base64 is not mistaken for an encrypted message.
pub fn is_e2ee_envelope(text: &str) -> bool {
    let text = text.trim();
    let text = text.strip_prefix("[Đã thu hồi] ").unwrap_or(text);
    // Base64 of `03 33` / `02 33`: cheap rejection, since this runs every GUI frame.
    if !(text.starts_with("AzM") || text.starts_with("AjM")) {
        return false;
    }
    let Ok(raw) = BASE64_ANY_PADDING.decode(text) else {
        return false;
    };
    match raw.as_slice() {
        [TYPE_PRE_KEY, VERSION_3, body @ ..] => has_envelope_fields(body, &[2, 3], 4),
        [TYPE_WHISPER, VERSION_3, body @ ..] if body.len() > WHISPER_MAC_LEN => {
            has_envelope_fields(&body[..body.len() - WHISPER_MAC_LEN], &[1], 4)
        }
        _ => false,
    }
}

/// Text to show for a message: the placeholder for an encrypted envelope, else `text`.
pub fn display_text(text: &str) -> &str {
    if is_e2ee_envelope(text) {
        E2EE_PLACEHOLDER
    } else {
        text
    }
}

/// Walk a protobuf body and require every `key_fields` entry to be a public key and
/// `payload_field` to be non-empty bytes, with nothing left over.
fn has_envelope_fields(mut body: &[u8], key_fields: &[u64], payload_field: u64) -> bool {
    let mut keys_found = 0;
    let mut payload_found = false;
    while !body.is_empty() {
        let Some(tag) = read_varint(&mut body) else {
            return false;
        };
        let field = tag >> 3;
        match tag & 7 {
            0 => {
                if read_varint(&mut body).is_none() {
                    return false;
                }
            }
            2 => {
                let Some(len) = read_varint(&mut body).and_then(|n| usize::try_from(n).ok()) else {
                    return false;
                };
                if len > body.len() {
                    return false;
                }
                let (value, rest) = body.split_at(len);
                body = rest;
                if key_fields.contains(&field) {
                    if value.len() != PUBLIC_KEY_LEN || value[0] != 0x05 {
                        return false;
                    }
                    keys_found += 1;
                } else if field == payload_field && !value.is_empty() {
                    payload_found = true;
                }
            }
            _ => return false,
        }
    }
    keys_found == key_fields.len() && payload_found
}

fn read_varint(input: &mut &[u8]) -> Option<u64> {
    let mut value = 0u64;
    for shift in (0..64).step_by(7) {
        let (&byte, rest) = input.split_first()?;
        *input = rest;
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Some(value);
        }
    }
    None
}
