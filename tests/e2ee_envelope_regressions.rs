//! Encrypted envelopes must never be shown to the user as message text.
//! All envelopes here are synthetic; none come from a real conversation.

use base64::{engine::general_purpose::STANDARD, Engine};
use zalo_rust::chat::{resolve_thread_preview_source, ChatMessage};
use zalo_rust::e2ee_envelope::{display_text, is_e2ee_envelope, E2EE_PLACEHOLDER};

fn bytes_field(field: u8, value: &[u8]) -> Vec<u8> {
    let mut out = vec![(field << 3) | 2, value.len() as u8];
    out.extend_from_slice(value);
    out
}

fn public_key(fill: u8) -> Vec<u8> {
    let mut key = vec![0x05];
    key.extend([fill; 32]);
    key
}

fn pre_key_envelope(ids_first: bool) -> Vec<u8> {
    let ids = [0x28, 0xef, 0x49, 0x30, 0x07];
    let mut fields = bytes_field(2, &public_key(0xa1));
    fields.extend(bytes_field(3, &public_key(0xb2)));
    fields.extend(bytes_field(4, &[0xc3; 67]));
    let mut out = vec![0x03, 0x33];
    if ids_first {
        out.extend(ids);
        out.extend(fields);
    } else {
        out.extend(fields);
        out.extend(ids);
    }
    out
}

fn whisper_envelope() -> Vec<u8> {
    let mut out = vec![0x02, 0x33];
    out.extend(bytes_field(1, &public_key(0xd4)));
    out.extend([0x10, 0x02, 0x18, 0x01]);
    out.extend(bytes_field(4, &[0xe5; 32]));
    out.extend([0xff; 8]);
    out
}

#[test]
fn recognizes_every_envelope_layout() {
    for raw in [
        pre_key_envelope(true),
        pre_key_envelope(false),
        whisper_envelope(),
    ] {
        let text = STANDARD.encode(&raw);
        assert!(is_e2ee_envelope(&text));
        assert!(is_e2ee_envelope(&format!(" {} \n", text.trim_end_matches('='))));
        assert!(is_e2ee_envelope(&format!("[Đã thu hồi] {text}")));
        assert_eq!(display_text(&text), E2EE_PLACEHOLDER);
    }
}

#[test]
fn ordinary_text_and_other_base64_stay_visible() {
    let mut truncated = pre_key_envelope(false);
    truncated.truncate(90);
    let mut bad_key = pre_key_envelope(false);
    bad_key[4] = 0x06;
    let samples = [
        String::new(),
        "AzM".to_string(),
        "AjM oi, mai gap nhe".to_string(),
        "AzMAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA".to_string(),
        "https://example.com/AzMabc".to_string(),
        STANDARD.encode(truncated),
        STANDARD.encode(bad_key),
        format!("mã: {}", STANDARD.encode(pre_key_envelope(true))),
    ];
    for text in &samples {
        assert!(!is_e2ee_envelope(text), "misread as encrypted: {text}");
        assert_eq!(display_text(text), text);
    }
}

#[test]
fn sidebar_preview_hides_envelope_with_or_without_loaded_messages() {
    let text = STANDARD.encode(pre_key_envelope(true));
    let msg = ChatMessage {
        text: text.clone(),
        ..Default::default()
    };
    assert_eq!(resolve_thread_preview_source(&text, None), E2EE_PLACEHOLDER);
    assert_eq!(
        resolve_thread_preview_source(&text, Some(&msg)),
        E2EE_PLACEHOLDER
    );
    assert_eq!(resolve_thread_preview_source("chào bạn", None), "chào bạn");
}
