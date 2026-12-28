//! AI digest: opt-in, transcript building, reply parsing and endpoint checks.
//! The model is a stub HTTP server on 127.0.0.1; nothing leaves this machine.

use std::io::{BufRead, BufReader, Read, Write};
use std::sync::mpsc::{channel, Receiver};

use zalo_rust::ai_digest::*;
use zalo_rust::llm::LlmEndpoint;
use zalo_rust::store::{MessageStore, StoredMessage};

const DAY: i64 = 86_400;
const NOW: i64 = 1_790_000_000;

fn msg(id: usize, ts: i64, sender: &str, text: &str, kind: &str) -> StoredMessage {
    StoredMessage {
        msg_id: id.to_string(),
        thread_id: "g1".into(),
        sender_id: "u".into(),
        sender_name: sender.into(),
        text: text.into(),
        msg_type: kind.into(),
        ts,
        is_outgoing: false,
        raw_json: String::new(),
    }
}

fn sample(id: &str) -> GroupSample {
    GroupSample { thread_id: id.into(), name: id.into(), lines: vec![] }
}

/// Serve `replies` one per request on localhost; the receiver yields each request body.
fn stub_model(replies: Vec<&'static str>) -> (LlmEndpoint, Receiver<String>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        for reply in replies {
            let (stream, _) = listener.accept().expect("accept");
            let mut reader = BufReader::new(stream);
            let mut length = 0;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).expect("header");
                if let Some(v) = line.to_lowercase().strip_prefix("content-length:") {
                    length = v.trim().parse().expect("length");
                }
                if line.trim().is_empty() {
                    break;
                }
            }
            let mut body = vec![0; length];
            reader.read_exact(&mut body).expect("body");
            tx.send(String::from_utf8(body).expect("utf8")).expect("send");
            let json = serde_json::json!({"choices":[{"message":{"content": reply}}]}).to_string();
            let mut stream = reader.into_inner();
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json}",
                json.len()
            )
            .expect("reply");
        }
    });
    let ep = LlmEndpoint {
        base_url: format!("http://{addr}/v1"),
        api_key: "test-key".into(),
        model: "test".into(),
        source: "settings".into(),
    };
    (ep, rx)
}

#[test]
fn groups_are_off_until_the_user_turns_them_on() {
    let mut store = MessageStore::open(":memory:").expect("store");
    assert!(!group_allowed(&store, "g1"));
    set_group_allowed(&mut store, "g1", true).expect("on");
    assert!(group_allowed(&store, "g1"));
    assert!(!group_allowed(&store, "g2"));
    set_group_allowed(&mut store, "g1", false).expect("off");
    assert!(!group_allowed(&store, "g1"));
}

#[test]
fn input_keeps_the_time_window_and_drops_noise() {
    let mut own = msg(5, NOW, "Me", "ok để tôi làm", "webchat");
    own.is_outgoing = true;
    let rows = vec![
        msg(1, NOW - 2 * DAY, "An", "tin cũ", "webchat"),
        msg(2, NOW * 1000, "An", "nộp\nbáo cáo", "webchat"),
        msg(3, NOW, "An", "[sticker]", "chat.sticker"),
        msg(4, NOW, "An", "https://cdn.example/secret.jpg", "chat.photo"),
        own,
        msg(6, NOW, "An", "https://example.com/bai-viet", "webchat"),
    ];
    let input = build_digest_input(&rows, (NOW - DAY) * 1000, false);
    assert_eq!((input.message_count, input.skipped, input.chunks.len()), (4, 0, 1));
    let text = &input.chunks[0];
    assert!(text.contains("An: nộp báo cáo\n"));
    assert!(text.contains("Tôi: ok để tôi làm"));
    assert!(text.contains("https://example.com/bai-viet"));
    assert!(!text.contains("tin cũ") && !text.contains("sticker") && !text.contains("secret"));
    let with_files = build_digest_input(&rows, (NOW - DAY) * 1000, true);
    assert!(with_files.chunks[0].contains("secret.jpg"));
}

#[test]
fn long_history_keeps_the_newest_and_reports_the_rest() {
    let body = "đ".repeat(1_400);
    let rows: Vec<_> = (0..300)
        .map(|i| msg(i, NOW + i as i64, "An", &format!("#{i}# {body}"), "webchat"))
        .collect();
    let input = build_digest_input(&rows, 0, false);
    assert_eq!(input.chunks.len(), 10);
    assert!(input.skipped > 0);
    assert_eq!(input.message_count + input.skipped, 300);
    assert!(input.chunks[9].contains("#299#"));
    assert!(!input.chunks.iter().any(|c| c.contains("#0#")));
}

#[test]
fn folder_reply_is_validated() {
    let samples = [sample("a"), sample("b"), sample("c")];
    let reply = "```json\n{\"folders\":[{\"name\":\" Công việc \",\"groups\":[1,99,0]},\
                 {\"name\":\"công việc\",\"groups\":[2,1]},{\"name\":\"\",\"groups\":[3]},\
                 {\"name\":\"Trống\",\"groups\":[]}]}\n```";
    let got = parse_folder_reply(reply, &samples).expect("parse");
    assert_eq!(
        got,
        vec![FolderSuggestion { name: "Công việc".into(), thread_ids: vec!["a".into(), "b".into()] }]
    );
    assert!(parse_folder_reply("xin lỗi", &samples).is_err());
    assert!(parse_folder_reply("{hỏng}", &samples).is_err());
}

#[test]
fn only_https_or_this_computer() {
    for ok in ["https://api.anthropic.com/v1", "http://127.0.0.1:11434/v1", "http://localhost:1/v1"] {
        assert!(validate_base_url(ok).is_ok(), "{ok}");
    }
    for bad in ["http://api.example.com/v1", "http://127.0.0.1.evil.example/v1", "ftp://localhost", ""] {
        assert!(validate_base_url(bad).is_err(), "{bad}");
    }
}

#[tokio::test]
async fn long_group_is_summarized_in_parts_then_merged() {
    let (ep, requests) = stub_model(vec!["phần một", "phần hai", " bản gộp \n"]);
    let input = DigestInput {
        chunks: vec!["tin A\n".into(), "tin B\n".into()],
        message_count: 2,
        skipped: 0,
    };
    let mut steps = Vec::new();
    let out = summarize_group(&ep, "Nhóm X", &input, |d, t| {
        steps.push((d, t));
        true
    })
    .await
    .expect("summary");
    assert_eq!(out, "bản gộp");
    assert_eq!(steps, vec![(0, 3), (1, 3), (2, 3)]);
    let bodies: Vec<String> = requests.iter().take(3).collect();
    assert!(bodies[0].contains("tin A") && !bodies[0].contains("tin B"));
    assert!(bodies[2].contains("phần một") && bodies[2].contains("phần hai"));
}

#[tokio::test]
async fn stop_sends_nothing_more() {
    let (ep, requests) = stub_model(vec!["không được gọi"]);
    let input = DigestInput { chunks: vec!["tin".into()], message_count: 1, skipped: 0 };
    assert!(summarize_group(&ep, "X", &input, |_, _| false).await.is_err());
    assert!(requests.try_recv().is_err());
}

#[tokio::test]
async fn folders_are_suggested_from_the_model_reply() {
    let (ep, requests) = stub_model(vec!["{\"folders\":[{\"name\":\"Gia đình\",\"groups\":[2]}]}"]);
    let got = suggest_folders(&ep, &[sample("a"), sample("b")], &["Công việc".into()], |_, _| true)
        .await
        .expect("folders");
    assert_eq!(got, vec![FolderSuggestion { name: "Gia đình".into(), thread_ids: vec!["b".into()] }]);
    assert!(requests.recv().expect("request").contains("Công việc"));
}

#[cfg(windows)]
#[test]
fn api_key_file_is_encrypted() {
    let path = std::env::temp_dir().join(format!("ctdoz-key-{}.json", std::process::id()));
    zalo_rust::auth::write_key_file(&path, " sk-test-only ").expect("write");
    let raw = std::fs::read_to_string(&path).expect("raw");
    let key = zalo_rust::auth::read_key_file(&path);
    std::fs::write(&path, "{\"key\":\"plain\"}").expect("plain");
    let plain = zalo_rust::auth::read_key_file(&path);
    let _ = std::fs::remove_file(&path);
    assert!(!raw.contains("sk-test-only"));
    assert_eq!(key.expect("key"), "sk-test-only");
    assert!(plain.is_err());
}
