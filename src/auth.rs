//! API key storage for LLM providers (ctdozlite's own auth, NOT opencode's).
//!
//! Priority: env (`CTDOZ_API_KEY` / per-vendor `<NAME>_API_KEY`) → OS keychain
//! (`ctdozlite/llm-api-key`) → settings field. Never reads another app's auth files.
//!
//! Commands (via `zlite --auth ...`):
//! - `status` [provider] : where the key would come from (value masked).
//! - `set <key>` : store in OS keychain.
//! - `clear` : delete from keychain.

#[cfg(target_os = "macos")]
use anyhow::Context;
use anyhow::Result;

pub const SERVICE: &str = "ctdozlite";
pub const ACCOUNT: &str = "llm-api-key";

/// Where the effective key came from (value never logged).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeySource {
    Env,
    Keychain,
    Vault,
    Settings,
    None,
}

/// Resolve the effective key. `settings_key`: value from app_settings.json.
/// If `env_name` is Some, that env var wins over generic `CTDOZ_API_KEY`.
pub fn resolve_key_for(settings_key: &str, env_name: Option<&str>) -> (String, KeySource) {
    if let Some(name) = env_name {
        if let Ok(k) = std::env::var(name) {
            if !k.trim().is_empty() {
                return (k, KeySource::Env);
            }
        }
    }
    if let Ok(k) = std::env::var("CTDOZ_API_KEY") {
        if !k.trim().is_empty() {
            return (k, KeySource::Env);
        }
    }
    if let Ok(k) = keychain_get() {
        if !k.trim().is_empty() {
            return (k, KeySource::Keychain);
        }
    }
    if let Some(k) = crate::ctdo_vault::load_llm_api_key() {
        return (k, KeySource::Vault);
    }
    if !settings_key.trim().is_empty() {
        return (settings_key.trim().to_string(), KeySource::Settings);
    }
    (String::new(), KeySource::None)
}

/// Back-compat: generic resolution without vendor env.
pub fn resolve_key(settings_key: &str) -> (String, KeySource) {
    resolve_key_for(settings_key, None)
}

/// Resolve only where an effective LLM key would come from, without returning the secret value.
pub fn resolve_key_source(settings_key: &str) -> KeySource {
    if std::env::var("CTDOZ_API_KEY")
        .ok()
        .is_some_and(|k| !k.trim().is_empty())
    {
        return KeySource::Env;
    }
    if keychain_get().ok().is_some_and(|k| !k.trim().is_empty()) {
        return KeySource::Keychain;
    }
    if crate::ctdo_vault::has_vault_llm_entry() {
        return KeySource::Vault;
    }
    if !settings_key.trim().is_empty() {
        return KeySource::Settings;
    }
    KeySource::None
}

pub fn describe_source(s: KeySource) -> &'static str {
    match s {
        KeySource::Env => "env",
        KeySource::Keychain => "kho mã hoá của máy (ctdozlite/llm-api-key)",
        KeySource::Vault => "secrets.ctdo (AES-256-GCM)",
        KeySource::Settings => "app_settings.json (khuyên dời sang keychain)",
        KeySource::None => "chưa có",
    }
}

#[cfg(target_os = "macos")]
pub fn keychain_get() -> Result<String> {
    let out = std::process::Command::new("security")
        .args(["find-generic-password", "-s", SERVICE, "-a", ACCOUNT, "-w"])
        .output()
        .context("gọi security thất bại")?;
    if !out.status.success() {
        anyhow::bail!("keychain: chưa lưu (dùng --auth set)");
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

#[cfg(target_os = "macos")]
pub fn keychain_set(key: &str) -> Result<()> {
    let _ = std::process::Command::new("security")
        .args(["delete-generic-password", "-s", SERVICE, "-a", ACCOUNT])
        .output();
    let st = std::process::Command::new("security")
        .args(["add-generic-password", "-s", SERVICE, "-a", ACCOUNT, "-w", key])
        .status()
        .context("gọi security thất bại")?;
    if !st.success() {
        anyhow::bail!("keychain: lưu thất bại");
    }
    Ok(())
}

#[cfg(target_os = "macos")]
pub fn keychain_clear() -> Result<()> {
    let st = std::process::Command::new("security")
        .args(["delete-generic-password", "-s", SERVICE, "-a", ACCOUNT])
        .status()
        .context("gọi security thất bại")?;
    if !st.success() {
        anyhow::bail!("keychain: không có gì để xóa (hoặc lỗi)");
    }
    Ok(())
}

/// Encrypted key file in the data folder (DPAPI on Windows), same vault as the login session.
#[cfg(not(target_os = "macos"))]
pub const KEY_FILE: &str = "llm_api_key.vault.json";

#[cfg(not(target_os = "macos"))]
pub fn keychain_get() -> Result<String> {
    read_key_file(std::path::Path::new(KEY_FILE))
}

#[cfg(not(target_os = "macos"))]
pub fn keychain_set(key: &str) -> Result<()> {
    write_key_file(std::path::Path::new(KEY_FILE), key)
}

#[cfg(not(target_os = "macos"))]
pub fn keychain_clear() -> Result<()> {
    std::fs::remove_file(KEY_FILE)
        .map_err(|e| anyhow::anyhow!("không xoá được API key đã lưu: {e}"))
}

#[cfg(not(target_os = "macos"))]
pub fn read_key_file(path: &std::path::Path) -> Result<String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| anyhow::anyhow!("chưa lưu API key: {e}"))?;
    let opened = crate::session_vault::open_session_json(&raw)?;
    if opened.was_legacy_plaintext {
        anyhow::bail!("tệp API key không được mã hoá");
    }
    Ok(opened.plaintext.trim().to_string())
}

#[cfg(not(target_os = "macos"))]
pub fn write_key_file(path: &std::path::Path, key: &str) -> Result<()> {
    let sealed = crate::session_vault::seal_session_json(key.trim().as_bytes())?;
    crate::data_dir::write_private_atomic(path, &sealed)
}

pub fn mask(key: &str) -> String {
    if key.trim().is_empty() {
        "(trống)".to_string()
    } else {
        "•••• (đã cấu hình)".to_string()
    }
}
