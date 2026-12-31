//! Fork builds track and auto-update against this fork's GitHub Releases (`TaoLaoVN/ctdozlite`).

use zalo_rust::updater::{
    effective_include_beta, is_newer_semver, parse_github_release_value,
    select_best_github_release, FORK_GITHUB_REPO,
};

#[test]
fn fork_release_is_installable_on_windows_arm64_with_sha256() {
    assert_eq!(FORK_GITHUB_REPO, "TaoLaoVN/ctdozlite");

    let digest = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let release = serde_json::json!({
        "tag_name": "v0.2.2-beta-arm64.2",
        "prerelease": true,
        "name": "v0.2.2-beta-arm64.2",
        "html_url": "https://github.com/TaoLaoVN/ctdozlite/releases/tag/v0.2.2-beta-arm64.2",
        "assets": [
            {
                "name": "ctdozlite-v0.2.2-beta-arm64.2-windows-arm64.exe",
                "browser_download_url": "https://github.com/TaoLaoVN/ctdozlite/releases/download/v0.2.2-beta-arm64.2/ctdozlite-v0.2.2-beta-arm64.2-windows-arm64.exe",
                "size": 70_000_000,
                "digest": format!("sha256:{digest}")
            },
            {
                "name": "SHA256SUMS.txt",
                "browser_download_url": "https://github.com/TaoLaoVN/ctdozlite/releases/download/v0.2.2-beta-arm64.2/SHA256SUMS.txt",
                "size": 120
            }
        ]
    });

    let current_ver = "0.2.2-beta-arm64.1";
    let include_beta = effective_include_beta(current_ver, false);
    assert!(
        include_beta,
        "fork prerelease builds must automatically check fork prereleases"
    );

    let best = select_best_github_release(std::slice::from_ref(&release), include_beta);
    assert!(best.is_some());

    let meta = parse_github_release_value(
        &release,
        current_ver,
        FORK_GITHUB_REPO,
        "windows",
        "aarch64",
        include_beta,
    );
    assert!(meta.has_update);
    assert_eq!(meta.latest_version, "0.2.2-beta-arm64.2");
    assert_eq!(
        meta.asset_name.as_deref(),
        Some("ctdozlite-v0.2.2-beta-arm64.2-windows-arm64.exe")
    );
    assert!(meta
        .download_url
        .as_deref()
        .is_some_and(|u| u.starts_with("https://github.com/TaoLaoVN/ctdozlite/releases/")));
    assert_eq!(meta.expected_sha256.as_deref(), Some(digest));
    assert!(meta.sha256sums_url.is_some());
}

#[test]
fn fork_version_progression_does_not_loop_and_upgrades_cleanly() {
    assert!(is_newer_semver("0.2.2-beta-arm64.1", "0.2.1-beta3-arm64.1"));
    assert!(!is_newer_semver("0.2.2-beta-arm64.1", "0.2.2-beta-arm64.1"));
    assert!(is_newer_semver("0.2.2-beta-arm64.2", "0.2.2-beta-arm64.1"));
    assert!(is_newer_semver("0.2.2-beta2-arm64.1", "0.2.2-beta-arm64.1"));
    assert!(is_newer_semver("0.2.2", "0.2.2-beta-arm64.1"));
    assert!(!effective_include_beta("0.2.2", false));
    assert!(effective_include_beta("0.2.2", true));
}
