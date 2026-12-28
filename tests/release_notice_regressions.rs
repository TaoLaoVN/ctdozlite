//! A custom build reports new upstream releases but never offers to install them.

use zalo_rust::updater::parse_github_release_value;

#[test]
fn new_release_is_reported_without_an_installable_asset() {
    let release = serde_json::json!({
        "tag_name": "v9.9.9",
        "name": "Bản 9.9.9",
        "html_url": "https://github.com/ctdoteam1110/ctdozlite/releases/tag/v9.9.9",
        "assets": [{
            "name": "ctdozlite-9.9.9-windows-x64.zip",
            "browser_download_url": "https://github.com/ctdoteam1110/ctdozlite/releases/download/v9.9.9/ctdozlite-9.9.9-windows-x64.zip",
            "size": 1000
        }]
    });
    let mut meta = parse_github_release_value(
        &release, "0.2.0", "ctdoteam1110/ctdozlite", "windows", "aarch64", false,
    );
    assert!(meta.download_url.is_some(), "upstream asset would be offered");

    meta.clear_install_asset();
    assert!(meta.has_update);
    assert_eq!(meta.latest_version, "9.9.9");
    assert!(meta.html_url.contains("v9.9.9"));
    assert!(meta.download_url.is_none() && meta.asset_name.is_none());
}
