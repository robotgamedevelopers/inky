//! Embeds the commit a binary was built from as `INKY_BUILD_SHA` (reported by `/health` as `build_sha`).
//!
//! An `INKY_BUILD_SHA` already in the build environment wins, so a release or packager can pin it, or set it
//! empty to embed nothing. Unset, the checkout's `git rev-parse HEAD` is used when there is a git checkout and
//! a `git` to ask; a crates.io source tree has neither, and the binary then reports `unknown`. The build never
//! fails for want of git.

use std::path::{Path, PathBuf};
use std::process::Command;

fn git(dir: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git").arg("-C").arg(dir).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8(out.stdout).ok()?;
    let text = text.trim();
    (!text.is_empty()).then(|| text.to_string())
}

fn main() {
    println!("cargo:rerun-if-env-changed=INKY_BUILD_SHA");
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var_os("INKY_BUILD_SHA").is_some() {
        return;
    }
    let Some(dir) = std::env::var_os("CARGO_MANIFEST_DIR").map(PathBuf::from) else { return };
    // Only the checkout this crate is the top of: a packaged crate unpacked inside some other repository must
    // not report that repository's commit.
    let top = git(&dir, &["rev-parse", "--show-toplevel"]).map(PathBuf::from);
    let same = |a: &Path, b: &Path| a.canonicalize().ok().zip(b.canonicalize().ok()).is_some_and(|(a, b)| a == b);
    if !top.is_some_and(|t| same(&t, &dir)) {
        return;
    }
    let Some(sha) = git(&dir, &["rev-parse", "--verify", "HEAD"]) else { return };
    if !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return;
    }
    // Rebuild when HEAD moves: HEAD itself (a checkout), the branch it names (a commit), and packed-refs.
    for path in ["HEAD", "packed-refs"] {
        if let Some(p) = git(&dir, &["rev-parse", "--git-path", path]) {
            println!("cargo:rerun-if-changed={}", dir.join(p).display());
        }
    }
    if let Some(branch) = git(&dir, &["symbolic-ref", "-q", "HEAD"]) {
        if let Some(p) = git(&dir, &["rev-parse", "--git-path", &branch]) {
            println!("cargo:rerun-if-changed={}", dir.join(p).display());
        }
    }
    println!("cargo:rustc-env=INKY_BUILD_SHA={sha}");
}
