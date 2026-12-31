//! Build script for the Windows `.scr` packaging step (R9.1, R9.2).
//!
//! On Windows it embeds version/product metadata — and an optional icon — into
//! the compiled executable so the packaged screen saver carries proper file
//! properties in Explorer and the screen-saver settings dialog.
//!
//! On every non-Windows target this is a no-op: the `winresource` build
//! dependency is declared only under `[target.'cfg(windows)'.build-dependencies]`,
//! and the block below is gated on `#[cfg(windows)]`, so `cargo build` /
//! `cargo test` still succeed everywhere. Even on Windows a failure to compile
//! the resource (for example, a missing resource-compiler toolchain) is
//! downgraded to a `cargo:warning` so developer builds never break.

fn main() {
    #[cfg(windows)]
    {
        let mut res = winresource::WindowsResource::new();
        res.set("ProductName", "Slime Mold Screen Saver");
        res.set(
            "FileDescription",
            "GPU-accelerated Physarum slime-mold screen saver",
        );
        res.set("CompanyName", "Slime Mold Screensaver");
        res.set("LegalCopyright", "Licensed under MIT OR Apache-2.0");

        // Version strings are sourced from the crate version so they stay in
        // sync with Cargo.toml automatically.
        res.set("FileVersion", env!("CARGO_PKG_VERSION"));
        res.set("ProductVersion", env!("CARGO_PKG_VERSION"));

        // The repo ships no icon; guard its presence so the optional icon step
        // is simply skipped when `assets/icon.ico` is absent instead of failing
        // the build.
        if std::path::Path::new("assets/icon.ico").exists() {
            res.set_icon("assets/icon.ico");
        }

        // Compiling resources requires a Windows resource compiler. If it is
        // unavailable, warn and continue rather than failing the whole build so
        // dev builds still work.
        if let Err(e) = res.compile() {
            println!("cargo:warning=winresource failed to embed metadata: {e}");
        }
    }
}
