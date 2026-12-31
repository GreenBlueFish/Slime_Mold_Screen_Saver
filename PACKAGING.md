# Packaging the Windows screen saver (`.scr`)

Maintainer notes for producing the installable screen-saver artifact (R9.1, R9.2).

## 1. Build the release executable

```powershell
cargo build --release
```

This produces `target\release\slime_mold_screensaver.exe`. The release binary is
built for the Windows GUI subsystem (no console window appears when the screen
saver launches), and on Windows the `build.rs` script embeds version/product
metadata — product name, description, company, copyright, and version strings
drawn from the crate version — via the `winresource` build dependency. The icon
step is applied only when `assets/icon.ico` exists; the repo ships no icon, so it
is skipped by default.

The metadata embedding is Windows-only and build-only: on other platforms
`build.rs` is a no-op, and a missing Windows resource-compiler toolchain only
emits a warning rather than failing the build.

## 2. Create the `.scr` artifact

A `.scr` screen saver is just a PE executable with the `.scr` extension. Copy the
release binary:

```powershell
Copy-Item target\release\slime_mold_screensaver.exe SlimeMoldScreensaver.scr
```

## 3. Install

- Right-click `SlimeMoldScreensaver.scr` in Explorer and choose **Install**, or
- Copy it to `C:\Windows\System32` (or `C:\Windows\SysWOW64` for 32-bit hosts) so
  it appears in the Windows screen-saver settings dialog.

## Command-line flags

Windows invokes the screen saver with these flags, which the binary maps to its
run modes:

- `/s` — run full screen.
- `/p <hwnd>` — render the small preview into the settings dialog's preview
  window, where `<hwnd>` is the host window handle.
- `/c` and `/c:<hwnd>` — show the configuration dialog (modal to `<hwnd>` when
  supplied).
