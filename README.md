# Slime Mold Screen Saver

A Windows screen saver that simulates *Physarum* slime mold. Large numbers of simple agents follow and lay down trails, and vein-like networks grow out of that. Written in Rust. It runs on the GPU with wgpu compute shaders and falls back to the CPU if there's no suitable GPU.

## Build and install

You need [Rust](https://rustup.rs) on Windows.

```powershell
cargo build --release
Copy-Item target\release\slime_mold_screensaver.exe SlimeMoldScreensaver.scr
```

Then right-click `SlimeMoldScreensaver.scr` and choose **Install**. More detail is in [PACKAGING.md](PACKAGING.md).

To try it without installing: `cargo run --release -- /s`

## Changing how it looks

- Edit `%APPDATA%\SlimeMoldScreensaver\settings.json`. Every option is in [SETTINGS.md](SETTINGS.md), including multiple species, rainbow colors and rotating between presets.
- Or tune it live with `cargo run --release --bin debug_viewer`. Keys are in [CONTROLS.md](CONTROLS.md).

## Known gaps

- The **Settings** button in Windows doesn't open anything yet, so edit the JSON file instead.
- The small preview in the Windows screen saver dialog is blank.
- Only the primary monitor is used.
- Three test files (`settings_loader_units`, `settings_prop_clamp`, `settings_prop_roundtrip`) don't compile, because they predate the `rainbow` and `rotation` settings. Plain `cargo test` stops on them.
