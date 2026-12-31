# Implementation Plan: Slime Mold Screen Saver

## Overview

This plan builds the GPU-accelerated Physarum slime-mold screen saver in Rust in dependency order: scaffold the crate and module layout first, then the pure headless core (argument parsing, settings validation, simulation math) with property-based tests implementing the design's Correctness Properties, then the CPU backend (rayon) over the shared math, then the GPU backend (wgpu WGSL), then the window/display manager and input/lifecycle controller, then the `.scr` entry-point wiring, config dialog, logging, and Windows packaging. Each task wires its output into the growing whole so no code is orphaned, and a final end-to-end integration task ties the full `.scr` run modes together.

The pure simulation core and the settings/argument logic are the reference contract and carry the property tests (Properties 1–11). GPU surface, windowing, multi-monitor, dialog, and timing behavior are covered by unit, integration, and smoke tests rather than property tests, per the design's Testing Strategy.

## Tasks

- [x] 1. Scaffold the Rust crate, module layout, and dependencies
  - Create a `cargo` binary crate `slime_mold_screensaver` with `main.rs` declaring `#![windows_subsystem = "windows"]` (GUI subsystem, no console) gated so tests still build.
  - Add dependencies in `Cargo.toml`: `wgpu`, `winit`, `rayon`, `serde` (derive), `serde_json`, `raw-window-handle`, `directories` (or `dirs`), and `windows` (feature-gated for Win32 preview/dialog); add `proptest` as a dev-dependency.
  - Create the module layout matching the design: `entry` (arg parsing), `settings` (loader + schema), `backend` (selector), `sim` (core: `engine` trait, `sim_math`, data models), `gpu` (wgpu backend), `cpu` (rayon backend), `renderer`, `display` (window/display manager), `lifecycle` (input/lifecycle controller), `log` (logger), `config_dialog`.
  - Define empty/stub public types and signatures only (`RunMode`, `Settings`, `SimulationEngine` trait, `Agent`, trail-map types) so later tasks fill them in; ensure `cargo build` and `cargo test` compile.
  - _Requirements: 9.1, 3.6_

- [x] 2. Implement argument parsing into run modes
  - [x] 2.1 Implement `parse_args` and `parse_hwnd` with the R1 mapping
    - Implement `RunMode` (`FullScreen`, `Preview(hwnd)`, `Config(Option<hwnd>)`, `Exit`) and `pub fn parse_args(args: &[String]) -> RunMode` normalizing the leading flag to lowercase.
    - Handle `/s` → FullScreen; `/p <hwnd>` and `/p:<hwnd>` → Preview or Exit on invalid/missing hwnd; `/c` and no-args → Config(None); `/c:<hwnd>` → Config(Some) or Config(None) on invalid hwnd; any unknown flag → Config(None).
    - Implement `parse_hwnd` accepting decimal and `0x` hex, rejecting zero/non-numeric.
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.10, 9.5_
  - [x] 2.2 Write property test for argument parsing
    - **Property 5: Argument parsing maps every command line to the correct run mode**
    - **Validates: Requirements 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.10, 9.5**
    - At least 100 iterations; tag `// Feature: slime-mold-screensaver, Property 5`.
  - [x] 2.3 Write unit tests for argument parser edge cases
    - Exact strings `/S`, `/P 0x1F`, `/c:0`, empty args, `/p` alone, unknown flags.
    - _Requirements: 1.4, 1.6, 1.10, 9.5_

- [x] 3. Implement the settings schema, defaults, and logger
  - [x] 3.1 Define the `Settings` schema, per-field ranges, and built-in defaults
    - Define strict `Settings` (global + `Vec<Species>`) and a loosely-typed "raw" intermediate with all-optional fields, with `serde` derives.
    - Encode every documented range and default (resolutionScale, backendPreference, monitorMode, cpuReducedResolution, cpuReducedAgentCount, and all per-species fields incl. color and agentCount) as constants.
    - _Requirements: 7.8, 4.2, 3.3, 3.4, 6.3_
  - [x] 3.2 Implement the non-fatal logger to a user-writable path
    - Append-only writer to `%APPDATA%\SlimeMoldScreensaver\screensaver.log` resolved via `directories`/`dirs`; all write failures are swallowed and never propagate.
    - Expose a logging entry point the settings loader, backend selector, engines, and display manager all call.
    - _Requirements: 11.6, 2.9_

- [x] 4. Implement the settings loader with validation, clamping, and defaults
  - [x] 4.1 Implement `load_settings` field validation and substitution
    - Resolve the config path, read the file; on missing file create it with defaults, on fs error use in-memory defaults and log, on unparseable JSON use all defaults and log.
    - For each field apply default-on-missing, default-on-wrong-type (log rejected value), default-on-out-of-range (log); clamp-on-exceed for agent counts / total count / resolution scale that exceed the backend max (log original + clamped + field).
    - Handle species: count 0 → default set, >8 → clamp to 8 and log, per-species bad field → default for that field and log.
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7, 7.8, 4.2, 4.5, 6.1, 6.2, 6.4, 6.7, 3.3, 3.4, 3.5_
  - [x] 4.2 Write property test: validation yields in-range, fully-populated settings
    - **Property 1: Settings validation yields in-range, fully-populated settings**
    - **Validates: Requirements 7.5, 7.6, 7.7, 7.8, 6.1, 6.2, 6.4, 6.7, 4.2, 3.3, 3.4, 3.5**
    - At least 100 iterations; tag `// Feature: slime-mold-screensaver, Property 1`.
  - [x] 4.3 Write property test: validation is idempotent
    - **Property 2: Settings validation is idempotent**
    - **Validates: Requirements 7.5, 7.6, 7.7**
    - At least 100 iterations; tag `// Feature: slime-mold-screensaver, Property 2`.
  - [x] 4.4 Write property test: settings round-trip through JSON
    - **Property 3: Settings round-trip through JSON**
    - **Validates: Requirements 7.1, 7.9**
    - At least 100 iterations; tag `// Feature: slime-mold-screensaver, Property 3`.
  - [x] 4.5 Write property test: clamp-on-exceed records and bounds the value
    - **Property 4: Clamp-on-exceed records and bounds the value**
    - **Validates: Requirements 4.4, 4.5**
    - At least 100 iterations; tag `// Feature: slime-mold-screensaver, Property 4`.
  - [x] 4.6 Write unit tests for loader edge cases
    - Missing file creates defaults; unparseable JSON → defaults; species count 0 → default set, 9 → clamped to 8.
    - _Requirements: 7.2, 7.4, 6.2, 6.7_

- [x] 5. Checkpoint - pure arg/settings core
  - Ensure all tests pass, ask the user if questions arise.

- [x] 6. Implement the pure simulation math and data models (`sim_math`)
  - [x] 6.1 Define `Agent` and `Trail_Map` data models
    - Implement `Agent { x, y, heading, species }` (16-byte layout) and the double-buffered trail map holding intensity (`f32`) and species-id (`u32`) channels for CPU, with views usable by the pure math.
    - _Requirements: 5.10, 6.6_
  - [x] 6.2 Implement `sense_sample` and `tie_break_left`
    - `sense_sample`: mean intensity over the `sensorSize × sensorSize` square centered on the sensor position, clamped to bounds.
    - `tie_break_left`: deterministic hash PRNG of `(agent_index, frame_index)`.
    - _Requirements: 5.1, 5.4_
  - [x] 6.3 Implement `steer` with tolerance and tie handling
    - Forward tied-for-max within 1e-4 → heading unchanged; only left&right tied → turn left/right by `tie_break_left`; otherwise rotate toward single strongest sensor; all turns scaled by `turnSpeed * dt`.
    - _Requirements: 5.2, 5.3, 5.4_
  - [x] 6.4 Implement `move_and_reflect`
    - Advance by `moveSpeed * dt` along heading; on out-of-bounds clamp to nearest boundary point and reflect heading about the crossed axis (negate X for vertical wall, Y for horizontal wall).
    - _Requirements: 5.5, 5.9_
  - [x] 6.5 Implement `decay_cell` and `diffuse_cell`
    - `decay_cell`: multiply by `clamp(1 - decayRate*dt, 0, 1)`, result clamped to [0,1].
    - `diffuse_cell`: move center toward 8-neighbor mean by `diffuseRate*dt`, clamped to [0,1].
    - _Requirements: 5.7, 5.8_
  - [x] 6.6 Write property test: intensity stays within [0,1]
    - **Property 6: Trail-map intensity stays within [0,1]**
    - **Validates: Requirements 5.6, 5.7, 5.8**
    - At least 100 iterations; tag `// Feature: slime-mold-screensaver, Property 6`.
  - [x] 6.7 Write property test: decay is monotonic non-increasing
    - **Property 7: Decay is monotonic non-increasing without deposits**
    - **Validates: Requirements 5.7**
    - At least 100 iterations; tag `// Feature: slime-mold-screensaver, Property 7`.
  - [x] 6.8 Write property test: agents remain within bounds after move + reflection
    - **Property 8: Agents remain within bounds after move + reflection**
    - **Validates: Requirements 5.9**
    - At least 100 iterations; tag `// Feature: slime-mold-screensaver, Property 8`.
  - [x] 6.9 Write property test: tie-breaking is deterministic
    - **Property 9: Tie-breaking is deterministic**
    - **Validates: Requirements 5.4**
    - At least 100 iterations; tag `// Feature: slime-mold-screensaver, Property 9`.
  - [x] 6.10 Write property test: forward-tie leaves heading unchanged
    - **Property 10: Forward-tie leaves heading unchanged**
    - **Validates: Requirements 5.3**
    - At least 100 iterations; tag `// Feature: slime-mold-screensaver, Property 10`.
  - [x] 6.11 Write unit tests for math edge cases
    - Corner hits (both axes crossed in one step), zero-length moves, sensor sampling at map edges (clamped squares).
    - _Requirements: 5.1, 5.9_

- [x] 7. Define the `SimulationEngine` trait and per-frame pipeline contract
  - Finalize `SimulationEngine` (`new`, `step`, `render`, `shutdown`) and `RenderTarget`/`SurfaceError` types so both backends and the renderer are backend-agnostic.
  - Implement the shared per-frame ordering (sense → steer → move → deposit → decay → diffuse) as a reusable sequence calling `sim_math`, with `dt` clamped to ≤ 0.1 s.
  - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8, 5.9, 3.6_

- [x] 8. Implement the CPU backend over the shared math
  - [x] 8.1 Implement `CpuSimulation` with rayon parallel passes
    - Implement `SimulationEngine` for `CpuSimulation`: seed agents/trail map at reduced resolution and agent count; `agents.par_iter_mut()` for sense/steer/move; race-free deposit (reduce or atomic bit-cast); `par_chunks_mut` double-buffered decay+diffuse; per-cell species-owned decay/diffuse rate.
    - Use `cpuReducedResolution`/`cpuReducedAgentCount` from settings with the documented defaults; simulate all configured species concurrently; carry per-agent species parameters.
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.6, 6.3, 6.5, 5.1, 5.2, 5.5, 5.6, 5.7, 5.8, 5.9_
  - [x] 8.2 Write unit tests for CPU deposit/decay/diffuse wiring
    - Verify parallel passes equal a single-threaded reference over the same `sim_math` on a small grid.
    - _Requirements: 3.1, 3.6_

- [x] 9. Implement the renderer mapping trail map to a colored frame
  - Implement `Renderer` that colors each cell by `species[cell.species].color * cell.intensity` (most-recent-depositor owns color) and presents to the bound surface; include a solid-black blanking render path.
  - Wire the renderer to accept frames from any `SimulationEngine::render` target.
  - _Requirements: 5.10, 6.6, 8.2_

- [x] 10. Checkpoint - headless CPU engine renders
  - Ensure all tests pass, ask the user if questions arise.

- [x] 11. Implement the GPU backend (wgpu WGSL compute + render)
  - [x] 11.1 Author the WGSL shaders transcribing `sim_math`
    - `agent_update` (workgroup 64: sense/steer/move + additive deposit, last-writer species), `decay_diffuse` (8×8 tiles, ping-pong intensity + species forward), and the `render` full-screen pass coloring by species+intensity.
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8, 5.9, 5.10, 6.6_
  - [x] 11.2 Implement `GpuSimulation` device, buffers, and dispatch
    - Implement `SimulationEngine` for `GpuSimulation`: create device/queue/pipelines once before first frame; agent storage buffer `total_agents*16`; two intensity textures + two species textures ping-ponged; dispatch `ceil(agents/64)` and `ceil(w/8)×ceil(h/8)`; keep all state resident (no per-frame host↔device transfer).
    - Seed agents on-device where possible; support 1,000,000–20,000,000 total agents with clamp-and-log against `max_storage_buffer_binding_size`.
    - _Requirements: 4.1, 4.3, 4.4, 4.5, 3.6, 6.5_
  - [x] 11.3 Write property test: GPU and CPU math equivalence
    - **Property 11: GPU and CPU math are equivalent at matching scale**
    - **Validates: Requirements 3.6, 5.1, 5.2, 5.5, 5.6, 5.7, 5.8**
    - Run the shared/transcribed math functions (no live adapter) against the CPU functions; at least 100 iterations; tag `// Feature: slime-mold-screensaver, Property 11`.

- [x] 12. Implement the backend selector and fallback tree
  - [x] 12.1 Implement `select_backend` adapter enumeration and scoring
    - Honor `backendPreference == cpu` (skip enumeration); enumerate all backends incl. Vulkan/DX12 across all vendors; filter suitable adapters (storage buffers, read-write/ping-pong textures, workgroup ≥ 64); score discrete > integrated > virtual/cpu, tie-break on `max_storage_buffer_binding_size`; vendor never excludes.
    - Empty/failed enumeration → CPU + log; no suitable adapter → CPU + log; chosen adapter → log backend + adapter name; device-creation failure re-enters forced-CPU exactly once.
    - Return a boxed `dyn SimulationEngine` per display so callers never branch on backend.
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 11.1, 10.4_
  - [x] 12.2 Write integration/example tests for backend selection
    - On a machine with/without a GPU (1–2 examples): verify discrete preference, CPU fallback, and the backend/adapter-name logging.
    - _Requirements: 2.4, 2.7, 2.8, 2.9_

- [x] 13. Implement the window/display manager (winit)
  - [x] 13.1 Implement full-screen per-monitor, primary-only, and single-display modes
    - Enumerate monitors via `available_monitors()`; create one full-screen window+surface+engine+renderer per display (per-monitor), each independently seeded, covering full pixel bounds, all up within 2 s; primary-only renders primary and blanks others; single display always renders regardless of mode.
    - _Requirements: 1.1, 8.1, 8.2, 8.4_
  - [x] 13.2 Implement the preview child window via raw window handle
    - Wrap the `/p` HWND in a `raw-window-handle` Win32 handle, create a wgpu surface against it at the preview client size, seed at small scale; poll `IsWindow(hwnd)` and terminate when destroyed.
    - _Requirements: 1.2, 1.9, 9.4_
  - [x] 13.3 Implement multi-monitor graceful fallback and blanking
    - If per-monitor init fails on any display, fall back to primary-only, blank all others, log each failed display id + reason, and keep running without terminating.
    - _Requirements: 8.3_
  - [x] 13.4 Implement surface-loss recovery
    - On lost surface, recreate up to 3 times (each ≤ 2 s); on success resume + log; on 3 failures terminate that display only, log, leave others running.
    - _Requirements: 11.2, 11.3, 11.4_
  - [x] 13.5 Write integration test for surface-loss recovery
    - Simulate a lost surface and assert ≤ 3 recreate attempts then per-display teardown.
    - _Requirements: 11.2, 11.3, 11.4_

- [x] 14. Implement the input/lifecycle controller and unified teardown
  - [x] 14.1 Implement grace period, dead-zone, and unified exit
    - Full-screen only: record start cursor + monotonic start time; ignore mouse movement during first 1000 ms; after grace, exit on >10 px cumulative displacement on either axis, any key press, or any mouse-button press; a shared atomic exit flag terminates all display instances on input from any display within the 500 ms single / 200 ms multi budget.
    - _Requirements: 1.7, 1.8, 8.5_
  - [x] 14.2 Implement deterministic teardown ordering
    - On exit: stop issuing frames, `device.poll(Wait)` and drop wgpu buffers/textures/pipelines, signal+join rayon/worker threads, then drop every surface and window; enforce engine/renderer dropped before surface before window.
    - _Requirements: 1.11, 1.12, 1.13_
  - [x] 14.3 Write unit tests for grace period and dead-zone logic
    - Movement within grace ignored; >10 px after grace triggers; key/button always triggers.
    - _Requirements: 1.7, 1.8_

- [x] 15. Checkpoint - simulation runs full-screen with input exit
  - Ensure all tests pass, ask the user if questions arise.

- [x] 16. Implement the config dialog with atomic save
  - [x] 16.1 Implement the dialog, load, edit, and atomic save
    - Native Win32 (`windows` crate) or small `egui` window; `/c:<hwnd>` modal to parent, `/c` and no-arg standalone; load validated `Settings`, edit global + per-species fields; on Save validate/clamp then write to a temp file and atomically rename over `settings.json` as valid JSON.
    - On write/rename failure leave the existing file unchanged, show an error indication, and log the failure.
    - _Requirements: 1.3, 1.4, 1.5, 7.9, 7.10_
  - [x] 16.2 Implement config dialog polish
    - Per-species list add/remove affordances and input niceties beyond the minimal editable fields.
    - _Requirements: 7.9_
  - [x] 16.3 Write integration tests for config save
    - Happy-path write, and a forced write failure asserting the old file is retained and an error is surfaced.
    - _Requirements: 7.9, 7.10_

- [x] 17. Implement the `.scr` entry point wiring all run modes
  - [x] 17.1 Wire `main` to dispatch run modes end to end
    - In `main`, call `parse_args`, `load_settings`, and dispatch: FullScreen → display manager + backend selector + lifecycle controller; Preview → preview window path; Config(..) → config dialog; Exit → silent exit (no render, no error dialog).
    - Handle all-backend init failure (GPU then CPU): log, terminate within 5 s, exit with no interaction-requiring dialog.
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.10, 9.2, 9.3, 9.4, 9.5, 11.5_
  - [x] 17.2 Write first-frame timing smoke tests
    - Example timing checks for `/s` GPU (≤ 3 s), `/s` CPU (≤ 5 s), and GPU→CPU fallback (≤ 5 s) first-frame presentation.
    - _Requirements: 10.1, 10.2, 10.4_

- [x] 18. Implement the Windows `.scr` packaging step
  - Configure `#![windows_subsystem = "windows"]` for release; add a build script (e.g. `winres`) embedding version/product metadata and icon; document/produce the `cargo build --release` → rename `slime_mold_screensaver.exe` to `SlimeMoldScreensaver.scr` artifact step.
  - _Requirements: 9.1, 9.2_

- [x] 19. Final end-to-end integration
  - Wire and verify the complete flow: each run mode launches correctly, GPU-to-CPU fallback works, multi-monitor per-monitor/primary-only/fallback paths render, input from any display tears all instances down within budget, settings load/clamp/log and config save are honored, and all GPU/CPU/surface resources release on exit.
  - _Requirements: 1.11, 1.12, 1.13, 3.6, 8.5, 11.1, 11.5_

- [x] 20. Final checkpoint - full screen saver
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for a faster MVP; they cover property tests, unit tests, integration/smoke tests, and config-dialog polish. Core-path implementation tasks are never optional.
- Each task references specific requirement sub-clauses and, for test tasks, the exact design Correctness Property for traceability.
- Property tests (Properties 1–11) run at ≥ 100 iterations against the headless pure core; Property 11 compares the shared/transcribed GPU math against the CPU math with no live adapter.
- GPU surface, windowing, multi-monitor, dialog, and timing behavior are covered by unit, integration, and smoke tests per the design's Testing Strategy, not property tests.
- Checkpoints provide incremental validation at the end of each major layer.

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["2.1", "3.1"] },
    { "id": 1, "tasks": ["2.2", "2.3", "3.2", "6.1"] },
    { "id": 2, "tasks": ["4.1", "6.2", "6.4", "6.5"] },
    { "id": 3, "tasks": ["4.2", "4.3", "4.4", "4.5", "4.6", "6.3", "6.6", "6.7", "6.8", "6.9", "6.11"] },
    { "id": 4, "tasks": ["6.10", "7"] },
    { "id": 5, "tasks": ["8.1", "11.1"] },
    { "id": 6, "tasks": ["8.2", "9", "11.2"] },
    { "id": 7, "tasks": ["11.3", "12.1", "13.1", "13.2"] },
    { "id": 8, "tasks": ["12.2", "13.3", "13.4", "14.1", "14.2", "16.1"] },
    { "id": 9, "tasks": ["13.5", "14.3", "16.2", "16.3", "17.1", "18"] },
    { "id": 10, "tasks": ["17.2", "19"] }
  ]
}
```
