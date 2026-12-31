# Design Document

## Overview

This design describes a GPU-accelerated Physarum-style slime mold simulation packaged as a native Windows screen saver (`.scr`) for Windows 10 and 11. The application is a single Rust executable built as a Windows GUI-subsystem binary, then renamed and shipped with a `.scr` extension so the Windows screen-saver subsystem can launch it with the conventional arguments.

The core idea: large populations of **Agents** move across a shared 2D **Trail_Map**, sense the map through three directional sensors (left/forward/right), steer toward higher trail concentration, deposit trail as they move, and the map decays and diffuses each frame. The result is the emergent branching networks characteristic of slime molds (the technique demonstrated in Sebastian Lague's *Coding Adventure: Ant and Slime Simulations*).

The simulation runs on the GPU via `wgpu` (WGSL compute + render shaders) across Vulkan/DX12 backends on NVIDIA/AMD/Intel hardware, preferring a discrete adapter. When no suitable GPU adapter exists or GPU init fails, it falls back to a multi-core CPU implementation via `rayon` at reduced resolution and agent count. Both implementations share one simulation contract (the `SimulationEngine` trait) and perform the same math so behavior is equivalent, differing only in scale.

Behavior is driven by a human-editable JSON **Settings_File** in a user-writable location (`%APPDATA%`), parsed and validated with `serde`/`serde_json`, with per-field defaults and range clamping. Diagnostic events are written to a log file, also in a user-writable location.

### Requirement Map

| Area | Requirements |
| --- | --- |
| `.scr` lifecycle, arguments, input-to-exit, resource release | R1, R9 |
| GPU detection/selection across vendors, backend choice | R2 |
| CPU multi-core fallback and scale | R3 |
| Configurable agent count and resolution scale, clamping | R4 |
| Simulation loop (sense/steer/move/deposit/decay/diffuse/render), boundary, tie-breaks | R5 |
| Multi-species parameters, concurrent simulation, per-species color | R6 |
| Settings file, validation, defaults, config save | R7 |
| Multi-monitor rendering, primary-only, graceful fallback, blanking | R8 |
| Windows 10/11 packaging and standard idle-timeout integration | R9 |
| Startup performance and sustained frame rate | R10 |
| Graceful error handling (GPU fallback, surface loss, all-backend failure, logging) | R11 |

## Architecture

The process is structured as a thin platform shell around a backend-agnostic simulation core. The entry point parses the `.scr` argument into a **run mode**, then either launches a headless config dialog or constructs one or more display instances. Each display instance owns a `SimulationEngine` (GPU or CPU) and a renderer bound to a surface. A single input/lifecycle controller supervises all instances and tears them down together on exit.

```mermaid
flowchart TD
    A[.scr Entry Point<br/>arg parsing: /s /p /c /c:hwnd none] --> M{Run Mode}
    M -->|/s| FS[Full-Screen Launcher]
    M -->|/p hwnd| PV[Preview Launcher]
    M -->|/c, /c:hwnd, none, unknown| CD[Config_Dialog]

    SL[Settings_Loader<br/>serde_json + validate/clamp] --> FS
    SL --> PV
    SL --> CD
    LOG[Logger<br/>user-writable log file] -.-> SL
    LOG -.-> BS
    LOG -.-> SE
    LOG -.-> WDM

    FS --> WDM[Window/Display Manager<br/>winit: per-monitor + preview + blanking]
    PV --> WDM

    WDM --> BS[Backend Selector<br/>Adapter_Selector + fallback tree]
    BS -->|GPU ok| GE[GpuSimulation<br/>wgpu WGSL compute + render]
    BS -->|no GPU / fail| CE[CpuSimulation<br/>rayon parallel]

    GE -. implements .-> SE[SimulationEngine trait<br/>sense/steer/move/deposit/decay/diffuse/render]
    CE -. implements .-> SE

    SE --> RD[Renderer<br/>trail-map -> colored frame]
    RD --> WDM

    IC[Input/Lifecycle Controller<br/>grace period, dead-zone, preview destroy,<br/>terminate all instances] --> WDM
    WDM --> IC
```

## Components and Interfaces

- **Entry Point / Argument Parser** (R1.1–R1.6, R9.5) — classifies the command line into a `RunMode` and dispatches. Pure, testable mapping (see Correctness Properties).
- **Settings_Loader** (R7, R4.2, R6.1–R6.4, R6.7, R3.3–R3.5) — locates/reads/creates the JSON file, deserializes with `serde`, validates each field, substitutes defaults, clamps ranges, and logs every substitution/rejection. Produces a fully-valid in-memory `Settings` value.
- **Backend Selector** (R2) — wraps the `Adapter_Selector`. Reads `backendPreference`; for `gpu` it enumerates adapters and picks one, for `cpu` it skips enumeration. Drives the fallback decision tree to the CPU backend.
- **SimulationEngine (trait)** (R5, R3.6) — the shared contract implemented by `GpuSimulation` and `CpuSimulation`. Both run the same per-frame pipeline with identical math.
- **Renderer** (R5.10, R6.6) — maps the trail map to a colored frame using each cell's owning species color, and presents to the surface.
- **Window/Display Manager** (R1.1–R1.2, R8) — uses `winit` to create full-screen-per-monitor windows, the preview child window (via raw window handle), and solid-black blanking surfaces for non-primary/failed displays.
- **Input/Lifecycle Controller** (R1.7–R1.13, R8.5) — enforces the startup grace period and mouse dead-zone, watches for key/button/large-mouse-move and preview-window destruction, and tears down every instance together, releasing GPU resources, joining CPU threads, and releasing surfaces.
- **Logger** (R2.8–R2.9, R11.6) — append-only diagnostic log to a user-writable path; logging failures are swallowed (never fatal).

### Key Interfaces

The `SimulationEngine` trait is the single contract both backends implement, so the renderer, display manager, and lifecycle controller are backend-agnostic (R3.6):

```rust
/// Backend-agnostic simulation contract (R5, R3.6).
pub trait SimulationEngine {
    /// Seed agents/trail map for one display, with a per-monitor RNG seed (R8.1).
    fn new(cfg: &Settings, width: u32, height: u32, seed: u64) -> Self where Self: Sized;

    /// Advance one frame: sense -> steer -> move -> deposit -> decay -> diffuse (R5.1-R5.9).
    fn step(&mut self, dt: f32);

    /// Produce the colored frame from the trail map (R5.10, R6.6) and present to the surface.
    fn render(&mut self, target: &RenderTarget) -> Result<(), SurfaceError>;

    /// Release GPU buffers / join CPU threads / drop surfaces (R1.11-R1.13).
    fn shutdown(self);
}

/// Pure, backend-shared math (same code called by CPU; transcribed to WGSL for GPU).
mod sim_math {
    pub fn sense_sample(map: &TrailView, pos: Vec2, size: u32) -> f32;      // R5.1
    pub fn steer(heading: f32, l: f32, f: f32, r: f32,
                 turn: f32, dt: f32, agent_idx: u32, frame: u32) -> f32;    // R5.2-R5.4
    pub fn move_and_reflect(pos: Vec2, heading: f32, speed: f32, dt: f32,
                            w: f32, h: f32) -> (Vec2, f32);                  // R5.5, R5.9
    pub fn decay_cell(v: f32, rate: f32, dt: f32) -> f32;                    // R5.7
    pub fn diffuse_cell(center: f32, neighbor_mean: f32, rate: f32, dt: f32) -> f32; // R5.8
    pub fn tie_break_left(agent_idx: u32, frame: u32) -> bool;              // R5.4
}

/// Pure argument -> run-mode mapping (R1.1-R1.6, R1.10, R9.5).
pub fn parse_args(args: &[String]) -> RunMode;

/// Raw file text -> fully-valid, in-range settings (R7, R4.2, R6, R3.3-R3.5).
pub fn load_settings(path: &Path) -> Settings;
```

Backends expose constructors `GpuSimulation` and `CpuSimulation`, both satisfying `SimulationEngine`. The `BackendSelector` returns a boxed `dyn SimulationEngine` per display so callers never branch on backend type.

## The `.scr` Entry Point

### Argument Parsing and Run Modes (R1.1–R1.6, R9.2–R9.5)

Windows passes screen-saver arguments case-insensitively and sometimes glues the HWND to the flag (`/c:12345`) or passes it as the next token (`/p 12345`). The parser normalizes the leading flag to lowercase and recognizes both forms.

| Command line | `RunMode` | Behavior |
| --- | --- | --- |
| `/s` | `FullScreen` | Run simulation across displays per `Monitor_Mode` (R1.1, R8). |
| `/p <hwnd>` | `Preview(hwnd)` | Render into the preview child window (R1.2). |
| `/p` with no/invalid hwnd | `Exit` | Terminate silently, no render, no error dialog (R1.10). |
| `/c` | `Config(None)` | Show Config_Dialog (R1.3). |
| `/c:<hwnd>` | `Config(Some(hwnd))` | Show Config_Dialog modal to `<hwnd>` (R1.4). |
| *(no args)* | `Config(None)` | Show Config_Dialog (R1.5). |
| anything else | `Config(None)` | Show Config_Dialog, do not start simulation (R1.6, R9.5). |

```
parse_args(args) -> RunMode:
  first = args.get(0)?.to_ascii_lowercase()      // flag token
  match first:
    None                          => Config(None)
    "/c"                          => Config(None)
    starts_with "/c:"             => Config(parse_hwnd(after ':') )   // invalid hwnd -> Config(None)
    "/s"                          => FullScreen
    "/p"                          => match parse_hwnd(args.get(1)) { Some(h) => Preview(h), None => Exit }
    starts_with "/p:"             => match parse_hwnd(after ':')      { Some(h) => Preview(h), None => Exit }
    _                             => Config(None)
```

`parse_hwnd` accepts decimal or `0x`-prefixed hex, rejects zero/non-numeric, and returns `None` on failure. A `/p` with a `None` HWND maps to `Exit` (R1.10); an invalid `/c:` HWND degrades to a non-modal `Config` rather than exiting (R1.4 is best-effort, config must still appear).

### Preview-Window Embedding (R1.2, R1.9, R9.4)

For `Preview(hwnd)` the manager wraps the raw `HWND` in a `raw-window-handle` `Win32WindowHandle` and asks `wgpu` to create a surface against it (via `winit`'s ability to adopt an existing handle, or a direct `Surface::create_surface_unsafe` from the raw handle). Render resolution is the preview client-area size; the simulation is seeded at a small scale so it starts within 2 seconds. A watcher polls `IsWindow(hwnd)`; when the preview window is destroyed the instance terminates (R1.9).

### Input-Driven Termination (R1.7, R1.8, R8.5)

Only in `FullScreen` mode. At full-screen start the controller records the initial cursor position and a monotonic start time.

- **Grace period** (R1.8): during the first 1000 ms, mouse *movement* is ignored as a trigger. Key presses and mouse-button presses still terminate (R1.7 lists them without the grace carve-out).
- **Dead-zone** (R1.7): after the grace period, terminate when cumulative displacement exceeds 10 px on either the X or Y axis relative to the recorded start position, or on any key press or mouse-button press.
- **Latency** (R1.7, R8.5): on a trigger the controller signals shutdown; all monitor instances exit together. The event loop targets teardown well within the 500 ms (single) / 200 ms (multi-display) budgets by breaking the loop immediately and running the shared shutdown path.

```
on_event(ev):
  if mode != FullScreen: return
  match ev:
    KeyDown | MouseButtonDown        => request_exit()
    CursorMoved(pos):
      if now - start < 1000ms: return          // grace (R1.8)
      dx = abs(pos.x - start.x); dy = abs(pos.y - start.y)
      if dx > 10 || dy > 10: request_exit()     // dead-zone (R1.7)
```

`request_exit()` sets a shared atomic flag observed by every display instance's loop, so input on *any* display terminates *all* instances (R8.5).

### Teardown (R1.11–R1.13)

Shutdown runs a deterministic sequence per instance: stop issuing frames, `device.poll(Wait)` to drain GPU work and drop all `wgpu` buffers/textures/pipelines (R1.11), signal and `join` the `rayon` pool / worker threads for CPU instances (R1.12), then drop every `Surface` and window (R1.13). Drop order is enforced by structuring each instance so the renderer/engine are dropped before the surface, and the surface before the window.

## Adapter Selection and Backend Fallback (R2)

```
select_backend(settings) -> Backend:
  if settings.backendPreference == CPU:            // R2.6
      log("backend=CPU (preference)"); return Cpu
  instance = wgpu::Instance(all_backends incl. VULKAN|DX12)   // R2.1
  adapters = instance.enumerate_adapters(all_backends)        // R2.1, R2.2 (all vendors)
  if adapters.is_empty() or enumeration errored:   // R2.8
      log("adapter enumeration failed/empty -> CPU"); return Cpu
  suitable = adapters.filter(supports_required_features)      // R2.3
  if suitable.is_empty():                          // R2.7
      log("no suitable adapter -> CPU"); return Cpu
  chosen = suitable.max_by_key(score)              // R2.4 discrete preference
  log("backend=GPU adapter=" + chosen.name)        // R2.9
  return Gpu(chosen)
```

`supports_required_features` checks the adapter reports compute-capable limits sufficient for the configured buffers: storage-buffer count/size for the agent array, read-write storage textures (or two ping-pong textures) for the trail map, and a workgroup size of 64+. `score` ranks `DeviceType::DiscreteGpu` highest, then `IntegratedGpu`, then `VirtualGpu`/`Cpu`, breaking ties by larger `max_storage_buffer_binding_size` (R2.4). Vendor (`VendorId`) is never used to exclude an adapter (R2.2).

The selector logs the chosen backend and adapter name for both GPU and CPU outcomes (R2.9). If device creation later fails for the chosen adapter, control passes to the error-handling fallback (R11.1), which re-enters `select_backend` forced to CPU.

### Fallback Decision Tree

```
                 backendPreference?
                 /                \
              CPU                 GPU
               |                   |
             [CPU]        enumerate adapters
                           /        |         \
                  enumerate fail  empty   has adapters
                      [CPU]       [CPU]        |
                                        filter suitable
                                         /          \
                                      none         >=1
                                     [CPU]      pick discrete
                                                      |
                                              create device
                                               /         \
                                            ok            fail (R11.1)
                                           [GPU]          [CPU]
```

## Data Models

The simulation operates on two core data types — `Agent` and `Trail_Map` — plus the validated `Settings` value produced by the loader. The full `Settings` schema (global options and the per-species parameter array) is specified in the **Settings Schema** section below; this section defines the runtime simulation data.

**Agent** — one simulated particle.

| Field | Type | Meaning |
| --- | --- | --- |
| `x`, `y` | `f32` | Position in trail-map pixel space. |
| `heading` | `f32` | Direction in radians. |
| `species` | `u32` | Index into the species array (0..N). |

Agents are a flat `Vec<Agent>` on CPU and a single storage buffer on GPU (`array<Agent>`), laid out as `{f32 x, f32 y, f32 heading, u32 species}` (16 bytes, naturally aligned).

**Trail_Map** — a 2D grid at render resolution. To support per-species coloring and the "most recent depositor wins" rule (R5.10), each cell stores:

| Field | Type | Meaning |
| --- | --- | --- |
| `intensity` | `f32` in [0,1] | Trail strength sensed, deposited, decayed, diffused. |
| `species` | `u32` | Species id of the most recent depositor at this cell. |

On GPU this is two textures (or two storage buffers): an `R32Float` intensity map and an `R32Uint` species-id map, double-buffered (ping-pong) so sense reads the previous frame while steering/moving/depositing writes the next. On CPU it is `Vec<f32>` (intensity) plus `Vec<u32>` (species id), also double-buffered for the diffuse pass.

Sensing uses only `intensity` (a single scalar field); the `species` channel exists purely for rendering color and is overwritten on deposit. This keeps the sense/steer math a single-channel problem while still satisfying per-species color.

## Simulation Engine Design

This section describes how the `SimulationEngine` contract (R5, R3.6) advances the data models above each frame, and how the GPU and CPU backends implement the same math.

### Per-Frame Pipeline

Each frame, scaled by `dt` (delta time in seconds, clamped to a sane max such as 0.1 s to avoid instability after a stall):

1. **Sense** (R5.1) — for each agent, compute three sensor positions at `sensorDistance` ahead along `heading - sensorAngle`, `heading`, `heading + sensorAngle`. Each sample is the **mean** `intensity` over the `sensorSize × sensorSize` square centered on the sensor position (clamped to bounds).
2. **Steer** (R5.2–R5.4) — compare `left`, `forward`, `right` samples:
   - Forward is (tied for) max within tolerance `1e-4` → heading unchanged (R5.3).
   - Only left & right tied for max within `1e-4` → turn left or right chosen by a deterministic per-agent PRNG, by `turnSpeed * dt` (R5.4).
   - Otherwise rotate toward the single strongest sensor by `turnSpeed * dt` (R5.2).
3. **Move** (R5.5, R5.9) — advance `(x,y)` by `moveSpeed * dt` along heading. If the step would leave bounds, clamp position to the nearest boundary point and reflect heading about the crossed axis (negate the X component for a vertical wall, the Y component for a horizontal wall) (R5.9).
4. **Deposit** (R5.6) — add the agent's species `trailDepositWeight` to `intensity` at the agent's cell, clamp to [0,1]; set that cell's `species` id to the agent's species (establishes "most recent depositor").
5. **Decay** (R5.7) — multiply every cell by `clamp(1 - trailDecayRate * dt, 0, 1)`, result clamped to [0,1].
6. **Diffuse** (R5.8) — move each cell toward the mean of its 8 neighbors by fraction `trailDiffuseRate * dt`, clamped to [0,1]. Reads from the previous buffer, writes the next (ping-pong) so the pass is order-independent.
7. **Render** (R5.10) — color each cell by the color of the species in its `species` channel, scaled by `intensity`, and present.

Where per-species rates differ, decay/diffuse use the rate of the species owning the cell (its `species` channel); this keeps a single trail field while honoring per-species decay/diffuse parameters (R6.3).

### Deterministic Tie-Breaking (R5.4)

The left/right choice uses a hash PRNG seeded from stable agent state so GPU and CPU produce the same choice for the same state: `seed = hash(agent_index, frame_index)`; `turn_left = (seed & 1) == 0`. Using `agent_index` (not address) and `frame_index` makes the choice reproducible and backend-independent.

### GPU Implementation

Three WGSL compute entry points plus one render pass:

- **`agent_update`** — one invocation per agent, workgroup size 64. Reads the previous intensity texture, performs sense → steer → move, writes new agent state, and performs deposit via atomic-free writes into the next intensity/species buffers. (Deposit collisions are resolved by the deposit being additive with clamp; the species write is "last writer wins", which matches the "most recent depositor" rule closely enough at frame granularity; where strict determinism is required the CPU reference defines the contract and the property tests target the CPU engine — see Testing Strategy.)
- **`decay_diffuse`** — one invocation per trail cell, 8×8 workgroup tiles. Reads previous intensity, applies decay then diffuse, writes next intensity; copies/forwards the species channel.
- **`render`** — a full-screen render pipeline samples the intensity + species maps and outputs the colored frame to the surface.

Buffers: agent storage buffer sized `total_agents * 16 bytes`; two intensity textures and two species textures sized `width * height`. Dispatch sizes are `ceil(total_agents / 64)` for agents and `ceil(width/8) × ceil(height/8)` for the field passes.

### CPU Implementation

Same math, expressed in safe Rust and parallelized with `rayon`:

- Agent update: `agents.par_iter_mut()` performs sense/steer/move; deposits are collected per-agent then applied (reduce) to avoid data races, or applied via per-cell atomics (`AtomicU32` over bit-cast f32) to mirror GPU additive deposit.
- Decay+diffuse: `par_chunks_mut` over rows of the destination buffer, each reading the source buffer's neighborhood (double-buffered, so no read/write aliasing) (R3.1).
- Scale: resolution and agent count come from `cpuReducedResolution` / `cpuReducedAgentCount` (R3.2), defaulting to 640×360 and 50,000 (R3.3, R3.4).

### GPU/CPU Equivalence (R3.6)

Both backends call into the same pure functions for the per-agent and per-cell math (`sense_sample`, `steer`, `move_and_reflect`, `decay_cell`, `diffuse_cell`, `tie_break`). The GPU WGSL is a transcription of these functions; the CPU path calls them directly. The headless simulation core is defined in pure Rust and is the reference contract; the property tests (below) exercise this core. The backends differ only in resolution and agent count (R3.6), not in rules.

## Multi-Species and Per-Species Color (R6)

Species are an array (1–8) of parameter sets, each with its own `color`. The trail map's `species` channel records, per cell, which species most recently deposited there. At render time each cell's displayed color is `species[cell.species].color * cell.intensity` (R5.10, R6.6). Overlap is resolved by most-recent-deposit: whichever species deposited last at a cell owns its color that frame (R5.10). All configured species are simulated concurrently within the one shared trail field (R6.5); agents carry their `species` index so their per-species parameters (speed, turn, sensors, deposit/decay/diffuse rates) apply individually (R6.3).

Species count handling: 1–8 configured as given (R6.1); >8 clamped to 8 with a log entry (R6.2); 0 species triggers the built-in default species configuration (R6.7).

## Multi-Monitor Design (R8)

The display manager enumerates monitors via `winit`'s `available_monitors()`.

- **Per-monitor independent** (R8.1): one full-screen window, surface, `SimulationEngine`, and renderer per display, each independently seeded (distinct RNG seed per monitor), covering the display's full pixel bounds. All instances must come up within 2 s.
- **Primary-only** (R8.2): one simulation on the primary display; every non-primary display gets a full-screen solid-black (zero-luminance) blanking surface.
- **Single display** (R8.4): always render on that one display regardless of `Monitor_Mode`.
- **Graceful fallback** (R8.3): if per-monitor init fails on one or more displays, fall back to simulating only the primary display, blank all others, log each failed display id and the fallback reason, and keep running (never terminate for this).
- **Unified termination** (R8.5): the shared exit flag terminates all instances on input from any display within the latency budget.

Blanking is a trivial render pass clearing the surface to black, owned by the same manager so it participates in the shared teardown.

## Settings Schema (R7, R4, R6, R3)

### Location

The Settings_File lives at `%APPDATA%\SlimeMoldScreensaver\settings.json` (resolved via the `dirs`/`directories` crate to the roaming config dir). The log file lives at `%APPDATA%\SlimeMoldScreensaver\screensaver.log`. Both are user-writable (R7.1, R11.6).

### Structure

```jsonc
{
  "global": {
    "resolutionScale": 1.0,          // f32, [0.1, 1.0]            (R4.1, R4.2, R7.8)
    "backendPreference": "gpu",      // "gpu" | "cpu"              (R2.5, R2.6, R7.8)
    "monitorMode": "perMonitor",     // "perMonitor" | "primaryOnly" (R8, R7.8)
    "cpuReducedResolution": [640, 360], // [u32 width, u32 height] (R3.2, R3.3)
    "cpuReducedAgentCount": 50000    // u32, [0, 10_000_000]       (R3.2, R3.4, R7.8)
  },
  "species": [                        // 1..8 entries              (R6.1, R6.2, R6.7)
    {
      "moveSpeed": 60.0,             // f32 px/s,  [0, 1000]
      "turnSpeed": 6.0,              // f32 rad/s, [0, 50]
      "sensorAngle": 0.5,           // f32 rad,   [0, PI]
      "sensorDistance": 9.0,        // f32 px,    [0, 256]
      "sensorSize": 1,               // u32 px,    [1, 16]
      "trailDepositWeight": 1.0,    // f32,       [0, 1]
      "trailDecayRate": 0.2,        // f32 /s,    [0, 10]
      "trailDiffuseRate": 3.0,      // f32 /s,    [0, 10]
      "color": [0.1, 0.9, 0.6],     // [f32;3] RGB each [0,1]
      "agentCount": 1000000          // u32,       [0, 10_000_000]  (R4.3)
    }
  ]
}
```

### Default Values

| Setting | Default | Range |
| --- | --- | --- |
| `resolutionScale` | `1.0` | 0.1–1.0 (R4.2) |
| `backendPreference` | `"gpu"` | gpu / cpu |
| `monitorMode` | `"perMonitor"` | perMonitor / primaryOnly |
| `cpuReducedResolution` | `[640, 360]` | width 160–7680, height 90–4320 (R3.3) |
| `cpuReducedAgentCount` | `50000` | 0–10,000,000 (R3.4) |
| `moveSpeed` | `60.0` | 0–1000 |
| `turnSpeed` | `6.0` | 0–50 |
| `sensorAngle` | `0.5` | 0–π |
| `sensorDistance` | `9.0` | 0–256 |
| `sensorSize` | `1` | 1–16 |
| `trailDepositWeight` | `1.0` | 0–1 |
| `trailDecayRate` | `0.2` | 0–10 |
| `trailDiffuseRate` | `3.0` | 0–10 |
| `color` | `[1.0, 1.0, 1.0]` | each 0–1 |
| `agentCount` | `1000000` | 0–10,000,000 (R4.3) |
| default species set | one species with the above | 1–8 (R6.7) |

Per-species total agent count across all species is supported from 1,000,000 up to 20,000,000 on GPU (R4.4); a total exceeding the backend maximum is clamped and logged (R4.5).

### Validation, Clamping, and Defaults

The loader deserializes into an intermediate "raw" structure where every field is optional and loosely typed, then folds each field into a strict `Settings` value through a `validate_field` step:

```
load_settings(path) -> Settings:
  text = read(path)  else {                         // R7.1
      if not exists: write(defaults_json); return Defaults   // R7.2
      else: log("fs error"); return Defaults_in_memory }     // R7.3, R11.6
  raw = serde_json::from_str(text)  else {
      log("parse failure"); return Defaults }                // R7.4
  for each field:
    present?  no  -> use default                              // R7.5
    wrong type?   -> use default, log rejected value          // R7.6
    out of range? -> use default (settings fields), log       // R7.7
                     OR clamp (agent counts / resolution scale per R4.5)
  species: count 0 -> default set; count >8 -> clamp to 8, log  // R6.1,R6.2,R6.7
  per-species field missing/bad/out-of-range -> default for that field, log  // R6.4
  return validated Settings
```

The distinction between **default-on-invalid** (most settings, R7.6/R7.7) and **clamp-on-exceed** (agent counts, total count, resolution scale when they exceed the backend max, R4.5) follows the requirements exactly: structural/type/range invalidity in the file → default; a valid value that merely exceeds what the selected backend can do → clamp to the supported maximum and log original+clamped+field.

The in-memory `Settings` value returned by the loader is always fully valid, so the rest of the system never re-checks ranges.

## Config Dialog Design (R1.3–R1.5, R7.9, R7.10)

The `/c`, `/c:<hwnd>`, no-arg, and unknown-arg modes open a minimal native Windows dialog. Approach: a lightweight native GUI using a Win32 dialog (via the `windows` crate) or a small `egui`/`eframe` window, sized to show the global settings and a per-species list. It loads the current validated `Settings`, lets the user edit global fields and per-species parameters, and on **Save** serializes the full current settings back to the JSON file (R7.9).

- `/c:<hwnd>` creates the dialog as modal to the supplied parent window (R1.4); `/c` and no-arg create a standalone top-level dialog (R1.3, R1.5).
- **Save-failure handling** (R7.10): writes to a temp file then atomically renames over `settings.json`. If the write/rename fails, the previous file is left unchanged, the dialog shows an error indication to the user, and the failure is logged. The dialog never corrupts the existing file on a failed save.
- The dialog performs the same validation/clamping as the loader before writing, so a saved file is always valid JSON within range (R7.9).

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

These properties target the headless simulation core and the pure settings/argument functions, exercised with the `proptest` crate. The windowing, GPU surface, and dialog layers are covered by example/integration tests instead (see Testing Strategy).

### Property 1: Settings validation yields in-range, fully-populated settings

*For any* arbitrary raw settings input (including missing fields, wrong-typed fields, and out-of-range values), the validated `Settings` returned by the loader SHALL have every field present and within its documented range, and species count SHALL be within 1..=8.

**Validates: Requirements 7.5, 7.6, 7.7, 7.8, 6.1, 6.2, 6.4, 6.7, 4.2, 3.3, 3.4, 3.5**

### Property 2: Settings validation is idempotent

*For any* raw settings input, validating it once and then validating the serialized result again SHALL produce an equal `Settings` value (validation reaches a fixed point).

**Validates: Requirements 7.5, 7.6, 7.7**

### Property 3: Settings round-trip through JSON

*For any* already-valid `Settings` value, serializing it to JSON and loading it back SHALL produce an equal `Settings` value.

**Validates: Requirements 7.1, 7.9**

### Property 4: Clamp-on-exceed records and bounds the value

*For any* configured per-species agent count, total agent count, or resolution scale that exceeds the selected backend maximum, the applied value SHALL equal the backend maximum (never greater), and SHALL be recorded.

**Validates: Requirements 4.4, 4.5**

### Property 5: Argument parsing maps every command line to the correct run mode

*For any* argument vector drawn from the standard forms (`/s`, `/p <hwnd>`, `/p` invalid/missing, `/c`, `/c:<hwnd>`, none, and arbitrary unknown flags, in any letter case), `parse_args` SHALL return the run mode specified by the R1 mapping table.

**Validates: Requirements 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.10, 9.5**

### Property 6: Trail-map intensity stays within [0,1]

*For any* trail map with all cell intensities in [0,1] and any valid species parameters and `dt`, after any single pipeline step (deposit, decay, or diffuse), every cell intensity SHALL remain within [0,1].

**Validates: Requirements 5.6, 5.7, 5.8**

### Property 7: Decay is monotonic non-increasing without deposits

*For any* trail map and valid `trailDecayRate` and `dt >= 0`, applying the decay step with no deposits SHALL leave every cell's intensity less than or equal to its prior value.

**Validates: Requirements 5.7**

### Property 8: Agents remain within bounds after move + reflection

*For any* agent position inside the map, any heading, any `moveSpeed` and `dt`, after the move-and-reflect step the agent's position SHALL lie within the trail-map bounds (inclusive of the boundary).

**Validates: Requirements 5.9**

### Property 9: Tie-breaking is deterministic

*For any* agent index and frame index, the left/right tie-break choice SHALL be a pure function of that input: repeated evaluation SHALL yield the same choice, independent of backend or iteration order.

**Validates: Requirements 5.4**

### Property 10: Forward-tie leaves heading unchanged

*For any* set of three sensor samples where the forward sample is tied for the maximum within tolerance 1e-4, the steer step SHALL return the agent's heading unchanged.

**Validates: Requirements 5.3**

### Property 11: GPU and CPU math are equivalent at matching scale

*For any* trail map, agent set, species parameters, and `dt`, the per-step results of the GPU math functions and the CPU math functions (sense/steer/move/deposit/decay/diffuse) SHALL be equal within floating-point tolerance when run at the same resolution and agent count.

**Validates: Requirements 3.6, 5.1, 5.2, 5.5, 5.6, 5.7, 5.8**

## Error Handling

| Failure | Handling | Requirement |
| --- | --- | --- |
| GPU init fails after an adapter is selected | Fall back to CPU within 5 s, log the GPU init failure + selected adapter id, continue without terminating. | R11.1, R10.4 |
| Display surface lost during run | Attempt surface recreation up to 3 times, each within 2 s. | R11.2 |
| Surface recreation succeeds | Resume simulation on that display, log "surface recreated". | R11.3 |
| Surface recreation fails all 3 attempts | Terminate that display's simulation, log the failure, leave other displays running. | R11.4 |
| Both GPU and CPU init fail | Log the all-backend failure, terminate within 5 s, exit with no interaction-requiring dialog. | R11.5 |
| Log write fails | Swallow the error, continue the current operation; never terminate for a logging failure. | R11.6 |
| Adapter enumeration fails/empty | Use CPU, log. | R2.7, R2.8 |
| `/p` without valid HWND | Exit silently, no render, no error dialog. | R1.10 |
| Per-monitor init fails on some displays | Fall back to primary-only, blank others, log each failed display + reason, keep running. | R8.3 |

The fallback paths are structured so a GPU failure re-enters backend selection forced to CPU exactly once; a second (CPU) failure is the terminal all-backend-failure case (R11.5). All error paths write diagnostics through the non-fatal logger (R11.6).

## Performance Considerations (R10, R4)

- **First-frame deadlines**: `/s` GPU first frame within 3 s (R10.1); `/s` CPU within 5 s (R10.2); GPU→CPU fallback first frame within 5 s (R10.4). The loader's 2 s budget (R7.1) and per-monitor 2 s init (R8.1) sit inside these. To hit them, device/pipeline creation and buffer allocation happen once before the first frame, agents are seeded on-device where possible, and the first frame presents before the simulation fully "warms up".
- **Sustained frame rate**: GPU ≥ 30 FPS over any 1 s window (R10.3); CPU ≥ 15 FPS (R3.7, R10.5). The GPU path keeps all state resident (no per-frame host↔device transfers) and uses ping-pong buffers; the CPU path runs at reduced resolution/agent count (R3.2) and parallelizes every pass with `rayon`.
- **Scale**: GPU supports 1,000,000–20,000,000 total agents (R4.4). Agent buffer is `total_agents * 16 bytes` (≈320 MB at 20 M), checked against the adapter's `max_storage_buffer_binding_size`; exceeding it clamps the total and logs (R4.5). Trail textures are `width*height*(4+4)` bytes; `resolutionScale` (R4.1) trades fidelity for throughput.
- **Delta-time scaling**: all rate-based updates multiply by `dt`, with `dt` clamped (e.g. ≤ 0.1 s) so a frame hitch cannot teleport agents or overshoot decay past the [0,1] clamp.

## Testing Strategy

The simulation core (pure math + settings + argument parsing) is separated from the platform layer (winit windows, wgpu surfaces, dialog) so the core can be tested headlessly with no GPU or display.

**Property-based tests (`proptest`)** — one test per correctness property (Properties 1–11), each configured for **at least 100 iterations**. Each test is tagged with a comment referencing its design property, format: `// Feature: slime-mold-screensaver, Property {number}: {property_text}`. These run against the headless CPU reference core; Property 11 runs the GPU math functions (the CPU-side WGSL transcription / shared pure functions) against the CPU functions, not a live GPU device, so the equivalence check needs no adapter.

**Unit tests** — specific examples and edge cases that properties don't pin down:
- Argument parser: exact strings `/S`, `/P 0x1F`, `/c:0`, empty args, `/p` alone.
- Boundary reflection: corner hits (both axes crossed in one step), zero-length moves.
- Sensor sampling at map edges (clamped square regions).
- Settings loader: missing file creates defaults; unparseable JSON → defaults; species count 0 → default set, 9 → clamped to 8.
- Deterministic seeding produces distinct per-monitor initial states.

**Integration / example tests** (not PBT — external/infra or UI, per the testing guidance):
- Backend selection on a machine with/without a GPU (1–2 examples); verifies discrete preference and CPU fallback logging.
- Surface-loss recovery: simulate a lost surface and assert ≤ 3 recreate attempts then per-display teardown (R11.2–R11.4).
- Config dialog save: happy-path write, and a forced write failure asserting the old file is retained and an error is surfaced (R7.10).
- First-frame timing smoke tests for `/s` GPU and CPU paths against the deadlines (R10.1, R10.2, R10.4) — run as example timing checks, not property tests, because the behavior does not vary meaningfully with input and is costly to repeat.

**Why these are split this way**: the pure simulation math and the settings/argument logic have universal "for all inputs" properties and are cheap to run thousands of times, so they are property tests. The GPU surface, multi-monitor wiring, idle-timeout integration, and dialog interactions test external services/infrastructure and one-time setup, where 100 iterations add no value over a couple of representative examples, so they are integration/smoke tests.

## Windows `.scr` Packaging and Build

- Build a native Windows binary with `cargo build --release`, producing `slime_mold_screensaver.exe`.
- Compile with the **Windows GUI subsystem** (`#![windows_subsystem = "windows"]`) so no console window appears when the screen-saver subsystem launches the process.
- Ship the artifact renamed to `SlimeMoldScreensaver.scr`. A `.scr` file is an ordinary PE executable; renaming `.exe` → `.scr` is sufficient for Windows to treat it as a screen saver and pass the standard `/s`, `/p <hwnd>`, `/c`, `/c:<hwnd>` arguments (R9.1).
- Installation is the standard Windows flow: right-click the `.scr` → **Install**, or place it in `System32`/`SysWOW64`, then select it in the Screen Saver settings. The OS idle timeout triggers `/s` (R9.2); there is no custom idle watcher.
- Optional: embed version/product metadata and an icon via a build script (`winres`) so the file presents correctly in the Windows screen-saver picker.
