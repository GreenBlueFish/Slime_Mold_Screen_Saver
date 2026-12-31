// common.wgsl — shared struct / binding declarations for the slime-mold GPU
// backend (task 11.1). These declarations are a faithful transcription of the
// CPU-side data models in `src/sim.rs` (`Agent`, `TrailMap`) and the per-species
// parameters in `src/settings.rs` (`Species`).
//
// IMPORTANT: this file is a reference/documentation of the shared layout. The
// GpuSimulation (task 11.2) concatenates or includes the entry-point files
// (agent_update.wgsl, decay_diffuse.wgsl, render.wgsl); each of those repeats
// the struct/binding declarations it needs so it is independently valid WGSL.
// Keep ALL copies of these structs in sync with this file and with the Rust
// source — Property 11 (task 11.3) verifies GPU/CPU math equivalence and the
// CPU reference in `src/sim.rs::sim_math` is authoritative.
//
// ---------------------------------------------------------------------------
// Agent — mirrors `#[repr(C)] struct Agent { f32 x, f32 y, f32 heading, u32
// species }` (16 bytes, naturally aligned). WGSL std430 lays this out as four
// 4-byte scalars = 16 bytes, matching the Rust layout exactly.
// ---------------------------------------------------------------------------
struct Agent {
    x: f32,        // position x in trail-map pixel space
    y: f32,        // position y in trail-map pixel space
    heading: f32,  // direction in radians
    species: u32,  // index into the species array
};

// ---------------------------------------------------------------------------
// Species — mirrors `src/settings.rs::Species`. The Rust struct field order is:
//   move_speed: f32, turn_speed: f32, sensor_angle: f32, sensor_distance: f32,
//   sensor_size: u32, trail_deposit_weight: f32, trail_decay_rate: f32,
//   trail_diffuse_rate: f32, color: [f32;3], agent_count: u32
//
// GPU layout note (std140/std430 alignment): a `vec3<f32>` aligns to 16 bytes.
// To keep the GPU-side Species packing simple, predictable, and alignment-safe
// the uniform/storage representation uses an EXPLICIT scalar-only layout: the
// color is carried as three separate f32 lanes (color_r/g/b) so there is no
// vec3 alignment padding to reason about, and the struct is a flat run of 4-byte
// scalars. GpuSimulation (task 11.2) packs the validated Rust `Species` into
// this exact scalar order when it uploads the species buffer.
//
// Field-by-field mapping to Rust `Species`:
//   move_speed           <- move_speed
//   turn_speed           <- turn_speed
//   sensor_angle         <- sensor_angle
//   sensor_distance      <- sensor_distance
//   sensor_size          <- sensor_size            (u32)
//   trail_deposit_weight <- trail_deposit_weight
//   trail_decay_rate     <- trail_decay_rate
//   trail_diffuse_rate   <- trail_diffuse_rate
//   color_r/g/b          <- color[0]/color[1]/color[2]
//   agent_count          <- agent_count            (u32)
//   _pad0                <- padding so the struct size is a multiple of 16
//                           bytes (12 scalars = 48 bytes, already a multiple of
//                           16; _pad0 reserved for future fields / explicit
//                           documentation of the 16-byte stride).
// Total: 12 x 4 = 48 bytes, which is a multiple of 16 so arrays of Species are
// std430-safe without implicit trailing padding.
// ---------------------------------------------------------------------------
struct Species {
    move_speed: f32,
    turn_speed: f32,
    sensor_angle: f32,
    sensor_distance: f32,
    sensor_size: u32,
    trail_deposit_weight: f32,
    trail_decay_rate: f32,
    trail_diffuse_rate: f32,
    color_r: f32,
    color_g: f32,
    color_b: f32,
    agent_count: u32,
};

// ---------------------------------------------------------------------------
// Params — per-dispatch uniform block. `width`/`height` are the trail-map
// dimensions, `dt` is the already-clamped (<= 0.1 s, see pipeline::clamp_dt)
// frame delta, `frame` is the frame index used by the tie-break hash, and
// `species_count` is the number of valid species entries. `agent_count` is the
// total number of live agents in the agent buffer (used to bounds-check the
// compute invocation). `_pad0` pads the block to a 16-byte multiple for
// uniform-buffer (std140) alignment.
// ---------------------------------------------------------------------------
struct Params {
    width: u32,
    height: u32,
    dt: f32,
    frame: u32,
    species_count: u32,
    agent_count: u32,
    _pad0: u32,
    _pad1: u32,
};

// ---------------------------------------------------------------------------
// Ping-pong buffering (documentation).
//
// The trail map is two scalar channels stored as flat row-major storage
// buffers, index = y * width + x (mirrors `TrailMap::idx`):
//   intensity_src / intensity_dst : array<f32>   trail strength in [0,1]
//   species_src   / species_dst   : array<u32>   most-recent-depositor species
//
// Per frame the backend binds the previous-frame buffers as *_src (read) and
// the next-frame buffers as *_dst (write), then swaps the bindings for the next
// frame (ping-pong). This mirrors the CPU double-buffering in
// `pipeline::diffuse` (src -> dst then `std::mem::swap`). Within one frame the
// ordering is:
//   1. agent_update : reads intensity_src (sense), writes agent state, then
//      deposits additively into intensity_dst and stamps species_dst
//      (last-writer-wins).  (sense -> steer -> move -> deposit)
//   2. decay_diffuse: reads the post-deposit intensity, applies decay then
//      diffuse, writes the final intensity + forwards species.
// See the per-file headers for how each stage binds src/dst.
// ---------------------------------------------------------------------------
