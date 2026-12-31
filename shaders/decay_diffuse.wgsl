// decay_diffuse.wgsl — compute stage transcribing the CPU decay + diffuse
// passes, one invocation per trail cell (task 11.1).
//
// Entry point:   @compute @workgroup_size(8, 8) fn decay_diffuse
// Transcribes:   src/sim.rs::sim_math::{decay_cell, diffuse_cell} and
//                src/sim.rs::pipeline::{decay, diffuse}.
//
// Requirements: 5.7 (decay), 5.8 (diffuse), 6.3 (per-cell species-owned rates),
//               5.10/6.6 (species channel forwarded for later coloring).
//
// ORDERING — matching the CPU pipeline. The CPU runs `decay(map)` IN PLACE over
// the whole map, THEN `diffuse(src=map, dst=scratch)` which reads the already-
// decayed map. To reproduce this faithfully in a single GPU pass that reads one
// consistent source buffer, every cell value this shader reads (the center AND
// each of its 8 neighbors) is first passed through decay_cell BEFORE computing
// the neighbor mean. That is exactly "decay the whole field, then diffuse the
// decayed field" without needing a second buffer or a second dispatch.
//
//   decayed(c)      = decay_cell(src[c], rate(owner(c)), dt)
//   neighbor_mean   = mean over 8 clamp-to-edge neighbors of decayed(n)
//   out(center)     = diffuse_cell(decayed(center), neighbor_mean,
//                                  diffuse_rate(owner(center)), dt)
//
// Each cell's decay/diffuse RATE comes from the species that owns that cell
// (species_src at that cell), exactly like pipeline::decay / pipeline::diffuse.
// The diffuse pass carries the species channel forward unchanged
// (species_dst = species_src), mirroring the CPU `dst.species.copy_from_slice`.
//
// Splitting into two passes (a decay pass writing a scratch buffer, then a
// diffuse pass) would be an equally faithful alternative; the single-pass
// decay-on-read form above is chosen because it needs no extra buffer and reads
// one consistent src. The CPU reference in src/sim.rs is AUTHORITATIVE and
// Property 11 (task 11.3) verifies equivalence.
//
// Binding model (ping-pong; see common.wgsl). This pass reads the post-deposit
// field (bound as *_src) and writes the final field (bound as *_dst):
//   @group(0) @binding(0) params        : uniform Params
//   @group(0) @binding(1) species       : storage, read        array<Species>
//   @group(0) @binding(2) intensity_src : storage, read        array<f32>
//   @group(0) @binding(3) intensity_dst : storage, read_write  array<f32>
//   @group(0) @binding(4) species_src   : storage, read        array<u32>
//   @group(0) @binding(5) species_dst   : storage, read_write  array<u32>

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

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> species: array<Species>;
@group(0) @binding(2) var<storage, read> intensity_src: array<f32>;
@group(0) @binding(3) var<storage, read_write> intensity_dst: array<f32>;
@group(0) @binding(4) var<storage, read> species_src: array<u32>;
@group(0) @binding(5) var<storage, read_write> species_dst: array<u32>;

fn cell_idx(x: u32, y: u32) -> u32 {
    return y * params.width + x;
}

fn species_at(id: u32) -> u32 {
    if (params.species_count == 0u) {
        return 0u;
    }
    let maxi = params.species_count - 1u;
    if (id > maxi) {
        return maxi;
    }
    return id;
}

// decay_cell — src/sim.rs::sim_math::decay_cell.
// factor = clamp(1 - rate*dt, 0, 1); result = clamp(v*factor, 0, 1).
fn decay_cell(v: f32, rate: f32, dt: f32) -> f32 {
    let factor = clamp(1.0 - rate * dt, 0.0, 1.0);
    return clamp(v * factor, 0.0, 1.0);
}

// diffuse_cell — src/sim.rs::sim_math::diffuse_cell.
// f = clamp(rate*dt, 0, 1); out = clamp(center + (neighbor_mean-center)*f, 0, 1).
fn diffuse_cell(center: f32, neighbor_mean: f32, rate: f32, dt: f32) -> f32 {
    let f = clamp(rate * dt, 0.0, 1.0);
    let out = center + (neighbor_mean - center) * f;
    return clamp(out, 0.0, 1.0);
}

// The decayed intensity of cell (x,y) using that cell's owning-species decay
// rate. This is the per-cell result of the CPU `decay` pass, computed on demand
// so the diffuse step reads a fully-decayed field (see ORDERING note above).
fn decayed_at(x: u32, y: u32) -> f32 {
    let idx = cell_idx(x, y);
    let owner = species_at(species_src[idx]);
    let rate = species[owner].trail_decay_rate;
    return decay_cell(intensity_src[idx], rate, params.dt);
}

@compute @workgroup_size(8, 8)
fn decay_diffuse(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    // Bounds-check: ignore invocations outside the trail map.
    if (x >= params.width || y >= params.height) {
        return;
    }
    if (params.width == 0u || params.height == 0u) {
        return;
    }

    let idx = cell_idx(x, y);

    // Forward the species channel unchanged (diffusion does not move species).
    species_dst[idx] = species_src[idx];

    // If there are no species, the CPU decay/diffuse passes are no-ops; keep
    // the intensity unchanged to match (species.is_empty() early return).
    if (params.species_count == 0u) {
        intensity_dst[idx] = intensity_src[idx];
        return;
    }

    let max_x = i32(params.width) - 1;
    let max_y = i32(params.height) - 1;
    let ix = i32(x);
    let iy = i32(y);

    // Mean of the 8 neighbors of the DECAYED field, clamp-to-edge at borders.
    var sum: f32 = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let nx = u32(clamp(ix + dx, 0, max_x));
            let ny = u32(clamp(iy + dy, 0, max_y));
            sum = sum + decayed_at(nx, ny);
        }
    }
    let neighbor_mean = sum / 8.0;

    // Center uses its own owning-species diffuse rate.
    let center_decayed = decayed_at(x, y);
    let owner = species_at(species_src[idx]);
    let diffuse_rate = species[owner].trail_diffuse_rate;

    intensity_dst[idx] = diffuse_cell(center_decayed, neighbor_mean, diffuse_rate, params.dt);
}
