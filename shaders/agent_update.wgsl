// agent_update.wgsl — compute stage transcribing the CPU sense -> steer -> move
// -> deposit pipeline for one agent per invocation (task 11.1).
//
// Entry point:   @compute @workgroup_size(64) fn agent_update
// Transcribes:   src/sim.rs::sim_math::{sense_sample, tie_break_left, steer,
//                move_and_reflect} and src/sim.rs::pipeline::{step_agents,
//                deposit} (the sense/steer/move + deposit portion of one frame).
//
// Requirements: 5.1 (sense), 5.2/5.3/5.4 (steer + tie rules), 5.5/5.9 (move +
//               reflect), 5.6 (deposit), 6.3/6.5 (per-species params).
//
// The CPU reference in src/sim.rs is AUTHORITATIVE; Property 11 (task 11.3)
// verifies this transcription agrees with it. Keep the math bit-faithful.
//
// Binding model (ping-pong; see common.wgsl):
//   @group(0) @binding(0) params         : uniform Params
//   @group(0) @binding(1) species        : storage, read        array<Species>
//   @group(0) @binding(2) agents         : storage, read_write  array<Agent>
//   @group(0) @binding(3) intensity_src  : storage, read        array<f32>  (sense input)
//   @group(0) @binding(4) intensity_dst  : storage, read_write  array<f32>  (deposit target)
//   @group(0) @binding(5) species_dst    : storage, read_write  array<u32>  (deposit species stamp)
//
// NOTE: intensity_dst is expected to already hold a copy of the pre-deposit
// field (the backend copies intensity_src -> intensity_dst before this pass, or
// seeds dst = src) so the additive deposit here accumulates on top of the
// current field, exactly matching the CPU `deposit` pass which adds onto the
// live map. species_dst likewise starts as a copy of species_src.

struct Agent {
    x: f32,
    y: f32,
    heading: f32,
    species: u32,
};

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
@group(0) @binding(2) var<storage, read_write> agents: array<Agent>;
@group(0) @binding(3) var<storage, read> intensity_src: array<f32>;
@group(0) @binding(4) var<storage, read_write> intensity_dst: array<f32>;
@group(0) @binding(5) var<storage, read_write> species_dst: array<u32>;

// Row-major cell index, mirrors TrailMap::idx / TrailView::idx: y*width + x.
fn cell_idx(x: u32, y: u32) -> u32 {
    return y * params.width + x;
}

// Clamp a species id to a valid index, falling back to 0 when empty. Mirrors
// pipeline::species_at.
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

// -------------------------------------------------------------------------
// tie_break_left — bit-exact transcription of src/sim.rs::sim_math::tie_break_left.
//
// Rust reference (u64):
//   let mut h = (agent_idx as u64) | ((frame as u64) << 32);
//   h = h.wrapping_add(0x9E37_79B9_7F4A_7C15);
//   h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
//   h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
//   h ^= h >> 31;
//   (h & 1) == 0
//
// WGSL has no u64, so a 64-bit value is emulated with two u32 lanes (hi, lo)
// and all of add / mul / xor / shift are implemented with explicit 32-bit
// wrapping arithmetic that reproduces the exact bit result. u32 arithmetic in
// WGSL already wraps modulo 2^32, which we rely on for the low-lane carries and
// the partial products.
// -------------------------------------------------------------------------

struct U64 { hi: u32, lo: u32 };

// 64-bit wrapping add of two emulated u64 values.
fn u64_add(a: U64, b: U64) -> U64 {
    let lo = a.lo + b.lo;                 // wraps mod 2^32
    // Carry out of the low lane: 1 iff the sum wrapped below either addend.
    var carry: u32 = 0u;
    if (lo < a.lo) {
        carry = 1u;
    }
    let hi = a.hi + b.hi + carry;         // wraps mod 2^32
    return U64(hi, lo);
}

// 64-bit xor.
fn u64_xor(a: U64, b: U64) -> U64 {
    return U64(a.hi ^ b.hi, a.lo ^ b.lo);
}

// 64-bit logical right shift by `s` in [0,63]. Mirrors the specific shift
// amounts used by splitmix64 (30, 27, 31), but handles the general case.
fn u64_shr(a: U64, s: u32) -> U64 {
    if (s == 0u) {
        return a;
    }
    if (s < 32u) {
        // Bits from hi fall into lo; hi shifts right.
        let lo = (a.lo >> s) | (a.hi << (32u - s));
        let hi = a.hi >> s;
        return U64(hi, lo);
    }
    // s in [32,63]: hi becomes 0, lo gets the (s-32)-shifted hi.
    let sh = s - 32u;
    let lo = a.hi >> sh;
    return U64(0u, lo);
}

// 64-bit wrapping multiply of two emulated u64 values, keeping the low 64 bits.
// Implemented via 16-bit limbs. Each partial product a_i*b_j is at most
// 0xFFFF*0xFFFF = 0xFFFE0001, which fits in a u32. A limb can receive several
// such products PLUS an incoming carry, and that running sum CAN exceed 2^32
// (e.g. limb 2 takes three products). To avoid losing carry bits we fold each
// 32-bit accumulator back into "this-limb low 16 bits" + "carry into next
// limb" after EACH addition, so the accumulator `acc` never needs to hold more
// than one product plus a bounded carry at a time. This reproduces Rust's
// `wrapping_mul` on u64 (low 64 bits kept).
fn u64_mul(a: U64, b: U64) -> U64 {
    // Split each 64-bit operand into four 16-bit limbs, little-endian:
    // a = a0 + a1<<16 + a2<<32 + a3<<48.
    let a0 = a.lo & 0xFFFFu;
    let a1 = a.lo >> 16u;
    let a2 = a.hi & 0xFFFFu;
    let a3 = a.hi >> 16u;

    let b0 = b.lo & 0xFFFFu;
    let b1 = b.lo >> 16u;
    let b2 = b.hi & 0xFFFFu;
    let b3 = b.hi >> 16u;

    // Result limbs 0..3 (16 bits of data each). Limbs >= 4 are discarded by the
    // wrapping (mod 2^64) multiply. We accumulate each result limb in a 32-bit
    // value that holds "16 bits of result + room for carry", flushing the high
    // half as carry into the next limb. Because we flush after every product
    // the accumulator stays well under 2^32 (one product 0xFFFE0001 plus a
    // 16-bit-ish carry).
    var r0: u32 = 0u;
    var r1: u32 = 0u;
    var r2: u32 = 0u;
    var r3: u32 = 0u;

    // Helper inline: add a partial product `p` into result limb index `k`
    // (0..3) and propagate carry upward through r(k+1), r(k+2), ... Since WGSL
    // has no closures we inline the propagation per contributing product.

    // --- limb 0 gets a0*b0
    r0 = r0 + a0 * b0;
    r1 = r1 + (r0 >> 16u);
    r0 = r0 & 0xFFFFu;

    // --- limb 1 gets a0*b1 and a1*b0 (flush carry after each)
    r1 = r1 + a0 * b1;
    r2 = r2 + (r1 >> 16u);
    r1 = r1 & 0xFFFFu;
    r1 = r1 + a1 * b0;
    r2 = r2 + (r1 >> 16u);
    r1 = r1 & 0xFFFFu;

    // --- limb 2 gets a0*b2, a1*b1, a2*b0. We keep r3 masked to 16 bits after
    // each carry-in so neither r2 nor r3 can approach 2^32 (each holds at most
    // one product plus a 16-bit carry before being flushed).
    r2 = r2 + a0 * b2;
    r3 = (r3 + (r2 >> 16u)) & 0xFFFFu;
    r2 = r2 & 0xFFFFu;
    r2 = r2 + a1 * b1;
    r3 = (r3 + (r2 >> 16u)) & 0xFFFFu;
    r2 = r2 & 0xFFFFu;
    r2 = r2 + a2 * b0;
    r3 = (r3 + (r2 >> 16u)) & 0xFFFFu;
    r2 = r2 & 0xFFFFu;

    // --- limb 3 gets a0*b3, a1*b2, a2*b1, a3*b0 (carry out of limb 3 is the
    // 2^64 overflow and is discarded). Mask to 16 bits after each product so
    // the accumulator never exceeds ~0xFFFF + 0xFFFE0001 < 2^32.
    r3 = (r3 + a0 * b3) & 0xFFFFu;
    r3 = (r3 + a1 * b2) & 0xFFFFu;
    r3 = (r3 + a2 * b1) & 0xFFFFu;
    r3 = (r3 + a3 * b0) & 0xFFFFu;

    let lo = r0 | (r1 << 16u);
    let hi = r2 | (r3 << 16u);
    return U64(hi, lo);
}

fn tie_break_left(agent_idx: u32, frame: u32) -> bool {
    // h = agent_idx as u64 | (frame as u64 << 32)  => lo = agent_idx, hi = frame
    var h = U64(frame, agent_idx);

    // + 0x9E37_79B9_7F4A_7C15
    h = u64_add(h, U64(0x9E3779B9u, 0x7F4A7C15u));

    // (h ^ (h >> 30)) * 0xBF58_476D_1CE4_E5B9
    h = u64_mul(u64_xor(h, u64_shr(h, 30u)), U64(0xBF58476Du, 0x1CE4E5B9u));

    // (h ^ (h >> 27)) * 0x94D0_49BB_1331_11EB
    h = u64_mul(u64_xor(h, u64_shr(h, 27u)), U64(0x94D049BBu, 0x133111EBu));

    // h ^= h >> 31
    h = u64_xor(h, u64_shr(h, 31u));

    // (h & 1) == 0  — only the low bit of the low lane matters.
    return (h.lo & 1u) == 0u;
}

// -------------------------------------------------------------------------
// sense_sample — transcription of src/sim.rs::sim_math::sense_sample.
// Mean intensity over the `size x size` square centered on `pos`, clamp-to-edge.
// -------------------------------------------------------------------------
fn sense_sample(px: f32, py: f32, size: u32) -> f32 {
    if (params.width == 0u || params.height == 0u) {
        return 0.0;
    }
    var s: u32 = size;
    if (s == 0u) {
        s = 1u;
    }

    // Center cell = cell containing pos (floor). i32 so the window can go
    // negative before clamping, matching the Rust `as i32` casts.
    let cx = i32(floor(px));
    let cy = i32(floor(py));
    let half = i32(s / 2u);

    let max_x = i32(params.width) - 1;
    let max_y = i32(params.height) - 1;

    var sum: f32 = 0.0;
    for (var oy: u32 = 0u; oy < s; oy = oy + 1u) {
        var yy = cy - half + i32(oy);
        yy = clamp(yy, 0, max_y);
        for (var ox: u32 = 0u; ox < s; ox = ox + 1u) {
            var xx = cx - half + i32(ox);
            xx = clamp(xx, 0, max_x);
            sum = sum + intensity_src[cell_idx(u32(xx), u32(yy))];
        }
    }
    return sum / f32(s * s);
}

// -------------------------------------------------------------------------
// steer — transcription of src/sim.rs::sim_math::steer.
// Same TOL = 1e-4, forward-tie rule, left/right tie via tie_break_left,
// single-strongest otherwise. delta = turn * dt; left => heading - delta,
// right => heading + delta.
// -------------------------------------------------------------------------
fn steer(
    heading: f32,
    left: f32,
    forward: f32,
    right: f32,
    turn: f32,
    dt: f32,
    agent_idx: u32,
    frame: u32,
) -> f32 {
    let TOL: f32 = 1e-4;
    let delta = turn * dt;

    let m = max(left, max(forward, right));

    // R5.3 forward-tie (also covers forward sole-max / all equal).
    if (forward >= m - TOL) {
        return heading;
    }

    // R5.4 left/right-only tie, broken deterministically per agent/frame.
    if (abs(left - right) <= TOL) {
        if (tie_break_left(agent_idx, frame)) {
            return heading - delta;
        }
        return heading + delta;
    }

    // R5.2 rotate toward the single strongest side sensor.
    if (left > right) {
        return heading - delta;
    }
    return heading + delta;
}

// -------------------------------------------------------------------------
// move_and_reflect — transcription of src/sim.rs::sim_math::move_and_reflect.
// Returns the new (x, y, heading) packed in a vec3. Advance by speed*dt along
// heading; clamp+reflect at [0,w]x[0,h]; atan2 guard for the (0,0) velocity.
// -------------------------------------------------------------------------
fn move_and_reflect(
    px: f32,
    py: f32,
    heading: f32,
    speed: f32,
    dt: f32,
    w: f32,
    h: f32,
) -> vec3<f32> {
    var hi_x: f32 = 0.0;
    if (w > 0.0) { hi_x = w; }
    var hi_y: f32 = 0.0;
    if (h > 0.0) { hi_y = h; }

    let step = speed * dt;
    var vx = cos(heading) * step;
    var vy = sin(heading) * step;

    // No movement: keep heading, clamp current position in-bounds.
    if (step == 0.0) {
        let cx = clamp(px, 0.0, hi_x);
        let cy = clamp(py, 0.0, hi_y);
        return vec3<f32>(cx, cy, heading);
    }

    var nx = px + vx;
    var ny = py + vy;

    // X axis reflect.
    if (nx < 0.0) {
        nx = 0.0;
        vx = -vx;
    } else if (nx > hi_x) {
        nx = hi_x;
        vx = -vx;
    }

    // Y axis reflect.
    if (ny < 0.0) {
        ny = 0.0;
        vy = -vy;
    } else if (ny > hi_y) {
        ny = hi_y;
        vy = -vy;
    }

    var new_heading = heading;
    if (!(vx == 0.0 && vy == 0.0)) {
        new_heading = atan2(vy, vx);
    }

    let fx = clamp(nx, 0.0, hi_x);
    let fy = clamp(ny, 0.0, hi_y);
    return vec3<f32>(fx, fy, new_heading);
}

// Clamp a float coordinate to a valid 0..=max cell index, NaN/<=0 -> 0.
// Mirrors pipeline::clamp_coord. (WGSL: a NaN comparison is false, so the
// `v > 0.0` branch is skipped for NaN, yielding 0, matching Rust.)
fn clamp_coord(v: f32, maxv: u32) -> u32 {
    if (v > 0.0) {
        let c = u32(v);
        if (c > maxv) {
            return maxv;
        }
        return c;
    }
    return 0u;
}

@compute @workgroup_size(64)
fn agent_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    // Bounds-check against the live agent count.
    if (i >= params.agent_count) {
        return;
    }

    var agent = agents[i];
    let sp = species[species_at(agent.species)];

    // --- Sense (R5.1): three sensor sample centers at sensor_distance ahead
    // along heading - sensor_angle, heading, heading + sensor_angle.
    let left_dir = agent.heading - sp.sensor_angle;
    let fwd_dir = agent.heading;
    let right_dir = agent.heading + sp.sensor_angle;

    let left_x = agent.x + cos(left_dir) * sp.sensor_distance;
    let left_y = agent.y + sin(left_dir) * sp.sensor_distance;
    let fwd_x = agent.x + cos(fwd_dir) * sp.sensor_distance;
    let fwd_y = agent.y + sin(fwd_dir) * sp.sensor_distance;
    let right_x = agent.x + cos(right_dir) * sp.sensor_distance;
    let right_y = agent.y + sin(right_dir) * sp.sensor_distance;

    let left = sense_sample(left_x, left_y, sp.sensor_size);
    let forward = sense_sample(fwd_x, fwd_y, sp.sensor_size);
    let right = sense_sample(right_x, right_y, sp.sensor_size);

    // --- Steer (R5.2-R5.4).
    let steered = steer(
        agent.heading,
        left,
        forward,
        right,
        sp.turn_speed,
        params.dt,
        i,
        params.frame,
    );

    // --- Move + reflect (R5.5, R5.9).
    let moved = move_and_reflect(
        agent.x,
        agent.y,
        steered,
        sp.move_speed,
        params.dt,
        f32(params.width),
        f32(params.height),
    );
    agent.x = moved.x;
    agent.y = moved.y;
    agent.heading = moved.z;

    // Write back agent state.
    agents[i] = agent;

    // --- Deposit (R5.6). Additive into intensity_dst at the agent's cell,
    // clamped to [0,1]; stamp species_dst with the agent's species
    // (last-writer-wins, matching the GPU deposit note in the design). Guard
    // indexing by clamping the (possibly boundary) position into a valid cell.
    if (params.width == 0u || params.height == 0u) {
        return;
    }
    let max_x = params.width - 1u;
    let max_y = params.height - 1u;
    let cxu = clamp_coord(agent.x, max_x);
    let cyu = clamp_coord(agent.y, max_y);
    let idx = cell_idx(cxu, cyu);

    // Additive-with-clamp. Concurrent agents on the same cell race here; the
    // design accepts additive-with-clamp + last-writer species for GPU, with
    // the CPU reference as the authoritative contract (see Property 11).
    let v = intensity_dst[idx] + sp.trail_deposit_weight;
    intensity_dst[idx] = clamp(v, 0.0, 1.0);
    species_dst[idx] = agent.species;
}
