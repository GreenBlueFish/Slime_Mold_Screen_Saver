// render.wgsl — full-screen render stage coloring the trail map (task 11.1).
//
// Entry points: @vertex fn vs_main   (full-screen triangle, no vertex buffer)
//               @fragment fn fs_main  (color = species[cell.species].color * intensity)
//
// Transcribes:  the per-cell render rule from src/sim.rs / design "Render"
//               step: each cell's displayed color is
//               species[cell.species].color * cell.intensity, most-recent
//               depositor owns the color.
//
// Requirements: 5.10 (color by owning species * intensity), 6.6 (per-species color).
//
// The final trail field is read as the two flat storage buffers produced by the
// decay_diffuse pass (intensity + species), indexed y*width + x. A standard
// full-screen triangle covers the viewport; the fragment maps its pixel
// coordinate to a trail cell and emits the colored result.
//
// Binding model:
//   @group(0) @binding(0) params    : uniform Params
//   @group(0) @binding(1) species   : storage, read  array<Species>
//   @group(0) @binding(2) intensity : storage, read  array<f32>   (final field)
//   @group(0) @binding(3) species_id: storage, read  array<u32>   (final owners)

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
@group(0) @binding(2) var<storage, read> intensity: array<f32>;
@group(0) @binding(3) var<storage, read> species_id: array<u32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    // UV in [0,1]x[0,1] across the full screen, origin top-left.
    @location(0) uv: vec2<f32>,
};

// Full-screen triangle: three clip-space vertices covering the viewport with no
// vertex/index buffer. vertex_index 0,1,2 -> a triangle that overspans NDC.
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    // Classic trick: positions at (-1,-1), (3,-1), (-1,3) in clip space with
    // matching UVs so the covered [-1,1]^2 maps to uv in [0,1].
    var out: VsOut;
    let x = f32((vi << 1u) & 2u);   // 0, 2, 0
    let y = f32(vi & 2u);           // 0, 0, 2
    // uv: (0,0),(2,0),(0,2)
    out.uv = vec2<f32>(x, y);
    // clip position: map uv [0,2] -> [-1,3]; flip Y so uv.y=0 is top.
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    return out;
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

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    if (params.width == 0u || params.height == 0u || params.species_count == 0u) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    // Map the UV to an integer trail cell, clamped to the last valid cell.
    let max_x = params.width - 1u;
    let max_y = params.height - 1u;
    var cx = u32(in.uv.x * f32(params.width));
    var cy = u32(in.uv.y * f32(params.height));
    if (cx > max_x) { cx = max_x; }
    if (cy > max_y) { cy = max_y; }

    let idx = cy * params.width + cx;
    let v = clamp(intensity[idx], 0.0, 1.0);
    let sp = species[species_at(species_id[idx])];

    // color = species color * intensity (R5.10, R6.6).
    let rgb = vec3<f32>(sp.color_r, sp.color_g, sp.color_b) * v;
    return vec4<f32>(rgb, 1.0);
}
