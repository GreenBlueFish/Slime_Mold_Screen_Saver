//! Full-screen screensaver runtime (R1.1, R1.7, R1.8, R10.1).
//!
//! This is the real runtime that the `.scr` `/s` (full-screen) and `/p`
//! (preview) branches dispatch into. It is **GPU-first with a CPU fallback**:
//!
//! - [`crate::backend::select_backend_kind`] decides GPU vs CPU from settings.
//!   On a GPU decision the runtime brings a surface-compatible wgpu device up
//!   and runs the compute [`GpuSimulation`], presenting its resident trail
//!   field directly via `shaders/render.wgsl`. If any part of GPU bring-up
//!   fails (wgpu setup or device/resident creation) the runtime logs the
//!   reason and falls back to the proven CPU path.
//! - The CPU path is unchanged: it runs [`CpuSimulation`] and blits
//!   [`render_to_rgba`] output to the surface via a full-screen textured
//!   triangle, the same approach the developer debug viewer uses (which is
//!   known to compile and run on the target machine).
//! - **Primary monitor only** — a single borderless-fullscreen winit window on
//!   the primary display. Multi-monitor spanning is future work handled by the
//!   display manager.
//!
//! Input handling matches the lifecycle contract: key/button presses exit
//! immediately, and cursor movement exits only after the startup grace period
//! once it leaves the dead-zone (R1.7, R1.8), enforced by
//! [`crate::lifecycle::InputMonitor`] / [`crate::lifecycle::LifecycleController`].
//! The GPU and CPU paths run in two sibling functions that share identical
//! input/exit/grace/logging logic (copied verbatim); only resource setup and
//! the per-frame "advance + fill the surface view" differ.
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use winit::event::{ElementState, Event, KeyEvent, WindowEvent};
use winit::event_loop::{ControlFlow, EventLoop};
use winit::window::{Window, WindowBuilder};
use crate::backend::Backend;
use crate::cpu::CpuSimulation;
use crate::gpu::GpuSimulation;
use crate::lifecycle::{InputEvent, InputMonitor, LifecycleController};
use crate::renderer::{rainbow_color, render_to_rgba};
use crate::settings::{Settings, Species};
use crate::sim::SimulationEngine;

/// Full-screen-triangle blit shader (verbatim from the debug viewer): samples
/// the source RGBA texture onto the surface. `uv.y` is oriented so the image is
/// upright (row 0 at the top). The source texture is the reduced-resolution
/// trail map; the GPU upscales it to the full-screen surface for free.
///
/// Used by the CPU path only; the GPU path presents its resident field via
/// `shaders/render.wgsl` and never touches this blit.
const SHADER: &str = r#"
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    // Full-screen triangle sweeping uv (0,0), (2,0), (0,2).
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: VsOut;
    // Clip position: map uv [0,2] -> clip; flip Y so uv.y = 0 is the top row.
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return textureSample(tex, samp, in.uv);
}
"#;

/// Run the full-screen screensaver until any qualifying input terminates it
/// (R1.1, R1.7, R1.8, R10.1).
///
/// Builds a single borderless-fullscreen window on the primary monitor, picks a
/// backend with [`crate::backend::select_backend_kind`], and dispatches into the
/// GPU or CPU sibling runner. The GPU runner falls back to the CPU runner on any
/// bring-up failure. Both runners own an event loop that drives frames on
/// `ControlFlow::Poll` and exits when the [`LifecycleController`]'s shared flag
/// is set by a key press, mouse-button press, cursor movement past the dead-zone
/// (after the grace period), or a window close request. On return, all owned
/// resources (simulation, surface, window) drop at scope end, which satisfies
/// the teardown intent.
pub fn run_fullscreen(cfg: &Settings) {
    crate::log::log("run_fullscreen: enter");

    // --- Window: borderless fullscreen on the primary monitor. ---
    let event_loop = match EventLoop::new() {
        Ok(el) => el,
        Err(e) => {
            crate::log::log(&format!("runtime: EventLoop::new failed: {e:?}"));
            return;
        }
    };
    crate::log::log("run_fullscreen: event_loop created");

    let primary = event_loop.primary_monitor();
    let window = match WindowBuilder::new()
        .with_title("Slime Mold Screen Saver")
        .with_fullscreen(Some(winit::window::Fullscreen::Borderless(primary)))
        // Create the window VISIBLE. A hidden borderless-fullscreen window on
        // Windows could fail to ever present / idle the run loop out, so we
        // accept a possible brief launch flash for now (correctness first) and
        // can re-address the flash once the runtime reliably RUNS.
        .build(&event_loop)
    {
        Ok(w) => Arc::new(w),
        Err(e) => {
            crate::log::log(&format!("runtime: window build failed: {e:?}"));
            return;
        }
    };
    window.set_cursor_visible(false);

    // Physical size of the full-screen window (display dimensions for the sim's
    // bookkeeping; the actual grid is the reduced CPU resolution derived inside
    // CpuSimulation::new from `cfg`).
    let size = window.inner_size();
    let disp_w = size.width.max(1);
    let disp_h = size.height.max(1);
    crate::log::log(&format!(
        "run_fullscreen: window built {disp_w}x{disp_h}"
    ));

    // Time-based seed so each launch produces a different starting layout.
    let seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x51176D);

    // Decide the backend and log it (Backend derives Debug).
    let backend = crate::backend::select_backend_kind(cfg);
    crate::log::log(&format!("run_fullscreen: backend={:?}", backend));

    match backend {
        Backend::Gpu => run_fullscreen_gpu(cfg, event_loop, window, disp_w, disp_h, seed),
        Backend::Cpu => run_fullscreen_cpu(cfg, event_loop, window, disp_w, disp_h, seed),
    }
}

/// GPU-backed full-screen runner (R4): brings a surface-compatible wgpu device
/// up, runs the compute [`GpuSimulation`], and presents its resident trail field
/// directly via `shaders/render.wgsl`. On any bring-up failure it logs the
/// reason and delegates to [`run_fullscreen_cpu`] with the same window/event
/// loop, so the screensaver always runs.
///
/// The input/exit/grace/logging logic in the event loop is copied verbatim from
/// the CPU runner: same key/button/cursor exit rules, the same two grace clocks,
/// the same 1200ms cursor floor, the same log lines, and the same surface-loss
/// recovery match. Only the resource setup and the per-frame body differ.
fn run_fullscreen_gpu(
    cfg: &Settings,
    event_loop: EventLoop<()>,
    window: Arc<Window>,
    disp_w: u32,
    disp_h: u32,
    seed: u64,
) {
    // --- Preset rotation (R-rotation). ---
    //
    // Build the rotation playlist from the top-level settings. When present it
    // drives which preset is on screen; the EFFECTIVE initial settings come from
    // the rotation's current entry, otherwise from `cfg`. The GPU sim and the
    // render-path species are built from these effective settings.
    let mut rotation = crate::rotation::Rotation::from_settings(cfg);
    let active: Settings = match rotation.as_ref() {
        Some(rot) => {
            crate::log::log(&format!(
                "run_fullscreen: rotation active, {} presets",
                rot.len()
            ));
            rot.current().clone()
        }
        None => cfg.clone(),
    };
    let mut species = active.species.clone();

    // --- wgpu setup (same pattern as the CPU path's setup). ---
    //
    // The async block returns `Option<(...)>`: on any wgpu failure
    // (create_surface / request_adapter / request_device) it logs the stage and
    // returns `None` so we can fall back to the CPU path instead of panicking.
    // On the GUI-subsystem release build a panic is invisible, so logging +
    // graceful fallback makes the failure stage visible in the log.
    let setup = pollster::block_on(async {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });
        let surface = match instance.create_surface(window.clone()) {
            Ok(s) => s,
            Err(e) => {
                crate::log::log(&format!("run_fullscreen: create_surface failed: {e:?}"));
                return None;
            }
        };
        let adapter = match instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
        {
            Some(a) => a,
            None => {
                crate::log::log("run_fullscreen: request_adapter failed: no adapter");
                return None;
            }
        };
        // Request a device with the adapter's own limits so the GPU sim's large
        // storage buffers are permitted up to what the hardware supports. The
        // same limits are handed to `ready_on` below, so capture them out.
        let adapter_limits = adapter.limits();
        let (device, queue) = match adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("screensaver-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: adapter_limits.clone(),
                },
                None,
            )
            .await
        {
            Ok(dq) => dq,
            Err(e) => {
                crate::log::log(&format!("run_fullscreen: request_device failed: {e:?}"));
                return None;
            }
        };
        let caps = surface.get_capabilities(&adapter);
        let surface_format = caps.formats[0];
        crate::log::log(&format!(
            "run_fullscreen: wgpu device ready, surface_format={surface_format:?}"
        ));
        let win_size = window.inner_size();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: win_size.width.max(1),
            height: win_size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);
        Some((device, queue, surface, config, surface_format, adapter_limits))
    });

    // Graceful failure: if wgpu setup returned None, the reason was already
    // logged inside the async block. Fall back to the CPU path on the same
    // window + event loop so the screensaver still runs.
    let (device, queue, surface, config, surface_format, adapter_limits) = match setup {
        Some(parts) => parts,
        None => {
            crate::log::log("run_fullscreen: GPU wgpu setup failed; falling back to CPU");
            run_fullscreen_cpu(cfg, event_loop, window, disp_w, disp_h, seed);
            return;
        }
    };

    // Bring the resident GPU simulation up on the surface-compatible device.
    // `ready_on` is synchronous and takes owned device/queue: `device` is also
    // used by the loop (surface configuration), so clone it; `queue` is only
    // used by the resident sim/present pass, so hand the original to `ready_on`.
    let mut gpu = match GpuSimulation::ready_on(
        device,
        queue,
        adapter_limits,
        &active,
        disp_w,
        disp_h,
        seed,
    ) {
        Ok(g) => g,
        Err(e) => {
            crate::log::log(&format!(
                "run_fullscreen: GPU bringup failed ({e}); falling back to CPU"
            ));
            run_fullscreen_cpu(cfg, event_loop, window, disp_w, disp_h, seed);
            return;
        }
    };
    crate::log::log("run_fullscreen: gpu sim created");

    // Build the present resources ONCE from the resident device. The resident
    // buffers are bound fresh each present, so these outlive every frame.
    let pr = gpu
        .resident()
        .expect("ready")
        .create_present_resources(surface_format);

    crate::log::log("run_fullscreen: wgpu setup complete, entering event loop");

    // The surface config must be mutable for Resized handling (same as CPU).
    let mut config = config;

    // --- Input / lifecycle. ---
    let controller = LifecycleController::new();
    // The InputMonitor is anchored at the first observed cursor position; until
    // then cursor baseline is unknown. Key/button presses exit regardless.
    let mut monitor: Option<InputMonitor> = None;
    // Clock for the grace period. IMPORTANT: this is NOT started at function
    // entry — the window/wgpu init below is slow, so anchoring the grace clock
    // here would let it expire before the OS delivers the first real cursor
    // events, instantly tripping the dead-zone on launch-time jitter. Instead
    // the clock starts at the FIRST observed cursor position (see CursorMoved),
    // so the 1000 ms grace genuinely protects the launch window.
    let mut grace_start: Option<Instant> = None;
    // The window is created VISIBLE now, so there is no reveal step. We keep
    // `first_frame_done` purely to log the first successful present once.
    let mut first_frame_done = false;
    // Logs the first RedrawRequested once, independent of whether the frame
    // presents, so the log shows whether redraw events arrive at all.
    let mut first_redraw_logged = false;
    let mut last = Instant::now();

    // Drive frames on Poll and request the very first redraw explicitly, so the
    // first frame is requested even if AboutToWait timing is odd on this setup.
    event_loop.set_control_flow(ControlFlow::Poll);
    window.request_redraw();

    // Startup grace for KEY and MOUSE-BUTTON presses, anchored at the moment we
    // enter the event loop. The keystroke that launched the screensaver from a
    // terminal (`cargo run -- /s`) is delivered to the fullscreen window as a
    // KeyboardInput(Pressed) the instant it gains focus; without this guard it
    // would dismiss the screensaver before the first frame ever draws. Ignoring
    // key/button presses for GRACE_PERIOD_MS absorbs that launch artifact. This
    // is a SEPARATE clock from the cursor dead-zone's `grace_start` (which is
    // anchored at the first cursor move) — two clocks, by design. `launch` is
    // `Copy` and is captured by the `move` closure below.
    // Rainbow animation clock: elapsed seconds drive per-species hue cycling for
    // any species whose `rainbow` flag is set. Started once, read each frame.
    let rainbow_clock = Instant::now();
    let launch = Instant::now();

    let _ = event_loop.run(move |event, elwt| match event {
        Event::WindowEvent { event, .. } => match event {
            WindowEvent::CloseRequested => {
                crate::log::log("run_fullscreen: exit (close requested)");
                controller.request_exit();
                elwt.exit();
            }
            // Key press exits (R1.7) — but NOT during the startup grace, so the
            // keystroke that launched `cargo run -- /s` from a terminal can't
            // instantly dismiss the screensaver before it draws. The grace
            // check is computed HERE (at event time) off the `launch` clock.
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => {
                if launch.elapsed().as_millis() < crate::lifecycle::GRACE_PERIOD_MS as u128 {
                    crate::log::log("run_fullscreen: key ignored (startup grace)");
                } else {
                    crate::log::log("run_fullscreen: exit (key)");
                    controller.request_exit();
                    elwt.exit();
                }
            }
            // Mouse-button press exits (R1.7) — same startup-grace guard as keys
            // above, so a launch-time button artifact can't dismiss instantly.
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                ..
            } => {
                if launch.elapsed().as_millis() < crate::lifecycle::GRACE_PERIOD_MS as u128 {
                    crate::log::log("run_fullscreen: button ignored (startup grace)");
                } else {
                    crate::log::log("run_fullscreen: exit (button)");
                    controller.request_exit();
                    elwt.exit();
                }
            }
            // Cursor movement: the first move only anchors the dead-zone
            // baseline AND starts the grace clock; later moves are judged
            // against the grace period + dead-zone (R1.7, R1.8).
            WindowEvent::CursorMoved { position, .. } => {
                let x = position.x;
                let y = position.y;
                match (monitor.as_ref(), grace_start) {
                    (Some(m), Some(started)) => {
                        // Belt-and-suspenders: ignore ALL cursor-move exits for
                        // a hard minimum after the grace clock starts, on top
                        // of the InputMonitor's own grace. This absorbs the
                        // launch-time cursor jitter (hand still on the mouse +
                        // focus-grab synthesized moves) that previously tripped
                        // the dead-zone immediately.
                        if started.elapsed().as_millis() < 1200 {
                            return;
                        }
                        let elapsed_ms = started.elapsed().as_millis() as u64;
                        controller.on_input(m, &InputEvent::CursorMoved { x, y }, elapsed_ms);
                        if controller.should_exit() {
                            crate::log::log("run_fullscreen: exit (cursor dead-zone)");
                            elwt.exit();
                        }
                    }
                    _ => {
                        // First observed cursor position anchors the dead-zone
                        // baseline and starts the grace clock; do NOT judge
                        // exit on this move.
                        monitor = Some(InputMonitor::new(x, y));
                        grace_start = Some(Instant::now());
                    }
                }
            }
            WindowEvent::Resized(new) => {
                config.width = new.width.max(1);
                config.height = new.height.max(1);
                surface.configure(gpu.resident().expect("ready").device(), &config);
            }
            WindowEvent::RedrawRequested => {
                if !first_redraw_logged {
                    crate::log::log("run_fullscreen: first RedrawRequested");
                    first_redraw_logged = true;
                }
                // Honor an exit requested outside this arm (e.g. cursor move)
                // so teardown happens promptly.
                if controller.should_exit() {
                    elwt.exit();
                    return;
                }
                // Advance the simulation by the real elapsed time (clamped).
                let dt = last.elapsed().as_secs_f32().min(0.1);
                last = Instant::now();
                // Preset rotation: BEFORE stepping, advance the playlist when the
                // current preset's hold time has elapsed. A matching agent total
                // lets us morph (swap params/colors, keep the live field); a
                // changed total forces a hard-cut reseed at the same dims.
                if let Some(rot) = rotation.as_mut() {
                    if let Some(newset) = rot.tick(std::time::Instant::now()) {
                        let new_species = newset.species.clone();
                        let new_total: u32 =
                            new_species.iter().map(|s| s.agent_count).sum();
                        let cur_total: u32 =
                            species.iter().map(|s| s.agent_count).sum();
                        if new_total == cur_total {
                            // Morph: same population, swap params/colors only.
                            species = new_species;
                            gpu.upload_species(&species);
                        } else {
                            // Hard-cut: population changed, reseed at same dims.
                            species = new_species;
                            gpu.reinit(newset, disp_w, disp_h, seed);
                        }
                        crate::log::log("run_fullscreen: rotation switch");
                    }
                }
                // Step FIRST so the &mut borrow of `gpu` ends at this semicolon;
                // the resident() &self borrow below then does not overlap it.
                gpu.step(dt);
                // Rainbow: if any species cycles its hue, re-upload the per-species
                // params with THIS frame's colors so the present shows the rainbow.
                if species.iter().any(|s| s.rainbow) {
                    let elapsed = rainbow_clock.elapsed().as_secs_f32();
                    let display_species: Vec<Species> = species
                        .iter()
                        .map(|s| {
                            let mut c = *s;
                            c.color = rainbow_color(s, elapsed);
                            c
                        })
                        .collect();
                    gpu.upload_species(&display_species);
                }
                // Acquire the next surface frame, recovering from loss. Same
                // match arms as the CPU path.
                let frame = match surface.get_current_texture() {
                    Ok(f) => f,
                    Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                        surface.configure(gpu.resident().expect("ready").device(), &config);
                        return;
                    }
                    Err(wgpu::SurfaceError::OutOfMemory) => {
                        crate::log::log("run_fullscreen: exit (surface out of memory)");
                        controller.request_exit();
                        elwt.exit();
                        return;
                    }
                    Err(_) => return,
                };
                let view = frame.texture.create_view(&Default::default());
                // Present the resident trail field directly; this records and
                // submits its own render pass into `view`.
                gpu.resident().expect("ready").present(&pr, &view);
                frame.present();
                // Log the first successful present once. The window is already
                // visible, so there is no reveal step here anymore.
                if !first_frame_done {
                    crate::log::log("run_fullscreen: first frame presented");
                    first_frame_done = true;
                }
            }
            _ => {}
        },
        // Continuously drive animation: ask for another frame each loop.
        Event::AboutToWait => {
            if controller.should_exit() {
                crate::log::log("run_fullscreen: exit (about-to-wait)");
                elwt.exit();
            } else {
                window.request_redraw();
            }
        }
        _ => {}
    });
    crate::log::log("run_fullscreen: event loop returned, exiting");
}

/// CPU-backed full-screen runner: the proven path that runs a [`CpuSimulation`]
/// at the settings' reduced CPU resolution and presents each frame by uploading
/// the colored trail map into a source texture and blitting it full-screen.
///
/// This is the original `run_fullscreen` body, unchanged in behavior: same input
/// handling, grace clocks, logging, surface-loss recovery, and frame work. It is
/// also the fallback target when GPU bring-up fails.
fn run_fullscreen_cpu(
    cfg: &Settings,
    event_loop: EventLoop<()>,
    window: Arc<Window>,
    disp_w: u32,
    disp_h: u32,
    seed: u64,
) {
    // --- Preset rotation (R-rotation). ---
    //
    // Build the rotation playlist from the top-level settings. When present it
    // selects the preset on screen; the EFFECTIVE initial settings come from the
    // rotation's current entry, otherwise from `cfg`. The CPU sim, the grid dims,
    // and the render-path species are all built from these effective settings.
    let mut rotation = crate::rotation::Rotation::from_settings(cfg);
    let active: Settings = match rotation.as_ref() {
        Some(rot) => {
            crate::log::log(&format!(
                "run_fullscreen: rotation active, {} presets",
                rot.len()
            ));
            rot.current().clone()
        }
        None => cfg.clone(),
    };

    // The trail-map (simulation) dimensions come from the reduced CPU
    // resolution in settings; the source texture and texture upload are sized
    // to these, and the blit upscales to the full-screen surface.
    let [gw, gh] = active.global.cpu_reduced_resolution;
    let gw = gw.max(1);
    let gh = gh.max(1);
    // Keep the species set for render_to_rgba coloring each frame. Mutable so a
    // rotation switch can swap in the new preset's species.
    let mut species = active.species.clone();

    let mut sim = CpuSimulation::new(&active, disp_w, disp_h, seed);
    crate::log::log("run_fullscreen: cpu sim created");

    // --- wgpu setup (same pattern as the debug viewer). ---
    //
    // The async block returns `Option<(...)>`: on any wgpu failure
    // (create_surface / request_adapter / request_device) it logs the reason
    // and returns `None` so the caller can log + return gracefully instead of
    // panicking. On the GUI-subsystem release build a panic is invisible, so a
    // silent/panic exit would look like an instant clean return; logging +
    // graceful return makes the failure stage visible in the log.
    let setup = pollster::block_on(async {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });
        let surface = match instance.create_surface(window.clone()) {
            Ok(s) => s,
            Err(e) => {
                crate::log::log(&format!("run_fullscreen: create_surface failed: {e:?}"));
                return None;
            }
        };
        let adapter = match instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
        {
            Some(a) => a,
            None => {
                crate::log::log("run_fullscreen: request_adapter failed: no adapter");
                return None;
            }
        };
        let (device, queue) = match adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("screensaver-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                },
                None,
            )
            .await
        {
            Ok(dq) => dq,
            Err(e) => {
                crate::log::log(&format!("run_fullscreen: request_device failed: {e:?}"));
                return None;
            }
        };
        let caps = surface.get_capabilities(&adapter);
            let surface_format = caps.formats[0];
            crate::log::log(&format!(
                "run_fullscreen: wgpu device ready, surface_format={surface_format:?}"
            ));
            let win_size = window.inner_size();
            let config = wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format: surface_format,
                width: win_size.width.max(1),
                height: win_size.height.max(1),
                present_mode: wgpu::PresentMode::Fifo,
                alpha_mode: caps.alpha_modes[0],
                view_formats: vec![],
                desired_maximum_frame_latency: 2,
            };
            surface.configure(&device, &config);
            // Source texture holding the latest simulation frame at the reduced
            // trail-map resolution (gw x gh RGBA8). Uploaded via write_texture,
            // sampled by the blit shader, upscaled to the surface.
            let src_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("screensaver-src-tex"),
                size: wgpu::Extent3d {
                    width: gw,
                    height: gh,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let src_view = src_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("screensaver-sampler"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::FilterMode::Nearest,
                ..Default::default()
            });
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("screensaver-blit"),
                source: wgpu::ShaderSource::Wgsl(SHADER.into()),
            });
            let bind_group_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("screensaver-bgl"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                            count: None,
                        },
                    ],
                });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("screensaver-bind-group"),
                layout: &bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&src_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                ],
            });
            let pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("screensaver-pipeline-layout"),
                    bind_group_layouts: &[&bind_group_layout],
                    push_constant_ranges: &[],
                });
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("screensaver-pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: "vs_main",
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: "fs_main",
                    targets: &[Some(wgpu::ColorTargetState {
                        format: surface_format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
            });
            Some((device, queue, surface, config, pipeline, bind_group, src_tex))
        });
    // Graceful failure: if wgpu setup returned None, the reason was already
    // logged inside the async block. Log + return instead of continuing.
    let (device, queue, surface, mut config, pipeline, bind_group, src_tex) = match setup {
        Some(parts) => parts,
        None => {
            crate::log::log("run_fullscreen: wgpu setup failed, exiting");
            return;
        }
    };
    crate::log::log("run_fullscreen: wgpu setup complete, entering event loop");

    // --- Input / lifecycle. ---
    let controller = LifecycleController::new();
    // The InputMonitor is anchored at the first observed cursor position; until
    // then cursor baseline is unknown. Key/button presses exit regardless.
    let mut monitor: Option<InputMonitor> = None;
    // Clock for the grace period. IMPORTANT: this is NOT started at function
    // entry — the window/wgpu init below is slow, so anchoring the grace clock
    // here would let it expire before the OS delivers the first real cursor
    // events, instantly tripping the dead-zone on launch-time jitter. Instead
    // the clock starts at the FIRST observed cursor position (see CursorMoved),
    // so the 1000 ms grace genuinely protects the launch window.
    let mut grace_start: Option<Instant> = None;
    // The window is created VISIBLE now, so there is no reveal step. We keep
    // `first_frame_done` purely to log the first successful present once.
    let mut first_frame_done = false;
    // Logs the first RedrawRequested once, independent of whether the frame
    // presents, so the log shows whether redraw events arrive at all.
    let mut first_redraw_logged = false;
    let mut last = Instant::now();

    // Drive frames on Poll and request the very first redraw explicitly, so the
    // first frame is requested even if AboutToWait timing is odd on this setup.
    event_loop.set_control_flow(ControlFlow::Poll);
    window.request_redraw();

    // Startup grace for KEY and MOUSE-BUTTON presses, anchored at the moment we
    // enter the event loop. The keystroke that launched the screensaver from a
    // terminal (`cargo run -- /s`) is delivered to the fullscreen window as a
    // KeyboardInput(Pressed) the instant it gains focus; without this guard it
    // would dismiss the screensaver before the first frame ever draws. Ignoring
    // key/button presses for GRACE_PERIOD_MS absorbs that launch artifact. This
    // is a SEPARATE clock from the cursor dead-zone's `grace_start` (which is
    // anchored at the first cursor move) — two clocks, by design. `launch` is
    // `Copy` and is captured by the `move` closure below.
    // Rainbow animation clock: elapsed seconds drive per-species hue cycling for
    // any species whose `rainbow` flag is set. Started once, read each frame.
    let rainbow_clock = Instant::now();
    let launch = Instant::now();

    let _ = event_loop.run(move |event, elwt| match event {
        Event::WindowEvent { event, .. } => match event {
            WindowEvent::CloseRequested => {
                crate::log::log("run_fullscreen: exit (close requested)");
                controller.request_exit();
                elwt.exit();
            }
            // Key press exits (R1.7) — but NOT during the startup grace, so the
            // keystroke that launched `cargo run -- /s` from a terminal can't
            // instantly dismiss the screensaver before it draws. The grace
            // check is computed HERE (at event time) off the `launch` clock.
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => {
                if launch.elapsed().as_millis() < crate::lifecycle::GRACE_PERIOD_MS as u128 {
                    crate::log::log("run_fullscreen: key ignored (startup grace)");
                } else {
                    crate::log::log("run_fullscreen: exit (key)");
                    controller.request_exit();
                    elwt.exit();
                }
            }
            // Mouse-button press exits (R1.7) — same startup-grace guard as keys
            // above, so a launch-time button artifact can't dismiss instantly.
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                ..
            } => {
                if launch.elapsed().as_millis() < crate::lifecycle::GRACE_PERIOD_MS as u128 {
                    crate::log::log("run_fullscreen: button ignored (startup grace)");
                } else {
                    crate::log::log("run_fullscreen: exit (button)");
                    controller.request_exit();
                    elwt.exit();
                }
            }
            // Cursor movement: the first move only anchors the dead-zone
            // baseline AND starts the grace clock; later moves are judged
            // against the grace period + dead-zone (R1.7, R1.8).
            WindowEvent::CursorMoved { position, .. } => {
                let x = position.x;
                let y = position.y;
                match (monitor.as_ref(), grace_start) {
                    (Some(m), Some(started)) => {
                        // Belt-and-suspenders: ignore ALL cursor-move exits for
                        // a hard minimum after the grace clock starts, on top
                        // of the InputMonitor's own grace. This absorbs the
                        // launch-time cursor jitter (hand still on the mouse +
                        // focus-grab synthesized moves) that previously tripped
                        // the dead-zone immediately.
                        if started.elapsed().as_millis() < 1200 {
                            return;
                        }
                        let elapsed_ms = started.elapsed().as_millis() as u64;
                        controller.on_input(m, &InputEvent::CursorMoved { x, y }, elapsed_ms);
                        if controller.should_exit() {
                            crate::log::log("run_fullscreen: exit (cursor dead-zone)");
                            elwt.exit();
                        }
                    }
                    _ => {
                        // First observed cursor position anchors the dead-zone
                        // baseline and starts the grace clock; do NOT judge
                        // exit on this move.
                        monitor = Some(InputMonitor::new(x, y));
                        grace_start = Some(Instant::now());
                    }
                }
            }
            WindowEvent::Resized(new) => {
                config.width = new.width.max(1);
                config.height = new.height.max(1);
                surface.configure(&device, &config);
            }
            WindowEvent::RedrawRequested => {
                if !first_redraw_logged {
                    crate::log::log("run_fullscreen: first RedrawRequested");
                    first_redraw_logged = true;
                }
                // Honor an exit requested outside this arm (e.g. cursor move)
                // so teardown happens promptly.
                if controller.should_exit() {
                    elwt.exit();
                    return;
                }
                // Advance the simulation by the real elapsed time (clamped).
                let dt = last.elapsed().as_secs_f32().min(0.1);
                last = Instant::now();
                // Preset rotation: BEFORE stepping, advance the playlist when the
                // current preset's hold time has elapsed. The CPU simulation clones
                // its species at construction and has no in-place setter, so BOTH
                // morph and hard-cut must REBUILD it; CPU-path rotation therefore
                // always reseeds (the morph/hard-cut distinction is a GPU-only
                // nicety). Force the grid dims to the originals so the upload
                // texture stays correctly sized.
                if let Some(rot) = rotation.as_mut() {
                    if let Some(newset) = rot.tick(std::time::Instant::now()) {
                        let mut cpu_set = newset.clone();
                        cpu_set.global.cpu_reduced_resolution = [gw, gh];
                        species = cpu_set.species.clone();
                        sim = CpuSimulation::new(&cpu_set, disp_w, disp_h, seed);
                        crate::log::log("run_fullscreen: rotation switch");
                    }
                }
                sim.step(dt);
                // Rainbow: build this frame's display species with per-species hue
                // cycling applied (color only; the simulation is unaffected).
                let any_rainbow = species.iter().any(|s| s.rainbow);
                let display_species: Vec<Species> = if any_rainbow {
                    let elapsed = rainbow_clock.elapsed().as_secs_f32();
                    species
                        .iter()
                        .map(|s| {
                            let mut c = *s;
                            c.color = rainbow_color(s, elapsed);
                            c
                        })
                        .collect()
                } else {
                    species.clone()
                };
                // Color the trail map and upload it into the source texture.
                let rgba = render_to_rgba(sim.trail_map(), &display_species);
                queue.write_texture(
                    wgpu::ImageCopyTexture {
                        texture: &src_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &rgba,
                    wgpu::ImageDataLayout {
                        offset: 0,
                        bytes_per_row: Some(4 * gw),
                        rows_per_image: Some(gh),
                    },
                    wgpu::Extent3d {
                        width: gw,
                        height: gh,
                        depth_or_array_layers: 1,
                    },
                );
                // Acquire the next surface frame, recovering from loss.
                let frame = match surface.get_current_texture() {
                    Ok(f) => f,
                    Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                        surface.configure(&device, &config);
                        return;
                    }
                    Err(wgpu::SurfaceError::OutOfMemory) => {
                        crate::log::log("run_fullscreen: exit (surface out of memory)");
                        controller.request_exit();
                        elwt.exit();
                        return;
                    }
                    Err(_) => return,
                };
                let view = frame.texture.create_view(&Default::default());
                let mut encoder = device.create_command_encoder(&Default::default());
                {
                    let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: None,
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    rp.set_pipeline(&pipeline);
                    rp.set_bind_group(0, &bind_group, &[]);
                    rp.draw(0..3, 0..1);
                }
                queue.submit(std::iter::once(encoder.finish()));
                frame.present();
                // Log the first successful present once. The window is already
                // visible, so there is no reveal step here anymore.
                if !first_frame_done {
                    crate::log::log("run_fullscreen: first frame presented");
                    first_frame_done = true;
                }
            }
            _ => {}
        },
        // Continuously drive animation: ask for another frame each loop.
        Event::AboutToWait => {
            if controller.should_exit() {
                crate::log::log("run_fullscreen: exit (about-to-wait)");
                elwt.exit();
            } else {
                window.request_redraw();
            }
        }
        _ => {}
    });
    crate::log::log("run_fullscreen: event loop returned, exiting");
}

/// Preview-mode entry point (R1.2) — currently a documented no-op.
///
/// Live preview rendering requires creating a wgpu surface against the host's
/// child window HWND via a raw-window-handle shim, which is fragile across
/// Windows versions and driver stacks. Until that is implemented, preview
/// returns immediately so the `/p` branch does not hang the host settings
/// window. The simulation and full-screen path are unaffected.
///
/// Future work: build a surface against `hwnd`, seed a small-scale
/// [`CpuSimulation`], and poll `IsWindow(hwnd)` so the preview terminates when
/// the host destroys its window (R1.9).
pub fn run_preview(_cfg: &Settings, hwnd: u64) {
    crate::log::log(&format!(
        "runtime: preview requested for hwnd={hwnd:#x}; live preview not yet implemented (no-op)"
    ));
}
