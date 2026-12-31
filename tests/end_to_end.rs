// Feature: slime-mold-screensaver, Task 19 — Final end-to-end integration.
//
// Requirements exercised: 1.11, 1.12, 1.13, 3.6, 8.5, 11.1, 11.5.
//
// The real GPU / window / winit event-loop runtime cannot run in CI (there is
// no display server and no GPU on a headless build), so the full present path
// is covered by the ignored smoke/equivalence tests. This file instead verifies
// that the headless-testable SEAMS of the whole system compose end to end:
//
//   1. run-mode dispatch                (entry::parse_args -> RunMode, routed
//      like `main` does, including the headless config dialog no-op)
//   2. CPU engine step + render + release (a full-lifetime CPU engine run)
//   3. settings load -> clamp -> save -> load round-trip stability
//   4. multi-monitor per-monitor / primary-only / init-fallback planning
//   5. unified input -> shared-flag -> deterministic teardown ordering
//   6. surface-loss recovery isolating a single display
//   7. GPU-preference backend selection with headless GPU->CPU fallback
//
// Every test is headless and deterministic; file tests use unique paths under
// `std::env::temp_dir()` and never touch `default_path()` / `%APPDATA%`.

use std::path::PathBuf;

use slime_mold_screensaver::backend::{select_backend, select_backend_kind, Backend};
use slime_mold_screensaver::config_dialog::{self, save_settings_atomic};
use slime_mold_screensaver::cpu::CpuSimulation;
use slime_mold_screensaver::display::{
    apply_init_fallback, plan_displays, DisplayRole, MonitorInfo, PlannedDisplay, RecoveryOutcome,
    SurfaceRecovery, MAX_SURFACE_RECREATE_ATTEMPTS,
};
use slime_mold_screensaver::entry::{parse_args, RunMode};
use slime_mold_screensaver::lifecycle::{
    run_teardown, InputEvent, InputMonitor, LifecycleController, TeardownStep, TEARDOWN_ORDER,
};
use slime_mold_screensaver::settings::{
    self, BackendLimits, BackendPreference, MonitorMode, Settings,
};
// The box returned by `select_backend` is a `Box<dyn SimulationEngine>`, so the
// trait must be in scope to call `step` / `render` through it.
use slime_mold_screensaver::sim::{RenderTarget, SimulationEngine};

// ---------------------------------------------------------------------------
// Test helpers
// ---------------------------------------------------------------------------

/// A unique temp path under the OS temp dir so these tests never touch the real
/// `%APPDATA%` settings file. The name carries the pid, a label, and a
/// nanosecond stamp so parallel/repeat runs never collide.
fn unique_temp_path(label: &str) -> PathBuf {
    let name = format!(
        "slime_mold_e2e_{}_{}_{}.json",
        label,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    );
    std::env::temp_dir().join(name)
}

/// Build an owned-`String` argv (what `parse_args` consumes) from `&str`s.
fn argv(parts: &[&str]) -> Vec<String> {
    parts.iter().map(|s| s.to_string()).collect()
}

/// Build a monitor at a fixed 1920x1080 with the given id / primary flag.
fn mon(id: usize, is_primary: bool) -> MonitorInfo {
    MonitorInfo {
        id,
        width: 1920,
        height: 1080,
        is_primary,
    }
}

/// Pull the seed out of a `Simulate` role, or panic if the display was blanked.
fn seed_of(role: DisplayRole) -> u64 {
    match role {
        DisplayRole::Simulate { seed } => seed,
        DisplayRole::Blank => panic!("expected Simulate role, got Blank"),
    }
}

// ---------------------------------------------------------------------------
// 1. Every run mode dispatches coherently through the entry seam (R1, R-arg).
// ---------------------------------------------------------------------------

/// Compose the entry seam end to end: for each representative command line map
/// it through `parse_args` to the expected `RunMode`, then route it the way
/// `main` does WITHOUT a display — the `Config` arm calls the headless-safe
/// `config_dialog::show_dialog` (must not panic), `Exit` does nothing, and the
/// `FullScreen` / `Preview` arms just assert the mode matched (constructing a
/// real `DisplayManager` needs no display but the windowing itself can't run
/// headlessly). This proves parse + dispatch hold together as one flow.
#[test]
fn every_run_mode_dispatches() {
    // (command line, expected RunMode) pairs covering the full R1 table.
    let cases: &[(&[&str], RunMode)] = &[
        (&["/s"], RunMode::FullScreen),             // R1.1
        (&["/p", "123"], RunMode::Preview(123)),    // R1.2
        (&["/c"], RunMode::Config(None)),           // R1.3
        (&["/c:5"], RunMode::Config(Some(5))),      // R1.4
        (&[], RunMode::Config(None)),               // R1.5
        (&["/x"], RunMode::Config(None)),           // R1.6 unknown flag
        (&["/p"], RunMode::Exit),                   // R1.10 missing hwnd
    ];

    for (args, expected) in cases {
        let mode = parse_args(&argv(args));
        assert_eq!(
            mode, *expected,
            "parse_args({args:?}) should map to {expected:?}, got {mode:?}"
        );

        // Route exactly like `main` would, headlessly.
        match mode {
            RunMode::Config(parent) => {
                // The native dialog cannot open headlessly; show_dialog loads
                // settings and returns without a window. It must not panic.
                config_dialog::show_dialog(parent);
            }
            RunMode::Exit => {
                // Silent termination path (R1.10): nothing to do.
            }
            RunMode::FullScreen | RunMode::Preview(_) => {
                // The display/windowing runtime isn't headless-runnable; having
                // matched the mode is the coherent end of the parse+dispatch
                // seam we can verify here.
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. A CPU engine steps, renders, and releases without leaking a panic
//    (R3.6 identical-rules backend; R1.11–R1.13 resource-release path).
// ---------------------------------------------------------------------------

/// Select the CPU backend end to end and drive a few frames through the public
/// `SimulationEngine` contract, then let the boxed engine drop. Dropping the
/// box IS the CPU engine's resource-release path (its owned agent/trail buffers
/// are freed at scope end; rayon's global pool is torn down with the process),
/// which is the headless-observable half of the R1.11–R1.13 teardown.
#[test]
fn cpu_backend_runs_a_few_frames_and_shuts_down() {
    let mut cfg = Settings::default();
    cfg.global.backend_preference = BackendPreference::Cpu; // force the CPU path

    // `select_backend` returns a ready, steppable `Box<dyn SimulationEngine>`.
    let mut engine = select_backend(&cfg, 800, 600, 7);

    let target = RenderTarget;
    for _ in 0..5 {
        engine.step(0.016);
        // render presents the colored frame; headlessly it is a safe Ok no-op.
        assert_eq!(
            engine.render(&target),
            Ok(()),
            "CPU render must succeed headlessly"
        );
    }

    // `shutdown(self)` takes the engine by value and is only callable on a
    // `Sized` concrete type, so it can't be invoked through the trait object.
    // Dropping the box here runs the CPU engine's release path — the end of
    // scope frees its agent/trail buffers (R1.11–R1.13 resource release).
    drop(engine);

    // Exercise `SimulationEngine::shutdown` directly on a concrete engine so
    // the explicit by-value teardown entry point is also covered end to end.
    let concrete = CpuSimulation::new(&cfg, 800, 600, 7);
    concrete.shutdown(); // must not panic; consumes self and releases state.
}

// ---------------------------------------------------------------------------
// 3. Settings load -> clamp -> save -> load is stable end to end
//    (R7 loader, R4.2 default-on-invalid, R4.4/R4.5 backend clamp).
// ---------------------------------------------------------------------------

/// Write a settings file with out-of-range values, load it (the loader folds
/// each bad field back into its in-range default), apply a small
/// `BackendLimits` clamp (R4.4/R4.5), then save the clamped value and load it
/// again — asserting the second load equals the clamped settings so the whole
/// load -> clamp -> save -> load pipeline is a fixed point.
#[test]
fn settings_load_clamp_save_roundtrip() {
    let in_path = unique_temp_path("roundtrip_in");
    let out_path = unique_temp_path("roundtrip_out");

    // A file with deliberately out-of-range values: resolutionScale 5.0 is far
    // above the [0.1, 1.0] range, and a species agentCount of 9_000_000 is in
    // the file-valid range but large enough to exercise the backend clamp.
    let bad_json = r#"{
        "global": {
            "resolutionScale": 5.0,
            "backendPreference": "cpu"
        },
        "species": [
            { "agentCount": 9000000, "color": [0.2, 0.4, 0.6] }
        ]
    }"#;
    std::fs::write(&in_path, bad_json).expect("seed the out-of-range settings file");

    // Load: every out-of-range / invalid field is substituted with its default
    // and the result is a strict, fully-valid Settings (R7.6/R7.7, R4.2).
    let loaded = settings::load_settings(&in_path);
    assert_eq!(
        loaded.global.resolution_scale,
        settings::ranges::RESOLUTION_SCALE_DEFAULT,
        "out-of-range resolutionScale (5.0) must default back to 1.0"
    );
    assert!(
        (settings::ranges::RESOLUTION_SCALE.0..=settings::ranges::RESOLUTION_SCALE.1)
            .contains(&loaded.global.resolution_scale),
        "resolutionScale must be in range after loading"
    );
    assert!(
        !loaded.species.is_empty(),
        "species must be present (1..=8) after loading"
    );
    // The in-file-valid agentCount survives loading (it's within the file range).
    assert_eq!(loaded.species[0].agent_count, 9_000_000);
    // The valid color we provided survives the trip.
    assert_eq!(loaded.species[0].color, [0.2, 0.4, 0.6]);

    // Apply a small backend ceiling. The per-species cap (500_000) is below the
    // loaded 9_000_000, so that species is clamped; the total cap (1_000_000)
    // is comfortably above the single clamped species, and the resolution cap
    // equals the already-defaulted 1.0 (no-op there).
    let limits = BackendLimits {
        max_total_agents: 1_000_000,
        max_per_species_agents: 500_000,
        max_resolution_scale: 1.0,
    };
    let (clamped, records) = settings::clamp_to_backend_max(loaded, limits);

    // Everything respects the caps after clamping.
    assert!(
        clamped.global.resolution_scale <= limits.max_resolution_scale,
        "resolutionScale must respect the backend max after clamp"
    );
    let total: u64 = clamped.species.iter().map(|s| s.agent_count as u64).sum();
    assert!(
        total <= limits.max_total_agents as u64,
        "total agents ({total}) must respect max_total_agents"
    );
    for (i, sp) in clamped.species.iter().enumerate() {
        assert!(
            sp.agent_count <= limits.max_per_species_agents,
            "species[{i}].agentCount ({}) must respect max_per_species_agents",
            sp.agent_count
        );
    }
    // The per-species clamp actually fired (9_000_000 -> 500_000).
    assert_eq!(clamped.species[0].agent_count, 500_000);
    assert!(
        records.iter().any(|r| r.field.contains("agentCount")),
        "a per-species agentCount clamp record should have been produced"
    );

    // Save the clamped value, load it back, and assert the pipeline is stable:
    // load -> clamp -> save -> load yields exactly the clamped settings.
    save_settings_atomic(&out_path, &clamped).expect("atomic save of clamped settings");
    let reloaded = settings::load_settings(&out_path);
    assert_eq!(
        reloaded, clamped,
        "load->clamp->save->load must be a fixed point (reloaded == clamped)"
    );

    let _ = std::fs::remove_file(&in_path);
    let _ = std::fs::remove_file(&out_path);
}

// ---------------------------------------------------------------------------
// 4. Multi-monitor planning + graceful init-fallback compose (R8.1–R8.4).
// ---------------------------------------------------------------------------

/// Build a 3-monitor layout with the primary in the middle and compose the two
/// planning seams with the fallback seam:
///   - PerMonitor  -> all three simulate, each with a distinct seed (R8.1).
///   - PrimaryOnly -> only the primary simulates; the others blank (R8.2).
///   - apply_init_fallback over the PerMonitor plan with one failed display ->
///     primary-only (primary simulates, all others blank), proving graceful
///     degradation reuses the primary-only shape (R8.3).
#[test]
fn multi_monitor_plans_and_fallback_compose() {
    // id 1 is the primary, sitting between id 0 and id 2.
    let monitors = [mon(0, false), mon(1, true), mon(2, false)];
    let base_seed = 0xABCD_1234;

    // --- PerMonitor: everyone simulates with distinct seeds (R8.1). ---
    let per = plan_displays(&monitors, MonitorMode::PerMonitor, base_seed);
    assert_eq!(per.len(), 3);
    assert!(
        per.iter().all(|p| matches!(p.role, DisplayRole::Simulate { .. })),
        "PerMonitor: every monitor must simulate"
    );
    let seeds: Vec<u64> = per.iter().map(|p| seed_of(p.role)).collect();
    assert_ne!(seeds[0], seeds[1], "PerMonitor seeds must be distinct (0 vs 1)");
    assert_ne!(seeds[1], seeds[2], "PerMonitor seeds must be distinct (1 vs 2)");
    assert_ne!(seeds[0], seeds[2], "PerMonitor seeds must be distinct (0 vs 2)");

    // --- PrimaryOnly: only the primary simulates; others blank (R8.2). ---
    let primary = plan_displays(&monitors, MonitorMode::PrimaryOnly, base_seed);
    assert_eq!(primary.len(), 3);
    for p in &primary {
        if p.monitor.is_primary {
            assert!(
                matches!(p.role, DisplayRole::Simulate { .. }),
                "PrimaryOnly: the primary (id {}) must simulate",
                p.monitor.id
            );
        } else {
            assert_eq!(
                p.role,
                DisplayRole::Blank,
                "PrimaryOnly: non-primary (id {}) must be blank",
                p.monitor.id
            );
        }
    }

    // --- Fallback: the PerMonitor plan, with display 0 failing, degrades to
    //     primary-only (R8.3). ---
    let failed = [0usize];
    let fallback: Vec<PlannedDisplay> = apply_init_fallback(&per, &failed);
    assert_eq!(fallback.len(), 3);
    for p in &fallback {
        if p.monitor.is_primary {
            assert!(
                matches!(p.role, DisplayRole::Simulate { .. }),
                "fallback: the primary must keep simulating"
            );
        } else {
            assert_eq!(
                p.role,
                DisplayRole::Blank,
                "fallback: every non-primary display (incl. the failed one) must blank"
            );
        }
    }
    // The surviving primary keeps its original PerMonitor seed (deterministic).
    let primary_plan_seed = per
        .iter()
        .find(|p| p.monitor.is_primary)
        .map(|p| seed_of(p.role))
        .expect("the per-monitor plan has a simulating primary");
    let primary_fallback_seed = fallback
        .iter()
        .find(|p| p.monitor.is_primary)
        .map(|p| seed_of(p.role))
        .expect("the fallback plan has a simulating primary");
    assert_eq!(
        primary_plan_seed, primary_fallback_seed,
        "fallback must preserve the primary's original simulate seed"
    );
}

// ---------------------------------------------------------------------------
// 5. Unified input -> one shared flag -> deterministic teardown (R8.5, R1.11–13)
// ---------------------------------------------------------------------------

/// Compose the lifecycle seams: a within-grace cursor move leaves the shared
/// exit flag unset, a key press sets it (modeling input on ANY display tripping
/// the single shared flag that terminates every display together, R8.5), and
/// the teardown the controller drives on exit visits every `TeardownStep` once
/// in the fixed `TEARDOWN_ORDER` (R1.11–R1.13).
#[test]
fn unified_input_teardown_flow() {
    let controller = LifecycleController::new();
    // Monitor anchored at the cursor position captured at full-screen start.
    let monitor = InputMonitor::new(500.0, 400.0);

    // A large cursor move but still inside the 1 s startup grace window: the
    // dead-zone is suppressed, so the shared flag stays unset (R1.8).
    controller.on_input(
        &monitor,
        &InputEvent::CursorMoved { x: 700.0, y: 400.0 },
        500, // elapsed_ms < GRACE_PERIOD_MS
    );
    assert!(
        !controller.should_exit(),
        "a within-grace move must not set the shared exit flag"
    );

    // A key press always terminates, even during grace — it sets the one shared
    // flag every display instance observes (R8.5).
    controller.on_input(&monitor, &InputEvent::KeyDown, 0);
    assert!(
        controller.should_exit(),
        "a key press must set the shared exit flag (unified teardown trigger)"
    );

    // On exit, the controller drives teardown; collect the steps it issues and
    // assert they occur exactly once each, in the fixed order (R1.11–R1.13).
    let mut via_controller = Vec::new();
    controller.teardown(|step| via_controller.push(step));
    assert_eq!(
        via_controller.as_slice(),
        &TEARDOWN_ORDER[..],
        "controller teardown must follow TEARDOWN_ORDER"
    );

    // The free-function teardown driver agrees, and the order is exactly the
    // documented engine->surface->window sequence.
    let mut via_free = Vec::new();
    run_teardown(|step| via_free.push(step));
    assert_eq!(
        via_free,
        vec![
            TeardownStep::StopFrames,
            TeardownStep::DrainGpu,
            TeardownStep::JoinThreads,
            TeardownStep::DropSurfaces,
            TeardownStep::DropWindows,
        ],
        "run_teardown must emit the StopFrames->DrainGpu->JoinThreads->DropSurfaces->DropWindows order"
    );
}

// ---------------------------------------------------------------------------
// 6. Surface-loss recovery isolates exactly one display (R11.2–R11.4).
// ---------------------------------------------------------------------------

/// Two per-display recovery trackers compose with the fallback story: when
/// display 0's surface is Lost and every recreation attempt fails, it exhausts
/// exactly `MAX_SURFACE_RECREATE_ATTEMPTS` and is terminated — while display 1,
/// untouched, has consumed zero attempts and keeps running. Losing one display
/// tears down only that one (R11.4).
#[test]
fn surface_loss_recovery_isolates_one_display() {
    use slime_mold_screensaver::sim::SurfaceError;

    let mut d0 = SurfaceRecovery::new(0);
    let d1 = SurfaceRecovery::new(1);

    // Display 0 loses its surface and every recreation attempt fails.
    let outcome = d0.on_surface_error(SurfaceError::Lost, || Err(()));
    assert_eq!(
        outcome,
        RecoveryOutcome::TerminateDisplay,
        "a persistently failing Lost surface must terminate the display"
    );
    assert_eq!(
        d0.attempts(),
        MAX_SURFACE_RECREATE_ATTEMPTS,
        "termination must come after exactly MAX attempts"
    );

    // Display 1 was never touched: it has consumed no attempts and is not
    // affected by display 0's loss (R11.4 isolation).
    assert_eq!(d1.attempts(), 0, "the untouched display must be unaffected");
    assert_eq!(d1.display_id(), 1);
}

// ---------------------------------------------------------------------------
// 7. GPU preference selects GPU or falls back to CPU, never panicking (R11.1).
// ---------------------------------------------------------------------------

/// With a GPU preference the backend decision is hardware-agnostic: on a
/// machine with a suitable adapter it selects GPU, and on headless CI (no
/// adapter) it falls back to CPU — either way `select_backend_kind` returns a
/// `Backend` without panicking, and `select_backend` hands back a steppable
/// engine. This exercises the GPU->CPU fallback decision end to end (R11.1).
#[test]
fn gpu_preference_falls_back_or_selects_gpu() {
    let mut cfg = Settings::default();
    cfg.global.backend_preference = BackendPreference::Gpu;

    // The decision never panics and resolves to one of the two kinds.
    let kind = select_backend_kind(&cfg);
    assert!(
        matches!(kind, Backend::Gpu | Backend::Cpu),
        "backend selection must resolve to GPU or CPU, got {kind:?}"
    );
    eprintln!("gpu_preference_falls_back_or_selects_gpu: selected backend = {kind:?}");

    // Whatever was chosen, we get a steppable engine (a parked Uninit GPU
    // engine whose step is a safe no-op, or a ready CPU engine). Stepping it
    // once must not panic.
    let mut engine = select_backend(&cfg, 640, 360, 1);
    engine.step(0.016);
    // Dropping the engine releases it; no panic is the end-to-end assertion.
    drop(engine);
}
