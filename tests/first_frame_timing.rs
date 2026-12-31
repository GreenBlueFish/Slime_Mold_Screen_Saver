//! First-frame timing smoke tests.
//!
//! Feature: slime-mold-screensaver, Task 17.2
//! Validates: Requirements 10.1, 10.2, 10.4
//!
//! Design budgets, measured from process start to first-frame presentation:
//!   * R10.1 — `/s` with GPU presents the first frame within 3 s.
//!   * R10.2 — `/s` with CPU presents the first frame within 5 s.
//!   * R10.4 — a GPU→CPU fallback still presents the first frame within 5 s.
//!
//! # Why this test is shaped the way it is
//!
//! A TRUE "first frame presented to a display surface" measurement needs a real
//! window + GPU surface (the display/runtime layer, task 13) and a real adapter,
//! and therefore cannot run headlessly. What CAN run headless — and is the
//! dominant cost of CPU first-frame readiness — is the CPU engine's
//! construct-and-first-step. So:
//!
//!   * The CPU budgets (R10.2 / R10.4) are checked for real here by timing the
//!     actual construct → first `step` → first `render` path a `/s` CPU launch
//!     takes, both directly ([`cpu_first_frame_within_budget`]) and through the
//!     backend selector ([`cpu_backend_selection_first_frame_within_budget`]).
//!   * The GPU budget (R10.1) is encoded as a documented constant and exercised
//!     by a `#[ignore]`d, self-skipping real-GPU smoke check
//!     ([`gpu_first_frame_smoke`]) that bounds device + pipeline bring-up plus
//!     the first compute step — the dominant GPU readiness cost short of an
//!     actual surface present.
//!   * [`budgets_match_requirements`] pins the two budget numbers to the spec.

use slime_mold_screensaver::backend::select_backend;
use slime_mold_screensaver::cpu::CpuSimulation;
use slime_mold_screensaver::settings::{BackendPreference, Settings};
use slime_mold_screensaver::sim::{RenderTarget, SimulationEngine};

use std::time::Instant;

// -----------------------------------------------------------------------------
// Budget constants, mirroring the design/requirements numbers in-code.
// -----------------------------------------------------------------------------

/// R10.1: `/s` with a GPU backend must present the first frame within 3 s.
const GPU_FIRST_FRAME_BUDGET_MS: u128 = 3000;

/// R10.2 / R10.4: `/s` with the CPU backend (incl. the GPU→CPU fallback) must
/// present the first frame within 5 s.
const CPU_FIRST_FRAME_BUDGET_MS: u128 = 5000;

/// Document the spec numbers directly in the test suite so a budget change in
/// the design is caught here (R10.1, R10.2, R10.4).
#[test]
fn budgets_match_requirements() {
    assert_eq!(
        GPU_FIRST_FRAME_BUDGET_MS, 3000,
        "R10.1: GPU first-frame budget is 3 s"
    );
    assert_eq!(
        CPU_FIRST_FRAME_BUDGET_MS, 5000,
        "R10.2/R10.4: CPU first-frame budget is 5 s"
    );
}

/// R10.2 — the real, headless-runnable CPU first-frame timing smoke test.
///
/// Times the dominant cost of CPU first-frame readiness end to end: build the
/// CPU engine at the settings' reduced resolution + agent count (default
/// 640×360, 50_000 agents — `CpuSimulation::new` derives the reduced grid
/// internally regardless of the passed display size), run one `step` (the first
/// simulated frame's state) and one `render` (a no-op `Ok` on CPU, but it still
/// exercises the trait call), all from a single `Instant`. On a dev box this is
/// milliseconds; the 5 s budget is intentionally generous.
#[test]
fn cpu_first_frame_within_budget() {
    let started = Instant::now();

    let cfg = Settings::default();
    // `new` derives the reduced grid (640×360) + reduced agent count (50_000)
    // internally; the 1920×1080 here is only the retained display size.
    let mut engine = CpuSimulation::new(&cfg, 1920, 1080, 0);

    engine.step(0.016);
    engine.render(&RenderTarget).ok();

    let elapsed = started.elapsed().as_millis();
    eprintln!("cpu_first_frame_within_budget: first frame ready in {elapsed} ms (budget {CPU_FIRST_FRAME_BUDGET_MS} ms)");

    assert!(
        elapsed <= CPU_FIRST_FRAME_BUDGET_MS,
        "R10.2: CPU first frame took {elapsed} ms, exceeding the {CPU_FIRST_FRAME_BUDGET_MS} ms budget"
    );
}

/// R10.4 (fallback path) — exercise the actual selection + build + first step a
/// `/s` CPU launch takes, through the backend selector.
///
/// With `backend_preference = Cpu` the selector returns a ready
/// [`CpuSimulation`] without any GPU enumeration; this models the CPU
/// first-frame readiness (and the end state of a GPU→CPU fallback) end to end
/// through `select_backend`. Timed from a single `Instant` across selection,
/// first `step`, and first `render`.
#[test]
fn cpu_backend_selection_first_frame_within_budget() {
    let mut cfg = Settings::default();
    cfg.global.backend_preference = BackendPreference::Cpu;

    let started = Instant::now();

    let mut engine = select_backend(&cfg, 1920, 1080, 0);
    engine.step(0.016);
    engine.render(&RenderTarget).ok();

    let elapsed = started.elapsed().as_millis();
    eprintln!("cpu_backend_selection_first_frame_within_budget: first frame ready in {elapsed} ms (budget {CPU_FIRST_FRAME_BUDGET_MS} ms)");

    assert!(
        elapsed <= CPU_FIRST_FRAME_BUDGET_MS,
        "R10.4: CPU (selector) first frame took {elapsed} ms, exceeding the {CPU_FIRST_FRAME_BUDGET_MS} ms budget"
    );
}

// -----------------------------------------------------------------------------
// GPU first-frame smoke — #[ignore]d AND self-skipping (needs a real adapter).
// -----------------------------------------------------------------------------

/// A tiny no-dependency executor: drive a `Future` to completion on this thread
/// with a no-op waker, so the test needs no async runtime (no `pollster`).
/// `wgpu` bring-up polls the device itself, so busy-polling with a no-op waker
/// is sufficient here. (Same helper pattern as `tests/gpu_cpu_equivalence.rs`.)
fn block_on<F: std::future::Future>(mut fut: F) -> F::Output {
    use std::pin::Pin;
    use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

    fn raw_waker() -> RawWaker {
        fn no_op(_: *const ()) {}
        fn clone(_: *const ()) -> RawWaker {
            raw_waker()
        }
        let vtable = &RawWakerVTable::new(clone, no_op, no_op, no_op);
        RawWaker::new(std::ptr::null(), vtable)
    }

    // SAFETY: the vtable functions are all no-ops / re-create the same waker, so
    // there is no state to misuse.
    let waker = unsafe { Waker::from_raw(raw_waker()) };
    let mut cx = Context::from_waker(&waker);

    let mut fut = unsafe { Pin::new_unchecked(&mut fut) };
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => return v,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

/// R10.1 — GPU first-frame smoke, `#[ignore]`d and self-skipping.
///
/// Bounds device + pipeline bring-up plus the first compute step, which is the
/// dominant GPU readiness cost. NOTE: true first-FRAME-PRESENTED timing also
/// needs a real surface (the display layer / runtime, task 13) to present into;
/// this smoke check intentionally stops at device+pipeline bring-up + first
/// step. It needs a real adapter, so it is `#[ignore]`d by default AND
/// self-skips (prints and returns, never fails) when no adapter is available.
#[test]
#[ignore = "requires a real GPU adapter; self-skips if none"]
fn gpu_first_frame_smoke() {
    use slime_mold_screensaver::gpu::GpuSimulation;

    let cfg = Settings::default();
    let (w, h) = (256u32, 256u32);
    let seed = 0u64;

    let started = Instant::now();

    // Attempt real device bring-up. No adapter => skip (test passes as no-op).
    let mut engine = match block_on(GpuSimulation::ready(&cfg, w, h, seed)) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("skipping GPU first-frame smoke: no GPU ({err})");
            return;
        }
    };

    // First compute step after bring-up, still under the same timer.
    engine.step(0.016);

    let elapsed = started.elapsed().as_millis();
    eprintln!("gpu_first_frame_smoke: device+pipeline bring-up + first step in {elapsed} ms (budget {GPU_FIRST_FRAME_BUDGET_MS} ms)");

    assert!(
        elapsed <= GPU_FIRST_FRAME_BUDGET_MS,
        "R10.1: GPU bring-up + first step took {elapsed} ms, exceeding the {GPU_FIRST_FRAME_BUDGET_MS} ms budget"
    );

    // Release the device cleanly (mirrors SimulationEngine::shutdown).
    engine.shutdown();
}
