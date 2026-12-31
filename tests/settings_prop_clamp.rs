//! Property-based test for backend-max clamp-on-exceed.
//!
//! Feature: slime-mold-screensaver, Property 4
//! Property 4: For ANY configured per-species agent count, total agent count
//! (summed across species), or resolution scale that exceeds the selected
//! backend maximum, the APPLIED value SHALL equal the backend maximum (never
//! greater), AND the clamp SHALL be recorded (original value, clamped value,
//! affected field).
//! Validates: Requirements 4.4, 4.5
//!
//! This lives in its own integration-test crate and exercises only the public
//! API (`clamp_to_backend_max` + the public schema types). It never touches the
//! real `%APPDATA%` settings file.

use proptest::prelude::*;
use slime_mold_screensaver::settings::{
    clamp_to_backend_max, ranges, BackendLimits, BackendPreference, ClampRecord, GlobalSettings,
    MonitorMode, Settings, Species,
};

/// Build a species with the given agent count and otherwise-default (valid)
/// fields. Only `agent_count` is relevant to Property 4.
fn species_with(agent_count: u32) -> Species {
    Species {
        agent_count,
        ..Species::default_species()
    }
}

/// Generate a per-species agent count that SOMETIMES exceeds the per-species
/// backend max (which the strategy pairs it with). We use a wide 0..=4_000_000
/// range so, combined with the generated per-species max below, both the
/// "within range" and "exceeds" cases are exercised.
fn agent_count_strategy() -> impl Strategy<Value = u32> {
    0u32..=4_000_000u32
}

/// Generate a valid-ish `Settings`: 1..=8 species each with a wide-range agent
/// count, and a resolution scale that sometimes exceeds the backend max. All
/// other fields are left at their valid defaults because Property 4 only
/// concerns agent counts and resolution scale.
fn settings_strategy() -> impl Strategy<Value = Settings> {
    let (min, max) = ranges::SPECIES_COUNT;
    let backend = prop_oneof![
        Just(BackendPreference::Gpu),
        Just(BackendPreference::Cpu),
    ];
    let monitor = prop_oneof![
        Just(MonitorMode::PerMonitor),
        Just(MonitorMode::PrimaryOnly),
    ];
    (
        proptest::collection::vec(agent_count_strategy(), min..=max),
        // Resolution scale 0.1..=2.0 straddles the backend max of 1.0 so the
        // clamp path is exercised roughly half the time.
        (100i64..=2000i64).prop_map(|m| (m as f32) / 1000.0),
        backend,
        monitor,
        ranges::CPU_REDUCED_WIDTH.0..=ranges::CPU_REDUCED_WIDTH.1,
        ranges::CPU_REDUCED_HEIGHT.0..=ranges::CPU_REDUCED_HEIGHT.1,
        ranges::CPU_REDUCED_AGENT_COUNT.0..=ranges::CPU_REDUCED_AGENT_COUNT.1,
    )
        .prop_map(
            |(counts, resolution_scale, backend_preference, monitor_mode, w, h, cpu_agents)| {
                Settings {
                    global: GlobalSettings {
                        resolution_scale,
                        backend_preference,
                        monitor_mode,
                        cpu_reduced_resolution: [w, h],
                        cpu_reduced_agent_count: cpu_agents,
                    },
                    species: counts.into_iter().map(species_with).collect(),
                }
            },
        )
}

/// Generate arbitrary `BackendLimits`: a per-species max in a reasonable range,
/// a total max at least large enough to be meaningful, and a resolution-scale
/// max of 1.0 (the normal backend ceiling).
fn limits_strategy() -> impl Strategy<Value = BackendLimits> {
    (
        1_000u32..=2_000_000u32,
        1_000_000u32..=20_000_000u32,
    )
        .prop_map(|(max_per_species_agents, max_total_agents)| BackendLimits {
            max_total_agents,
            max_per_species_agents,
            max_resolution_scale: 1.0,
        })
}

/// Find a clamp record for a given field name, if any.
fn record_for<'a>(records: &'a [ClampRecord], field: &str) -> Option<&'a ClampRecord> {
    records.iter().find(|r| r.field == field)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn clamp_on_exceed_records_and_bounds(
        settings in settings_strategy(),
        limits in limits_strategy(),
    ) {
        // Snapshot the inputs so we can verify "never increased" and that every
        // over-max field produced a matching record.
        let original = settings.clone();

        let (clamped, records) = clamp_to_backend_max(settings, limits);

        // 1) Every species agent count is within the per-species max.
        for s in &clamped.species {
            prop_assert!(
                s.agent_count <= limits.max_per_species_agents,
                "per-species count {} exceeds max {}",
                s.agent_count,
                limits.max_per_species_agents
            );
        }

        // 2) The summed total is within the total max.
        let final_total: u64 =
            clamped.species.iter().map(|s| s.agent_count as u64).sum();
        prop_assert!(
            final_total <= limits.max_total_agents as u64,
            "total {} exceeds max {}",
            final_total,
            limits.max_total_agents
        );

        // 3) Resolution scale is within the max.
        prop_assert!(
            clamped.global.resolution_scale <= limits.max_resolution_scale,
            "resolution scale {} exceeds max {}",
            clamped.global.resolution_scale,
            limits.max_resolution_scale
        );

        // 4) No value was ever increased.
        prop_assert_eq!(clamped.species.len(), original.species.len());
        for (c, o) in clamped.species.iter().zip(original.species.iter()) {
            prop_assert!(
                c.agent_count <= o.agent_count,
                "agent count increased: {} -> {}",
                o.agent_count,
                c.agent_count
            );
        }
        prop_assert!(
            clamped.global.resolution_scale <= original.global.resolution_scale,
            "resolution scale increased: {} -> {}",
            original.global.resolution_scale,
            clamped.global.resolution_scale
        );

        // 5a) For every per-species count over the max, there is a record whose
        //     `clamped` equals the applied maximum and `original` equals the
        //     input value (and clamped <= original). Fields in range produce no
        //     per-species record.
        for (i, o) in original.species.iter().enumerate() {
            let field = format!("species[{i}].agentCount");
            if o.agent_count > limits.max_per_species_agents {
                let rec = record_for(&records, &field)
                    .expect("over-max per-species count must be recorded");
                prop_assert_eq!(rec.clamped, limits.max_per_species_agents as f64);
                prop_assert_eq!(rec.original, o.agent_count as f64);
                prop_assert!(rec.clamped <= rec.original);
            } else {
                prop_assert!(
                    record_for(&records, &field).is_none(),
                    "in-range per-species count must not be recorded"
                );
            }
        }

        // 5b) Resolution scale record iff it exceeded the max.
        {
            let rec = record_for(&records, "global.resolutionScale");
            if original.global.resolution_scale > limits.max_resolution_scale {
                let rec = rec.expect("over-max resolution scale must be recorded");
                prop_assert_eq!(rec.clamped, limits.max_resolution_scale as f64);
                prop_assert_eq!(rec.original, original.global.resolution_scale as f64);
                prop_assert!(rec.clamped <= rec.original);
            } else {
                prop_assert!(rec.is_none(), "in-range resolution scale must not be recorded");
            }
        }

        // 5c) Total-agents record iff the total AFTER per-species clamping
        //     exceeds the total max. `clamp_to_backend_max` applies the
        //     total-agents clamp last, over the per-species-clamped counts, so
        //     the decision and the recorded `original` must use that
        //     post-per-species total -- not the raw input total. When
        //     per-species clamping alone brings the total at/under the max, the
        //     function correctly produces no `totalAgents` record.
        {
            // Total after per-species clamping, before any total clamp.
            let post_species_total: u64 = original
                .species
                .iter()
                .map(|s| (s.agent_count.min(limits.max_per_species_agents)) as u64)
                .sum();

            let rec = record_for(&records, "totalAgents");
            if post_species_total > limits.max_total_agents as u64 {
                let rec = rec.expect("over-max total must be recorded");
                prop_assert_eq!(rec.clamped, limits.max_total_agents as f64);
                prop_assert_eq!(rec.original, post_species_total as f64);
                prop_assert!(rec.clamped <= rec.original);
                // The applied total equals the maximum exactly.
                prop_assert_eq!(final_total, limits.max_total_agents as u64);
            } else {
                prop_assert!(rec.is_none(), "in-range total must not be recorded");
                // Nothing further to reduce: the final total is exactly the
                // post-per-species total and within the max.
                prop_assert_eq!(final_total, post_species_total);
                prop_assert!(final_total <= limits.max_total_agents as u64);
            }
        }

        // 6) Idempotence: re-applying to the result yields the same Settings and
        //    an empty record list (nothing left to clamp).
        let (again, again_records) = clamp_to_backend_max(clamped.clone(), limits);
        prop_assert_eq!(again, clamped);
        prop_assert!(
            again_records.is_empty(),
            "second clamp pass produced records: {:?}",
            again_records
        );
    }
}
