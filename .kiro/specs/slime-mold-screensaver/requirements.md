# Requirements Document

## Introduction

This feature is a GPU-accelerated slime mold simulation (Physarum polycephalum style) packaged as a native Windows screen saver (`.scr`) targeting Windows 10 and Windows 11. The simulation models large populations of agents that move across the display, sense a shared trail map through three directional sensors (forward, left, right), deposit trail as they travel, and steer toward higher trail concentrations. Each frame, the trail map decays and diffuses, producing the emergent branching networks characteristic of slime mold behavior. The implementation draws on the technique demonstrated in Sebastian Lague's Slime Simulation.

The application is written in Rust and uses the `wgpu` crate for cross-vendor GPU compute, targeting Vulkan and DX12 backends so it runs on NVIDIA, AMD, and Intel GPUs. When no suitable GPU adapter is found, the simulation falls back to a CPU multi-core implementation (via `rayon`) at reduced resolution and agent count. The screen saver integrates with the standard Windows screen saver mechanism: it is a native executable renamed to `.scr` that honors the conventional `/s`, `/p <hwnd>`, and `/c` command-line arguments, and relies on the built-in Windows idle timeout rather than any custom idle watcher.

Behavior is driven by a human-editable JSON settings file that configures global options (resolution scale, GPU-vs-CPU preference, monitor mode, agent counts) and per-species characteristics (move speed, turn speed, sensor angle, sensor distance, sensor size, trail deposit weight, trail decay rate, trail diffuse rate, color, and per-type agent count). The number of species is itself configurable.

## Glossary

- **Screen_Saver**: The native Windows screen saver executable distributed with a `.scr` extension.
- **Simulation_Engine**: The component that advances the slime mold simulation state each frame, regardless of whether it executes on GPU or CPU.
- **GPU_Backend**: The `wgpu`-based execution path that runs simulation compute and rendering on a GPU adapter via a Vulkan or DX12 backend.
- **CPU_Backend**: The `rayon`-based multi-core execution path used when no suitable GPU adapter is available.
- **Adapter_Selector**: The component that enumerates GPU adapters across all available backends and vendors and selects a suitable adapter.
- **Agent**: A single simulated particle that has a position and heading, reads the Trail_Map through three sensors, deposits trail, and updates its heading and position each frame.
- **Trail_Map**: The two-dimensional buffer of trail intensity values that Agents deposit into and sense from, and that decays and diffuses each frame.
- **Species**: A configured slime mold type with its own set of simulation parameters, color, and agent count. Multiple Species may be simulated simultaneously.
- **Settings_File**: The human-editable JSON file that stores global settings and per-Species characteristics.
- **Settings_Loader**: The component that locates, reads, validates, and applies the Settings_File, supplying defaults when values are missing or invalid.
- **Config_Dialog**: The configuration user interface shown when the Screen_Saver is launched with the `/c` argument.
- **Preview_Window**: The small preview rendering surface identified by the window handle passed with the `/p` argument.
- **Monitor_Mode**: The global setting that selects how the simulation is distributed across displays (per-monitor independent rendering or primary-monitor only).
- **Resolution_Scale**: The global multiplier applied to the native display resolution to determine simulation and render resolution.

## Requirements

### Requirement 1: Screen Saver Lifecycle and Command-Line Argument Handling

**User Story:** As a Windows user, I want the slime mold screen saver to respond correctly to the standard screen saver command-line arguments, so that Windows can run it full screen, preview it, and open its configuration the same way as any built-in screen saver.

#### Acceptance Criteria

1. WHEN the Screen_Saver is launched with the `/s` argument, THE Screen_Saver SHALL run the simulation in full-screen mode spanning all connected active displays with no window chrome, title bar, or cursor visible.
2. WHEN the Screen_Saver is launched with the `/p` argument followed by a window handle, THE Screen_Saver SHALL render the simulation into the Preview_Window identified by that window handle, constrained to the Preview_Window client area bounds.
3. WHEN the Screen_Saver is launched with the `/c` argument, THE Screen_Saver SHALL display the Config_Dialog.
4. WHEN the Screen_Saver is launched with the `/c:<hwnd>` argument variant, THE Screen_Saver SHALL display the Config_Dialog as a modal child of the window identified by `<hwnd>`.
5. WHEN the Screen_Saver is launched with no arguments, THE Screen_Saver SHALL display the Config_Dialog.
6. IF the Screen_Saver is launched with an argument other than `/s`, `/p`, `/c`, `/c:<hwnd>`, or no argument, THEN THE Screen_Saver SHALL display the Config_Dialog without starting the simulation.
7. WHILE running in full-screen mode, WHEN the Screen_Saver detects a cumulative mouse pointer displacement of more than 10 pixels along either axis from the position recorded at full-screen start, a mouse button press, or a key press, THE Screen_Saver SHALL terminate within 500 milliseconds.
8. WHILE within the first 1000 milliseconds after entering full-screen mode, THE Screen_Saver SHALL ignore mouse pointer displacement as a termination trigger.
9. WHEN the Preview_Window identified by the `/p` window handle is destroyed, THE Screen_Saver SHALL terminate.
10. IF the `/p` argument is supplied without a valid window handle, THEN THE Screen_Saver SHALL terminate without rendering and without displaying an error dialog.
11. WHEN the Screen_Saver terminates, THE Screen_Saver SHALL release all allocated GPU resources before process exit.
12. WHEN the Screen_Saver terminates, THE Screen_Saver SHALL join all CPU worker threads before process exit.
13. WHEN the Screen_Saver terminates, THE Screen_Saver SHALL release all open display surfaces before process exit.

### Requirement 2: GPU Detection and Selection Across Vendors

**User Story:** As a user with a non-NVIDIA GPU, I want the screen saver to detect and use my GPU regardless of vendor, so that the simulation runs accelerated on NVIDIA, AMD, and Intel hardware.

#### Acceptance Criteria

1. WHEN the Simulation_Engine starts, THE Adapter_Selector SHALL enumerate GPU adapters across all available `wgpu` backends, including Vulkan and DX12.
2. WHEN enumerating adapters, THE Adapter_Selector SHALL consider adapters from NVIDIA, AMD, and Intel vendors without restricting selection to a single vendor.
3. WHEN one or more GPU adapters support the compute and rendering features required by the Simulation_Engine, THE Adapter_Selector SHALL select one such adapter and the Simulation_Engine SHALL use the GPU_Backend.
4. WHEN multiple suitable GPU adapters are available, THE Adapter_Selector SHALL prefer a discrete / high-performance adapter over an integrated adapter.
5. WHERE the Settings_File specifies a GPU-versus-CPU preference of GPU, WHEN a suitable GPU adapter is available, THE Simulation_Engine SHALL execute on the GPU_Backend.
6. WHERE the Settings_File specifies a GPU-versus-CPU preference of CPU, THE Simulation_Engine SHALL execute on the CPU_Backend without enumerating GPU adapters for selection.
7. IF no enumerated GPU adapter supports the features required by the Simulation_Engine, THEN THE Simulation_Engine SHALL use the CPU_Backend.
8. IF adapter enumeration fails entirely, THEN THE Simulation_Engine SHALL use the CPU_Backend and record the failure in a diagnostic log.
9. WHEN the Adapter_Selector selects an execution backend, THE Simulation_Engine SHALL record the selected backend and adapter name in a diagnostic log for both GPU_Backend and CPU_Backend selections.

### Requirement 3: CPU Multi-Core Fallback

**User Story:** As a user on a machine without a suitable GPU, I want the simulation to still run using my CPU cores at a reduced scale, so that the screen saver works even when GPU acceleration is unavailable.

#### Acceptance Criteria

1. WHEN the Simulation_Engine uses the CPU_Backend, THE CPU_Backend SHALL distribute Agent updates and Trail_Map processing across all available logical CPU cores using `rayon`.
2. WHEN the Simulation_Engine uses the CPU_Backend, THE Simulation_Engine SHALL apply the reduced CPU resolution and reduced CPU agent count defined in the Settings_File.
3. IF the Settings_File does not define a reduced CPU resolution, THEN THE CPU_Backend SHALL apply the built-in default reduced resolution of 640x360.
4. IF the Settings_File does not define a reduced CPU agent count, THEN THE CPU_Backend SHALL apply the built-in default reduced agent count of 50,000.
5. IF the configured reduced CPU resolution or reduced CPU agent count is of an invalid type or outside its permitted range, THEN THE CPU_Backend SHALL apply the corresponding built-in default and record the rejected value in a diagnostic log.
6. WHEN the Simulation_Engine uses the CPU_Backend, THE CPU_Backend SHALL produce the same simulation behavior defined in Requirement 5 as the GPU_Backend, differing only in resolution and agent count.
7. WHILE the CPU_Backend is active at the configured reduced resolution and agent count, THE Simulation_Engine SHALL sustain a render rate of at least 15 frames per second averaged over any 1-second window.

### Requirement 4: Configurable Agent Count and Resolution Scale

**User Story:** As a user tuning performance, I want to adjust the agent count and resolution scale, so that I can match the simulation load to my hardware.

#### Acceptance Criteria

1. WHEN the GPU_Backend starts rendering, THE Simulation_Engine SHALL read the Resolution_Scale from the Settings_File and render at a buffer resolution equal to the native display resolution multiplied by the Resolution_Scale, where Resolution_Scale is a value from 0.1 to 1.0 inclusive.
2. IF the Settings_File omits the Resolution_Scale or contains a Resolution_Scale outside the range 0.1 to 1.0 inclusive, THEN THE Simulation_Engine SHALL apply a default Resolution_Scale of 1.0 and record the substitution in a diagnostic log.
3. WHEN the Settings_File specifies a per-Species Agent count, THE Simulation_Engine SHALL simulate exactly the specified number of Agents for that Species, where each per-Species count is an integer from 0 to 10,000,000 inclusive.
4. WHERE the GPU_Backend is active, THE Simulation_Engine SHALL support a total Agent count, summed across all Species, of at least 1,000,000 and up to 20,000,000 as configured in the Settings_File.
5. IF a configured per-Species Agent count, the total Agent count, or the Resolution_Scale exceeds the maximum supported by the selected backend, THEN THE Simulation_Engine SHALL clamp the value to the supported maximum, continue the simulation using the clamped value, and record the original value, the clamped value, and the affected setting in a diagnostic log.

### Requirement 5: Simulation Loop and Slime Mold Behavior

**User Story:** As a viewer, I want to see emergent slime mold networks form and evolve, so that the screen saver is visually engaging.

#### Acceptance Criteria

1. WHILE the simulation is running, FOR each frame THE Simulation_Engine SHALL, for every Agent, sample the Trail_Map at three sensor positions located at the Agent's Species sensor distance ahead of the Agent along the headings offset by minus the Species sensor angle (left sensor), zero (forward sensor), and plus the Species sensor angle (right sensor), where each sample is the mean Trail_Map intensity over the square region of side length equal to the Species sensor size centered on the sensor position.
2. WHILE the simulation is running, FOR each frame THE Simulation_Engine SHALL rotate each Agent's heading toward the sensor with the highest sampled trail intensity by an angle equal to that Agent's Species turn speed multiplied by the frame delta time in seconds.
3. IF two or more sensors share the highest sampled trail intensity within a tolerance of 0.0001 and the forward sensor is among them, THEN THE Simulation_Engine SHALL leave the Agent's heading unchanged for that frame.
4. IF exactly the left sensor and right sensor share the highest sampled trail intensity within a tolerance of 0.0001, THEN THE Simulation_Engine SHALL rotate the Agent's heading left or right selected by a deterministic pseudo-random choice seeded from the Agent, by an angle equal to that Agent's Species turn speed multiplied by the frame delta time in seconds.
5. WHILE the simulation is running, FOR each frame THE Simulation_Engine SHALL move each Agent forward along its heading by a distance equal to that Agent's Species move speed multiplied by the frame delta time in seconds.
6. WHILE the simulation is running, FOR each frame THE Simulation_Engine SHALL add that Agent's Species trail deposit weight to the Trail_Map intensity at the cell containing each Agent's position, clamping the resulting intensity to the range 0.0 to 1.0 inclusive.
7. WHILE the simulation is running, FOR each frame THE Simulation_Engine SHALL multiply each Trail_Map cell intensity by the quantity (1.0 minus the Species trail decay rate multiplied by the frame delta time in seconds), clamped to the range 0.0 to 1.0 inclusive.
8. WHILE the simulation is running, FOR each frame THE Simulation_Engine SHALL diffuse each Trail_Map cell intensity toward the mean intensity of its eight neighboring cells by a fraction equal to the Species trail diffuse rate multiplied by the frame delta time in seconds, with the resulting intensity clamped to the range 0.0 to 1.0 inclusive.
9. WHEN an Agent's forward movement would place the Agent outside the Trail_Map bounds, THE Simulation_Engine SHALL set the Agent's position to the nearest point on the Trail_Map boundary and reflect the Agent's heading about the crossed boundary axis.
10. WHILE the simulation is running, FOR each frame THE Simulation_Engine SHALL render the Trail_Map to the display with each cell colored using the color of the Species whose Agents most recently deposited at that cell.

### Requirement 6: Multi-Species Support

**User Story:** As a user, I want to configure multiple slime mold species with distinct parameters and colors, so that the simulation shows varied, interacting networks.

#### Acceptance Criteria

1. WHEN the Settings_File defines a number of Species in the inclusive range 1 to 8, THE Settings_Loader SHALL configure that number of Species in the Simulation_Engine.
2. IF the configured Species count exceeds 8, THEN THE Settings_Loader SHALL clamp it to 8 and record the adjustment in a diagnostic log.
3. THE Settings_Loader SHALL apply each Species' move speed, turn speed, sensor angle, sensor distance, sensor size, trail deposit weight, trail decay rate, trail diffuse rate, color, and agent count from the Settings_File.
4. IF an individual per-Species parameter is missing, of invalid type, or outside its permitted range, THEN THE Settings_Loader SHALL apply the built-in default for that parameter and record the affected Species and parameter in a diagnostic log.
5. WHEN multiple Species are configured, THE Simulation_Engine SHALL simulate every configured Species concurrently within the same simulation.
6. WHEN rendering, THE Simulation_Engine SHALL display each Species using the color assigned to that Species in the Settings_File.
7. IF the Settings_File defines zero Species, THEN THE Settings_Loader SHALL apply the built-in default Species configuration.

### Requirement 7: Settings File, Validation, and Defaults

**User Story:** As a user, I want a human-editable JSON settings file with sensible defaults and validation, so that I can customize the simulation without corrupting it.

#### Acceptance Criteria

1. WHEN the Screen_Saver starts, THE Settings_Loader SHALL read the JSON Settings_File from the user-writable configuration location within 2 seconds.
2. IF the Settings_File does not exist at startup, THEN THE Settings_Loader SHALL create a Settings_File populated with the built-in default values and continue startup using those default values.
3. IF the Settings_File cannot be created or written due to a file-system error, THEN THE Settings_Loader SHALL continue startup using the built-in default values held in memory and record the file-system failure in a diagnostic log.
4. IF the Settings_File contains text that does not parse as valid JSON, THEN THE Settings_Loader SHALL apply the built-in default values for all settings and record the parse failure in a diagnostic log.
5. IF an individual setting is absent from the Settings_File, THEN THE Settings_Loader SHALL apply the built-in default value for that setting.
6. IF an individual setting value has a type that does not match the expected type for that setting, THEN THE Settings_Loader SHALL apply the built-in default value for that setting and record the rejected value in a diagnostic log.
7. IF an individual setting value is of the correct type but falls outside its permitted range, THEN THE Settings_Loader SHALL apply the built-in default value for that setting and record the rejected value in a diagnostic log.
8. THE Settings_Loader SHALL read the following global settings from the Settings_File: Resolution_Scale constrained to the inclusive range 0.1 to 1.0, a GPU-versus-CPU preference constrained to the values GPU or CPU, Monitor_Mode, and per-simulation agent counts each constrained to the inclusive integer range 0 to 10,000,000.
9. WHEN the Config_Dialog saves changes, THE Config_Dialog SHALL write all current setting values to the Settings_File as valid JSON.
10. IF the Config_Dialog cannot write the Settings_File when saving changes, THEN THE Config_Dialog SHALL retain the previously stored Settings_File contents unchanged, present an error indication to the user that the save failed, and record the write failure in a diagnostic log.

### Requirement 8: Multi-Monitor Handling

**User Story:** As a user with multiple displays, I want the simulation to run on all my monitors when possible and fall back gracefully when it cannot, so that the screen saver behaves reliably on any display setup.

#### Acceptance Criteria

1. WHERE the Monitor_Mode is per-monitor independent, WHEN two or more displays are connected, THE Screen_Saver SHALL render a separate, independently-seeded simulation instance on each connected display within 2 seconds of startup, covering the full pixel bounds of each display's resolution.
2. WHERE the Monitor_Mode is primary-monitor only, WHEN the Screen_Saver starts, THE Screen_Saver SHALL render the simulation on the primary display covering its full pixel bounds and SHALL fill every non-primary display with a solid black (zero-luminance) surface.
3. IF per-monitor independent rendering fails to initialize on one or more of the connected displays, THEN THE Screen_Saver SHALL render the simulation on the primary display only, fill all other displays with a solid black (zero-luminance) surface, and append a diagnostic log entry recording the identifier of each display that failed to initialize and the reason for the fallback, while continuing to run without terminating.
4. WHEN exactly one display is connected, THE Screen_Saver SHALL render the simulation on that display covering its full pixel bounds regardless of the configured Monitor_Mode.
5. WHEN input is detected on any connected display, THE Screen_Saver SHALL terminate all active simulation instances on all displays within 200 milliseconds.

### Requirement 9: Windows 10 and 11 Compatibility

**User Story:** As a Windows 10 or Windows 11 user, I want the screen saver to install and run through the standard Windows screen saver settings, so that I can use it with the built-in idle timeout.

#### Acceptance Criteria

1. THE Screen_Saver SHALL be distributed as a native executable with a `.scr` file extension that is launchable on Windows 10 and Windows 11.
2. WHEN Windows launches the Screen_Saver with the run command-line argument after the configured idle timeout elapses, THE Screen_Saver SHALL begin rendering full-screen within 2 seconds without invoking any custom idle-detection component.
3. WHEN Windows launches the Screen_Saver with the configuration command-line argument, THE Screen_Saver SHALL display the Config_Dialog within 2 seconds.
4. WHEN Windows launches the Screen_Saver with the preview command-line argument and a parent window handle, THE Screen_Saver SHALL render into the Preview_Window as defined in Requirement 1 within 2 seconds.
5. IF the Screen_Saver is launched with an unrecognized or missing command-line argument, THEN THE Screen_Saver SHALL exit without displaying a full-screen window and without reporting an unhandled error.

### Requirement 10: Startup Performance

**User Story:** As a user, I want the screen saver to begin displaying quickly after it launches, so that there is no noticeable delay when the display goes idle.

#### Acceptance Criteria

1. WHEN the Screen_Saver is launched with the `/s` argument and the GPU_Backend is available, THE Screen_Saver SHALL render the first simulation frame to the display within 3 seconds, measured from process start to first frame presentation.
2. WHEN the Screen_Saver is launched with the `/s` argument and the CPU_Backend is used, THE Screen_Saver SHALL render the first simulation frame to the display within 5 seconds, measured from process start to first frame presentation.
3. WHILE the GPU_Backend is active at the configured resolution and agent count, THE Simulation_Engine SHALL sustain a render rate of at least 30 frames per second averaged over any 1-second window.
4. IF GPU_Backend initialization fails during launch with the `/s` argument, THEN THE Screen_Saver SHALL fall back to the CPU_Backend and render the first simulation frame to the display within 5 seconds, measured from process start to first frame presentation.
5. WHILE the CPU_Backend is active at the configured resolution and agent count, THE Simulation_Engine SHALL sustain a render rate of at least 15 frames per second averaged over any 1-second window.

### Requirement 11: Graceful Error Handling

**User Story:** As a user, I want the screen saver to handle failures without crashing or hanging, so that a problem during the simulation does not disrupt my session.

#### Acceptance Criteria

1. IF GPU_Backend initialization fails after an adapter is selected, THEN THE Simulation_Engine SHALL fall back to the CPU_Backend within 5 seconds, record a diagnostic message indicating the GPU_Backend initialization failure and the selected adapter identifier, and continue the simulation without terminating.
2. WHILE the simulation is running, IF a display surface is lost, THEN THE Screen_Saver SHALL attempt to recreate the surface up to 3 times, with each attempt completing within 2 seconds.
3. WHEN surface recreation succeeds within 3 attempts, THE Screen_Saver SHALL resume the simulation on the affected display and record a diagnostic message indicating the surface was recreated.
4. IF surface recreation fails on all 3 attempts, THEN THE Screen_Saver SHALL terminate the simulation on the affected display, record a diagnostic message indicating the surface recreation failure, and leave simulations on other displays running.
5. IF the Simulation_Engine fails to initialize on both the GPU_Backend and the CPU_Backend, THEN THE Screen_Saver SHALL record a diagnostic message indicating the all-backend initialization failure, terminate within 5 seconds, and exit without displaying a dialog that requires user interaction to dismiss.
6. WHEN the Simulation_Engine records a diagnostic message, THE Simulation_Engine SHALL write the message to a log file in a user-writable location, and IF the log file cannot be written, THEN THE Simulation_Engine SHALL continue the current operation without terminating.
