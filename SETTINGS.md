# Settings Reference (`settings.json`)

The screen saver reads its configuration from:

```
%APPDATA%\SlimeMoldScreensaver\settings.json
```

If the file is missing it is created with defaults on first run. Every field is validated on load: anything missing, mistyped, or out of range is replaced with its documented default (and noted in `%APPDATA%\SlimeMoldScreensaver\screensaver.log`), so a partial or slightly wrong file still runs. Keys are camelCase.

The file has three top-level sections: `global`, `species`, and `rotation`.

```json
{
  "global": { ... },
  "species": [ { ... }, ... ],
  "rotation": [ { ... }, ... ]
}
```

---

## `global`

Machine-wide options that are not per-species.

| Field | Type | Default | Range / values | Meaning |
|---|---|---|---|---|
| `resolutionScale` | number | `1.0` | `0.1`–`1.0` | Render scale factor. `1.0` = full resolution. |
| `backendPreference` | string | `"gpu"` | `"gpu"` or `"cpu"` | Which engine to prefer. `"gpu"` runs the on-device compute sim and falls back to multi-core CPU if no suitable GPU is found; `"cpu"` forces the CPU engine. |
| `monitorMode` | string | `"perMonitor"` | `"perMonitor"` or `"primaryOnly"` | How multiple monitors are handled. (The current build runs the primary monitor only; this is reserved for multi-monitor support.) |
| `cpuReducedResolution` | `[width, height]` | `[640, 360]` | width `160`–`7680`, height `90`–`4320` | Simulation grid size for the CPU engine. The grid is upscaled to the screen. Larger = sharper but slower. |
| `cpuReducedAgentCount` | integer | `50000` | `0`–`10000000` | Total agents for the CPU engine. |

---

## `species`

An array of 1 to 8 species. Each species is one colony of agents with its own behavior and color, all sharing the screen. If the array is empty or missing, one default species is used. More than 8 entries: only the first 8 are kept.

| Field | Type | Default | Range | Meaning |
|---|---|---|---|---|
| `moveSpeed` | number | `60.0` | `0.0`–`1000.0` | Pixels per second each agent travels. |
| `turnSpeed` | number | `6.0` | `0.0`–`50.0` | How fast agents steer toward sensed trails. |
| `sensorAngle` | number | `0.5` | `0.0`–`3.14159` (pi) | Angle (radians) between the forward sensor and the left/right sensors. |
| `sensorDistance` | number | `9.0` | `0.0`–`256.0` | How far ahead (pixels) agents sense trails. |
| `sensorSize` | integer | `1` | `1`–`16` | Sensor sampling radius in cells. |
| `trailDepositWeight` | number | `1.0` | `0.0`–`1.0` | How much trail each agent lays down per step. |
| `trailDecayRate` | number | `0.2` | `0.0`–`10.0` | How quickly trails fade. Higher = shorter-lived trails. |
| `trailDiffuseRate` | number | `3.0` | `0.0`–`10.0` | How quickly trails blur/spread into neighbors. |
| `color` | `[r, g, b]` | `[1.0, 1.0, 1.0]` | each `0.0`–`1.0` | Species color. Ignored when `rainbow` is `true`. |
| `agentCount` | integer | `1000000` | `0`–`10000000` | Number of agents in this species. |
| `rainbow` | boolean | `false` | `true`/`false` | When `true`, the whole species cycles its color through the rainbow over time, ignoring `color`. |
| `rainbowSpeed` | number | `0.1` | `0.0`–`10.0` | Rainbow cycling speed, in full hue sweeps per second. `0.1` = one full rainbow every 10 seconds. Only used when `rainbow` is `true`. |

Notes:
- Agent counts matter for performance. The GPU engine handles large counts well; the CPU engine is slower, so lower `agentCount` / `cpuReducedResolution` if the CPU fallback is choppy.
- Classic slime-mold "networks" form best with low decay, moderate diffuse, and small sensor angles. Experiment in the debug viewer (press keys to tune live, `S` to save a preset).

---

## `rotation`

An optional playlist that makes the screen saver cycle through saved preset files. Leave it as `[]` (or omit it) to just run the top-level `species` with no rotation.

Each entry names a preset file in:

```
%APPDATA%\SlimeMoldScreensaver\presets\
```

These preset files are produced by the debug viewer's `S` key (`preset_01.json`, `preset_02.json`, ...). A preset file has the same shape as `settings.json` (its `species` array is what gets used).

| Field | Type | Default | Range | Meaning |
|---|---|---|---|---|
| `preset` | string | (required) | — | File name of the preset inside the `presets\` folder, e.g. `"preset_01.json"`. |
| `minutes` | number | `5.0` | `0.1`–`1440.0` | How long to hold this preset before switching, in minutes. |

Behavior:
- Presets play in **random** order and the playlist **loops forever**; the same preset may be chosen twice in a row.
- When switching between two presets that have the **same total agent count**, the transition is a smooth **morph** (the trail field is kept, only colors/behavior change). When the total agent count **differs**, the switch is a **hard cut** (the field reseeds). For smooth transitions, give your rotation presets the same total `agentCount`.
- An entry whose preset file is missing or unreadable is skipped. If no entries are usable, rotation is disabled and the top-level `species` runs instead.

---

## Full example

A two-preset rotation with a rainbow fallback species:

```json
{
  "global": {
    "resolutionScale": 1.0,
    "backendPreference": "gpu",
    "monitorMode": "primaryOnly",
    "cpuReducedResolution": [1280, 720],
    "cpuReducedAgentCount": 240000
  },
  "species": [
    {
      "moveSpeed": 40.0,
      "turnSpeed": 6.0,
      "sensorAngle": 0.5,
      "sensorDistance": 9.0,
      "sensorSize": 1,
      "trailDepositWeight": 1.0,
      "trailDecayRate": 0.08,
      "trailDiffuseRate": 1.0,
      "color": [0.1, 0.9, 1.0],
      "agentCount": 120000,
      "rainbow": true,
      "rainbowSpeed": 0.1
    }
  ],
  "rotation": [
    { "preset": "preset_01.json", "minutes": 5 },
    { "preset": "preset_02.json", "minutes": 3 }
  ]
}
```

To run with no rotation, set `"rotation": []` and the top-level `species` is used.
