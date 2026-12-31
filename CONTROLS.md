# Debug Viewer Controls

Live-tuning keyboard reference for the slime-mold debug viewer.

Run it with:

```powershell
cargo run --bin debug_viewer
```

All parameter edits apply to the **currently selected species** (switch with `Tab`).
Changing a parameter restarts the simulation from a fresh scatter so you see the
new behavior cleanly. The selected species' full parameter block is printed to the
console after every change.

## Parameter tuning

| Key | Action |
| --- | --- |
| `1` / `2` | move speed − / + (5) |
| `3` / `4` | turn speed − / + (0.5) |
| `5` / `6` | sensor angle − / + (0.05) |
| `7` / `8` | sensor distance − / + (1) |
| `9` / `0` | trail decay rate − / + (0.02) |
| `-` / `=` | trail diffuse rate − / + (0.25) |
| `[` / `]` | trail deposit weight − / + (0.05) |
| `,` / `.` | agent count − / + (10,000) - respawns the population |

## Repulsion (saturation avoidance)

Viewer-only experiment: agents steer **away** from cells whose trail is above the
threshold, which breaks up over-dense clumps.

| Key | Action |
| --- | --- |
| `V` | toggle repulsion ON / OFF |
| `;` / `'` | repel threshold − / + (0.05, range 0–1, applies live) |

Lower threshold = more aggressive repulsion (breaks groups up sooner).
Higher threshold = only the densest cores repel.

**Note:** repulsion is a viewer-only experiment and is **not** saved to
`settings.json` (the shipping engine does not support it yet).

## Actions

| Key | Action |
| --- | --- |
| `Tab` | select the next species (the tuning keys then affect it) |
| `R` | reseed — new random agent layout, same parameters |
| `Space` | restart — clears the trail map |
| `S` | **save** the current species to `%APPDATA%\SlimeMoldScreensaver\settings.json` |
| `Esc` / close window | quit |

`S` writes the real settings file the screen saver reads, via the same atomic
save the config dialog uses - so a preset you like here becomes the screen
saver's config.
