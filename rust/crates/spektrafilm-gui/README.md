# spektrafilm-gui

Native GPUI desktop shell for the Rust spektrafilm runtime.

```bash
cargo run -p spektrafilm-gui --profile gui
```

The `gui` profile inherits `release` but disables LTO and uses more codegen
units, giving an optimized runtime without the long, memory-hungry release
link.  Use the plain `dev` profile only for development; its simulation speed
is much slower.

## Layout

- `src/app.rs` — window, viewer, tabs, footer, background preview/scan/save jobs.
- `src/manifest.rs` — labels, ranges, enums, and field ordering transcribed from
  `spektrafilm_gui.param_manifest`.
- `src/state.rs` — JSON-backed GUI state, Python-compatible persistence, and
  profile-default synchronization.
- `src/pipeline.rs` — state → `RuntimePhotoParams`, display conversions, image
  loading/saving, and external profile overrides.

## Full scans

`PREVIEW` runs the simulation on a size-limited copy; `FULL SCAN` runs it on the
loaded source image.  Full scans use all CPU cores through the core runtime
(`rayon`), and the viewer/export conversions are parallel too.  Large images
still take proportionally longer and use more memory, so tune with `PREVIEW`
and run `FULL SCAN` immediately before `SAVE`.

## Compatibility

The GUI reads and writes the Python GUI's `gui_default_state.json` shape
(flat `input_image` / `special` / `simulation` / `display`, plus nested
sections and legacy aliases).  The test fixtures in `tests/fixtures/` are
generated from the Python reference; `cargo test -p spektrafilm-gui` checks
that the Rust default state and mapped parameters match them exactly.

External profile packs are supported with:

```bash
spektrafilm-gui --profiles-dir ./my_profile_pack
spektrafilm-gui --film-file ./my_film.json --print-file ./my_paper.json
```

## Build weight

GPUI and its GPU stack are large.  The workspace `dev`/`test` profiles disable
debug info for dependencies (`[profile.dev.package."*"]` /
`[profile.test.package."*"]`), which keeps the GUI link fast and its RAM use
bounded.  The first build still compiles the whole GPUI dependency tree.

## Linux note

GPUI needs X11 or Wayland, `libxkbcommon`, fontconfig, freetype, and a Vulkan or
GLES driver.  If only the runtime `libxkbcommon-x11.so.0` is installed (no
`-devel` symlink), `build.rs` exposes it to the linker automatically.
