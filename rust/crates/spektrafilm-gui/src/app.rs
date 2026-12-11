//! GPUI desktop shell for spektrafilm.
//!
//! The layout follows the Python `spektrafilm_gui` napari shell: a viewer on
//! the left with a status/zoom strip, and a tabbed, scrollable parameter
//! sidebar on the right.  The parameter surface is generated from
//! [`crate::manifest`], while the scientific work is delegated to the Rust
//! runtime crate.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use gpui_kit::component::scroll::ScrollableElement;
use gpui_kit::component::searchable_list::SearchableListItem;
use gpui_kit::component::{
    ActiveTheme, Disableable, IndexPath,
    button::{Button, ButtonVariants},
    checkbox::Checkbox,
    collapsible::Collapsible,
    h_flex,
    input::{Input, InputEvent, InputState, NumberInput},
    select::{SearchableVec, Select, SelectEvent, SelectState},
    tab::{Tab, TabBar},
    theme::{Theme, ThemeMode},
    v_flex,
};
use gpui_kit::prelude::*;
use gpui_kit::*;

use spektrafilm::image::RgbImage;
use spektrafilm::raw::RawWhiteBalance;
use spektrafilm::runtime::process::Simulator;

use crate::manifest::{
    DynamicEnum, FieldRef, PanelSpec, ParamKind, ParamSpec, advanced_panels, config_panels,
    film_panels, main_panels, print_panels,
};
use crate::pipeline;
use crate::state::{
    GuiState, PROFILE_SYNC_SECTION_NAMES, clear_default_state, default_state_path,
    load_default_state, load_state_from_path, save_default_state, save_state_to_path,
};

actions!(spektrafilm_gui, [Quit]);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TabKind {
    Main,
    Film,
    Print,
    Advanced,
    Config,
}

impl TabKind {
    const ALL: [TabKind; 5] = [
        TabKind::Main,
        TabKind::Film,
        TabKind::Print,
        TabKind::Advanced,
        TabKind::Config,
    ];

    fn index(self) -> usize {
        match self {
            TabKind::Main => 0,
            TabKind::Film => 1,
            TabKind::Print => 2,
            TabKind::Advanced => 3,
            TabKind::Config => 4,
        }
    }

    fn from_index(index: usize) -> Self {
        Self::ALL.get(index).copied().unwrap_or(TabKind::Main)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Zoom {
    Fit,
    Percent(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SimulationMode {
    Preview,
    Scan,
}

const IMAGE_FILTER_EXTENSIONS: &[&str] = &[
    "png", "PNG", "jpg", "JPG", "jpeg", "JPEG", "tif", "TIF", "tiff", "TIFF", "exr", "EXR",
];
const RAW_FILTER_EXTENSIONS: &[&str] = &[
    "dng", "DNG", "cr2", "CR2", "cr3", "CR3", "nef", "NEF", "arw", "ARW", "raf", "RAF", "orf",
    "ORF", "rw2", "RW2", "pef", "PEF", "srw", "SRW", "x3f", "X3F", "3fr", "3FR", "iiq", "IIQ",
    "raw", "RAW",
];
const JSON_FILTER_EXTENSIONS: &[&str] = &["json", "JSON"];
const ALL_FILES_FILTER: &[&str] = &["*"];

#[derive(Clone)]
struct ChoiceItem {
    value: SharedString,
    title: SharedString,
}

impl SearchableListItem for ChoiceItem {
    type Value = SharedString;

    fn title(&self) -> SharedString {
        self.title.clone()
    }

    fn value(&self) -> &Self::Value {
        &self.value
    }
}

enum FieldWidget {
    Bool,
    Number {
        inputs: Vec<Entity<InputState>>,
    },
    Enum {
        select: Entity<SelectState<SearchableVec<ChoiceItem>>>,
    },
}

struct FieldBinding {
    section: &'static str,
    spec: &'static ParamSpec,
    widget: FieldWidget,
}

pub struct SpektrafilmApp {
    state: GuiState,
    active_tab: TabKind,
    main_panels: Vec<PanelSpec>,
    film_panels: Vec<PanelSpec>,
    print_panels: Vec<PanelSpec>,
    advanced_panels: Vec<PanelSpec>,
    config_panels: Vec<PanelSpec>,
    open_sections: HashSet<String>,
    bindings: Vec<FieldBinding>,
    binding_index: HashMap<String, usize>,
    subscriptions: Vec<Subscription>,
    path_input: Entity<InputState>,
    pending_sync: bool,
    pending_path: Option<String>,

    current_input: Option<RgbImage>,
    current_preview: Option<RgbImage>,
    input_path: Option<PathBuf>,
    input_render: Option<Arc<RenderImage>>,
    output_scan: Option<RgbImage>,
    output_render: Option<Arc<RenderImage>>,
    output_color_space: String,
    output_is_preview: bool,
    display_image: Option<Arc<RenderImage>>,
    display_size: (usize, usize),
    showing_output: bool,
    zoom: Zoom,

    simulator: Option<Simulator>,
    next_stock_specifics: bool,
    busy: bool,
    pending_preview: bool,
    auto_preview_generation: u64,
    scan_for_print: bool,
    scan_for_print_restore: Option<(bool, bool, bool)>,
    status: String,
}

impl SpektrafilmApp {
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let state = load_default_state();
        let main_panels = main_panels();
        let film_panels = film_panels();
        let print_panels = print_panels();
        let advanced_panels = advanced_panels();
        let config_panels = config_panels();

        let mut open_sections = HashSet::new();
        for panels in [
            &main_panels,
            &film_panels,
            &print_panels,
            &advanced_panels,
            &config_panels,
        ] {
            for panel in panels {
                if !panel.collapsed {
                    open_sections.insert(panel.key.to_string());
                }
            }
        }

        let path_input = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("no image selected")
                .default_value("")
        });

        let mut app = Self {
            state,
            active_tab: TabKind::Main,
            main_panels,
            film_panels,
            print_panels,
            advanced_panels,
            config_panels,
            open_sections,
            bindings: Vec::new(),
            binding_index: HashMap::new(),
            subscriptions: Vec::new(),
            path_input,
            pending_sync: false,
            pending_path: None,
            current_input: None,
            current_preview: None,
            input_path: None,
            input_render: None,
            output_scan: None,
            output_render: None,
            output_color_space: "sRGB".to_string(),
            output_is_preview: false,
            display_image: None,
            display_size: (1, 1),
            showing_output: false,
            zoom: Zoom::Fit,
            simulator: None,
            next_stock_specifics: true,
            busy: false,
            pending_preview: false,
            auto_preview_generation: 0,
            scan_for_print: false,
            scan_for_print_restore: None,
            status: "ready".to_string(),
        };

        app.subscribe_path_input(cx);
        app.build_bindings(window, cx);
        app.refresh_placeholder();
        app
    }

    fn subscribe_path_input(&mut self, cx: &mut Context<Self>) {
        let input = self.path_input.clone();
        let subscription = cx.subscribe(&input, |this, _, event: &InputEvent, cx| {
            if matches!(event, InputEvent::PressEnter { .. }) {
                let path = this.path_input.read(cx).value().to_string();
                if !path.trim().is_empty() {
                    this.load_input_path(PathBuf::from(path.trim()), cx);
                }
            }
        });
        self.subscriptions.push(subscription);
    }

    fn build_bindings(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let mut seen: HashSet<String> = HashSet::new();
        let mut unique: Vec<FieldRef> = Vec::new();
        for panels in [
            &self.main_panels,
            &self.film_panels,
            &self.print_panels,
            &self.advanced_panels,
            &self.config_panels,
        ] {
            for panel in panels {
                for field in &panel.fields {
                    let id = field_id(field.section, field.spec);
                    if seen.insert(id) {
                        unique.push(*field);
                    }
                }
            }
        }

        let film_choices = make_choices(pipeline::profile_choices(true));
        let paper_choices = make_choices(pipeline::profile_choices(false));

        for field in unique {
            let id = field_id(field.section, field.spec);
            let widget = match field.spec.kind {
                ParamKind::Bool => FieldWidget::Bool,
                ParamKind::Int { .. } | ParamKind::Float { .. } => {
                    let value = self.number_value(field.section, field.spec, 0);
                    let input = self.make_number_input(window, cx, &id, field.spec, 0, value);
                    FieldWidget::Number {
                        inputs: vec![input],
                    }
                }
                ParamKind::IntTuple { len, .. } | ParamKind::FloatTuple { len, .. } => {
                    let mut inputs = Vec::with_capacity(len);
                    for index in 0..len {
                        let value = self.number_value(field.section, field.spec, index);
                        inputs.push(
                            self.make_number_input(window, cx, &id, field.spec, index, value),
                        );
                    }
                    FieldWidget::Number { inputs }
                }
                ParamKind::Enum(options) => {
                    let items = options
                        .iter()
                        .map(|value| ChoiceItem {
                            value: SharedString::from(*value),
                            title: SharedString::from(*value),
                        })
                        .collect::<Vec<_>>();
                    let select = self.make_select(window, cx, &id, &field, items);
                    FieldWidget::Enum { select }
                }
                ParamKind::DynamicEnum(kind) => {
                    let items = match kind {
                        DynamicEnum::Films => film_choices.clone(),
                        DynamicEnum::Papers => paper_choices.clone(),
                    };
                    let select = self.make_select(window, cx, &id, &field, items);
                    FieldWidget::Enum { select }
                }
            };
            self.binding_index.insert(id, self.bindings.len());
            self.bindings.push(FieldBinding {
                section: field.section,
                spec: field.spec,
                widget,
            });
        }
    }

    fn number_value(&self, section: &str, spec: &ParamSpec, index: usize) -> f64 {
        match spec.kind {
            ParamKind::IntTuple { .. } | ParamKind::FloatTuple { .. } => self
                .state
                .get_f64_at(section, spec.path, index)
                .unwrap_or(0.0),
            _ => self.state.get_f64(section, spec.path).unwrap_or(0.0),
        }
    }

    fn make_number_input(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
        id: &str,
        spec: &'static ParamSpec,
        index: usize,
        value: f64,
    ) -> Entity<InputState> {
        let (min, max, step) = match spec.kind {
            ParamKind::Int { min, max, step }
            | ParamKind::Float { min, max, step, .. }
            | ParamKind::FloatTuple { min, max, step, .. }
            | ParamKind::IntTuple { min, max, step, .. } => (min, max, step),
            _ => (None, None, 1.0),
        };
        let text = format_number(value, spec);
        let input = cx.new(|cx| {
            let mut state = InputState::new(window, cx).default_value(text);
            if let Some(min) = min {
                state = state.min(min);
            }
            if let Some(max) = max {
                state = state.max(max);
            }
            if step > 0.0 {
                state = state.step(step);
            }
            state
        });
        let id = id.to_string();
        let subscription =
            cx.subscribe(&input, move |this, _, event: &InputEvent, cx| match event {
                InputEvent::Change => {
                    this.commit_number(&id, index, true, cx);
                }
                InputEvent::PressEnter { .. } | InputEvent::Blur => {
                    this.commit_number(&id, index, false, cx);
                }
                _ => {}
            });
        self.subscriptions.push(subscription);
        input
    }

    fn make_select(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
        id: &str,
        field: &FieldRef,
        items: Vec<ChoiceItem>,
    ) -> Entity<SelectState<SearchableVec<ChoiceItem>>> {
        let current = self.state.get_string(field.section, field.spec.path);
        let selected = items
            .iter()
            .position(|item| item.value.as_ref() == current)
            .map(IndexPath::new);
        let select = cx.new(|cx| SelectState::new(SearchableVec::new(items), selected, window, cx));
        let id = id.to_string();
        let subscription = cx.subscribe(
            &select,
            move |this, _, event: &SelectEvent<SearchableVec<ChoiceItem>>, cx| {
                if let SelectEvent::Confirm(Some(value)) = event {
                    this.commit_enum(&id, value.as_ref(), cx);
                }
            },
        );
        self.subscriptions.push(subscription);
        select
    }

    fn refresh_placeholder(&mut self) {
        self.display_image = None;
        self.display_size = (1, 1);
        self.zoom = Zoom::Fit;
    }

    fn panels_for_tab(&self) -> &[PanelSpec] {
        match self.active_tab {
            TabKind::Main => &self.main_panels,
            TabKind::Film => &self.film_panels,
            TabKind::Print => &self.print_panels,
            TabKind::Advanced => &self.advanced_panels,
            TabKind::Config => &self.config_panels,
        }
    }

    fn binding_for(&self, section: &str, spec: &ParamSpec) -> Option<&FieldBinding> {
        let id = field_id(section, spec);
        self.binding_index
            .get(&id)
            .and_then(|index| self.bindings.get(*index))
    }

    fn commit_number(&mut self, id: &str, index: usize, live: bool, cx: &mut Context<Self>) {
        let Some(&binding_index) = self.binding_index.get(id) else {
            return;
        };
        let (section, spec, inputs) = {
            let binding = &self.bindings[binding_index];
            let FieldWidget::Number { inputs } = &binding.widget else {
                return;
            };
            (binding.section, binding.spec, inputs.clone())
        };
        let Some(input) = inputs.get(index) else {
            return;
        };
        let text = input.read(cx).value().to_string();
        let Ok(mut value) = text.trim().parse::<f64>() else {
            if !live {
                self.pending_sync = true;
                cx.notify();
            }
            return;
        };
        let (min, max, is_int, is_tuple) = match spec.kind {
            ParamKind::Int { min, max, .. } => (min, max, true, false),
            ParamKind::Float { min, max, .. } => (min, max, false, false),
            ParamKind::IntTuple { min, max, .. } => (min, max, true, true),
            ParamKind::FloatTuple { min, max, .. } => (min, max, false, true),
            _ => (None, None, false, false),
        };
        if is_int {
            value = value.round();
        }
        if let Some(min) = min {
            value = value.max(min);
        }
        if let Some(max) = max {
            value = value.min(max);
        }
        let current = if is_tuple {
            self.state.get_f64_at(section, spec.path, index)
        } else {
            self.state.get_f64(section, spec.path)
        };
        let unchanged = current
            .map(|current| (current - value).abs() <= 1e-12)
            .unwrap_or(false);
        if !unchanged {
            self.state
                .set_number(section, spec.path, value, is_tuple.then_some(index));
        }
        if live {
            if !unchanged && triggers_preview(section, spec.path) {
                self.request_auto_preview(cx);
            }
        } else {
            self.on_field_committed(section, spec.path, cx);
        }
    }

    fn commit_enum(&mut self, id: &str, value: &str, cx: &mut Context<Self>) {
        let Some(&binding_index) = self.binding_index.get(id) else {
            return;
        };
        let (section, spec) = {
            let binding = &self.bindings[binding_index];
            (binding.section, binding.spec)
        };
        self.state.set_string(section, spec.path, value);
        if section == "simulation"
            && (spec.path == "selection.film_stock" || spec.path == "selection.print_paper")
        {
            self.apply_profile_defaults(cx);
        } else {
            self.on_field_committed(section, spec.path, cx);
        }
        cx.notify();
    }

    fn set_bool_field(&mut self, id: &str, value: bool, cx: &mut Context<Self>) {
        let Some(&binding_index) = self.binding_index.get(id) else {
            return;
        };
        let (section, spec) = {
            let binding = &self.bindings[binding_index];
            (binding.section, binding.spec)
        };
        self.state.set_bool(section, spec.path, value);
        match (section, spec.path) {
            ("simulation", "workflow.auto_preview") => {
                if value {
                    self.request_auto_preview(cx);
                }
            }
            ("simulation", "io.scan_film") => self.request_auto_preview(cx),
            ("gui_only.display", "use_display_transform") => {
                self.refresh_derived_displays(cx);
            }
            ("gui_only.display", "gray_18_canvas") => {}
            _ => self.on_field_committed(section, spec.path, cx),
        }
        cx.notify();
    }

    fn on_field_committed(&mut self, section: &str, path: &str, cx: &mut Context<Self>) {
        if section == "gui_only.display" && path == "settings.preview_max_size" {
            self.refresh_preview_cache(cx);
        }
        if section == "input_image"
            && (path == "io.input_color_space" || path == "io.input_cctf_decoding")
        {
            self.refresh_preview_cache(cx);
        }
        if triggers_preview(section, path) {
            self.request_auto_preview(cx);
        }
        cx.notify();
    }

    fn apply_profile_defaults(&mut self, cx: &mut Context<Self>) {
        let (film_stock, print_paper) = self.state.selection();
        if film_stock.is_empty() || print_paper.is_empty() {
            return;
        }
        // Profile loading + digesting is the expensive part of switching
        // stocks, so keep it off the UI thread.
        let state = self.state.clone();
        let film_for_task = film_stock.clone();
        let paper_for_task = print_paper.clone();
        let task = cx.background_executor().spawn(async move {
            let params = pipeline::build_params(&state, false, true)?;
            let params = pipeline::digest_after_selection(params);
            Ok::<_, String>(pipeline::state_after_profile_sync(
                &params,
                &film_for_task,
                &paper_for_task,
            ))
        });
        cx.spawn(async move |this, cx| {
            let result = task.await;
            let _ = this.update(cx, |this, cx| {
                match result {
                    Ok(state) => {
                        if this.state.selection() != (film_stock.clone(), print_paper.clone()) {
                            cx.notify();
                            return;
                        }
                        this.state
                            .apply_sections_from(&state, PROFILE_SYNC_SECTION_NAMES);
                        this.pending_sync = true;
                        this.next_stock_specifics = true;
                        this.status =
                            format!("applied profile defaults for {film_stock} / {print_paper}");
                        this.request_auto_preview(cx);
                    }
                    Err(error) => this.status = error,
                }
                cx.notify();
            });
        })
        .detach();
        cx.notify();
    }

    fn request_auto_preview(&mut self, cx: &mut Context<Self>) {
        if !self.state.auto_preview() || self.current_preview.is_none() {
            return;
        }
        if self.busy {
            self.pending_preview = true;
            return;
        }
        self.auto_preview_generation = self.auto_preview_generation.wrapping_add(1);
        let generation = self.auto_preview_generation;
        let timer = cx.background_executor().timer(Duration::from_millis(300));
        cx.spawn(async move |this, cx| {
            timer.await;
            let _ = this.update(cx, |this, cx| {
                if this.auto_preview_generation == generation && !this.busy {
                    this.start_simulation(SimulationMode::Preview, false, cx);
                }
            });
        })
        .detach();
    }

    fn start_simulation(
        &mut self,
        mode: SimulationMode,
        report_status: bool,
        cx: &mut Context<Self>,
    ) {
        if self.busy {
            return;
        }
        let image = match mode {
            SimulationMode::Preview => self.current_preview.clone(),
            SimulationMode::Scan => self.current_input.clone(),
        };
        let Some(image) = image else {
            self.status = "Load an input image before running the simulation.".to_string();
            cx.notify();
            return;
        };

        // Building params parses profiles and digests them; do it in the
        // background so editing stays responsive even on the first run.
        let state = self.state.clone();
        let preview = mode == SimulationMode::Preview;
        let apply_stock_specifics = self.next_stock_specifics;
        let output_color_space = state.output_color_space();
        let use_display_transform = state.use_display_transform();
        let label = match mode {
            SimulationMode::Preview => "Preview",
            SimulationMode::Scan => "Full scan",
        };
        self.busy = true;
        self.pending_preview = false;
        if report_status {
            self.status = format!("Computing {}...", label.to_lowercase());
        }

        let cached_simulator = self.simulator.take();
        let task = cx.background_executor().spawn(async move {
            let mut cached_simulator = cached_simulator;
            let params = match pipeline::build_params(&state, preview, apply_stock_specifics) {
                Ok(params) => params,
                Err(error) => return Err((error, cached_simulator)),
            };
            let mut simulator = match cached_simulator.take() {
                Some(mut simulator) => match simulator.update_params(params) {
                    Ok(()) => simulator,
                    Err(error) => return Err((error.to_string(), None)),
                },
                None => match Simulator::new(params) {
                    Ok(simulator) => simulator,
                    Err(error) => return Err((error.to_string(), None)),
                },
            };
            let scan = match simulator.process(&image) {
                Ok(scan) => scan,
                Err(error) => return Err((error.to_string(), None)),
            };
            let display =
                pipeline::output_display_image(&scan, &output_color_space, use_display_transform);
            let render = pipeline::to_render_image(&display);
            Ok::<_, (String, Option<Simulator>)>((scan, render, output_color_space, simulator))
        });

        cx.spawn(async move |this, cx| {
            let result = task.await;
            let _ = this.update(cx, |this, cx| {
                this.busy = false;
                match result {
                    Ok((scan, render, output_color_space, simulator)) => {
                        let (width, height) = (scan.width, scan.height);
                        let elapsed = simulator.get_total_elapsed_time().unwrap_or(0.0);
                        this.display_size = (width, height);
                        this.output_scan = Some(scan);
                        this.output_render = Some(render.clone());
                        this.output_color_space = output_color_space;
                        this.output_is_preview = preview;
                        this.display_image = Some(render);
                        this.showing_output = true;
                        this.zoom = Zoom::Fit;
                        this.simulator = Some(simulator);
                        this.next_stock_specifics = false;
                        this.status =
                            format!("{label} completed: {width} x {height} in {elapsed:.2}s.");
                    }
                    Err((error, simulator)) => {
                        if let Some(simulator) = simulator {
                            this.simulator = Some(simulator);
                        }
                        this.status = format!("{label} failed: {error}");
                    }
                }
                if this.pending_preview {
                    this.pending_preview = false;
                    this.request_auto_preview(cx);
                }
                cx.notify();
            });
        })
        .detach();
        cx.notify();
    }

    fn load_input_path(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        let raw = spektrafilm::raw::is_raw_path(&path);
        let white_balance = self.raw_white_balance();
        self.status = if raw {
            format!("Decoding RAW {}...", path.display())
        } else {
            format!("Loading {}...", path.display())
        };
        let path_for_task = path.clone();
        let task = cx.background_executor().spawn(async move {
            if raw {
                pipeline::load_raw_image(&path_for_task, white_balance)
            } else {
                pipeline::load_input_image(&path_for_task)
            }
        });
        cx.spawn(async move |this, cx| {
            let result = task.await;
            let _ = this.update(cx, |this, cx| {
                match result {
                    Ok(image) => {
                        this.input_path = Some(path.clone());
                        this.current_input = Some(image);
                        this.output_scan = None;
                        this.output_render = None;
                        this.showing_output = false;
                        this.zoom = Zoom::Fit;
                        if raw {
                            this.state.set_string(
                                "input_image",
                                "io.input_color_space",
                                "ProPhoto RGB",
                            );
                            this.state
                                .set_bool("input_image", "io.input_cctf_decoding", false);
                            this.pending_sync = true;
                        }
                        this.refresh_preview_cache(cx);
                        this.status = if raw {
                            format!("Loaded RAW {} as linear ProPhoto RGB.", path.display())
                        } else {
                            format!("Loaded {}.", path.display())
                        };
                        this.request_auto_preview(cx);
                    }
                    Err(error) => {
                        this.status = format!("Failed to load image: {error}");
                    }
                }
                cx.notify();
            });
        })
        .detach();
        cx.notify();
    }

    fn refresh_preview_cache(&mut self, cx: &mut Context<Self>) {
        let Some(input) = self.current_input.as_ref() else {
            return;
        };
        let max_size = self.state.display_preview_max_size();
        let preview = pipeline::resize_for_preview(input, max_size);
        if !self.showing_output {
            let io = self.state.input_image_io();
            let display = pipeline::input_display_image(
                &preview,
                &io.input_color_space,
                io.input_cctf_decoding,
            );
            let render = pipeline::to_render_image(&display);
            self.display_size = (preview.width, preview.height);
            self.input_render = Some(render.clone());
            self.display_image = Some(render);
        }
        self.current_preview = Some(preview);
        cx.notify();
    }

    fn refresh_derived_displays(&mut self, cx: &mut Context<Self>) {
        if self.showing_output {
            if let Some(scan) = self.output_scan.as_ref() {
                let display = pipeline::output_display_image(
                    scan,
                    &self.output_color_space,
                    self.state.use_display_transform(),
                );
                let render = pipeline::to_render_image(&display);
                self.display_size = (scan.width, scan.height);
                self.output_render = Some(render.clone());
                self.display_image = Some(render);
            }
        } else if let Some(preview) = self.current_preview.as_ref() {
            let io = self.state.input_image_io();
            let display = pipeline::input_display_image(
                preview,
                &io.input_color_space,
                io.input_cctf_decoding,
            );
            let render = pipeline::to_render_image(&display);
            self.display_size = (preview.width, preview.height);
            self.input_render = Some(render.clone());
            self.display_image = Some(render);
        }
        cx.notify();
    }

    fn sync_fields(&self, window: &mut Window, cx: &mut Context<Self>) {
        for binding in &self.bindings {
            match &binding.widget {
                FieldWidget::Bool => {}
                FieldWidget::Number { inputs } => {
                    for (index, input) in inputs.iter().enumerate() {
                        let value = self.number_value(binding.section, binding.spec, index);
                        let text = format_number(value, binding.spec);
                        input.update(cx, |state, cx| state.set_value(text, window, cx));
                    }
                }
                FieldWidget::Enum { select } => {
                    let value = SharedString::from(
                        self.state.get_string(binding.section, binding.spec.path),
                    );
                    select.update(cx, |state, cx| {
                        state.set_selected_value(&value, window, cx);
                    });
                }
            }
        }
        cx.notify();
    }

    fn rotate_input(&mut self, quarter_turns: i32, cx: &mut Context<Self>) {
        let Some(input) = self.current_input.as_ref() else {
            return;
        };
        self.current_input = Some(pipeline::rotate_image(input, quarter_turns));
        self.output_scan = None;
        self.output_render = None;
        self.showing_output = false;
        self.zoom = Zoom::Fit;
        self.refresh_preview_cache(cx);
        self.request_auto_preview(cx);
        cx.notify();
    }

    fn raw_white_balance(&self) -> RawWhiteBalance {
        match self
            .state
            .get_string("gui_only.load_raw", "white_balance")
            .as_str()
        {
            "daylight" => RawWhiteBalance::Daylight,
            "tungsten" => RawWhiteBalance::Tungsten,
            "custom" => RawWhiteBalance::Custom {
                temperature: self
                    .state
                    .get_f64("gui_only.load_raw", "temperature")
                    .unwrap_or(6500.0)
                    .round()
                    .clamp(1000.0, 20000.0) as u32,
                tint: self
                    .state
                    .get_f64("gui_only.load_raw", "tint")
                    .unwrap_or(1.0) as f32,
            },
            _ => RawWhiteBalance::AsShot,
        }
    }

    fn browse_input(&mut self, cx: &mut Context<Self>) {
        let task = cx.background_executor().spawn(async move {
            rfd::FileDialog::new()
                .add_filter("Images", IMAGE_FILTER_EXTENSIONS)
                .add_filter("RAW images", RAW_FILTER_EXTENSIONS)
                .add_filter("All files", ALL_FILES_FILTER)
                .pick_file()
        });
        cx.spawn(async move |this, cx| {
            let path = task.await;
            if let Some(path) = path {
                let _ = this.update(cx, |this, cx| {
                    this.pending_path = Some(path.display().to_string());
                    this.load_input_path(path, cx);
                });
            }
        })
        .detach();
    }

    fn save_output(&mut self, cx: &mut Context<Self>) {
        let Some(scan) = self.output_scan.clone() else {
            self.status = "Run a simulation before saving the output layer.".to_string();
            cx.notify();
            return;
        };
        let default_name = self
            .input_path
            .as_ref()
            .and_then(|p| p.file_stem().and_then(|s| s.to_str()))
            .map(|stem| format!("{stem}.jpg"))
            .unwrap_or_else(|| "output.jpg".to_string());
        let output_color_space = self.output_color_space.clone();
        let saving_color_space = self.state.saving_color_space();
        let saving_cctf_encoding = self.state.saving_cctf_encoding();
        let output_is_preview = self.output_is_preview;
        let (output_width, output_height) = (scan.width, scan.height);

        let task = cx.background_executor().spawn(async move {
            let path = rfd::FileDialog::new()
                .set_file_name(&default_name)
                .add_filter("Images", IMAGE_FILTER_EXTENSIONS)
                .add_filter("All files", ALL_FILES_FILTER)
                .save_file();
            let Some(path) = path else {
                return Ok::<_, String>(None);
            };
            let path = if path.extension().is_none() {
                path.with_extension("jpg")
            } else {
                path
            };
            pipeline::save_output_image(
                &path,
                &scan,
                &output_color_space,
                &saving_color_space,
                saving_cctf_encoding,
            )?;
            Ok(Some(path))
        });
        cx.spawn(async move |this, cx| {
            let result = task.await;
            let _ = this.update(cx, |this, cx| {
                match result {
                    Ok(Some(path)) => {
                        this.status = if output_is_preview {
                            format!(
                                "Saved preview ({output_width} x {output_height}) to {}. Use FULL SCAN for source resolution.",
                                path.display()
                            )
                        } else {
                            format!(
                                "Saved full-resolution output ({output_width} x {output_height}) to {}",
                                path.display()
                            )
                        };
                    }
                    Ok(None) => {}
                    Err(error) => this.status = format!("Failed to save output image: {error}"),
                }
                cx.notify();
            });
        })
        .detach();
        cx.notify();
    }

    fn save_current_as_default(&mut self, cx: &mut Context<Self>) {
        match save_default_state(&self.state) {
            Ok(path) => self.status = format!("Saved current GUI state as {}", path.display()),
            Err(error) => self.status = format!("Failed to save default GUI state: {error}"),
        }
        cx.notify();
    }

    fn save_state_to_file(&mut self, cx: &mut Context<Self>) {
        let state = self.state.clone();
        let task = cx.background_executor().spawn(async move {
            let path = rfd::FileDialog::new()
                .set_file_name("gui_state.json")
                .add_filter("JSON", JSON_FILTER_EXTENSIONS)
                .add_filter("All files", ALL_FILES_FILTER)
                .save_file();
            let Some(path) = path else {
                return Ok::<_, String>(None);
            };
            let path = if path.extension().is_none() {
                path.with_extension("json")
            } else {
                path
            };
            save_state_to_path(&state, &path)?;
            Ok(Some(path))
        });
        cx.spawn(async move |this, cx| {
            let result = task.await;
            let _ = this.update(cx, |this, cx| {
                match result {
                    Ok(Some(path)) => {
                        this.status = format!("Saved GUI state to {}", path.display())
                    }
                    Ok(None) => {}
                    Err(error) => this.status = format!("Failed to save GUI state: {error}"),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn load_state_from_file(&mut self, cx: &mut Context<Self>) {
        let task = cx.background_executor().spawn(async move {
            let path = rfd::FileDialog::new()
                .add_filter("JSON", JSON_FILTER_EXTENSIONS)
                .add_filter("All files", ALL_FILES_FILTER)
                .pick_file();
            let Some(path) = path else {
                return Ok::<_, String>(None);
            };
            let state = load_state_from_path(&path)?;
            Ok(Some((path, state)))
        });
        cx.spawn(async move |this, cx| {
            let result = task.await;
            let _ = this.update(cx, |this, cx| {
                match result {
                    Ok(Some((path, state))) => {
                        this.state = state;
                        this.pending_sync = true;
                        this.scan_for_print = false;
                        this.scan_for_print_restore = None;
                        this.refresh_preview_cache(cx);
                        this.refresh_derived_displays(cx);
                        this.status = format!("Loaded GUI state from {}", path.display());
                        this.request_auto_preview(cx);
                    }
                    Ok(None) => {}
                    Err(error) => this.status = format!("Failed to load GUI state: {error}"),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn restore_factory_default(&mut self, cx: &mut Context<Self>) {
        match clear_default_state() {
            Ok(()) => {
                self.state = GuiState::factory_default();
                self.pending_sync = true;
                self.scan_for_print = false;
                self.scan_for_print_restore = None;
                self.refresh_preview_cache(cx);
                self.refresh_derived_displays(cx);
                self.status = "Restored factory default GUI state".to_string();
                self.request_auto_preview(cx);
            }
            Err(error) => self.status = format!("Failed to clear the saved default: {error}"),
        }
        cx.notify();
    }

    fn set_scan_for_print(&mut self, active: bool, cx: &mut Context<Self>) {
        if active {
            if self.scan_for_print_restore.is_none() {
                self.scan_for_print_restore = Some((
                    self.state.get_bool("scanner", "white_correction"),
                    self.state.get_bool("scanner", "black_correction"),
                    self.state.get_bool("glare", "active"),
                ));
            }
            self.state.set_bool("scanner", "white_correction", true);
            self.state.set_bool("scanner", "black_correction", true);
            self.state.set_bool("glare", "active", false);
            self.status =
                "Scan-for-print: scanner white/black correction on, glare off".to_string();
        } else if let Some((white, black, glare)) = self.scan_for_print_restore.take() {
            self.state.set_bool("scanner", "white_correction", white);
            self.state.set_bool("scanner", "black_correction", black);
            self.state.set_bool("glare", "active", glare);
            self.status = "Scan-for-print disabled".to_string();
        }
        self.scan_for_print = active;
        self.pending_sync = true;
        self.request_auto_preview(cx);
        cx.notify();
    }

    fn toggle_section(&mut self, key: &str) {
        if !self.open_sections.remove(key) {
            self.open_sections.insert(key.to_string());
        }
    }

    fn render_sidebar(&self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let tabs = TabKind::ALL
            .iter()
            .map(|tab| {
                let label = match tab {
                    TabKind::Main => "MAIN",
                    TabKind::Film => "FILM",
                    TabKind::Print => "PRINT",
                    TabKind::Advanced => "ADVANCED",
                    TabKind::Config => "CONFIG",
                };
                Tab::new().label(label)
            })
            .collect::<Vec<_>>();
        let tab_bar = TabBar::new("main-tabs")
            .selected_index(self.active_tab.index())
            .children(tabs)
            .on_click(cx.listener(|this, index, _, cx| {
                this.active_tab = TabKind::from_index(*index);
                cx.notify();
            }));

        let panels = self
            .panels_for_tab()
            .iter()
            .map(|panel| self.render_panel(panel, window, cx))
            .collect::<Vec<_>>();

        v_flex()
            .w(px(470.))
            .h_full()
            .flex_shrink_0()
            .bg(rgb(0x000000))
            .border_l_1()
            .border_color(rgb(0x171717))
            .child(div().px(px(10.)).pt(px(8.)).child(tab_bar))
            .child(
                div()
                    .flex_1()
                    .overflow_y_scrollbar()
                    .child(v_flex().p(px(10.)).gap(px(6.)).children(panels)),
            )
            .child(self.render_footer(cx))
            .into_any_element()
    }

    fn render_panel(
        &self,
        panel: &PanelSpec,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let open = self.open_sections.contains(panel.key);
        let key = panel.key.to_string();
        let header = h_flex()
            .id(SharedString::from(format!("section-{}", panel.key)))
            .w_full()
            .items_center()
            .gap_1()
            .py_1()
            .cursor_pointer()
            .child(div().w(px(14.)).text_color(rgb(0xee9470)).child(if open {
                "▾"
            } else {
                "▸"
            }))
            .child(
                div()
                    .text_sm()
                    .text_color(rgb(0xcecece))
                    .child(panel.title.to_lowercase()),
            )
            .child(div().flex_1().h(px(1.)).ml_1().bg(rgb(0x202020)))
            .on_click(cx.listener(move |this, _, _, cx| {
                this.toggle_section(&key);
                cx.notify();
            }));

        let body = match panel.key {
            "filepicker" => self.render_filepicker(cx),
            "load_raw" => self.render_load_raw(panel, cx),
            "gui_config" => self.render_gui_config(cx),
            "about" => render_about(),
            "display" => self.render_display_panel(panel, window, cx),
            _ => self.render_fields(panel, cx),
        };

        Collapsible::new()
            .open(open)
            .child(header)
            .content(div().pl(px(18.)).pb(px(4.)).child(body))
            .into_any_element()
    }

    fn render_fields(&self, panel: &PanelSpec, cx: &mut Context<Self>) -> AnyElement {
        let mut fields = Vec::new();
        for field in &panel.fields {
            let id = field_id(field.section, field.spec);
            if let Some(&index) = self.binding_index.get(&id) {
                fields.push(self.render_field(index, cx));
            }
        }
        v_flex().gap(px(4.)).children(fields).into_any_element()
    }

    fn render_display_panel(
        &self,
        panel: &PanelSpec,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let mut fields = Vec::new();
        for field in &panel.fields {
            let id = field_id(field.section, field.spec);
            if let Some(&index) = self.binding_index.get(&id) {
                fields.push(self.render_field(index, cx));
            }
        }
        fields.push(
            h_flex()
                .mt_1()
                .child(
                    Button::new("update-preview")
                        .label("update")
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.refresh_preview_cache(cx);
                            this.request_auto_preview(cx);
                        })),
                )
                .child(div().flex_1())
                .into_any_element(),
        );
        v_flex().gap(px(4.)).children(fields).into_any_element()
    }

    fn render_field(&self, binding_index: usize, cx: &mut Context<Self>) -> AnyElement {
        let binding = &self.bindings[binding_index];
        let spec = binding.spec;
        let section = binding.section;
        let id = field_id(section, spec);
        let label = div()
            .flex_1()
            .text_xs()
            .text_color(rgb(0x8d8d8d))
            .child(spec.label.to_lowercase());

        let control: AnyElement = match &binding.widget {
            FieldWidget::Bool => {
                let checked = self.state.get_bool(section, spec.path);
                let id_for_cb = id.clone();
                Checkbox::new(SharedString::from(format!("bool-{id}")))
                    .checked(checked)
                    .on_change(cx.listener(move |this, checked, _, cx| {
                        this.set_bool_field(&id_for_cb, *checked, cx);
                    }))
                    .into_any_element()
            }
            FieldWidget::Number { inputs } => {
                let count = inputs.len();
                h_flex()
                    .gap_1()
                    .children(inputs.iter().map(|input| {
                        NumberInput::new(input)
                            .appearance(true)
                            .stepper(true)
                            .w(px(if count == 1 { 190. } else { 62. }))
                            .into_any_element()
                    }))
                    .into_any_element()
            }
            FieldWidget::Enum { select } => Select::new(select)
                .id(SharedString::from(format!("select-{id}")))
                .w(px(225.))
                .into_any_element(),
        };

        h_flex()
            .w_full()
            .items_center()
            .justify_between()
            .gap_2()
            .child(label)
            .child(control)
            .into_any_element()
    }

    fn render_filepicker(&self, cx: &mut Context<Self>) -> AnyElement {
        v_flex()
            .gap_1()
            .child(
                h_flex()
                    .w_full()
                    .gap_1()
                    .items_center()
                    .child(
                        div()
                            .flex_1()
                            .min_w(px(0.))
                            .child(Input::new(&self.path_input).w_full()),
                    )
                    .child(
                        div().flex_shrink_0().child(
                            Button::new("browse-input")
                                .label("select file")
                                .on_click(cx.listener(|this, _, _, cx| this.browse_input(cx))),
                        ),
                    ),
            )
            .child(
                h_flex().gap_1().child(div().flex_1()).child(
                    Button::new("load-input")
                        .label("load")
                        .on_click(cx.listener(|this, _, _, cx| {
                            let path = this.path_input.read(cx).value().to_string();
                            if !path.trim().is_empty() {
                                this.load_input_path(PathBuf::from(path.trim()), cx);
                            }
                        })),
                ),
            )
            .into_any_element()
    }

    fn render_load_raw(&self, panel: &PanelSpec, cx: &mut Context<Self>) -> AnyElement {
        v_flex()
            .gap_1()
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(0x8d8d8d))
                    .child("Decode DNG/CR2/CR3/NEF/ARW/... with LibRaw into linear ProPhoto RGB."),
            )
            .child(
                h_flex()
                    .w_full()
                    .gap_1()
                    .items_center()
                    .child(
                        div()
                            .flex_1()
                            .min_w(px(0.))
                            .child(Input::new(&self.path_input).w_full()),
                    )
                    .child(
                        div().flex_shrink_0().child(
                            Button::new("browse-raw")
                                .label("select raw")
                                .on_click(cx.listener(|this, _, _, cx| this.browse_input(cx))),
                        ),
                    ),
            )
            .child(
                h_flex().gap_1().child(div().flex_1()).child(
                    Button::new("load-raw")
                        .label("load raw")
                        .on_click(cx.listener(|this, _, _, cx| {
                            let path = this.path_input.read(cx).value().to_string();
                            if !path.trim().is_empty() {
                                this.load_input_path(PathBuf::from(path.trim()), cx);
                            }
                        })),
                ),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(0x707070))
                    .child("Requires the system LibRaw runtime. As-shot/daylight white balance is supported; custom white balance and lens correction are not implemented yet."),
            )
            .child(self.render_fields(panel, cx))
            .into_any_element()
    }

    fn render_gui_config(&self, cx: &mut Context<Self>) -> AnyElement {
        v_flex()
            .gap_1()
            .child(
                h_flex()
                    .gap_1()
                    .child(
                        Button::new("save-default")
                            .label("save current as default")
                            .on_click(
                                cx.listener(|this, _, _, cx| this.save_current_as_default(cx)),
                            ),
                    )
                    .child(
                        Button::new("save-state")
                            .label("save current to file")
                            .on_click(cx.listener(|this, _, _, cx| this.save_state_to_file(cx))),
                    ),
            )
            .child(
                h_flex()
                    .gap_1()
                    .child(
                        Button::new("load-state")
                            .label("load from file")
                            .on_click(cx.listener(|this, _, _, cx| this.load_state_from_file(cx))),
                    )
                    .child(
                        Button::new("restore-default")
                            .label("restore factory default")
                            .on_click(
                                cx.listener(|this, _, _, cx| this.restore_factory_default(cx)),
                            ),
                    ),
            )
            .child(
                div()
                    .mt_1()
                    .text_xs()
                    .text_color(rgb(0x606060))
                    .child(format!(
                        "startup default: {}",
                        default_state_path().display()
                    )),
            )
            .into_any_element()
    }

    fn render_footer(&self, cx: &mut Context<Self>) -> AnyElement {
        let auto_preview = self.state.auto_preview();
        let scan_film = self.state.scan_film();
        v_flex()
            .p(px(8.))
            .gap_1()
            .border_t_1()
            .border_color(rgb(0x171717))
            .child(
                h_flex()
                    .gap_3()
                    .items_center()
                    .child(
                        Checkbox::new("auto-preview-toggle")
                            .label("auto preview")
                            .checked(auto_preview)
                            .on_change(cx.listener(|this, checked, _, cx| {
                                this.state.set_bool(
                                    "simulation",
                                    "workflow.auto_preview",
                                    *checked,
                                );
                                if *checked {
                                    this.request_auto_preview(cx);
                                }
                                cx.notify();
                            })),
                    )
                    .child(
                        Checkbox::new("scan-film-toggle")
                            .label("scan film")
                            .checked(scan_film)
                            .on_change(cx.listener(|this, checked, _, cx| {
                                this.state.set_bool("simulation", "io.scan_film", *checked);
                                this.request_auto_preview(cx);
                                cx.notify();
                            })),
                    )
                    .child(
                        Checkbox::new("scan-for-print-toggle")
                            .label("scan for print")
                            .checked(self.scan_for_print)
                            .on_change(cx.listener(|this, checked, _, cx| {
                                this.set_scan_for_print(*checked, cx);
                            })),
                    ),
            )
            .child(
                h_flex()
                    .gap_1()
                    .child(
                        Button::new("preview-button")
                            .label("PREVIEW")
                            .primary()
                            .disabled(self.busy)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.start_simulation(SimulationMode::Preview, true, cx)
                            })),
                    )
                    .child(
                        Button::new("scan-button")
                            .label("FULL SCAN")
                            .disabled(self.busy)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.start_simulation(SimulationMode::Scan, true, cx)
                            })),
                    )
                    .child(
                        Button::new("save-button")
                            .label("SAVE")
                            .disabled(self.busy)
                            .on_click(cx.listener(|this, _, _, cx| this.save_output(cx))),
                    ),
            )
            .child(div().text_xs().text_color(rgb(0x606060)).child(
                "PREVIEW uses the preview size limit; FULL SCAN uses the loaded source image.",
            ))
            .into_any_element()
    }

    fn render_viewer(&self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let background = if self.state.gray_18_canvas() {
            rgb(0x767676)
        } else {
            rgb(0x000000)
        };
        let padding_fraction = self.state.white_padding() as f32;
        let image = if let Some(image) = self.display_image.clone() {
            let (width, height) = self.display_size;
            match self.zoom {
                Zoom::Fit => {
                    // The sidebar is fixed at 470px; reserve a little room for
                    // the toolbar and status strip so the fit is stable before
                    // GPUI has measured the image area.
                    let viewport = window.viewport_size();
                    let available_width = (viewport.width.as_f32() - 470.0 - 40.0).max(160.0);
                    let available_height = (viewport.height.as_f32() - 100.0).max(160.0);
                    let scale = (available_width / width as f32)
                        .min(available_height / height as f32)
                        .max(0.001);
                    let display_width = width as f32 * scale;
                    let display_height = height as f32 * scale;
                    let padding = (display_width.max(display_height) * padding_fraction).max(2.0);
                    div()
                        .size_full()
                        .flex()
                        .items_center()
                        .justify_center()
                        .child(
                            div()
                                .bg(rgb(0xf2f2f2))
                                .p(px(padding))
                                .child(img(image).w(px(display_width)).h(px(display_height))),
                        )
                        .into_any_element()
                }
                Zoom::Percent(percent) => {
                    let scale = (percent as f32 / 100.0) / window.scale_factor().max(0.01);
                    let padding = (width.max(height) as f32 * padding_fraction * scale).max(0.0);
                    div()
                        .size_full()
                        .overflow_scrollbar()
                        .child(
                            div().p(px(12.)).child(
                                div().bg(rgb(0xf2f2f2)).p(px(padding)).child(
                                    img(image)
                                        .w(px(width as f32 * scale))
                                        .h(px(height as f32 * scale)),
                                ),
                            ),
                        )
                        .into_any_element()
                }
            }
        } else {
            div()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .text_sm()
                .text_color(rgb(0x8d8d8d))
                .child("load an image to begin")
                .into_any_element()
        };

        v_flex()
            .flex_1()
            .min_w(px(0.))
            .h_full()
            .bg(background)
            .child(div().flex_1().overflow_hidden().child(image))
            .child(self.render_view_toolbar(cx))
            .into_any_element()
    }

    fn render_view_toolbar(&self, cx: &mut Context<Self>) -> AnyElement {
        h_flex()
            .p(px(8.))
            .gap_1()
            .items_center()
            .flex_wrap()
            .child(
                Button::new("rotate-ccw")
                    .label("ccw rotate")
                    .on_click(cx.listener(|this, _, _, cx| this.rotate_input(1, cx))),
            )
            .child(
                Button::new("rotate-cw")
                    .label("cw rotate")
                    .on_click(cx.listener(|this, _, _, cx| this.rotate_input(-1, cx))),
            )
            .child(
                Button::new("zoom-100")
                    .label("100%")
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.zoom = Zoom::Percent(100);
                        cx.notify();
                    })),
            )
            .child(
                Button::new("zoom-200")
                    .label("200%")
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.zoom = Zoom::Percent(200);
                        cx.notify();
                    })),
            )
            .child(
                Button::new("zoom-400")
                    .label("400%")
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.zoom = Zoom::Percent(400);
                        cx.notify();
                    })),
            )
            .child(
                Button::new("reset-view")
                    .label("reset view")
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.zoom = Zoom::Fit;
                        cx.notify();
                    })),
            )
            .child(
                div()
                    .flex_1()
                    .text_xs()
                    .text_color(rgb(0x8d8d8d))
                    .child(self.status.clone()),
            )
            .into_any_element()
    }
}

impl Render for SpektrafilmApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if let Some(path) = self.pending_path.take() {
            let input = self.path_input.clone();
            input.update(cx, |state, cx| state.set_value(path, window, cx));
        }
        if self.pending_sync {
            self.sync_fields(window, cx);
            self.pending_sync = false;
        }
        let sidebar = self.render_sidebar(window, cx);
        let viewer = self.render_viewer(window, cx);
        div()
            .size_full()
            .flex()
            .flex_row()
            .bg(cx.theme().background)
            .text_color(cx.theme().foreground)
            .child(viewer)
            .child(sidebar)
    }
}

fn field_id(section: &str, spec: &ParamSpec) -> String {
    format!("{}:{}", section, spec.path)
}

fn format_number(value: f64, spec: &ParamSpec) -> String {
    match spec.kind {
        ParamKind::Int { .. } | ParamKind::IntTuple { .. } => {
            format!("{}", value.round() as i64)
        }
        ParamKind::Float { decimals, .. } | ParamKind::FloatTuple { decimals, .. } => {
            format!("{:.*}", decimals, value)
        }
        _ => format!("{value}"),
    }
}

fn triggers_preview(section: &str, path: &str) -> bool {
    if section == "simulation" {
        return !matches!(
            path,
            "workflow.auto_preview"
                | "workflow.saving_color_space"
                | "workflow.saving_cctf_encoding"
        );
    }
    if section == "gui_only.display" {
        // Display-only settings do not change the simulation result.
        return false;
    }
    if section == "gui_only.load_raw" {
        return false;
    }
    true
}

fn make_choices(choices: Vec<pipeline::ProfileChoice>) -> Vec<ChoiceItem> {
    choices
        .into_iter()
        .map(|choice| ChoiceItem {
            value: SharedString::from(choice.value),
            title: SharedString::from(choice.title),
        })
        .collect()
}

fn render_about() -> AnyElement {
    v_flex()
        .gap_1()
        .text_xs()
        .text_color(rgb(0x8d8d8d))
        .child("spektrafilm — Rust port")
        .child("Runtime: spektrafilm (Rust)")
        .child("UI: GPUI / GPUI Kit")
        .child("The Python GUI state file is compatible.")
        .child("EXIF/IPTC/XMP/ICC metadata writing and RAW decoding are not ported.")
        .into_any_element()
}

pub fn run() {
    gpui_kit::application().run(|cx| {
        gpui_kit::init(cx);
        Theme::change(ThemeMode::Dark, None, cx);
        cx.on_window_closed(|cx, _| {
            if cx.windows().is_empty() {
                cx.quit();
            }
        })
        .detach();
        cx.bind_keys([
            KeyBinding::new("cmd-q", Quit, None),
            KeyBinding::new("ctrl-q", Quit, None),
        ]);
        cx.on_action(|_: &Quit, cx| cx.quit());

        // Keep the initial window inside the usable desktop area.  On a
        // 1366x768 screen the old 1380x900 default put the right sidebar
        // partly off-screen, which looked like clipped controls.
        let (display_width, display_height) = cx
            .primary_display()
            .map(|display| {
                let bounds = display.visible_bounds();
                (bounds.size.width.as_f32(), bounds.size.height.as_f32())
            })
            .unwrap_or((1380.0, 900.0));
        let window_width = (display_width - 40.0).clamp(760.0, 1380.0);
        let window_height = (display_height - 60.0).clamp(560.0, 900.0);
        let bounds = Bounds::centered(None, size(px(window_width), px(window_height)), cx);
        let options = WindowOptions {
            titlebar: Some(TitlebarOptions {
                title: Some(SharedString::from("spektrafilm")),
                ..Default::default()
            }),
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            window_min_size: Some(size(px(760.), px(560.))),
            ..Default::default()
        };
        gpui_kit::open_window(options, cx, |window, cx| {
            cx.new(|cx| SpektrafilmApp::new(window, cx))
        })
        .expect("failed to open spektrafilm window");
        cx.activate(true);
    });
}
