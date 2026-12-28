//! Touch-screen gestures shared by the chat stream and the media viewers.

use eframe::egui::{self, Id, Pos2, Vec2};

/// Whether the latest pointer input came from a finger rather than a mouse.
///
/// A finger leaves no pointer behind when it lifts, so this stays `true` until a mouse moves
/// over the window again.
pub(super) fn touch_mode(ctx: &egui::Context) -> bool {
    ctx.input(|i| {
        i.any_touches() || (i.has_touch_screen() && i.pointer.latest_pos().is_none())
    })
}

/// Pointer facts needed by [`LongPressTracker::step`] for one frame.
#[derive(Clone, Copy, Debug)]
pub struct LongPressInput {
    /// When the current press began, `None` when nothing is pressed.
    pub press_start: Option<f64>,
    /// Exactly one finger is down.
    pub single_touch: bool,
    /// The press is still short and still enough to end as a click.
    pub could_be_click: bool,
    pub now: f64,
    pub hold_secs: f64,
}

/// Detects one long press per touch: a finger held in place for `hold_secs`.
#[derive(Clone, Copy, Debug, Default)]
pub struct LongPressTracker {
    press_start: Option<f64>,
    done: bool,
}

impl LongPressTracker {
    /// Advance one frame. Returns `true` on the single frame the long press is recognized.
    pub fn step(&mut self, input: LongPressInput) -> bool {
        if input.press_start != self.press_start {
            self.press_start = input.press_start;
            self.done = false;
        }
        let Some(start) = input.press_start else {
            return false;
        };
        if self.done {
            return false;
        }
        let held = input.now - start > input.hold_secs;
        if !input.single_touch || (!held && !input.could_be_click) {
            self.done = true;
            return false;
        }
        self.done = held;
        held
    }
}

fn long_press_pos_id() -> Id {
    Id::new("chat_long_press_pos")
}

/// Track long presses once per frame, before the chat stream is drawn.
pub(super) fn update_long_press(ctx: &egui::Context) {
    let hold_secs = ctx.options(|o| o.input_options.max_click_duration);
    let max_dist = ctx.options(|o| o.input_options.max_click_dist);
    let (input, origin, pos) = ctx.input(|i| {
        (
            LongPressInput {
                press_start: i.pointer.press_start_time(),
                single_touch: i.any_touches() && i.multi_touch().is_none(),
                could_be_click: i.pointer.could_any_button_be_click(),
                now: i.time,
                hold_secs,
            },
            i.pointer.press_origin(),
            i.pointer.interact_pos(),
        )
    });
    let tracker_id = Id::new("chat_long_press_tracker");
    let mut tracker: LongPressTracker = ctx.data(|d| d.get_temp(tracker_id)).unwrap_or_default();
    let fired = tracker.step(input);
    let pressed_at = match (fired, origin, pos) {
        (true, Some(origin), Some(pos)) if origin.distance(pos) <= max_dist => Some(pos),
        _ => None,
    };
    ctx.data_mut(|d| {
        d.insert_temp(tracker_id, tracker);
        if let Some(pos) = pressed_at {
            d.insert_temp(long_press_pos_id(), pos);
        } else {
            d.remove::<Pos2>(long_press_pos_id());
        }
    });
}

/// Where a long press landed this frame, if it hit the visible part of `ui` and nothing above it.
pub(super) fn long_press_pos(ui: &egui::Ui) -> Option<Pos2> {
    let pos: Pos2 = ui.ctx().data(|d| d.get_temp(long_press_pos_id()))?;
    let on_top = ui
        .ctx()
        .layer_id_at(pos)
        .is_none_or(|layer| layer == ui.layer_id());
    (on_top && ui.clip_rect().contains(pos)).then_some(pos)
}

/// Two-finger gesture of the current frame, as seen by a full-window viewer.
pub(super) struct PinchFrame {
    pub(super) gesture: Option<egui::MultiTouchInfo>,
    /// The current press took part in a pinch, so its release is not a tap.
    pub(super) press_was_pinch: bool,
}

pub(super) fn pinch_frame(ctx: &egui::Context) -> PinchFrame {
    let (gesture, pressed) = ctx.input(|i| (i.multi_touch(), i.pointer.any_pressed()));
    let id = Id::new("viewer_press_was_pinch");
    let press_was_pinch = ctx.data_mut(|d| {
        let was = d.get_temp::<bool>(id).unwrap_or(false);
        let now = gesture.is_some() || (was && !pressed);
        d.insert_temp(id, now);
        now
    });
    PinchFrame {
        gesture,
        press_was_pinch,
    }
}

/// Apply one pinch frame to the image viewer, keeping the point between the fingers in place.
///
/// `center` is the finger midpoint relative to the stage center. Returns the new zoom and pan.
pub fn image_viewer_pinch_zoom(
    zoom: f32,
    pan: Vec2,
    center: Vec2,
    translation: Vec2,
    zoom_delta: f32,
) -> (f32, Vec2) {
    let factor = if zoom_delta.is_finite() && zoom_delta > 0.0 {
        zoom_delta
    } else {
        1.0
    };
    let new_zoom = (zoom * factor).clamp(0.25, 8.0);
    let rel = center - translation - pan;
    let new_pan = pan + translation - rel * (new_zoom / zoom.max(0.01) - 1.0);
    (new_zoom, new_pan)
}

/// Accumulate pinch factors into whole map zoom levels.
///
/// Map tiles double in scale per level, so a level changes once the fingers have spread or
/// closed by 1.5x. Returns the level change and the factor to carry into the next frame.
pub fn map_pinch_steps(accum: f32, zoom_delta: f32) -> (i32, f32) {
    let valid = |f: f32| f.is_finite() && f > 0.0;
    let accum = if valid(accum) { accum } else { 1.0 };
    let total = if valid(zoom_delta) {
        accum * zoom_delta
    } else {
        accum
    };
    if total >= 1.5 {
        (1, total / 2.0)
    } else if total <= 1.0 / 1.5 {
        (-1, total * 2.0)
    } else {
        (0, total)
    }
}
