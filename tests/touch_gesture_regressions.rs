use eframe::egui::{vec2, Vec2};
use zalo_rust::gui::{
    image_viewer_pinch_zoom, map_pinch_steps, LongPressInput, LongPressTracker,
};

fn frame(press_start: Option<f64>, now: f64, could_be_click: bool) -> LongPressInput {
    LongPressInput {
        press_start,
        single_touch: press_start.is_some(),
        could_be_click,
        now,
        hold_secs: 0.8,
    }
}

#[test]
fn long_press_fires_once_per_still_touch() {
    let mut tracker = LongPressTracker::default();
    assert!(!tracker.step(frame(Some(1.0), 1.0, true)));
    assert!(!tracker.step(frame(Some(1.0), 1.5, true)));
    assert!(tracker.step(frame(Some(1.0), 1.9, false)));
    assert!(!tracker.step(frame(Some(1.0), 2.5, false)));

    assert!(!tracker.step(frame(None, 2.6, false)));
    assert!(!tracker.step(frame(Some(3.0), 3.0, true)));
    assert!(tracker.step(frame(Some(3.0), 3.9, false)));
}

#[test]
fn swipe_that_stops_moving_is_not_a_long_press() {
    let mut tracker = LongPressTracker::default();
    assert!(!tracker.step(frame(Some(1.0), 1.0, true)));
    assert!(!tracker.step(frame(Some(1.0), 1.2, false)));
    assert!(!tracker.step(frame(Some(1.0), 2.5, false)));
}

#[test]
fn mouse_hold_and_second_finger_never_long_press() {
    let mut mouse = frame(Some(1.0), 2.0, false);
    mouse.single_touch = false;
    assert!(!LongPressTracker::default().step(mouse));

    let mut tracker = LongPressTracker::default();
    let mut two_fingers = frame(Some(1.0), 1.2, true);
    two_fingers.single_touch = false;
    assert!(!tracker.step(two_fingers));
    assert!(!tracker.step(frame(Some(1.0), 2.0, false)));
}

#[test]
fn image_pinch_keeps_the_point_between_the_fingers_in_place() {
    let (zoom, pan) = image_viewer_pinch_zoom(1.0, Vec2::ZERO, vec2(100.0, 0.0), Vec2::ZERO, 2.0);
    assert_eq!((zoom, pan), (2.0, vec2(-100.0, 0.0)));

    let (zoom, pan) =
        image_viewer_pinch_zoom(1.0, Vec2::ZERO, vec2(30.0, 0.0), vec2(30.0, 0.0), 1.0);
    assert_eq!((zoom, pan), (1.0, vec2(30.0, 0.0)));
}

#[test]
fn image_pinch_stays_in_bounds_and_ignores_broken_factors() {
    assert_eq!(
        image_viewer_pinch_zoom(8.0, Vec2::ZERO, vec2(50.0, 0.0), Vec2::ZERO, 3.0),
        (8.0, Vec2::ZERO)
    );
    for bad in [f32::NAN, f32::INFINITY, 0.0, -1.0] {
        assert_eq!(
            image_viewer_pinch_zoom(1.5, Vec2::ZERO, vec2(50.0, 0.0), Vec2::ZERO, bad),
            (1.5, Vec2::ZERO)
        );
    }
}

#[test]
fn map_pinch_changes_one_level_per_large_spread() {
    let (steps, accum) = map_pinch_steps(1.0, 1.25);
    assert_eq!((steps, accum), (0, 1.25));
    let (steps, accum) = map_pinch_steps(accum, 1.25);
    assert_eq!(steps, 1);
    assert!((accum - 0.781_25).abs() < 1e-6);

    assert_eq!(map_pinch_steps(1.0, 0.5), (-1, 1.0));
    assert_eq!(map_pinch_steps(1.0, f32::NAN), (0, 1.0));
}
