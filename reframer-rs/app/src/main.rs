//! Reframer (Rust): toolchain smoke test. Opens a Qt Quick window and reads the given camera file
//! with FFmpeg, proving Qt, FFmpeg, libclang and MSVC are all wired up before the real player.
//!
//!     reframer [FILE.lrv|FILE.insv]

use qmetaobject::prelude::*;

#[derive(QObject, Default)]
struct Backend {
    base: qt_base_class!(trait QObject),
    info: qt_property!(QString; NOTIFY info_changed),
    info_changed: qt_signal!(),
}

/// One line per stream, so we can see both 8K lenses of an .insv (or the LRV's single stream).
fn describe(path: &str) -> String {
    match ffmpeg_next::format::input(&path) {
        Ok(ctx) => {
            let mut out = format!(
                "{}\n{:.1} min, {} streams",
                std::path::Path::new(path).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
                ctx.duration() as f64 / 1e6 / 60.0,
                ctx.streams().count()
            );
            for s in ctx.streams() {
                let p = s.parameters();
                let codec = ffmpeg_next::codec::context::Context::from_parameters(p)
                    .ok()
                    .and_then(|c| c.decoder().video().ok().map(|v| format!("{}x{} video", v.width(), v.height())))
                    .unwrap_or_else(|| format!("{:?}", s.parameters().medium()));
                out.push_str(&format!("\n  stream {}: {}", s.index(), codec));
            }
            out
        }
        Err(e) => format!("{path}: {e}"),
    }
}

fn main() {
    ffmpeg_next::init().expect("FFmpeg failed to initialise");
    let ver = ffmpeg_next::format::version();
    let mut info = format!(
        "FFmpeg libavformat {}.{}.{}",
        ver >> 16,
        (ver >> 8) & 0xff,
        ver & 0xff
    );
    if let Some(path) = std::env::args().nth(1) {
        info.push_str("\n\n");
        info.push_str(&describe(&path));
    }
    println!("{info}");

    let backend = QObjectBox::new(Backend { info: info.into(), ..Default::default() });
    let mut engine = QmlEngine::new();
    engine.set_object_property("backend".into(), backend.pinned());
    engine.load_data(include_str!("../qml/main.qml").into());
    engine.exec();
}
