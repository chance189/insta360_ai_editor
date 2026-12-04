//! Compiles the small C++ glue in src/ (cpp! blocks) against Qt, and the 360 view shader into
//! Qt's .qsb format with Qt's own shader compiler.
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let inc = std::env::var("DEP_QT_INCLUDE_PATH").expect("qttypes didn't find Qt (is QMAKE set?)");
    let mut cfg = cpp_build::Config::new();
    for f in std::env::var("DEP_QT_COMPILE_FLAGS").unwrap_or_default().split_terminator(';') {
        cfg.flag(f);
    }
    cfg.include(&inc);
    for m in ["QtCore", "QtGui", "QtQml", "QtQuick", "QtMultimedia"] {
        cfg.include(format!("{inc}/{m}"));
    }
    cfg.flag_if_supported("/std:c++17").flag_if_supported("/Zc:__cplusplus").flag_if_supported("/permissive-");
    cfg.build("src/main.rs");

    // shaders: Vulkan-style GLSL -> .qsb (SPIR-V + HLSL + GLSL + MSL), the format ShaderEffect loads
    let qmake = PathBuf::from(std::env::var("QMAKE").expect("QMAKE not set"));
    let qsb = qmake.parent().unwrap().join(if cfg!(windows) { "qsb.exe" } else { "qsb" });
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    for name in ["view.frag"] {
        let src = PathBuf::from("shaders").join(name);
        println!("cargo:rerun-if-changed={}", src.display());
        let st = Command::new(&qsb)
            .args(["--glsl", "100 es,120,150", "--hlsl", "50", "--msl", "12", "-o"])
            .arg(out.join(format!("{name}.qsb")))
            .arg(&src)
            .status()
            .expect("could not run qsb");
        assert!(st.success(), "qsb failed on {}", src.display());
    }
    println!("cargo:rerun-if-changed=src");
}
