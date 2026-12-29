//! Bundles the Telegram TinyASR runtime into the app when the build
//! provides it. The Windows workflow downloads the pinned English pack
//! and builds tinyasr.dll, then points BUADIVE_TINYASR_DIR at them.
//! Without that directory the app still builds; the pack is then fetched
//! once, automatically, on first voice use.
use std::path::PathBuf;

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let src = std::env::var("BUADIVE_TINYASR_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("assets/tinyasr"));
    for name in ["tinyasr.dll", "en-ru-uk.tzf.gz", "silero_vad.onnx.gz"] {
        let from = src.join(name);
        println!("cargo:rerun-if-changed={}", from.display());
        let bytes = std::fs::read(&from).unwrap_or_default();
        std::fs::write(out.join(name), bytes).unwrap();
    }
    println!("cargo:rerun-if-env-changed=BUADIVE_TINYASR_DIR");
}
