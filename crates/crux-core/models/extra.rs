// Built-in networks beyond the denoiser, included by `render/net.rs`.
// Each returns (ONNX bytes, JSON metadata, version tag for caches).

fn builtin_sharpen() -> Option<(&'static [u8], &'static str, &'static str)> {
    Some((include_bytes!("sharpen-4.onnx"), include_str!("sharpen-4.json"), "sharpen-4"))
}

fn builtin_starless() -> Option<(&'static [u8], &'static str, &'static str)> {
    Some((include_bytes!("starless-3.onnx"), include_str!("starless-3.json"), "starless-3"))
}
