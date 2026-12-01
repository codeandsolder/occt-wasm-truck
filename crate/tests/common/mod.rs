use occt_wasm::{
    OcctKernel,
    wasmtime::{Engine, Module},
};
use std::sync::OnceLock;

/// Compile once per test binary; each invocation has its own kernel store.
pub fn shared_module() -> Result<&'static Module, &'static str> {
    static MODULE: OnceLock<Result<Module, String>> = OnceLock::new();
    MODULE
        .get_or_init(|| {
            let engine =
                Engine::new(&OcctKernel::engine_config()).map_err(|error| error.to_string())?;
            OcctKernel::compile(&engine).map_err(|error| error.to_string())
        })
        .as_ref()
        .map_err(String::as_str)
}

pub fn kernel() -> Result<OcctKernel, Box<dyn std::error::Error>> {
    Ok(OcctKernel::from_module(shared_module()?)?)
}
