//! The kernels at every precision are valid WGSL and translate for Vulkan
//! (SPIR-V) and DX12 (HLSL), as wgpu would on those backends. This checks
//! native f64 on machines whose GPU lacks it (Metal); running it needs an
//! adapter with `SHADER_F64`.

#![cfg(feature = "gpu")]

use cqam_engine::gpu::{Precision, kernels_source};
use naga::back::{hlsl, spv};
use naga::valid::{Capabilities, ValidationFlags, Validator};

fn module(precision: Precision) -> (naga::Module, naga::valid::ModuleInfo) {
    let source = kernels_source(precision);
    let module = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|e| panic!("{:?}: {}", precision, e.emit_to_string(&source)));
    let capabilities = match precision {
        Precision::F64 => Capabilities::FLOAT64,
        _ => Capabilities::empty(),
    };
    let info = Validator::new(ValidationFlags::all(), capabilities)
        .validate(&module)
        .unwrap_or_else(|e| panic!("{:?}: {}", precision, e.emit_to_string(&source)));
    (module, info)
}

#[test]
fn kernels_translate_at_every_precision() {
    for precision in [Precision::F32, Precision::Df64, Precision::F64] {
        let (module, info) = module(precision);
        assert_eq!(module.entry_points.len(), 22, "{:?}", precision);
        let words = spv::write_vec(&module, &info, &spv::Options::default(), None)
            .unwrap_or_else(|e| panic!("{:?}: SPIR-V: {}", precision, e));
        assert!(!words.is_empty());
        let mut hlsl_text = String::new();
        let options = hlsl::Options { shader_model: hlsl::ShaderModel::V6_0, ..Default::default() };
        hlsl::Writer::new(&mut hlsl_text, &options, &Default::default())
            .write(&module, &info, None)
            .unwrap_or_else(|e| panic!("{:?}: HLSL: {}", precision, e));
        assert!(hlsl_text.contains("RWByteAddressBuffer"), "{:?}", precision);
    }
}

/// Without the capability, the f64 kernels are refused: the native path
/// really uses f64.
#[test]
fn native_f64_needs_the_capability() {
    let source = kernels_source(Precision::F64);
    let module = naga::front::wgsl::parse_str(&source).unwrap();
    let refused = Validator::new(ValidationFlags::all(), Capabilities::empty()).validate(&module);
    assert!(refused.is_err());
}
