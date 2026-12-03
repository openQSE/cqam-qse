//! Noise profiles: building a [`NoiseModel`] from a name or a TOML file, and
//! choosing the [`NoiseMethod`] that simulates it.
//!
//! This is the single place front ends (`cqam-run`, `cqam-dbg`) turn a
//! user-supplied `--noise` / `--noise-method` into simulator settings, so they
//! accept the same profiles and pick the same methods.

use std::fs;
use std::sync::Arc;

use cqam_core::error::CqamError;

use super::{
    NeutralAtomNoise, NoiseMethod, NoiseModel, PhotonicNoise, SpinQubitNoise,
    SuperconductingNoise, TrappedIonNoise,
};

/// Names of the built-in noise profiles (one per hardware modality).
pub const BUILTIN_PROFILES: &[&str] =
    &["superconducting", "trapped-ion", "neutral-atom", "photonic", "spin"];

/// Largest register for which automatic selection picks the density-matrix
/// method. Above it the 4^n density matrix gets too large (13 qubits is
/// already 1 GiB per register) and trajectories are used instead.
pub const AUTO_DENSITY_MATRIX_MAX_QUBITS: u8 = 12;

/// Same limit when running many shots, where each shot pays the cost again.
pub const AUTO_DENSITY_MATRIX_MAX_QUBITS_SHOTS: u8 = 10;

impl NoiseMethod {
    /// Parse a method name: `density-matrix` (or `dm`), `trajectory` (or `traj`).
    pub fn parse(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "density-matrix" | "dm" => Some(Self::DensityMatrix),
            "trajectory" | "traj" => Some(Self::Trajectory),
            _ => None,
        }
    }

    /// Canonical name, as accepted by [`NoiseMethod::parse`].
    pub fn name(self) -> &'static str {
        match self {
            Self::DensityMatrix => "density-matrix",
            Self::Trajectory => "trajectory",
        }
    }

    /// The method used when none is requested: density matrix (exact) for
    /// small registers, trajectories (sampled) for large ones.
    pub fn auto_select(num_qubits: u8, shots: bool) -> Self {
        let limit = if shots {
            AUTO_DENSITY_MATRIX_MAX_QUBITS_SHOTS
        } else {
            AUTO_DENSITY_MATRIX_MAX_QUBITS
        };
        if num_qubits > limit { Self::Trajectory } else { Self::DensityMatrix }
    }
}

/// Bytes one density matrix of `num_qubits` qubits occupies (4^n complex
/// entries of 16 bytes). Saturates instead of overflowing.
pub fn density_matrix_bytes(num_qubits: u8) -> u64 {
    let entries = 1u64.checked_shl(2 * num_qubits as u32).unwrap_or(u64::MAX);
    entries.saturating_mul(16)
}

/// Whether `spec` names a profile file rather than a built-in profile.
pub fn is_profile_file(spec: &str) -> bool {
    spec.ends_with(".toml")
}

/// TOML envelope used to read the `modality` field before full deserialization.
#[derive(serde::Deserialize)]
struct NoiseTomlEnvelope {
    modality: String,
}

/// Build a noise model from a built-in profile name or a `.toml` file path.
///
/// A file's `modality` field selects the model; its other fields override
/// that model's defaults. A name selects a built-in profile with default
/// parameters (see [`BUILTIN_PROFILES`]).
pub fn build_noise_model(spec: &str) -> Result<Arc<dyn NoiseModel>, CqamError> {
    if is_profile_file(spec) {
        let content = fs::read_to_string(spec).map_err(|e| {
            CqamError::ConfigError(format!("Cannot read noise TOML '{}': {}", spec, e))
        })?;
        build_noise_model_from_toml(&content, spec)
    } else {
        match spec {
            "superconducting" => Ok(Arc::new(SuperconductingNoise::default())),
            "trapped-ion" => Ok(Arc::new(TrappedIonNoise::default())),
            "neutral-atom" => Ok(Arc::new(NeutralAtomNoise::default())),
            "photonic" => Ok(Arc::new(PhotonicNoise::default())),
            "spin" => Ok(Arc::new(SpinQubitNoise::default())),
            other => Err(CqamError::ConfigError(format!(
                "unknown noise model: '{}'. Valid: {}, or a .toml file",
                other,
                BUILTIN_PROFILES.join(", ")
            ))),
        }
    }
}

/// Build a noise model from the contents of a profile file. `origin` names
/// the file in error messages.
pub fn build_noise_model_from_toml(
    content: &str,
    origin: &str,
) -> Result<Arc<dyn NoiseModel>, CqamError> {
    let envelope: NoiseTomlEnvelope = toml::from_str(content).map_err(|e| {
        CqamError::ConfigError(format!("Failed to parse noise TOML '{}': {}", origin, e))
    })?;

    fn parse<T: serde::de::DeserializeOwned + NoiseModel + 'static>(
        content: &str,
        modality: &str,
    ) -> Result<Arc<dyn NoiseModel>, CqamError> {
        let model: T = toml::from_str(content).map_err(|e| {
            CqamError::ConfigError(format!("Failed to parse {} noise config: {}", modality, e))
        })?;
        Ok(Arc::new(model))
    }

    match envelope.modality.as_str() {
        "superconducting" => parse::<SuperconductingNoise>(content, "superconducting"),
        "trapped-ion" => parse::<TrappedIonNoise>(content, "trapped-ion"),
        "neutral-atom" => parse::<NeutralAtomNoise>(content, "neutral-atom"),
        "photonic" => parse::<PhotonicNoise>(content, "photonic"),
        "spin" => parse::<SpinQubitNoise>(content, "spin"),
        other => Err(CqamError::ConfigError(format!(
            "unknown modality '{}' in noise TOML '{}'. Valid: {}",
            other,
            origin,
            BUILTIN_PROFILES.join(", ")
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_profiles_all_build() {
        for name in BUILTIN_PROFILES {
            let model = build_noise_model(name).unwrap();
            assert_eq!(model.name(), *name);
        }
        assert!(build_noise_model("bogus").is_err());
    }

    #[test]
    fn toml_profile_overrides_defaults() {
        let model = build_noise_model_from_toml(
            "modality = \"superconducting\"\nsingle_gate_time = 1e-6\n",
            "inline",
        )
        .unwrap();
        assert_eq!(model.name(), "superconducting");
        assert_eq!(model.single_gate_time(), 1e-6);
        assert!(build_noise_model_from_toml("modality = \"x\"", "inline").is_err());
    }

    #[test]
    fn method_parse_and_auto_select() {
        assert_eq!(NoiseMethod::parse("DM"), Some(NoiseMethod::DensityMatrix));
        assert_eq!(NoiseMethod::parse("trajectory"), Some(NoiseMethod::Trajectory));
        assert_eq!(NoiseMethod::parse("exact"), None);
        assert_eq!(NoiseMethod::auto_select(12, false), NoiseMethod::DensityMatrix);
        assert_eq!(NoiseMethod::auto_select(13, false), NoiseMethod::Trajectory);
        assert_eq!(NoiseMethod::auto_select(11, true), NoiseMethod::Trajectory);
    }

    #[test]
    fn density_matrix_memory() {
        assert_eq!(density_matrix_bytes(1), 64);
        assert_eq!(density_matrix_bytes(13), 1 << 30);
        assert_eq!(density_matrix_bytes(40), u64::MAX);
    }
}
