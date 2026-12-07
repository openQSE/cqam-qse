//! Noise profiles: building a [`NoiseModel`] from a name or a TOML file, and
//! choosing the [`NoiseMethod`] that simulates it.
//!
//! This is the single place front ends (`cqam-run`, `cqam-dbg`) turn a
//! user-supplied `--noise` / `--noise-method` into simulator settings, so they
//! accept the same profiles and pick the same methods.

use std::collections::HashSet;
use std::fs;
use std::sync::{Arc, Mutex, OnceLock};

use cqam_core::error::CqamError;

use super::{
    NeutralAtomNoise, NoiseMethod, NoiseModel, PhotonicNoise, SpinQubitNoise, SuperconductingNoise,
    TrappedIonNoise,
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

/// Build a noise model from a built-in profile name or a `.toml` file path.
///
/// A file's `modality` field selects the model; its other fields override
/// that model's defaults, and a field the model does not have is an error. A name selects a built-in profile with default
/// parameters (see [`BUILTIN_PROFILES`]).
///
/// Prints a warning to stderr (once per process for each profile and
/// parameter set) when the profile sets parameters the simulator does not
/// model; see [`NoiseModel::unmodelled_parameters`].
pub fn build_noise_model(spec: &str) -> Result<Arc<dyn NoiseModel>, CqamError> {
    let model = build_noise_model_quietly(spec)?;
    if let Some(warning) = unmodelled_parameters_warning(model.as_ref())
        && first_time(&warning)
    {
        eprintln!("{}", warning);
    }
    Ok(model)
}

/// The warning for a model's unmodelled parameters, if it has any.
pub fn unmodelled_parameters_warning(model: &dyn NoiseModel) -> Option<String> {
    let names = model.unmodelled_parameters();
    if names.is_empty() {
        return None;
    }
    Some(format!(
        "warning: the {} noise profile sets {}, which the simulator does not model; \
         {} no effect",
        model.name(),
        names.join(", "),
        if names.len() == 1 { "it has" } else { "they have" }
    ))
}

/// True the first time `message` is passed in this process.
fn first_time(message: &str) -> bool {
    static SEEN: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    let mut seen = SEEN.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    seen.insert(message.to_string())
}

fn build_noise_model_quietly(spec: &str) -> Result<Arc<dyn NoiseModel>, CqamError> {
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
    let mut params: toml::Table = toml::from_str(content).map_err(|e| {
        CqamError::ConfigError(format!("Failed to parse noise TOML '{}': {}", origin, e))
    })?;
    // The modality picks the model; the rest are its parameters.
    let modality = match params.remove("modality") {
        Some(toml::Value::String(modality)) => modality,
        Some(_) => {
            return Err(CqamError::ConfigError(format!(
                "noise TOML '{}': `modality` must be a string",
                origin
            )));
        }
        None => {
            return Err(CqamError::ConfigError(format!(
                "noise TOML '{}' has no `modality` (one of: {})",
                origin,
                BUILTIN_PROFILES.join(", ")
            )));
        }
    };

    fn parse<T: serde::de::DeserializeOwned + NoiseModel + 'static>(
        params: toml::Table,
        modality: &str,
    ) -> Result<Arc<dyn NoiseModel>, CqamError> {
        let model: T = toml::Value::Table(params).try_into().map_err(|e| {
            CqamError::ConfigError(format!("Failed to parse {} noise config: {}", modality, e))
        })?;
        Ok(Arc::new(model))
    }

    match modality.as_str() {
        "superconducting" => parse::<SuperconductingNoise>(params, "superconducting"),
        "trapped-ion" => parse::<TrappedIonNoise>(params, "trapped-ion"),
        "neutral-atom" => parse::<NeutralAtomNoise>(params, "neutral-atom"),
        "photonic" => parse::<PhotonicNoise>(params, "photonic"),
        "spin" => parse::<SpinQubitNoise>(params, "spin"),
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
    fn a_misspelt_profile_key_is_an_error() {
        let err = |content: &str| {
            build_noise_model_from_toml(content, "inline").err().map(|e| e.to_string())
        };
        let typo = err("modality = \"superconducting\"\nsingle_gate_tim = 1e-6\n");
        assert!(typo.as_deref().is_some_and(|e| e.contains("unknown field `single_gate_tim`")));
        // Another modality's parameter is no parameter of this one.
        let other = err("modality = \"spin\"\nms_gate_error = 0.01\n");
        assert!(other.as_deref().is_some_and(|e| e.contains("unknown field `ms_gate_error`")));
        let missing = err("t1 = 1.0\n");
        assert!(missing.as_deref().is_some_and(|e| e.contains("modality")), "{:?}", missing);

        let examples = concat!(env!("CARGO_MANIFEST_DIR"), "/../examples/noise_profiles");
        for entry in fs::read_dir(examples).unwrap() {
            let path = entry.unwrap().path();
            let spec = path.to_str().unwrap();
            assert!(build_noise_model_quietly(spec).is_ok(), "{}", spec);
        }
    }

    #[test]
    fn unmodelled_parameters_are_reported() {
        let model = build_noise_model("superconducting").unwrap();
        assert_eq!(model.unmodelled_parameters(), ["crosstalk_zz", "leakage_rate"]);
        let warning = unmodelled_parameters_warning(model.as_ref()).unwrap();
        assert!(warning.contains("crosstalk_zz, leakage_rate"), "{}", warning);

        // Zero means "not set": nothing to warn about.
        let model = build_noise_model_from_toml(
            "modality = \"superconducting\"\ncrosstalk_zz = 0.0\nleakage_rate = 0.0\n",
            "inline",
        )
        .unwrap();
        assert!(unmodelled_parameters_warning(model.as_ref()).is_none());

        let model = build_noise_model("trapped-ion").unwrap();
        assert_eq!(model.unmodelled_parameters(), ["shuttle_heating", "crosstalk_ratio"]);
        let model = build_noise_model("spin").unwrap();
        assert_eq!(model.unmodelled_parameters(), ["crosstalk_fraction"]);
        for name in ["neutral-atom", "photonic"] {
            assert!(build_noise_model(name).unwrap().unmodelled_parameters().is_empty());
        }
    }

    #[test]
    fn warnings_are_printed_once() {
        assert!(first_time("test warning"));
        assert!(!first_time("test warning"));
        assert!(first_time("another test warning"));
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
