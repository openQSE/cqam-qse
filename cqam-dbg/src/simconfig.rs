//! Simulation settings used by the debugger.
//!
//! This is `cqam-run`'s own [`SimConfig`], so one config file configures
//! both tools with the same keys and defaults. The debugger runs a program
//! once (and says so when `shots` is set): `shots` only chooses the
//! automatic noise method, as it does in cqam-run. QPU settings are ignored, as are `engine` and `precision`: the
//! debugger always simulates on the CPU, in f64.

pub use cqam_run::simconfig::{
    DEFAULT_FIDELITY_THRESHOLD, DEFAULT_MAX_CYCLES, SimConfig, random_seed,
};

#[cfg(test)]
mod tests {
    use super::*;
    use cqam_sim::noise::NoiseMethod;

    #[test]
    fn reads_cqam_run_config_keys() {
        let cfg: SimConfig = toml::from_str(
            "noise_model = \"trapped-ion\"\nnoise_method = \"trajectory\"\nshots = 100\n",
        )
        .unwrap();
        assert_eq!(cfg.noise_profile(), Some("trapped-ion"));
        assert_eq!(cfg.requested_noise_method(), Ok(Some(NoiseMethod::Trajectory)));
        // Omitted keys get cqam-run's defaults, not "off".
        assert_eq!(cfg.fidelity_threshold, Some(DEFAULT_FIDELITY_THRESHOLD));
        assert_eq!(cfg.max_cycles_or_default(), DEFAULT_MAX_CYCLES);
    }

    #[test]
    fn none_and_auto_mean_unset() {
        let cfg = SimConfig {
            noise_model: Some("none".into()),
            noise_method: Some("auto".into()),
            ..SimConfig::default()
        };
        assert_eq!(cfg.noise_profile(), None);
        assert_eq!(cfg.requested_noise_method(), Ok(None));
        let bad = SimConfig { noise_method: Some("exact".into()), ..SimConfig::default() };
        assert!(bad.requested_noise_method().is_err());
    }
}
