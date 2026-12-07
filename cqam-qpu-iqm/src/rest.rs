use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use reqwest::blocking::Client;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::IqmError;
use crate::circuit::IqmCircuit;

#[derive(Clone)]
pub(crate) struct IqmRestClient {
    client: Client,
    base: String,
    token: Option<String>,
    timeout: Duration,
}

impl IqmRestClient {
    pub(crate) fn new(base: &str, token: Option<&str>) -> Result<Self, IqmError> {
        let url = reqwest::Url::parse(base)
            .map_err(|e| IqmError::Configuration(format!("invalid server URL: {e}")))?;
        if !matches!(url.scheme(), "http" | "https")
            || url.host_str().is_none()
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return Err(IqmError::Configuration("server URL must be an HTTP(S) origin".into()));
        }
        // An IPv6 host is written in brackets: "[::1]".
        let loopback = match url.host_str() {
            Some("localhost") => true,
            Some(host) => host
                .trim_start_matches('[')
                .trim_end_matches(']')
                .parse::<std::net::IpAddr>()
                .is_ok_and(|ip| ip.is_loopback()),
            None => false,
        };
        if url.scheme() == "http" && token.is_some() && !loopback {
            return Err(IqmError::Configuration(
                "bearer token requires HTTPS for a remote server".into(),
            ));
        }
        let client = Client::builder()
            .timeout(Duration::from_secs(120))
            .build()
            .map_err(|e| IqmError::Configuration(cqam_qpu::error_chain(&e)))?;
        Ok(Self {
            client,
            base: base.trim_end_matches('/').to_owned(),
            token: token.map(str::to_owned),
            timeout: Duration::from_secs(14_400),
        })
    }

    pub(crate) fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    fn request(&self, method: reqwest::Method, path: &str) -> reqwest::blocking::RequestBuilder {
        let request = self
            .client
            .request(method, format!("{}/api/v1/{path}", self.base))
            .header(reqwest::header::ACCEPT, "application/json");
        match &self.token {
            Some(token) => request.bearer_auth(token),
            None => request,
        }
    }

    fn json(&self, request: reqwest::blocking::RequestBuilder) -> Result<Value, IqmError> {
        let response = request.send().map_err(|e| IqmError::Api(cqam_qpu::error_chain(&e)))?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().unwrap_or_default();
            return Err(IqmError::Api(format!(
                "HTTP {status}: {}",
                body.chars().take(500).collect::<String>()
            )));
        }
        response.json().map_err(|e| {
            IqmError::Api(format!("invalid JSON response: {}", cqam_qpu::error_chain(&e)))
        })
    }

    pub(crate) fn device(&self, alias: Option<&str>) -> Result<String, IqmError> {
        let devices = self.json(self.request(reqwest::Method::GET, "quantum-computers"))?;
        let list = devices
            .get("quantum_computers")
            .and_then(Value::as_array)
            .ok_or_else(|| IqmError::Api("quantum-computers response has no list".into()))?;
        let names =
            list.iter().filter_map(|d| d.get("alias").and_then(Value::as_str)).collect::<Vec<_>>();
        match alias {
            Some(name) if names.contains(&name) => Ok(name.into()),
            Some(name) => Err(IqmError::Configuration(format!(
                "quantum computer '{name}' not found; available: {}",
                names.join(", ")
            ))),
            None if names.len() == 1 => Ok(names[0].into()),
            None => Err(IqmError::Configuration(format!(
                "specify a quantum computer alias; available: {}",
                names.join(", ")
            ))),
        }
    }

    pub(crate) fn architecture(&self, device: &str) -> Result<Value, IqmError> {
        self.json(self.request(
            reqwest::Method::GET,
            &format!("calibration-sets/{device}/default/dynamic-quantum-architecture"),
        ))
    }

    pub(crate) fn submit(
        &self,
        device: &str,
        circuit: &IqmCircuit,
        shots: u32,
    ) -> Result<String, IqmError> {
        let body = json!({"circuits": [circuit], "shots": shots});
        let response = self.json(
            self.request(reqwest::Method::POST, &format!("jobs/{device}/circuit"))
                .query(&[("use_timeslot", "false")])
                .json(&body),
        )?;
        response
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| IqmError::Api("job submission response has no id".into()))
    }

    pub(crate) fn status(&self, job_id: &str) -> Result<Value, IqmError> {
        validate_job_id(job_id)?;
        self.json(self.request(reqwest::Method::GET, &format!("jobs/{job_id}")))
    }

    pub(crate) fn counts(&self, job_id: &str) -> Result<BTreeMap<u64, u32>, IqmError> {
        validate_job_id(job_id)?;
        let value = self.json(self.request(
            reqwest::Method::GET,
            &format!("jobs/{job_id}/artifacts/measurement_counts"),
        ))?;
        let batch: Vec<IqmCounts> = serde_json::from_value(value)
            .map_err(|e| IqmError::InvalidResult(format!("invalid measurement counts: {e}")))?;
        if batch.len() != 1 {
            return Err(IqmError::InvalidResult(format!(
                "expected one circuit result, got {}",
                batch.len()
            )));
        }
        batch[0].to_cqam()
    }

    pub(crate) fn poll(&self, job_id: &str) -> Result<BTreeMap<u64, u32>, IqmError> {
        let start = Instant::now();
        loop {
            let job = self.status(job_id)?;
            match job.get("status").and_then(Value::as_str) {
                Some("completed") => return self.counts(job_id),
                Some("failed" | "cancelled" | "canceled") => {
                    return Err(IqmError::Api(format!(
                        "job {job_id} {}: {}",
                        job["status"], job["errors"]
                    )));
                }
                Some(_) => {}
                None => {
                    return Err(IqmError::Api(format!("job {job_id} response has no status")));
                }
            }
            if start.elapsed() >= self.timeout {
                return Err(IqmError::Timeout(format!(
                    "job {job_id} did not complete within {} seconds",
                    self.timeout.as_secs()
                )));
            }
            std::thread::sleep(
                Duration::from_secs(1).min(self.timeout.saturating_sub(start.elapsed())),
            );
        }
    }
}

fn validate_job_id(id: &str) -> Result<(), IqmError> {
    if id.is_empty() || !id.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-') {
        return Err(IqmError::Configuration("job id must be a UUID".into()));
    }
    Ok(())
}

#[derive(Deserialize)]
struct IqmCounts {
    measurement_keys: Vec<String>,
    counts: BTreeMap<String, u32>,
}

impl IqmCounts {
    fn to_cqam(&self) -> Result<BTreeMap<u64, u32>, IqmError> {
        let mut positions = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for key in &self.measurement_keys {
            let suffix = key
                .strip_prefix("cqam_m")
                .ok_or_else(|| IqmError::InvalidResult(format!("unknown measurement key {key}")))?;
            let (index, bit) = suffix
                .split_once("_c")
                .ok_or_else(|| IqmError::InvalidResult(format!("invalid measurement key {key}")))?;
            let index: u32 = index
                .parse()
                .map_err(|_| IqmError::InvalidResult(format!("invalid measurement key {key}")))?;
            let bit: u32 = bit
                .parse()
                .map_err(|_| IqmError::InvalidResult(format!("invalid measurement key {key}")))?;
            if bit >= 64 || !seen.insert(index) {
                return Err(IqmError::InvalidResult(format!(
                    "invalid or duplicate measurement key {key}"
                )));
            }
            positions.push((index, bit));
        }
        if positions.is_empty() {
            return Err(IqmError::InvalidResult("no measurement keys".into()));
        }
        let mut out = BTreeMap::new();
        for (bits, count) in &self.counts {
            if bits.len() != positions.len() {
                return Err(IqmError::InvalidResult(format!("bitstring {bits} has wrong width")));
            }
            let mut state = 0u64;
            let mut digits = bits
                .bytes()
                .zip(&positions)
                .map(|(digit, &(index, bit))| (index, bit, digit))
                .collect::<Vec<_>>();
            digits.sort_by_key(|(index, _, _)| *index);
            for (_, bit, digit) in digits {
                match digit {
                    b'1' => state |= 1u64 << bit,
                    b'0' => state &= !(1u64 << bit),
                    _ => {
                        return Err(IqmError::InvalidResult(format!(
                            "non-binary bitstring {bits}"
                        )));
                    }
                }
            }
            let entry = out.entry(state).or_insert(0u32);
            *entry = entry
                .checked_add(*count)
                .ok_or_else(|| IqmError::InvalidResult("count overflow".into()))?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A request that fails says why: here, that nothing listens on the
    /// port, which reqwest's own message leaves out.
    #[test]
    fn a_failed_request_reports_its_cause() {
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let client = IqmRestClient::new(&format!("http://127.0.0.1:{port}"), None).unwrap();
        match client.device(None) {
            Err(IqmError::Api(message)) => {
                assert!(message.to_lowercase().contains("connect"), "{message}")
            }
            other => panic!("{:?}", other.map(|_| ())),
        }
    }

    /// A token may go over plain http only to this machine.
    #[test]
    fn a_token_over_http_needs_a_loopback_host() {
        for host in ["localhost", "127.0.0.1", "[::1]"] {
            let client = IqmRestClient::new(&format!("http://{host}:9000"), Some("token"));
            assert!(client.is_ok(), "{host}");
        }
        assert!(matches!(
            IqmRestClient::new("http://iqm.example", Some("token")),
            Err(IqmError::Configuration(_))
        ));
    }

    #[test]
    fn maps_measurement_keys_to_classical_bits() {
        let counts = IqmCounts {
            measurement_keys: vec!["cqam_m0_c3".into(), "cqam_m1_c0".into()],
            counts: BTreeMap::from([("10".into(), 7), ("01".into(), 2)]),
        };
        assert_eq!(counts.to_cqam().unwrap(), BTreeMap::from([(8, 7), (1, 2)]));
    }

    #[test]
    fn repeated_classical_bit_uses_last_measurement() {
        let counts = IqmCounts {
            measurement_keys: vec!["cqam_m1_c0".into(), "cqam_m0_c0".into()],
            counts: BTreeMap::from([("01".into(), 5), ("10".into(), 2)]),
        };
        assert_eq!(counts.to_cqam().unwrap(), BTreeMap::from([(0, 5), (1, 2)]));
    }
}
