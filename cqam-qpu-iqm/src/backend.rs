use std::collections::BTreeMap;
use std::time::Duration;

use cqam_core::error::CqamError;
use cqam_core::native_ir::{self, NativeGateSet};
use cqam_qpu::adaptive::{self, Batch};
use cqam_qpu::traits::{
    CalibrationData, ConnectivityGraph, ConvergenceCriterion, QpuBackend, QpuMetrics, RawResults,
};
use serde_json::Value;

use crate::IqmError;
use crate::circuit::convert;
use crate::rest::IqmRestClient;

/// A CQAM backend for an IQM Radiance quantum computer.
///
/// `connect` discovers the currently calibrated qubits and CZ loci. This is
/// necessary because Radiance systems have distinct physical qubit labels and
/// calibration-dependent connectivity. The backend targets IQM Server's v1
/// circuit job API (IQM OS 4.6).
#[derive(Clone)]
pub struct IqmQpuBackend {
    device: String,
    qubits: Vec<String>,
    connectivity: ConnectivityGraph,
    rest: IqmRestClient,
}

impl IqmQpuBackend {
    /// Connect to an IQM Server. If `quantum_computer` is `None`, the server
    /// must advertise exactly one computer. Authentication is optional for
    /// on-premises servers that do not require a bearer token.
    pub fn connect(
        server_url: &str,
        quantum_computer: Option<&str>,
        token: Option<&str>,
    ) -> Result<Self, IqmError> {
        let rest = IqmRestClient::new(server_url, token)?;
        let device = rest.device(quantum_computer)?;
        let architecture = rest.architecture(&device)?;
        Self::from_architecture(device, rest, architecture)
    }

    fn from_architecture(
        device: String,
        rest: IqmRestClient,
        architecture: Value,
    ) -> Result<Self, IqmError> {
        let qubits = architecture
            .get("qubits")
            .and_then(Value::as_array)
            .ok_or_else(|| IqmError::Api("dynamic architecture has no qubits".into()))?
            .iter()
            .map(|q| {
                q.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| IqmError::Api("invalid qubit name".into()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        if qubits.is_empty() || qubits.len() > u32::MAX as usize {
            return Err(IqmError::Api("dynamic architecture has no usable qubits".into()));
        }
        let unique = qubits.iter().collect::<std::collections::HashSet<_>>();
        if unique.len() != qubits.len() {
            return Err(IqmError::Api("dynamic architecture has duplicate qubit names".into()));
        }
        let gates = architecture
            .get("gates")
            .and_then(Value::as_object)
            .ok_or_else(|| IqmError::Api("dynamic architecture has no gates".into()))?;
        for gate in ["prx", "measure"] {
            if !gates.contains_key(gate) {
                return Err(IqmError::Api(format!("calibration does not support {gate}")));
            }
        }
        let mut edges = Vec::new();
        if let Some(cz) = gates.get("cz") {
            let mut loci = Vec::new();
            if let Some(list) = cz.get("loci").and_then(Value::as_array) {
                loci.extend(list);
            }
            if let Some(implementations) = cz.get("implementations").and_then(Value::as_object) {
                for implementation in implementations.values() {
                    if let Some(list) = implementation.get("loci").and_then(Value::as_array) {
                        loci.extend(list);
                    }
                }
            }
            for locus in loci {
                let Some(pair) = locus.as_array() else {
                    continue;
                };
                if pair.len() != 2 {
                    continue;
                }
                let Some(a) = pair[0].as_str() else { continue };
                let Some(b) = pair[1].as_str() else { continue };
                let Some(ia) = qubits.iter().position(|q| q == a) else {
                    continue;
                };
                let Some(ib) = qubits.iter().position(|q| q == b) else {
                    continue;
                };
                if ia != ib {
                    edges.push((ia as u32, ib as u32));
                }
            }
        }
        if qubits.len() > 1 && edges.is_empty() {
            return Err(IqmError::Api("no calibrated qubit-qubit CZ loci found".into()));
        }
        let connectivity = ConnectivityGraph::from_edges(qubits.len() as u32, &edges);
        Ok(Self { device, qubits, connectivity, rest })
    }

    pub fn with_poll_timeout(mut self, seconds: u64) -> Self {
        self.rest = self.rest.with_timeout(Duration::from_secs(seconds));
        self
    }

    /// Submit a single circuit and return its IQM job ID for later polling.
    pub fn submit_job(&self, circuit: &native_ir::Circuit, shots: u32) -> Result<String, IqmError> {
        if shots == 0 {
            return Err(IqmError::InvalidCircuit("shots must be positive".into()));
        }
        let iqm_circuit = convert(circuit, &self.qubits, &self.connectivity)?;
        self.rest.submit(&self.device, &iqm_circuit, shots)
    }

    pub fn qubit_names(&self) -> &[String] {
        &self.qubits
    }
    pub fn device_name(&self) -> &str {
        &self.device
    }

    fn results(
        &self,
        counts: BTreeMap<u64, u32>,
        circuit: Option<&native_ir::Circuit>,
    ) -> Result<RawResults, IqmError> {
        let total_shots = counts
            .values()
            .try_fold(0u32, |sum, n| sum.checked_add(*n))
            .ok_or_else(|| IqmError::InvalidResult("shot count overflow".into()))?;
        if total_shots == 0 {
            return Err(IqmError::InvalidResult("completed job has no measurements".into()));
        }
        let metrics = QpuMetrics {
            shots_used: total_shots,
            circuit_depth: circuit.map_or(0, |c| c.depth),
            swap_count: circuit.map_or(0, |c| c.swap_count),
            physical_qubits_used: circuit.map_or(0, |c| c.num_physical_qubits),
            ..QpuMetrics::default()
        };
        Ok(RawResults { counts, total_shots, metrics })
    }
}

impl QpuBackend for IqmQpuBackend {
    fn gate_set(&self) -> &NativeGateSet {
        &NativeGateSet::Superconducting
    }
    fn connectivity(&self) -> &ConnectivityGraph {
        &self.connectivity
    }
    fn max_qubits(&self) -> u32 {
        self.qubits.len() as u32
    }

    fn compile(&self, circuit: &native_ir::Circuit) -> Result<(), CqamError> {
        convert(circuit, &self.qubits, &self.connectivity).map(|_| ()).map_err(Into::into)
    }

    fn submit(
        &mut self,
        circuit: &native_ir::Circuit,
        convergence: &ConvergenceCriterion,
        shot_budget: u32,
    ) -> Result<RawResults, CqamError> {
        if shot_budget == 0 {
            return Err(IqmError::InvalidCircuit("shot budget must be positive".into()).into());
        }
        let iqm_circuit = convert(circuit, &self.qubits, &self.connectivity)?;
        let run = adaptive::run(convergence, shot_budget, |shots| {
            let job_id = self.rest.submit(&self.device, &iqm_circuit, shots)?;
            let result = self.results(self.rest.poll(&job_id)?, None)?;
            Ok(Batch { counts: result.counts, shots: result.total_shots })
        })?;
        self.results(run.counts, Some(circuit))
            .map(|mut result| {
                result.total_shots = run.shots;
                result.metrics.shots_used = run.shots;
                result.metrics.batches = run.batches;
                result.metrics.converged = run.converged;
                result
            })
            .map_err(Into::into)
    }

    fn poll_results(&self, job_id: &str) -> Result<Option<RawResults>, CqamError> {
        let job = self.rest.status(job_id)?;
        match job.get("status").and_then(Value::as_str) {
            Some("completed") => {
                self.results(self.rest.counts(job_id)?, None).map(Some).map_err(Into::into)
            }
            Some("failed" | "cancelled" | "canceled") => {
                Err(IqmError::Api(format!("job {job_id} {}: {}", job["status"], job["errors"]))
                    .into())
            }
            Some(_) => Ok(None),
            None => Err(IqmError::Api(format!("job {job_id} response has no status")).into()),
        }
    }

    fn calibration(&self) -> Result<Box<dyn CalibrationData>, CqamError> {
        Err(CqamError::QpuCalibrationError {
            detail: "IQM quality metrics are not loaded by this backend".into(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cqam_core::native_ir::{
        ApplyGate1q, ApplyGate2q, NativeGate1, NativeGate2, Observe, Op, PhysicalQubit,
    };
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::time::{Duration, Instant};

    /// The two-qubit device the tests discover: QB1 and QB7, one CZ.
    fn discovery_routes() -> Vec<(String, String)> {
        let architecture = r#"{"qubits":["QB1","QB7"],"gates":{"prx":{},"measure":{},"cz":{"implementations":{"default":{"loci":[["QB1","QB7"]]}}}}}"#;
        vec![
            (
                "GET /api/v1/quantum-computers".to_string(),
                r#"{"quantum_computers":[{"alias":"radiance"}]}"#.to_string(),
            ),
            (
                "GET /api/v1/calibration-sets/radiance/default/dynamic-quantum-architecture"
                    .to_string(),
                architecture.to_string(),
            ),
        ]
    }

    /// The three requests of one job: submit, status, counts.
    fn job_routes(id: &str, counts: &str) -> Vec<(String, String)> {
        vec![
            (
                "POST /api/v1/jobs/radiance/circuit".to_string(),
                format!(r#"{{"id":"{id}","status":"waiting"}}"#),
            ),
            (format!("GET /api/v1/jobs/{id} "), format!(r#"{{"id":"{id}","status":"completed"}}"#)),
            (format!("GET /api/v1/jobs/{id}/artifacts/measurement_counts"), counts.to_string()),
        ]
    }

    /// Serve `routes` in order, one connection each, checking each
    /// request's line and bearer token. Joined, the server gives each
    /// request's JSON body (Null for none).
    fn serve(
        routes: Vec<(String, String)>,
    ) -> (std::net::SocketAddr, std::thread::JoinHandle<Vec<Value>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let mut payloads = Vec::new();
            for (route, body) in routes {
                // Building the HTTP client can take seconds (3.5 s on one
                // machine, 8 s with eight test processes at once), so the
                // wait is generous: it only bounds a client that never
                // connects.
                let deadline = Instant::now() + Duration::from_secs(60);
                let mut stream = loop {
                    match listener.accept() {
                        Ok((stream, _)) => break stream,
                        Err(e)
                            if e.kind() == std::io::ErrorKind::WouldBlock
                                && Instant::now() < deadline =>
                        {
                            std::thread::sleep(Duration::from_millis(5))
                        }
                        Err(e) => panic!("mock server accept failed: {e}"),
                    }
                };
                // On macOS the stream inherits the listener's nonblocking
                // mode, and a read before the request arrives fails with
                // WouldBlock; the timeout applies only to a blocking read.
                stream.set_nonblocking(false).unwrap();
                stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                assert!(line.starts_with(&route), "expected {route}, got {line}");
                let mut length = 0;
                let mut authorized = false;
                loop {
                    line.clear();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" {
                        break;
                    }
                    let lower = line.to_ascii_lowercase();
                    if let Some(value) = lower.strip_prefix("content-length:") {
                        length = value.trim().parse().unwrap();
                    }
                    if lower.starts_with("authorization: bearer test-token") {
                        authorized = true;
                    }
                }
                assert!(authorized, "bearer token missing");
                let mut payload = Value::Null;
                if length > 0 {
                    let mut bytes = vec![0; length];
                    reader.read_exact(&mut bytes).unwrap();
                    payload = serde_json::from_slice(&bytes).unwrap();
                }
                payloads.push(payload);
                write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body).unwrap();
            }
            payloads
        });
        (address, server)
    }

    /// A criterion no job could meet is refused before any job: the server
    /// serves discovery only.
    #[test]
    fn a_zero_minimum_batch_sends_no_job() {
        let (address, server) = serve(discovery_routes());
        let mut backend =
            IqmQpuBackend::connect(&format!("http://{address}"), None, Some("test-token")).unwrap();
        let mut circuit = native_ir::Circuit::new(1);
        circuit.ops.push(Op::Measure(Observe { qubit: PhysicalQubit(0), clbit: 0 }));
        let zero = ConvergenceCriterion { min_batch_size: 0, ..ConvergenceCriterion::default() };
        let err = backend.submit(&circuit, &zero, 100).unwrap_err().to_string();
        assert!(err.contains("min_batch_size must be at least 1"), "{err}");
        assert_eq!(server.join().unwrap().len(), 2);
    }

    /// After the first job the jobs follow the estimator: at 75/25 it
    /// wants thousands more shots, so the second job takes the 900 left.
    #[test]
    fn batches_follow_the_estimator() {
        let key = r#""measurement_keys":["cqam_m0_c0"]"#;
        let mut routes = discovery_routes();
        routes.extend(job_routes(
            "22222222-2222-2222-2222-222222222222",
            &format!(r#"[{{{key},"counts":{{"0":75,"1":25}}}}]"#),
        ));
        routes.extend(job_routes(
            "33333333-3333-3333-3333-333333333333",
            &format!(r#"[{{{key},"counts":{{"0":675,"1":225}}}}]"#),
        ));
        let (address, server) = serve(routes);

        let mut backend =
            IqmQpuBackend::connect(&format!("http://{address}"), None, Some("test-token")).unwrap();
        let mut circuit = native_ir::Circuit::new(1);
        circuit
            .ops
            .push(Op::Gate1q(ApplyGate1q { qubit: PhysicalQubit(0), gate: NativeGate1::Sx }));
        circuit.ops.push(Op::Measure(Observe { qubit: PhysicalQubit(0), clbit: 0 }));
        let raw = backend.submit(&circuit, &ConvergenceCriterion::default(), 1000).unwrap();
        assert_eq!(raw.counts, BTreeMap::from([(0, 750), (1, 250)]));
        assert_eq!(raw.total_shots, 1000);
        assert_eq!((raw.metrics.batches, raw.metrics.converged), (2, false));
        let payloads = server.join().unwrap();
        let shots: Vec<&Value> =
            payloads.iter().map(|p| &p["shots"]).filter(|s| !s.is_null()).collect();
        assert_eq!(shots, [100, 900]);
    }

    #[test]
    fn discovers_submits_and_decodes_counts() {
        let mut routes = discovery_routes();
        routes.extend(job_routes(
            "11111111-1111-1111-1111-111111111111",
            r#"[{"measurement_keys":["cqam_m0_c1","cqam_m1_c0"],"counts":{"00":1,"11":2}}]"#,
        ));
        let (address, server) = serve(routes);

        let mut backend =
            IqmQpuBackend::connect(&format!("http://{address}"), None, Some("test-token")).unwrap();
        assert_eq!(backend.qubit_names(), &["QB1", "QB7"]);
        assert!(backend.connectivity().are_connected(0, 1));
        let mut circuit = native_ir::Circuit::new(2);
        circuit
            .ops
            .push(Op::Gate1q(ApplyGate1q { qubit: PhysicalQubit(0), gate: NativeGate1::Sx }));
        circuit.ops.push(Op::Gate2q(ApplyGate2q {
            qubit_a: PhysicalQubit(0),
            qubit_b: PhysicalQubit(1),
            gate: NativeGate2::Cx,
        }));
        circuit.ops.push(Op::Measure(Observe { qubit: PhysicalQubit(0), clbit: 1 }));
        circuit.ops.push(Op::Measure(Observe { qubit: PhysicalQubit(1), clbit: 0 }));
        backend.compile(&circuit).unwrap();
        let raw = backend
            .submit(
                &circuit,
                &ConvergenceCriterion { min_batch_size: 3, ..ConvergenceCriterion::default() },
                3,
            )
            .unwrap();
        assert_eq!(raw.counts, BTreeMap::from([(0, 1), (3, 2)]));
        assert_eq!(raw.total_shots, 3);
        let payloads = server.join().unwrap();
        assert_eq!(payloads[2]["shots"], 3);
        assert_eq!(payloads[2]["circuits"][0]["instructions"][2]["name"], "cz");
    }
}
