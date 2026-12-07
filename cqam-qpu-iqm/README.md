# CQAM on IQM Radiance

This crate submits CQAM native circuits to an IQM Radiance quantum computer through the IQM Server circuit job API. It discovers the computer's currently calibrated qubit names and CZ connections before execution. CQAM's `SX`, `X`, `RZ`, and `CX` gates are lowered to IQM `PRX` and `CZ`; `RZ` is tracked as a virtual frame.

The implementation uses the IQM OS 4.6 `api/v1` routes documented by the [IQM client](https://docs.iqm.tech/4.6/iqm-client/) and [published client source](https://github.com/iqm-finland/sdk/blob/main/src/4.6.3/iqm-client/src/iqm/iqm_server_client/iqm_server_client.py). IQM requires a server URL and, on a server with multiple quantum computers, a computer alias. Use the root server URL, an `http` or `https` origin without a path such as `/api/v1` or a computer name, and without a query or fragment.

```sh
export IQM_SERVER_URL=https://your-iqm-server.example
export IQM_TOKEN=your-bearer-token
cargo run -p cqam-run --features iqm -- program.cqam \
  --backend iqm --qpu-device your-computer-alias
```

`--iqm-server-url` and `--iqm-token` override the environment variables; an empty `IQM_TOKEN` counts as unset. If the server has one computer, `--qpu-device` may be omitted. On-premises servers without authentication can omit the token. A token is sent only over `https`, or over `http` to `localhost` or a loopback address such as `127.0.0.1` or `[::1]`; otherwise the backend refuses to start.

Each `qobserve` runs its circuit as adaptive jobs, as on every QPU backend: `--qpu-min-batch` shots first (100 by default), then batches sized for convergence, within the observation's `--qpu-shots` budget (4096 by default). A budget too small to converge, such as 1000 shots for an outcome split 50/50 (which needs about 3140), spends it all, and `cqam-run` notes that after its report.

Job status is polled every second, and each HTTP request times out after 120 seconds. `--qpu-timeout` sets the total time to wait for each job; the default is four hours.

For library use, call `IqmQpuBackend::connect(server_url, device_alias, token)`, then use the `QpuBackend` trait. `submit_job` returns a job ID for later `poll_results` calls. Results are mapped to CQAM classical bit indices through IQM measurement keys. CQAM's result format supports at most 64 classical bits.

Calibration quality metrics are not loaded; `calibration()` returns an explicit unavailable-data error, and estimated fidelity is unset (`0.0`) in execution metrics. Hardware execution requires access to a compatible IQM Server; the local tests use a mock HTTP server.
