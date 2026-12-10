//! Qubit routing: places the program's qubits on the device's and inserts
//! SWAPs so that every two-qubit gate acts on coupled qubits.
//!
//! SABRE (Li, Ding and Xie, ASPLOS 2019). Ops run in dependency order from a
//! front layer, the ops whose predecessors on each of their wires have all
//! run. Ops that need no coupling run at once, as do two-qubit gates on
//! coupled qubits. When only uncoupled two-qubit gates are left in front,
//! one SWAP is inserted, on an edge touching their qubits: the one that most
//! lowers the mean distance of the front-layer gates plus half the mean
//! distance of the next two-qubit gates (the lookahead). If as many SWAPs as
//! the device has qubits pass with no gate run, the nearest front gate is
//! brought together along a shortest path instead, so routing always
//! finishes. (SABRE also scales the cost by a decay on recently swapped
//! qubits. On the six benchmarks in the tests it changed two SWAP counts,
//! 78 to 79 and 61 to 58, and the fallback was needed with or without it,
//! never, so it is left out.)
//!
//! The initial layout comes from routing the two-qubit gates forward and
//! backward, twice, each pass starting where the last ended, so the end of
//! a backward pass is a layout suited to the start of the circuit. The
//! program is then routed from that layout and from the identity, and the
//! routing with the lower cost is kept; a tie keeps the identity, which
//! keeps the circuit on the device's lowest-numbered qubits.
//!
//! Calibration data, when there is some, gives each edge a cost: the
//! log-infidelity of a two-qubit gate on it, -ln(1 - error), relative to the
//! mean over the device's edges (at least 0.1 of it; an edge without a
//! finite error rate costs the mean). Without calibration every edge costs
//! one. A routing's cost, its two-qubit gates' edges plus three times its
//! SWAPs', estimates the fidelity it loses, and decides between layouts.
//! Distances stay hop counts, since SWAPs dominate that loss: weighting
//! them by cost made routings take 21% to 53% more SWAPs and lose more. A
//! SWAP's edge instead adds `SWAP_EDGE_WEIGHT` (0.1) times its cost to the SWAP
//! choice, which also breaks ties toward reliable edges. With calibration,
//! the layout search also starts from the most reliable region of the
//! device: grown from its best edge along its best edges, and filled with
//! the program's qubits in breadth-first order of their interactions.
//! Readout and one-qubit errors are not used.

use std::collections::VecDeque;

use crate::error::MicroError;
use cqam_core::circuit_ir::{self, ApplyGate2q, Gate2q, Op, QWire};
use cqam_qpu::traits::{CalibrationData, ConnectivityGraph};

/// Result of the routing pass.
pub struct RoutingResult {
    /// Virtual -> physical qubit mapping at the start of the circuit.
    pub initial_layout: Vec<u32>,
    /// Final virtual -> physical qubit mapping.
    pub virtual_to_physical: Vec<u32>,
    /// Number of SWAP gates inserted.
    pub swaps_inserted: u32,
}

/// Two-qubit gates the lookahead looks at.
const EXTENDED_SET_SIZE: usize = 20;
/// Weight of the lookahead against the front layer.
const EXTENDED_SET_WEIGHT: f64 = 0.5;
/// Forward-and-backward passes that choose the initial layout.
const LAYOUT_ROUNDS: usize = 2;
/// With calibration, a SWAP's cost adds this times its edge's relative cost
/// (1 for an average edge). On random circuits on heavy-hex 27 with error
/// rates from 0.2% to 5%, the predicted loss over 12 circuits was 0.921 of
/// hop-count routing's with 0, 0.917 with 0.05, 0.892 with 0.1 and 0.888
/// with 0.2 (worse than hop-count routing on 3, 4, 1 and 2 circuits).
const SWAP_EDGE_WEIGHT: f64 = 0.1;

/// Where routing starts the program's qubits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InitialLayout {
    /// Virtual qubit i on physical qubit i.
    Identity,
    /// The cheapest of the identity and the layouts found by routing
    /// forward and backward (see the module documentation).
    #[default]
    Search,
}

/// Route a circuit onto a device connectivity graph, searching for its
/// initial layout.
///
/// When every pair of the program's qubits is coupled (all-to-all devices
/// and simulators) the program is returned unchanged. Otherwise see the
/// module documentation.
pub fn route(
    program: &circuit_ir::MicroProgram,
    connectivity: &ConnectivityGraph,
    calibration: Option<&dyn CalibrationData>,
) -> Result<(circuit_ir::MicroProgram, RoutingResult), MicroError> {
    route_from(program, connectivity, calibration, InitialLayout::Search)
}

/// [`route`], starting from the given kind of initial layout.
pub fn route_from(
    program: &circuit_ir::MicroProgram,
    connectivity: &ConnectivityGraph,
    calibration: Option<&dyn CalibrationData>,
    layout: InitialLayout,
) -> Result<(circuit_ir::MicroProgram, RoutingResult), MicroError> {
    route_with(program, Router::new(connectivity, calibration), layout)
}

/// [`route_from`] with a given router.
fn route_with(
    program: &circuit_ir::MicroProgram,
    router: Router<'_>,
    layout: InitialLayout,
) -> Result<(circuit_ir::MicroProgram, RoutingResult), MicroError> {
    let connectivity = router.graph;
    let n = program.num_wires as usize;
    let device = connectivity.num_qubits as usize;
    if n > device {
        return Err(MicroError::TooManyQubits {
            required: program.num_wires,
            available: connectivity.num_qubits,
        });
    }

    // No routing needed when every pair of the program's qubits is coupled
    // (the common case for simulators).
    if n <= 1 || all_pairs_connected(connectivity, n) {
        let identity: Vec<u32> = (0..n as u32).collect();
        let result = RoutingResult {
            initial_layout: identity.clone(),
            virtual_to_physical: identity,
            swaps_inserted: 0,
        };
        return Ok((program.clone(), result));
    }

    let dag = Dag::of_program(program)?;

    // The initial layout, from passes over the two-qubit gates alone.
    let mut starts = vec![Layout::identity(device)];
    if layout == InitialLayout::Search {
        let pairs: Vec<(usize, usize)> = dag.two_qubit.iter().flatten().copied().collect();
        let forward = Dag::of_pairs(pairs.iter().copied(), n);
        let backward = Dag::of_pairs(pairs.iter().rev().copied(), n);
        let mut seeds = vec![Layout::identity(device)];
        if router.calibrated {
            seeds.push(router.reliable_layout(&pairs, n));
        }
        for mut layout in seeds {
            for _ in 0..LAYOUT_ROUNDS {
                router.run(&forward, &mut layout)?;
                router.run(&backward, &mut layout)?;
            }
            starts.push(layout);
        }
    }

    let mut best: Option<(Layout, Vec<Event>, f64)> = None;
    for start in starts {
        let events = router.run(&dag, &mut start.clone())?;
        let cost = router.routing_cost(&dag, &start, &events);
        if best.as_ref().is_none_or(|(_, _, lowest)| cost < *lowest) {
            best = Some((start, events, cost));
        }
    }
    let (initial, events, _) = best.expect("the identity layout is always tried");
    let swaps = events.iter().filter(|e| matches!(e, Event::Swap(..))).count();

    // Replay the chosen routing.
    let mut layout = initial.clone();
    let mut out = circuit_ir::MicroProgram::new(program.num_wires);
    out.wire_map = program.wire_map.clone();
    // Highest physical qubit the circuit uses or leaves a program qubit on.
    let mut widest = initial.v2p[..n].iter().copied().max().unwrap_or(0);
    for event in events {
        match event {
            Event::Swap(p, q) => {
                widest = widest.max(p).max(q);
                out.push(Op::Gate2q(ApplyGate2q {
                    wire_a: QWire(p),
                    wire_b: QWire(q),
                    gate: Gate2q::Swap,
                }));
                layout.swap(p, q);
            }
            Event::Op(i) => {
                let op = map_op(&program.ops[i], &layout.v2p);
                widest = op_wires(&op).into_iter().fold(widest, u32::max);
                out.push(op);
            }
        }
    }
    widest = layout.v2p[..n].iter().copied().fold(widest, u32::max);
    out.num_wires = widest + 1;

    let result = RoutingResult {
        initial_layout: initial.v2p[..n].to_vec(),
        virtual_to_physical: layout.v2p[..n].to_vec(),
        swaps_inserted: swaps as u32,
    };
    Ok((out, result))
}

/// Check whether every pair of the physical qubits 0..n is directly coupled.
///
/// The program's virtual qubits start on physical qubits 0..n, so routing is
/// a no-op exactly when that set is a clique of the device graph. (Counting
/// all of the device's edges is not enough: a larger device can have more
/// than n(n-1)/2 edges without coupling these qubits to each other.)
fn all_pairs_connected(connectivity: &ConnectivityGraph, n: usize) -> bool {
    (0..n as u32).all(|a| ((a + 1)..n as u32).all(|b| connectivity.are_connected(a, b)))
}

/// A step of a routing: an op of the program, or a SWAP of two physical
/// qubits.
#[derive(Debug, Clone, Copy)]
enum Event {
    Op(usize),
    Swap(u32, u32),
}

/// Where each virtual qubit is, and which virtual qubit each physical one
/// holds. Covers every physical qubit: virtual qubits from the program's
/// width up are idle placeholders, which SWAPs may move.
#[derive(Debug, Clone)]
struct Layout {
    v2p: Vec<u32>,
    p2v: Vec<u32>,
}

impl Layout {
    fn identity(size: usize) -> Layout {
        let all: Vec<u32> = (0..size as u32).collect();
        Layout { v2p: all.clone(), p2v: all }
    }

    fn swap(&mut self, p: u32, q: u32) {
        let (a, b) = (self.p2v[p as usize], self.p2v[q as usize]);
        self.p2v.swap(p as usize, q as usize);
        self.v2p[a as usize] = q;
        self.v2p[b as usize] = p;
    }
}

/// The dependency graph of a program's ops: an op depends on the last
/// earlier op on each of its wires.
struct Dag {
    /// The two virtual qubits of each two-qubit gate; None for other ops.
    two_qubit: Vec<Option<(usize, usize)>>,
    successors: Vec<Vec<usize>>,
    /// The number of distinct ops each op depends on.
    predecessors: Vec<u32>,
}

impl Dag {
    fn new(ops: impl Iterator<Item = (Vec<usize>, Option<(usize, usize)>)>, width: usize) -> Dag {
        let mut dag =
            Dag { two_qubit: Vec::new(), successors: Vec::new(), predecessors: Vec::new() };
        let mut last: Vec<Option<usize>> = vec![None; width];
        for (i, (wires, pair)) in ops.enumerate() {
            dag.two_qubit.push(pair);
            dag.successors.push(Vec::new());
            let mut count = 0;
            for w in wires {
                if let Some(j) = last[w].replace(i)
                    && dag.successors[j].last() != Some(&i)
                {
                    dag.successors[j].push(i);
                    count += 1;
                }
            }
            dag.predecessors.push(count);
        }
        dag
    }

    fn of_program(program: &circuit_ir::MicroProgram) -> Result<Dag, MicroError> {
        let width = program.num_wires as usize;
        let ops = program
            .ops
            .iter()
            .map(|op| {
                match op {
                    Op::Kernel(_) => {
                        return Err(MicroError::RoutingFailed {
                            detail: "Kernel ops must be decomposed before routing".to_string(),
                        });
                    }
                    Op::CustomUnitary { .. } => {
                        return Err(MicroError::UnsupportedGate {
                            gate: "CustomUnitary in routing".to_string(),
                        });
                    }
                    _ => {}
                }
                let wires: Vec<usize> = op_wires(op).into_iter().map(|w| w as usize).collect();
                if let Some(&w) = wires.iter().find(|&&w| w >= width) {
                    return Err(MicroError::RoutingFailed {
                        detail: format!("wire {} outside the {}-wire program", w, width),
                    });
                }
                let pair = match op {
                    Op::Gate2q(g) => Some((g.wire_a.0 as usize, g.wire_b.0 as usize)),
                    _ => None,
                };
                Ok((wires, pair))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Dag::new(ops.into_iter(), width))
    }

    fn of_pairs(pairs: impl Iterator<Item = (usize, usize)>, width: usize) -> Dag {
        Dag::new(pairs.map(|(a, b)| (vec![a, b], Some((a, b)))), width)
    }
}

/// The wires an op acts on.
fn op_wires(op: &Op) -> Vec<u32> {
    match op {
        Op::Gate1q(g) => vec![g.wire.0],
        Op::Gate2q(g) => vec![g.wire_a.0, g.wire_b.0],
        Op::Measure(o) => o.wires.iter().map(|w| w.0).collect(),
        Op::Barrier(b) => b.wires.iter().map(|w| w.0).collect(),
        Op::Reset(r) => vec![r.wire.0],
        Op::MeasQubit { wire } => vec![wire.0],
        Op::Prep(p) => p.wires.iter().map(|w| w.0).collect(),
        Op::PrepProduct(p) => p.wires.iter().map(|w| w.0).collect(),
        Op::Kernel(k) => k.wires.iter().map(|w| w.0).collect(),
        Op::CustomUnitary { wires, .. } => wires.iter().map(|w| w.0).collect(),
        Op::GlobalPhase(_) => vec![],
        Op::Conditioned(c) => vec![c.control.0, c.target.0],
    }
}

/// `op` with each virtual wire replaced by its physical qubit.
fn map_op(op: &Op, v2p: &[u32]) -> Op {
    let at = |w: &QWire| QWire(v2p[w.0 as usize]);
    let all = |ws: &[QWire]| ws.iter().map(at).collect::<Vec<_>>();
    match op {
        Op::Gate1q(g) => {
            Op::Gate1q(circuit_ir::ApplyGate1q { wire: at(&g.wire), gate: g.gate.clone() })
        }
        Op::Gate2q(g) => Op::Gate2q(ApplyGate2q {
            wire_a: at(&g.wire_a),
            wire_b: at(&g.wire_b),
            gate: g.gate.clone(),
        }),
        Op::Measure(o) => Op::Measure(circuit_ir::Observe {
            wires: all(&o.wires),
            mode: o.mode,
            ctx0: o.ctx0,
            ctx1: o.ctx1,
        }),
        Op::Barrier(b) => Op::Barrier(circuit_ir::Barrier { wires: all(&b.wires) }),
        Op::Reset(r) => Op::Reset(circuit_ir::Reset { wire: at(&r.wire) }),
        Op::MeasQubit { wire } => Op::MeasQubit { wire: at(wire) },
        Op::Prep(p) => Op::Prep(circuit_ir::Prepare { wires: all(&p.wires), dist: p.dist }),
        Op::PrepProduct(p) => Op::PrepProduct(circuit_ir::PrepProduct {
            wires: all(&p.wires),
            amplitudes: p.amplitudes.clone(),
        }),
        Op::GlobalPhase(phi) => Op::GlobalPhase(*phi),
        Op::Conditioned(c) => Op::Conditioned(circuit_ir::Conditioned {
            control: at(&c.control),
            nth: c.nth,
            target: at(&c.target),
            gate: c.gate.clone(),
        }),
        Op::Kernel(_) | Op::CustomUnitary { .. } => {
            unreachable!("Dag::of_program refuses kernels and custom unitaries")
        }
    }
}

/// A device's coupling graph with the cost of a gate on each edge and the
/// distance between every two qubits.
struct Router<'a> {
    graph: &'a ConnectivityGraph,
    size: usize,
    /// SWAPs with no gate run before the shortest-path fallback.
    patience: usize,
    /// Whether `weight` comes from calibration data.
    calibrated: bool,
    /// The cost of a two-qubit gate on the edge p-q at `p * size + q`
    /// (see the module documentation); infinite where there is no edge.
    weight: Vec<f64>,
    /// Hops between physical qubits p and q at `p * size + q`; infinite
    /// between components.
    distance: Vec<f64>,
}

impl<'a> Router<'a> {
    fn new(graph: &'a ConnectivityGraph, calibration: Option<&dyn CalibrationData>) -> Router<'a> {
        let size = graph.num_qubits as usize;
        let edges: Vec<(u32, u32)> =
            graph.edges().iter().copied().filter(|&(a, b)| a != b && (b as usize) < size).collect();
        // Log-infidelity of a two-qubit gate on each edge, where known.
        // The compiler's cache key holds what is read here
        // (`cache::calibration_bits`): a new read from calibration goes
        // there too.
        let losses: Vec<Option<f64>> = edges
            .iter()
            .map(|&(a, b)| {
                let error = calibration?.two_gate_error(a, b);
                error.is_finite().then(|| -(1.0 - error.clamp(0.0, 0.999)).ln())
            })
            .collect();
        let known: Vec<f64> = losses.iter().flatten().copied().collect();
        let mean = known.iter().sum::<f64>() / known.len().max(1) as f64;
        let calibrated = mean > 0.0;
        let mut weight = vec![f64::INFINITY; size * size];
        for (&(a, b), loss) in edges.iter().zip(&losses) {
            let w = match loss {
                Some(loss) if calibrated => (loss / mean).max(0.1),
                _ => 1.0,
            };
            weight[a as usize * size + b as usize] = w;
            weight[b as usize * size + a as usize] = w;
        }

        let mut distance = vec![f64::INFINITY; size * size];
        let mut queue = VecDeque::new();
        for source in 0..size {
            let row = &mut distance[source * size..(source + 1) * size];
            row[source] = 0.0;
            queue.push_back(source);
            while let Some(p) = queue.pop_front() {
                for &q in graph.neighbors(p as u32) {
                    let q = q as usize;
                    if q < size && row[q].is_infinite() {
                        row[q] = row[p] + 1.0;
                        queue.push_back(q);
                    }
                }
            }
        }
        Router { graph, size, patience: size, calibrated, weight, distance }
    }

    fn distance(&self, p: u32, q: u32) -> f64 {
        self.distance[p as usize * self.size + q as usize]
    }

    fn weight(&self, p: u32, q: u32) -> f64 {
        self.weight[p as usize * self.size + q as usize]
    }

    /// The cost of a routing from `start`: each two-qubit gate's edge, and
    /// three times each SWAP's.
    fn routing_cost(&self, dag: &Dag, start: &Layout, events: &[Event]) -> f64 {
        let mut layout = start.clone();
        let mut cost = 0.0;
        for &event in events {
            match event {
                Event::Swap(p, q) => {
                    cost += 3.0 * self.weight(p, q);
                    layout.swap(p, q);
                }
                Event::Op(i) => {
                    if let Some((a, b)) = dag.two_qubit[i] {
                        cost += self.weight(layout.v2p[a], layout.v2p[b]);
                    }
                }
            }
        }
        cost
    }

    /// A layout on the most reliable region of the device: grown from its
    /// cheapest edge, one qubit at a time, along the cheapest edge leaving
    /// it, and holding the program's `n` qubits in breadth-first order of
    /// their interactions `pairs`, starting from the busiest.
    fn reliable_layout(&self, pairs: &[(usize, usize)], n: usize) -> Layout {
        let cheapest = |from: &[u32], taken: &[bool]| {
            from.iter()
                .flat_map(|&p| self.neighbors(p).map(move |q| (p, q)))
                .filter(|&(_, q)| !taken[q as usize])
                .min_by(|&(a, b), &(c, d)| self.weight(a, b).total_cmp(&self.weight(c, d)))
        };
        let mut taken = vec![false; self.size];
        let all: Vec<u32> = (0..self.size as u32).collect();
        let mut region = Vec::new();
        if let Some((p, q)) = cheapest(&all, &taken) {
            region.extend([p, q]);
            taken[p as usize] = true;
            taken[q as usize] = true;
        }
        while region.len() < n {
            let Some((_, q)) = cheapest(&region, &taken) else { break };
            region.push(q);
            taken[q as usize] = true;
        }
        // The rest of the device, for a disconnected region and the
        // placeholders.
        region.extend(all.iter().copied().filter(|&p| !taken[p as usize]));

        let mut partners = vec![Vec::new(); n];
        for &(a, b) in pairs {
            partners[a].push(b);
            partners[b].push(a);
        }
        let mut order = Vec::with_capacity(self.size);
        let mut placed = vec![false; n];
        let mut by_activity: Vec<usize> = (0..n).collect();
        by_activity.sort_by_key(|&v| std::cmp::Reverse(partners[v].len()));
        for root in by_activity {
            if placed[root] {
                continue;
            }
            placed[root] = true;
            let mut queue = VecDeque::from([root]);
            while let Some(v) = queue.pop_front() {
                order.push(v as u32);
                for &u in &partners[v] {
                    if !placed[u] {
                        placed[u] = true;
                        queue.push_back(u);
                    }
                }
            }
        }
        order.extend(n as u32..self.size as u32);

        let mut layout = Layout { v2p: vec![0; self.size], p2v: vec![0; self.size] };
        for (&v, &p) in order.iter().zip(&region) {
            layout.v2p[v as usize] = p;
            layout.p2v[p as usize] = v;
        }
        layout
    }

    fn neighbors(&self, p: u32) -> impl Iterator<Item = u32> + '_ {
        self.graph.neighbors(p).iter().copied().filter(|&q| (q as usize) < self.size)
    }

    /// Route `dag` from `layout`, leaving `layout` where the routing ends.
    fn run(&self, dag: &Dag, layout: &mut Layout) -> Result<Vec<Event>, MicroError> {
        let count = dag.predecessors.len();
        let mut remaining = dag.predecessors.clone();
        let mut front: Vec<usize> = (0..count).filter(|&i| remaining[i] == 0).collect();
        let mut events = Vec::with_capacity(count);
        // SWAPs since a gate last ran.
        let mut stalled = 0;
        // Marks for the lookahead's walk, one stamp per walk.
        let (mut seen, mut stamp) = (vec![0u32; count], 0u32);
        while !front.is_empty() {
            // Run every op that can run, and whatever that frees.
            let mut ran = false;
            let mut i = 0;
            while i < front.len() {
                let g = front[i];
                let ready = match dag.two_qubit[g] {
                    Some((a, b)) => self.graph.are_connected(layout.v2p[a], layout.v2p[b]),
                    None => true,
                };
                if !ready {
                    i += 1;
                    continue;
                }
                front.swap_remove(i);
                events.push(Event::Op(g));
                for &s in &dag.successors[g] {
                    remaining[s] -= 1;
                    if remaining[s] == 0 {
                        front.push(s);
                    }
                }
                ran = true;
            }
            if front.is_empty() {
                break;
            }
            if ran {
                stalled = 0;
            }

            let gate_distance = |g: usize, layout: &Layout| {
                let (a, b) = dag.two_qubit[g].expect("only two-qubit gates wait");
                self.distance(layout.v2p[a], layout.v2p[b])
            };
            if stalled >= self.patience {
                // Bring the nearest front gate together along a shortest path.
                let g = *front
                    .iter()
                    .min_by(|&&x, &&y| {
                        gate_distance(x, layout).total_cmp(&gate_distance(y, layout))
                    })
                    .expect("the front is not empty");
                let (a, b) = dag.two_qubit[g].expect("only two-qubit gates wait");
                let path = self.graph.shortest_path(layout.v2p[a], layout.v2p[b]);
                if path.len() < 2 {
                    return Err(no_path(layout.v2p[a], layout.v2p[b]));
                }
                for step in path[..path.len() - 1].windows(2) {
                    layout.swap(step[0], step[1]);
                    events.push(Event::Swap(step[0], step[1]));
                }
                stalled = 0;
                continue;
            }

            stamp += 1;
            let extended = lookahead(dag, &front, &mut seen, stamp);
            let mut candidates: Vec<(u32, u32)> = front
                .iter()
                .flat_map(|&g| {
                    let (a, b) = dag.two_qubit[g].expect("only two-qubit gates wait");
                    [layout.v2p[a], layout.v2p[b]]
                })
                .flat_map(|p| self.neighbors(p).map(move |q| (p.min(q), p.max(q))))
                .collect();
            candidates.sort_unstable();
            candidates.dedup();
            let mut best: Option<((u32, u32), f64)> = None;
            for &(p, q) in &candidates {
                let mut cost = self.cost(dag, &front, &extended, layout, p, q);
                if self.calibrated {
                    cost += SWAP_EDGE_WEIGHT * self.weight(p, q);
                }
                if best.is_none_or(|(_, lowest)| cost < lowest) {
                    best = Some(((p, q), cost));
                }
            }
            let Some(((p, q), _)) = best else {
                let (a, b) = dag.two_qubit[front[0]].expect("only two-qubit gates wait");
                return Err(no_path(layout.v2p[a], layout.v2p[b]));
            };
            layout.swap(p, q);
            events.push(Event::Swap(p, q));
            stalled += 1;
        }
        Ok(events)
    }

    /// The SABRE cost of swapping physical qubits p and q: the mean distance
    /// of the front-layer gates, plus the weighted mean of the lookahead's,
    /// after the swap.
    fn cost(
        &self,
        dag: &Dag,
        front: &[usize],
        extended: &[usize],
        layout: &Layout,
        p: u32,
        q: u32,
    ) -> f64 {
        let at = |v: usize| match layout.v2p[v] {
            x if x == p => q,
            x if x == q => p,
            x => x,
        };
        let mean = |gates: &[usize]| {
            let total: f64 = gates
                .iter()
                .map(|&g| {
                    let (a, b) = dag.two_qubit[g].expect("only two-qubit gates are weighed");
                    self.distance(at(a), at(b))
                })
                .sum();
            total / gates.len() as f64
        };
        let mut cost = mean(front);
        if !extended.is_empty() {
            cost += EXTENDED_SET_WEIGHT * mean(extended);
        }
        cost
    }
}

/// The first two-qubit gates after the front layer, in breadth-first order
/// of the dependency graph, up to [`EXTENDED_SET_SIZE`]. `seen` marks the
/// ops this walk (`stamp`) has visited.
fn lookahead(dag: &Dag, front: &[usize], seen: &mut [u32], stamp: u32) -> Vec<usize> {
    let mut extended = Vec::new();
    let mut queue: VecDeque<usize> =
        front.iter().flat_map(|&g| dag.successors[g].iter().copied()).collect();
    let mut visited = 0;
    while let Some(g) = queue.pop_front() {
        if seen[g] == stamp {
            continue;
        }
        seen[g] = stamp;
        if dag.two_qubit[g].is_some() {
            extended.push(g);
            if extended.len() == EXTENDED_SET_SIZE {
                break;
            }
        }
        // Long runs of one-qubit ops would otherwise make the walk costly.
        visited += 1;
        if visited == 10 * EXTENDED_SET_SIZE {
            break;
        }
        queue.extend(dag.successors[g].iter().copied());
    }
    extended
}

fn no_path(p: u32, q: u32) -> MicroError {
    MicroError::RoutingFailed { detail: format!("no path between physical qubits {} and {}", p, q) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decompose::tests::apply_ops_to_sv;
    use cqam_core::circuit_ir::{
        ApplyGate1q, ApplyGate2q, Gate1q, Gate2q, MicroProgram, Op, Param, QWire,
    };
    use cqam_core::complex::C64;

    #[test]
    fn test_route_all_to_all_no_swaps() {
        let mut mp = MicroProgram::new(3);
        mp.push(Op::Gate2q(ApplyGate2q { wire_a: QWire(0), wire_b: QWire(2), gate: Gate2q::Cx }));
        let conn = ConnectivityGraph::all_to_all(3);
        let (routed, result) = route(&mp, &conn, None).unwrap();
        assert_eq!(result.swaps_inserted, 0);
        assert_eq!(routed.ops.len(), 1);
    }

    #[test]
    fn test_route_linear_adjacent_cx() {
        let mut mp = MicroProgram::new(3);
        mp.push(Op::Gate2q(ApplyGate2q { wire_a: QWire(0), wire_b: QWire(1), gate: Gate2q::Cx }));
        let conn = ConnectivityGraph::linear(3);
        let (_, result) = route(&mp, &conn, None).unwrap();
        assert_eq!(result.swaps_inserted, 0);
    }

    /// CX gates between the given pairs, each after an H on its control.
    fn cx_program(n: u32, pairs: &[(u32, u32)]) -> MicroProgram {
        let mut mp = MicroProgram::new(n);
        for &(a, b) in pairs {
            mp.push(Op::Gate1q(ApplyGate1q { wire: QWire(a), gate: Gate1q::H }));
            mp.push(Op::Gate2q(ApplyGate2q {
                wire_a: QWire(a),
                wire_b: QWire(b),
                gate: Gate2q::Cx,
            }));
        }
        mp
    }

    /// A triangle of interactions does not fit on a line: whatever the
    /// layout, one pair is apart, so routing must insert a SWAP.
    #[test]
    fn test_route_linear_triangle_needs_a_swap() {
        let mp = cx_program(3, &[(0, 1), (1, 2), (0, 2)]);
        let conn = ConnectivityGraph::linear(3);
        let (routed, result) = route(&mp, &conn, None).unwrap();
        assert!(result.swaps_inserted >= 1);
        assert_equivalent(&mp, &routed, &result, &conn);
    }

    /// One distant gate needs no SWAP: the initial layout puts its qubits
    /// side by side.
    #[test]
    fn test_route_linear_distant_cx_is_placed_adjacent() {
        let mp = cx_program(3, &[(0, 2)]);
        let conn = ConnectivityGraph::linear(3);
        let (routed, result) = route(&mp, &conn, None).unwrap();
        assert_eq!(result.swaps_inserted, 0);
        assert_equivalent(&mp, &routed, &result, &conn);
    }

    #[test]
    fn test_route_preserves_single_qubit_gates() {
        let mut mp = MicroProgram::new(3);
        mp.push(Op::Gate1q(ApplyGate1q { wire: QWire(0), gate: Gate1q::H }));
        mp.push(Op::Gate1q(ApplyGate1q { wire: QWire(2), gate: Gate1q::X }));
        let conn = ConnectivityGraph::linear(3);
        let (routed, result) = route(&mp, &conn, None).unwrap();
        assert_eq!(result.swaps_inserted, 0);
        assert_eq!(routed.ops.len(), 2);
    }

    #[test]
    fn test_route_empty_program() {
        let mp = MicroProgram::new(3);
        let conn = ConnectivityGraph::linear(3);
        let (routed, result) = route(&mp, &conn, None).unwrap();
        assert_eq!(result.swaps_inserted, 0);
        assert!(routed.ops.is_empty());
    }

    #[test]
    fn test_route_no_two_qubit_gates() {
        let mut mp = MicroProgram::new(3);
        mp.push(Op::Gate1q(ApplyGate1q { wire: QWire(0), gate: Gate1q::H }));
        let conn = ConnectivityGraph::linear(3);
        let (_, result) = route(&mp, &conn, None).unwrap();
        assert_eq!(result.swaps_inserted, 0);
    }

    #[test]
    fn test_route_multiple_distant_cx() {
        let mp = cx_program(4, &[(0, 3), (1, 3)]);
        let conn = ConnectivityGraph::linear(4);
        let (routed, result) = route(&mp, &conn, None).unwrap();
        assert_equivalent(&mp, &routed, &result, &conn);
    }

    /// The routed circuit computes what the program does. Every
    /// two-qubit gate acts on coupled qubits, every op stays inside the
    /// routed width, and for every basis input of the program's n qubits,
    /// placed on the device by the initial layout (other device qubits in
    /// |0>), the output read through the final layout equals the program's
    /// output, amplitude by amplitude.
    fn assert_equivalent(
        program: &MicroProgram,
        routed: &MicroProgram,
        result: &RoutingResult,
        conn: &ConnectivityGraph,
    ) {
        assert_all_2q_gates_coupled(routed, conn);
        let (n, d) = (program.num_wires as usize, routed.num_wires as usize);
        assert!(routed.ops.iter().flat_map(op_wires).all(|w| (w as usize) < d));
        // Big-endian: wire w is bit width-1-w of a basis index.
        let place = |x: usize, layout: &[u32]| {
            (0..n)
                .filter(|v| x >> (n - 1 - v) & 1 == 1)
                .fold(0, |acc, v| acc | 1 << (d - 1 - layout[v] as usize))
        };
        for x in 0..1usize << n {
            let mut input = vec![C64::ZERO; 1 << n];
            input[x] = C64::ONE;
            let want = apply_ops_to_sv(&input, &program.ops, n as u8);
            let mut on_device = vec![C64::ZERO; 1 << d];
            on_device[place(x, &result.initial_layout)] = C64::ONE;
            let got = apply_ops_to_sv(&on_device, &routed.ops, d as u8);
            let mut expected = vec![C64::ZERO; 1 << d];
            for (y, &amp) in want.iter().enumerate() {
                expected[place(y, &result.virtual_to_physical)] = amp;
            }
            for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
                assert!((*g - *e).norm() < 1e-10, "input {x}: amplitude {i} is {g:?}, not {e:?}");
            }
        }
    }

    /// Seeded pseudo-random circuits of H, T, Rz, CX and CZ.
    fn random_program(n: u32, gates: usize, seed: u64) -> MicroProgram {
        let mut s = seed;
        let mut next = |m: u64| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 33) % m
        };
        let mut mp = MicroProgram::new(n);
        for _ in 0..gates {
            let a = next(n as u64) as u32;
            let b = (a + 1 + next(n as u64 - 1) as u32) % n;
            let op = match next(5) {
                0 => Op::Gate1q(ApplyGate1q { wire: QWire(a), gate: Gate1q::H }),
                1 => Op::Gate1q(ApplyGate1q { wire: QWire(a), gate: Gate1q::T }),
                2 => Op::Gate1q(ApplyGate1q {
                    wire: QWire(a),
                    gate: Gate1q::Rz(Param::Resolved(next(1000) as f64 / 100.0)),
                }),
                3 => {
                    Op::Gate2q(ApplyGate2q { wire_a: QWire(a), wire_b: QWire(b), gate: Gate2q::Cx })
                }
                _ => {
                    Op::Gate2q(ApplyGate2q { wire_a: QWire(a), wire_b: QWire(b), gate: Gate2q::Cz })
                }
            };
            mp.push(op);
        }
        mp
    }

    /// Random circuits route to equivalent circuits on a line, a ring, a
    /// T, a grid, and a ring larger than the program.
    #[test]
    fn test_routed_random_circuits_are_equivalent() {
        let grid: Vec<(u32, u32)> = vec![(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)];
        let ring6: Vec<(u32, u32)> = (0..6).map(|q| (q, (q + 1) % 6)).collect();
        let cases = [
            (5, ConnectivityGraph::linear(5)),
            (5, ConnectivityGraph::from_edges(5, &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)])),
            (5, ConnectivityGraph::from_edges(5, &[(0, 1), (1, 2), (1, 3), (3, 4)])),
            (6, ConnectivityGraph::from_edges(6, &grid)),
            (4, ConnectivityGraph::from_edges(6, &ring6)),
        ];
        for (seed, (n, conn)) in cases.into_iter().enumerate() {
            let mp = random_program(n, 60, seed as u64 + 1);
            let (routed, result) = route(&mp, &conn, None).unwrap();
            assert_equivalent(&mp, &routed, &result, &conn);
            assert_same_ops_per_wire(&mp, &routed, &result);
        }
    }

    /// Every op of the program, in the same order on each of its wires: the
    /// routed ops, without the inserted SWAPs (`program` has none) and with
    /// each wire read back through the layout at that point, give each
    /// wire's ops in the program's order. A global phase has no wire and
    /// must appear as often.
    fn assert_same_ops_per_wire(
        program: &MicroProgram,
        routed: &MicroProgram,
        result: &RoutingResult,
    ) {
        let mut p2v = vec![u32::MAX; routed.num_wires as usize];
        for (v, &p) in result.initial_layout.iter().enumerate() {
            p2v[p as usize] = v as u32;
        }
        let mut unrouted = Vec::new();
        for op in &routed.ops {
            match op {
                Op::Gate2q(g) if matches!(g.gate, Gate2q::Swap) => {
                    p2v.swap(g.wire_a.0 as usize, g.wire_b.0 as usize)
                }
                _ => unrouted.push(map_op(op, &p2v)),
            }
        }
        let on = |ops: &[Op], w: u32| -> Vec<String> {
            ops.iter()
                .filter(|op| op_wires(op).contains(&w))
                .map(|op| format!("{:?}", op))
                .collect()
        };
        for w in 0..program.num_wires {
            assert_eq!(on(&unrouted, w), on(&program.ops, w), "wire {}", w);
        }
        let phases = |ops: &[Op]| ops.iter().filter(|op| matches!(op, Op::GlobalPhase(_))).count();
        assert_eq!(phases(&unrouted), phases(&program.ops));
        assert_eq!(unrouted.len(), program.ops.len());
    }

    /// The shortest-path fallback alone (no patience: it brings every
    /// blocked gate together) also routes correctly.
    #[test]
    fn test_shortest_path_fallback_routes_correctly() {
        let ring6: Vec<(u32, u32)> = (0..6).map(|q| (q, (q + 1) % 6)).collect();
        let cases = [
            (5, ConnectivityGraph::linear(5)),
            (5, ConnectivityGraph::from_edges(5, &[(0, 1), (1, 2), (1, 3), (3, 4)])),
            (4, ConnectivityGraph::from_edges(6, &ring6)),
        ];
        for (seed, (n, conn)) in cases.into_iter().enumerate() {
            let mp = random_program(n, 60, seed as u64 + 7);
            let impatient = Router { patience: 0, ..Router::new(&conn, None) };
            let (routed, result) = route_with(&mp, impatient, InitialLayout::Search).unwrap();
            assert!(result.swaps_inserted >= 1);
            assert_equivalent(&mp, &routed, &result, &conn);
            assert_same_ops_per_wire(&mp, &routed, &result);
        }
    }

    /// Measurements, resets, barriers and a global phase follow their qubits
    /// through the SWAPs, in order on each wire.
    #[test]
    fn test_routed_non_gate_ops_follow_their_qubits() {
        let mut mp = cx_program(3, &[(0, 1), (1, 2), (0, 2)]);
        mp.push(Op::GlobalPhase(0.5));
        mp.push(Op::Reset(circuit_ir::Reset { wire: QWire(1) }));
        mp.push(Op::Barrier(circuit_ir::Barrier { wires: vec![QWire(0), QWire(2)] }));
        mp.push(Op::MeasQubit { wire: QWire(2) });
        mp.push(Op::Gate2q(ApplyGate2q { wire_a: QWire(2), wire_b: QWire(1), gate: Gate2q::Cz }));
        mp.push(Op::Measure(circuit_ir::Observe {
            wires: vec![QWire(1), QWire(0), QWire(2)],
            mode: cqam_core::instruction::ObserveMode::Dist,
            ctx0: 0,
            ctx1: 0,
        }));
        let conn = ConnectivityGraph::linear(3);
        let (routed, result) = route(&mp, &conn, None).unwrap();
        assert!(result.swaps_inserted >= 1);
        assert_same_ops_per_wire(&mp, &routed, &result);
    }

    /// `count` pairs of distinct qubits below `n`, from a seeded LCG.
    fn random_pairs(n: u32, count: usize, seed: u64) -> Vec<(u32, u32)> {
        let mut s = seed;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) % n as u64) as u32
        };
        (0..count)
            .map(|_| {
                loop {
                    let (a, b) = (next(), next());
                    if a != b {
                        break (a, b);
                    }
                }
            })
            .collect()
    }

    /// Lookahead and the initial layout cut SWAPs to at most 70% of what the
    /// router this replaced, one shortest path per distant gate, inserted
    /// (42, 8, 131, 101, 480 and 1642 on these); the repeated path 0-3-1-2
    /// fits a line and needs none.
    #[test]
    fn test_route_swap_counts() {
        let qft: Vec<(u32, u32)> = (0..8).flat_map(|i| (i + 1..8).map(move |j| (i, j))).collect();
        let path: Vec<(u32, u32)> = (0..10).flat_map(|_| [(0, 3), (3, 1), (1, 2)]).collect();
        let grid: Vec<(u32, u32)> = (0..9u32)
            .flat_map(|q| [(q % 3 < 2).then_some((q, q + 1)), (q < 6).then_some((q, q + 3))])
            .flatten()
            .collect();
        let cases = [
            (cx_program(8, &qft), ConnectivityGraph::linear(8), 42),
            (cx_program(4, &path), ConnectivityGraph::linear(4), 8),
            (cx_program(6, &random_pairs(6, 100, 1)), ConnectivityGraph::linear(6), 131),
            (cx_program(9, &random_pairs(9, 100, 2)), ConnectivityGraph::from_edges(9, &grid), 101),
            (cx_program(10, &random_pairs(10, 200, 3)), ConnectivityGraph::heavy_hex(27), 480),
            (cx_program(20, &random_pairs(20, 500, 4)), ConnectivityGraph::heavy_hex(27), 1642),
        ];
        for (mp, conn, old) in cases {
            let (routed, result) = route(&mp, &conn, None).unwrap();
            assert_all_2q_gates_coupled(&routed, &conn);
            assert!(
                result.swaps_inserted * 10 <= old * 7,
                "{} SWAPs, greedy {}",
                result.swaps_inserted,
                old
            );
            if old == 8 {
                assert_eq!(result.swaps_inserted, 0);
            }
        }
    }

    /// Every two-qubit gate of `routed` acts on a coupled pair.
    fn assert_all_2q_gates_coupled(routed: &MicroProgram, conn: &ConnectivityGraph) {
        for op in &routed.ops {
            if let Op::Gate2q(g) = op {
                assert!(
                    conn.are_connected(g.wire_a.0, g.wire_b.0),
                    "gate on uncoupled qubits {} and {}",
                    g.wire_a.0,
                    g.wire_b.0
                );
            }
        }
    }

    #[test]
    fn test_route_on_device_larger_than_program() {
        // linear(10) has 9 edges, more than the 6 of a complete graph on
        // 4 qubits, but a 4-cycle of interactions does not fit on a line.
        let mp = cx_program(4, &[(0, 3), (3, 1), (1, 2), (2, 0)]);
        let conn = ConnectivityGraph::linear(10);
        let (routed, result) = route(&mp, &conn, None).unwrap();
        assert!(result.swaps_inserted >= 1);
        assert_equivalent(&mp, &routed, &result, &conn);
        assert_eq!(result.virtual_to_physical.len(), 4);
    }

    #[test]
    fn test_route_through_qubit_outside_program() {
        // Ring 0-4-2-3-1-0: no triangle, so the 3-wire program needs SWAPs,
        // and the routed circuit may use physical qubit 4, outside it.
        let conn = ConnectivityGraph::from_edges(5, &[(0, 4), (4, 2), (2, 3), (3, 1), (1, 0)]);
        let mp = cx_program(3, &[(0, 1), (1, 2), (2, 0), (0, 1), (1, 2), (2, 0)]);
        let (routed, result) = route(&mp, &conn, None).unwrap();
        assert!(result.swaps_inserted >= 1);
        assert_equivalent(&mp, &routed, &result, &conn);
    }

    /// Calibration with a two-qubit error rate per edge (0.01 by default).
    struct EdgeErrors(Vec<((u32, u32), f64)>);

    impl CalibrationData for EdgeErrors {
        fn t1(&self, _: u32) -> f64 {
            1e-4
        }
        fn t2(&self, _: u32) -> f64 {
            1e-4
        }
        fn single_gate_error(&self, _: u32) -> f64 {
            1e-4
        }
        fn two_gate_error(&self, a: u32, b: u32) -> f64 {
            let edge = (a.min(b), a.max(b));
            self.0.iter().find(|(e, _)| *e == edge).map_or(0.01, |&(_, error)| error)
        }
        fn readout_error(&self, _: u32) -> f64 {
            0.01
        }
        fn single_gate_time(&self) -> f64 {
            3.5e-8
        }
        fn two_gate_time(&self) -> f64 {
            3e-7
        }
        fn estimate_circuit_fidelity(&self, _: &cqam_core::native_ir::Circuit) -> f64 {
            1.0
        }
    }

    /// -ln of the success probability the calibration predicts for the
    /// routed circuit's two-qubit gates, a SWAP being three.
    fn log_loss(routed: &MicroProgram, calibration: &dyn CalibrationData) -> f64 {
        routed
            .ops
            .iter()
            .map(|op| match op {
                Op::Gate2q(g) => {
                    let times = if matches!(g.gate, Gate2q::Swap) { 3.0 } else { 1.0 };
                    -times * (1.0 - calibration.two_gate_error(g.wire_a.0, g.wire_b.0)).ln()
                }
                _ => 0.0,
            })
            .sum()
    }

    /// On a 6-ring whose edge 0-1 fails 30% of the time, a chain of five
    /// qubits fits with no SWAP either way; the identity layout puts it on
    /// the bad edge, the calibrated routing on the other five.
    #[test]
    fn test_calibration_keeps_gates_off_a_bad_edge() {
        let ring6: Vec<(u32, u32)> = (0..6).map(|q| (q, (q + 1) % 6)).collect();
        let conn = ConnectivityGraph::from_edges(6, &ring6);
        let calibration = EdgeErrors(vec![((0, 1), 0.3)]);
        let chain: Vec<(u32, u32)> =
            (0..5).flat_map(|_| [(0, 1), (1, 2), (2, 3), (3, 4)]).collect();
        let mp = cx_program(5, &chain);
        let on_bad_edge = |routed: &MicroProgram| {
            routed.ops.iter().any(|op| matches!(op, Op::Gate2q(g) if g.wire_a.0.min(g.wire_b.0) == 0 && g.wire_a.0.max(g.wire_b.0) == 1))
        };

        let (blind, _) = route(&mp, &conn, None).unwrap();
        assert!(on_bad_edge(&blind));
        let (routed, result) = route(&mp, &conn, Some(&calibration)).unwrap();
        assert!(!on_bad_edge(&routed), "{:?}", routed.ops);
        assert_eq!(result.swaps_inserted, 0);
        assert_equivalent(&mp, &routed, &result, &conn);
    }

    /// On heavy-hex 27 with error rates from 0.2% to 5%, calibrated routing
    /// of 12 random circuits predicts at most 0.91 of the loss of routing by
    /// hop count (-ln of the success probability, summed; measured 0.892,
    /// and 0.921 without [`SWAP_EDGE_WEIGHT`]).
    #[test]
    fn test_calibration_lowers_predicted_loss() {
        let conn = ConnectivityGraph::heavy_hex(27);
        let mut s = 99u64;
        let errors: Vec<((u32, u32), f64)> = conn
            .edges()
            .iter()
            .map(|&e| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (e, 0.002 + 0.048 * ((s >> 11) as f64 / (1u64 << 53) as f64))
            })
            .collect();
        let calibration = EdgeErrors(errors);
        let (mut blind_loss, mut aware_loss) = (0.0, 0.0);
        for seed in 1..=12 {
            let mp = cx_program(10, &random_pairs(10, 150, seed));
            let (blind, _) = route(&mp, &conn, None).unwrap();
            let (aware, result) = route(&mp, &conn, Some(&calibration)).unwrap();
            assert_all_2q_gates_coupled(&aware, &conn);
            assert_same_ops_per_wire(&mp, &aware, &result);
            blind_loss += log_loss(&blind, &calibration);
            aware_loss += log_loss(&aware, &calibration);
        }
        assert!(aware_loss <= 0.91 * blind_loss, "{aware_loss} against {blind_loss}");
    }

    #[test]
    fn test_route_program_wider_than_device_is_an_error() {
        let mut mp = MicroProgram::new(4);
        mp.push(Op::Gate2q(ApplyGate2q { wire_a: QWire(0), wire_b: QWire(3), gate: Gate2q::Cx }));
        let conn = ConnectivityGraph::linear(3);
        assert!(matches!(
            route(&mp, &conn, None),
            Err(MicroError::TooManyQubits { required: 4, available: 3 })
        ));
    }
}
