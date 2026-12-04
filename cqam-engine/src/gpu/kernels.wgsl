// CQAM state-engine kernels, f32.
//
// A state is a vector of 2^N complex numbers (vec2<f32>): the amplitudes of
// an N-qubit pure state, or the row-major density matrix of an N/2-qubit
// mixed state. The host turns qubits into bit positions of the vector index
// (bit 0 is the least significant), so these kernels only see positions.
//
// Every entry point runs one thread per work item; `P.total` is the number of
// items and `P.row_x` the threads in one row of a 2-D dispatch.

struct Params {
    n_bits: u32,
    k: u32,
    ctrl: u32,
    total: u32,
    row_x: u32,
    a: u32,
    b: u32,
    c: u32,
    f0: f32,
    f1: f32,
    f2: f32,
    f3: f32,
    // pos[0..32]: the k target positions, targets[0] first (the most
    // significant bit of a sub-index). pos[32..64]: the same, ascending.
    pos: array<vec4<u32>, 16>,
};

@group(0) @binding(0) var<uniform> P: Params;
// The state, updated in place, or the output of an out-of-place kernel.
@group(0) @binding(1) var<storage, read_write> v: array<vec2<f32>>;
// The input of an out-of-place kernel.
@group(0) @binding(2) var<storage, read> src: array<vec2<f32>>;
// Complex data: a matrix, a diagonal, phases, block sums.
@group(0) @binding(3) var<storage, read> cdata: array<vec2<f32>>;
// Integer data: a permutation table, phase keys.
@group(0) @binding(4) var<storage, read> udata: array<u32>;
// Real partial sums, one per workgroup.
@group(0) @binding(5) var<storage, read_write> fout: array<f32>;
// A second input.
@group(0) @binding(6) var<storage, read> src2: array<vec2<f32>>;
// Complex partial sums.
@group(0) @binding(7) var<storage, read_write> cout: array<vec2<f32>>;

const WG: u32 = 256u;

var<workgroup> wsum: array<f32, 256>;
var<workgroup> widx: array<u32, 256>;

fn tpos(t: u32) -> u32 {
    return P.pos[t >> 2u][t & 3u];
}

fn spos(t: u32) -> u32 {
    let i = t + 32u;
    return P.pos[i >> 2u][i & 3u];
}

fn tid(g: vec3<u32>) -> u32 {
    return g.y * P.row_x + g.x;
}

fn ctrl_on(i: u32) -> bool {
    return (i & P.ctrl) == P.ctrl;
}

fn low_mask(p: u32) -> u32 {
    return (1u << p) - 1u;
}

// The sub-index of `i` over the targets.
fn sub_of(i: u32) -> u32 {
    var s = 0u;
    for (var t = 0u; t < P.k; t++) {
        s = (s << 1u) | ((i >> tpos(t)) & 1u);
    }
    return s;
}

// `i` with its target bits replaced by the sub-index `s`.
fn with_sub(i: u32, s: u32) -> u32 {
    var j = i;
    for (var t = 0u; t < P.k; t++) {
        let p = tpos(t);
        let bit = (s >> (P.k - 1u - t)) & 1u;
        j = (j & ~(1u << p)) | (bit << p);
    }
    return j;
}

// `x` with a zero bit inserted at every target position.
fn spread(x: u32) -> u32 {
    var y = x;
    for (var t = 0u; t < P.k; t++) {
        let p = spos(t);
        y = ((y >> p) << (p + 1u)) | (y & low_mask(p));
    }
    return y;
}

// `i` with its target bits removed: the index of its block.
fn squeeze(i: u32) -> u32 {
    var y = i;
    for (var t = P.k; t > 0u; t--) {
        let p = spos(t - 1u);
        y = ((y >> (p + 1u)) << p) | (y & low_mask(p));
    }
    return y;
}

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn conj(a: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x, -a.y);
}

// --- Unitaries -------------------------------------------------------------

// The 2^k x 2^k matrix `cdata` on one block per thread, in place (k <= 4).
// Items: blocks (2^(N-k)).
@compute @workgroup_size(256)
fn mat_small(@builtin(global_invocation_id) g: vec3<u32>) {
    let t = tid(g);
    if (t >= P.total) {
        return;
    }
    let base = spread(t);
    if (!ctrl_on(base)) {
        return;
    }
    let d = 1u << P.k;
    var x: array<vec2<f32>, 16>;
    for (var s = 0u; s < d; s++) {
        x[s] = v[with_sub(base, s)];
    }
    for (var r = 0u; r < d; r++) {
        var acc = vec2<f32>(0.0, 0.0);
        for (var c = 0u; c < d; c++) {
            acc += cmul(cdata[r * d + c], x[c]);
        }
        v[with_sub(base, r)] = acc;
    }
}

// The matrix `cdata` on any number of targets: v = M src, one output per
// thread. Items: 2^N.
@compute @workgroup_size(256)
fn mat_large(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = tid(g);
    if (i >= P.total) {
        return;
    }
    if (!ctrl_on(i)) {
        v[i] = src[i];
        return;
    }
    let d = 1u << P.k;
    let r = sub_of(i);
    var acc = vec2<f32>(0.0, 0.0);
    for (var c = 0u; c < d; c++) {
        acc += cmul(cdata[r * d + c], src[with_sub(i, c)]);
    }
    v[i] = acc;
}

// diag(cdata) on the targets, in place. Items: 2^N.
@compute @workgroup_size(256)
fn diag(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = tid(g);
    if (i >= P.total || !ctrl_on(i)) {
        return;
    }
    v[i] = cmul(cdata[sub_of(i)], v[i]);
}

// Sparse phases: sub-index udata[e] gets phase cdata[e]; keys ascending,
// P.a of them. In place. Items: 2^N.
@compute @workgroup_size(256)
fn phases(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = tid(g);
    if (i >= P.total || !ctrl_on(i)) {
        return;
    }
    let s = sub_of(i);
    var lo = 0u;
    var hi = P.a;
    while (lo < hi) {
        let mid = (lo + hi) / 2u;
        if (udata[mid] < s) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo < P.a && udata[lo] == s) {
        v[i] = cmul(cdata[lo], v[i]);
    }
}

// A basis permutation: v[s] = src[udata[s]] on the targets (udata is the
// inverse of the permutation). Items: 2^N.
@compute @workgroup_size(256)
fn perm(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = tid(g);
    if (i >= P.total) {
        return;
    }
    if (!ctrl_on(i)) {
        v[i] = src[i];
        return;
    }
    v[i] = src[with_sub(i, udata[sub_of(i)])];
}

// Reverse the bits of the target sub-index. Items: 2^N.
@compute @workgroup_size(256)
fn bitrev(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = tid(g);
    if (i >= P.total) {
        return;
    }
    if (!ctrl_on(i)) {
        v[i] = src[i];
        return;
    }
    let s = reverseBits(sub_of(i)) >> (32u - P.k);
    v[i] = src[with_sub(i, s)];
}

// Twiddle w^e of a Fourier transform on P.k targets, w = exp(+-i pi / 2^(k-1)),
// from the tables in cdata: w^(m 2^L) at m < 2^(k-1-L), then w^l at
// 2^(k-1-L) + l, with L = k / 2 low bits of e.
fn twiddle(e: u32) -> vec2<f32> {
    let lo_bits = P.k / 2u;
    let hi = cdata[e >> lo_bits];
    let lo = cdata[(1u << (P.k - 1u - lo_bits)) + (e & low_mask(lo_bits))];
    return cmul(hi, lo);
}

// One radix-2 stage of a Fourier transform on bit-reversed input, in place:
// the butterflies across position P.a, with half-size P.b, twiddle
// w^(j << P.c) for butterfly j, and scale P.f0. Items: 2^(N-1).
@compute @workgroup_size(256)
fn fft_stage(@builtin(global_invocation_id) g: vec3<u32>) {
    let t = tid(g);
    if (t >= P.total) {
        return;
    }
    let p = P.a;
    let i0 = ((t >> p) << (p + 1u)) | (t & low_mask(p));
    let i1 = i0 | (1u << p);
    if (!ctrl_on(i0)) {
        return;
    }
    let j = sub_of(i0) & (P.b - 1u);
    let w = twiddle(j << P.c);
    let u = v[i0];
    let x = cmul(w, v[i1]);
    v[i0] = (u + x) * P.f0;
    v[i1] = (u - x) * P.f0;
}

// --- Grover reflection ---------------------------------------------------------

// Partial sums of each block: item t sums sub-indices [c, c + P.c) of block
// t / P.a, chunk c = (t % P.a) * P.c, of a block of P.b. Items: blocks * P.a.
@compute @workgroup_size(256)
fn block_partial(@builtin(global_invocation_id) g: vec3<u32>) {
    let t = tid(g);
    if (t >= P.total) {
        return;
    }
    let base = spread(t / P.a);
    let s0 = (t % P.a) * P.c;
    let s1 = min(s0 + P.c, P.b);
    var acc = vec2<f32>(0.0, 0.0);
    for (var s = s0; s < s1; s++) {
        acc += src[with_sub(base, s)];
    }
    cout[t] = acc;
}

// Sums of P.c consecutive values of rows of length P.a: P.b outputs per row.
// Items: rows * P.b.
@compute @workgroup_size(256)
fn row_sum(@builtin(global_invocation_id) g: vec3<u32>) {
    let t = tid(g);
    if (t >= P.total) {
        return;
    }
    let row = t / P.b;
    let s0 = (t % P.b) * P.c;
    let s1 = min(s0 + P.c, P.a);
    var acc = vec2<f32>(0.0, 0.0);
    for (var s = s0; s < s1; s++) {
        acc += src[row * P.a + s];
    }
    cout[t] = acc;
}

// 2|u><u| - I on each block: v = P.f0 * (block sum) - v. Items: 2^N.
@compute @workgroup_size(256)
fn reflect_apply(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = tid(g);
    if (i >= P.total || !ctrl_on(i)) {
        return;
    }
    v[i] = cdata[squeeze(i)] * P.f0 - v[i];
}

// --- Reductions ------------------------------------------------------------------

fn reduce_to_fout(li: u32, wg: vec3<u32>, nw: vec3<u32>, acc: f32) {
    wsum[li] = acc;
    workgroupBarrier();
    for (var s = WG / 2u; s > 0u; s >>= 1u) {
        if (li < s) {
            wsum[li] += wsum[li + s];
        }
        workgroupBarrier();
    }
    if (li == 0u) {
        fout[wg.y * nw.x + wg.x] = wsum[0];
    }
}

// Sum of |src[i]|^2 over i < P.total with (i & P.a) == P.b, P.c items per
// thread; one partial sum per workgroup.
@compute @workgroup_size(256)
fn norm_sq_sum(
    @builtin(global_invocation_id) g: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nw: vec3<u32>,
) {
    let t = tid(g);
    var acc = 0.0;
    for (var q = 0u; q < P.c; q++) {
        let i = t * P.c + q;
        if (i < P.total && (i & P.a) == P.b) {
            let x = src[i];
            acc += x.x * x.x + x.y * x.y;
        }
    }
    reduce_to_fout(li, wg, nw, acc);
}

// Sum of Re(src[i * P.k]) (the diagonal, P.k = dim + 1) over i < P.total
// with (i & P.a) == P.b, P.c items per thread.
@compute @workgroup_size(256)
fn diag_sum(
    @builtin(global_invocation_id) g: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nw: vec3<u32>,
) {
    let t = tid(g);
    var acc = 0.0;
    for (var q = 0u; q < P.c; q++) {
        let i = t * P.c + q;
        if (i < P.total && (i & P.a) == P.b) {
            acc += src[i * P.k].x;
        }
    }
    reduce_to_fout(li, wg, nw, acc);
}

// The probability of basis state i of src: |src[i]|^2, or for a density
// matrix (P.b = 1) the diagonal entry Re(src[i * P.k]), P.k = dim + 1.
fn prob(i: u32) -> f32 {
    if (P.b == 1u) {
        return src[i * P.k].x;
    }
    let x = src[i];
    return x.x * x.x + x.y * x.y;
}

// Sum over basis states i < P.total of w^P.a * prob(i) (P.a = 1 or 2), with
// w = (i - P.ctrl) - P.f0: the shift's integer part in P.ctrl and its
// fraction in P.f0. The integer difference is taken in integers: as floats,
// fast math may regroup it as i - (P.ctrl + P.f0) and round the shift.
// P.c states per thread; one partial sum per workgroup.
@compute @workgroup_size(256)
fn moment(
    @builtin(global_invocation_id) g: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nw: vec3<u32>,
) {
    let t = tid(g);
    var acc = 0.0;
    for (var q = 0u; q < P.c; q++) {
        let i = t * P.c + q;
        if (i < P.total) {
            let w = f32(i32(i) - i32(P.ctrl)) - P.f0;
            var term = w * prob(i);
            if (P.a == 2u) {
                term *= w;
            }
            acc += term;
        }
    }
    reduce_to_fout(li, wg, nw, acc);
}

// The most probable basis state among i < P.total, the highest index on
// ties: one (probability, index) pair per workgroup in cout, the index as an
// f32 (exact below 2^24). P.c states per thread.
@compute @workgroup_size(256)
fn argmax(
    @builtin(global_invocation_id) g: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nw: vec3<u32>,
) {
    let t = tid(g);
    var best = -1.0;
    var at = 0u;
    for (var q = 0u; q < P.c; q++) {
        let i = t * P.c + q;
        if (i < P.total) {
            let p = prob(i);
            if (p >= best) {
                best = p;
                at = i;
            }
        }
    }
    wsum[li] = best;
    widx[li] = at;
    workgroupBarrier();
    for (var s = WG / 2u; s > 0u; s >>= 1u) {
        if (li < s) {
            let o = li + s;
            if (wsum[o] > wsum[li] || (wsum[o] == wsum[li] && widx[o] > widx[li])) {
                wsum[li] = wsum[o];
                widx[li] = widx[o];
            }
        }
        workgroupBarrier();
    }
    if (li == 0u) {
        cout[wg.y * nw.x + wg.x] = vec2<f32>(wsum[0], f32(widx[0]));
    }
}

// Sum over blocks of x^dagger G x, G = cdata (2^k x 2^k), x a block of src:
// the squared norm of K src for G = K^dagger K. P.c blocks per thread,
// P.total blocks (k <= 4).
@compute @workgroup_size(256)
fn quad_form(
    @builtin(global_invocation_id) g: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nw: vec3<u32>,
) {
    let t = tid(g);
    let d = 1u << P.k;
    var acc = 0.0;
    for (var q = 0u; q < P.c; q++) {
        let b = t * P.c + q;
        if (b < P.total) {
            let base = spread(b);
            var x: array<vec2<f32>, 16>;
            for (var s = 0u; s < d; s++) {
                x[s] = src[with_sub(base, s)];
            }
            for (var r = 0u; r < d; r++) {
                var y = vec2<f32>(0.0, 0.0);
                for (var c = 0u; c < d; c++) {
                    y += cmul(cdata[r * d + c], x[c]);
                }
                acc += cmul(conj(x[r]), y).x;
            }
        }
    }
    reduce_to_fout(li, wg, nw, acc);
}

// --- Measurement and structure ------------------------------------------------------------

// Keep the entries whose bit P.a (and bit P.b, if below 32) is P.c, scaled
// by P.f0; zero the rest. Items: 2^N.
@compute @workgroup_size(256)
fn collapse(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = tid(g);
    if (i >= P.total) {
        return;
    }
    var keep = ((i >> P.a) & 1u) == P.c;
    if (P.b < 32u) {
        keep = keep && ((i >> P.b) & 1u) == P.c;
    }
    if (keep) {
        v[i] = v[i] * P.f0;
    } else {
        v[i] = vec2<f32>(0.0, 0.0);
    }
}

// |psi><psi| from the P.a-qubit pure state src. Items: 4^(P.a).
@compute @workgroup_size(256)
fn promote(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = tid(g);
    if (i >= P.total) {
        return;
    }
    let r = i >> P.a;
    let c = i & low_mask(P.a);
    v[i] = cmul(src[r], conj(src[c]));
}

// src (x) src2 for pure states, src2 of P.a qubits. Items: 2^(na+nb).
@compute @workgroup_size(256)
fn tensor_pure(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = tid(g);
    if (i >= P.total) {
        return;
    }
    v[i] = cmul(src[i >> P.a], src2[i & low_mask(P.a)]);
}

// src (x) src2 for density matrices of P.a and P.b qubits. Items: 4^(na+nb).
@compute @workgroup_size(256)
fn tensor_mixed(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = tid(g);
    if (i >= P.total) {
        return;
    }
    let na = P.a;
    let nb = P.b;
    let n = na + nb;
    let r = i >> n;
    let c = i & low_mask(n);
    let ra = r >> nb;
    let rb = r & low_mask(nb);
    let ca = c >> nb;
    let cb = c & low_mask(nb);
    v[i] = cmul(src[(ra << na) | ca], src2[(rb << nb) | cb]);
}

// The reduced density matrix of the first P.a qubits of the pure state src,
// tracing out P.b qubits. Items: 4^(P.a).
@compute @workgroup_size(256)
fn ptrace_pure(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = tid(g);
    if (i >= P.total) {
        return;
    }
    let r = i >> P.a;
    let c = i & low_mask(P.a);
    var acc = vec2<f32>(0.0, 0.0);
    for (var q = 0u; q < (1u << P.b); q++) {
        acc += cmul(src[(r << P.b) | q], conj(src[(c << P.b) | q]));
    }
    v[i] = acc;
}

// The same for the density matrix src. Items: 4^(P.a).
@compute @workgroup_size(256)
fn ptrace_mixed(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = tid(g);
    if (i >= P.total) {
        return;
    }
    let n = P.a + P.b;
    let r = i >> P.a;
    let c = i & low_mask(P.a);
    var acc = vec2<f32>(0.0, 0.0);
    for (var q = 0u; q < (1u << P.b); q++) {
        acc += src[((((r << P.b) | q)) << n) | ((c << P.b) | q)];
    }
    v[i] = acc;
}

// v[t] = src[k * (dim + 1)] for k = P.a + t, dim + 1 = P.b: a run of the
// diagonal. Items: the run's length.
@compute @workgroup_size(256)
fn diag_extract(@builtin(global_invocation_id) g: vec3<u32>) {
    let t = tid(g);
    if (t >= P.total) {
        return;
    }
    v[t] = src[(P.a + t) * P.b];
}
