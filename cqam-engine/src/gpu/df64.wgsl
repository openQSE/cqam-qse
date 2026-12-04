// Arithmetic of the kernels in df64 ("double-single"): a real is the
// unevaluated sum hi + lo of two f32 with |lo| <= ulp(hi) / 2, 48 bits of
// mantissa in f32's exponent range; a complex number is (re, im) of them,
// (re.hi, re.lo, im.hi, im.lo).
//
// The error-free transformations below need each operation rounded exactly
// as written. Metal compiles with fast math, which may regroup
// (a + b) - a as b and so lose the error term. Every intermediate passes
// through `opaque`, an XOR with P.zero (always 0) that the compiler cannot
// see through, so nothing is regrouped across it.

alias R = vec2<f32>;
alias C = vec4<f32>;

fn opaque(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ P.zero);
}

// a + b = s + e exactly (Knuth).
fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = opaque(a + b);
    let bb = opaque(s - a);
    let e = opaque(opaque(a - opaque(s - bb)) + opaque(b - bb));
    return vec2<f32>(s, e);
}

// a + b = s + e exactly, given |a| >= |b| (Dekker).
fn quick_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = opaque(a + b);
    let e = opaque(b - opaque(s - a));
    return vec2<f32>(s, e);
}

// a * b = p + e exactly.
fn two_prod(a: f32, b: f32) -> vec2<f32> {
    let p = opaque(a * b);
    return vec2<f32>(p, opaque(fma(a, b, -p)));
}

fn r_of(x: f32) -> R {
    return vec2<f32>(x, 0.0);
}

// The real hi + lo, given as a normalised pair of f32.
fn r_pair(hi: f32, lo: f32) -> R {
    return vec2<f32>(hi, lo);
}

fn r_of_i32(x: i32) -> R {
    let hi = f32(x);
    return vec2<f32>(hi, f32(x - i32(hi)));
}

fn r_add(a: R, b: R) -> R {
    let s = two_sum(a.x, b.x);
    let t = two_sum(a.y, b.y);
    let u = quick_two_sum(s.x, opaque(s.y + t.x));
    return quick_two_sum(u.x, opaque(u.y + t.y));
}

fn r_mul(a: R, b: R) -> R {
    let p = two_prod(a.x, b.x);
    return quick_two_sum(p.x, opaque(p.y + opaque(a.x * b.y + a.y * b.x)));
}

fn r_gt(a: R, b: R) -> bool {
    return a.x > b.x || (a.x == b.x && a.y > b.y);
}

fn r_eq(a: R, b: R) -> bool {
    return a.x == b.x && a.y == b.y;
}

fn c_add(a: C, b: C) -> C {
    return vec4<f32>(r_add(a.xy, b.xy), r_add(a.zw, b.zw));
}

fn c_sub(a: C, b: C) -> C {
    return c_add(a, -b);
}

fn c_mul(a: C, b: C) -> C {
    let re = r_add(r_mul(a.xy, b.xy), -r_mul(a.zw, b.zw));
    let im = r_add(r_mul(a.xy, b.zw), r_mul(a.zw, b.xy));
    return vec4<f32>(re, im);
}

fn c_scale(a: C, s: R) -> C {
    return vec4<f32>(r_mul(a.xy, s), r_mul(a.zw, s));
}

fn c_conj(a: C) -> C {
    return vec4<f32>(a.xy, -a.zw);
}

fn c_re(a: C) -> R {
    return a.xy;
}

fn c_norm_sq(a: C) -> R {
    return r_add(r_mul(a.xy, a.xy), r_mul(a.zw, a.zw));
}
