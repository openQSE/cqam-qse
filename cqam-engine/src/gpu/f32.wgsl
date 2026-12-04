// Arithmetic of the kernels in f32: a real is an f32, a complex number
// (re, im).

alias R = f32;
alias C = vec2<f32>;

fn r_of(x: f32) -> R {
    return x;
}

// The real hi + lo, given as two f32 (lo is below this precision).
fn r_pair(hi: f32, lo: f32) -> R {
    return hi;
}

fn r_of_i32(x: i32) -> R {
    return f32(x);
}

fn r_add(a: R, b: R) -> R {
    return a + b;
}

fn r_mul(a: R, b: R) -> R {
    return a * b;
}

fn r_gt(a: R, b: R) -> bool {
    return a > b;
}

fn r_eq(a: R, b: R) -> bool {
    return a == b;
}

fn c_add(a: C, b: C) -> C {
    return a + b;
}

fn c_sub(a: C, b: C) -> C {
    return a - b;
}

fn c_mul(a: C, b: C) -> C {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn c_scale(a: C, s: R) -> C {
    return a * s;
}

fn c_conj(a: C) -> C {
    return vec2<f32>(a.x, -a.y);
}

fn c_re(a: C) -> R {
    return a.x;
}

fn c_norm_sq(a: C) -> R {
    return a.x * a.x + a.y * a.y;
}
