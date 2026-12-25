use std::f64::consts::FRAC_PI_2;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }

    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }

    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }

    #[inline]
    pub fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    #[inline]
    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }

    #[inline]
    pub fn sq_len(self) -> f64 {
        self.x * self.x + self.y * self.y + self.z * self.z
    }

    #[inline]
    pub fn len(self) -> f64 {
        self.sq_len().sqrt()
    }

    #[inline]
    pub fn rescale(self, new_len: f64) -> Self {
        let l = self.len();
        if l == 0.0 {
            return Self::default();
        }
        let f = new_len / l;
        Self::new(self.x * f, self.y * f, self.z * f)
    }

    #[inline]
    pub fn orthogonal(self) -> Self {
        if self.y.abs() < self.z.abs() {
            Self::new(self.z, 0.0, -self.x)
        } else {
            Self::new(self.y, -self.x, 0.0)
        }
    }
}

#[inline]
pub fn squared_distance(a: Vec3, b: Vec3) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let dz = b.z - a.z;
    dx * dx + dy * dy + dz * dz
}

#[inline]
pub fn distance(a: Vec3, b: Vec3) -> f64 {
    squared_distance(a, b).sqrt()
}

#[inline]
fn rot_z(theta: f64, v: Vec3) -> Vec3 {
    let (s, c) = theta.sin_cos();
    Vec3::new(c * v.x - s * v.y, s * v.x + c * v.y, v.z)
}

#[inline]
fn rot_y(theta: f64, v: Vec3) -> Vec3 {
    let (s, c) = theta.sin_cos();
    Vec3::new(c * v.x + s * v.z, v.y, -s * v.x + c * v.z)
}

/// Rotate `vec` by `theta` radians around `axis`, matching PROPKA's Euler
/// alignment rotation (including collinear/zero-axis safety).
pub fn rotate_vector_around_axis(theta: f64, mut axis: Vec3, mut vec: Vec3) -> Vec3 {
    let mut gamma = 0.0;
    if axis.y != 0.0 {
        if axis.x != 0.0 {
            let rxy = (axis.x * axis.x + axis.y * axis.y).sqrt();
            let ratio = (axis.y / rxy).clamp(-1.0, 1.0);
            gamma = -(axis.x / axis.x.abs()) * ratio.asin();
        } else {
            gamma = FRAC_PI_2;
        }
        vec = rot_z(gamma, vec);
        axis = rot_z(gamma, axis);
    }
    let mut beta = 0.0;
    if axis.x != 0.0 {
        let rxz = (axis.x * axis.x + axis.z * axis.z).sqrt();
        let ratio = (axis.z / rxz).clamp(-1.0, 1.0);
        beta = -(axis.x / axis.x.abs()) * ratio.acos();
        vec = rot_y(beta, vec);
    }
    vec = rot_z(theta, vec);
    vec = rot_y(-beta, vec);
    vec = rot_z(-gamma, vec);
    vec
}

/// Returns `(dist_12, cos_angle, dist_23)` where the angle is between
/// `(p3 -> p2)` and `(p2 -> p1)`.
#[inline]
pub fn angle_distance_factors(p1: Vec3, p2: Vec3, p3: Vec3) -> (f64, f64, f64) {
    let mut d32 = p2.sub(p3);
    let dist_23 = d32.len();
    if dist_23 > 0.0 {
        d32 = Vec3::new(d32.x / dist_23, d32.y / dist_23, d32.z / dist_23);
    }
    let mut d21 = p1.sub(p2);
    let dist_12 = d21.len();
    if dist_12 > 0.0 {
        d21 = Vec3::new(d21.x / dist_12, d21.y / dist_12, d21.z / dist_12);
    }
    let f_angle = d21.dot(d32);
    (dist_12, f_angle, dist_23)
}

/// Round to 3 decimal places using IEEE round-half-to-even (matching Python `round(x, 3)`).
#[inline]
pub fn round_3(v: f64) -> f64 {
    (v * 1000.0).round_ties_even() / 1000.0
}

/// Decode a hybrid-36 encoded integer string (PDB atom serials > 99999).
pub fn decode_hybrid36(s: &str) -> Result<i32, String> {
    let orig = s;
    let mut s = s.trim();
    let sign = if let Some(rest) = s.strip_prefix('-') {
        s = rest;
        -1i64
    } else {
        1i64
    };
    if s.is_empty() {
        return Err(format!("invalid literal for hybrid-36 conversion: '{orig}'"));
    }
    let bytes = s.as_bytes();
    let n = bytes.len() as u32;
    let first = bytes[0];
    if first.is_ascii_digit() {
        let v: i64 = s
            .parse()
            .map_err(|_| format!("invalid literal for hybrid-36 conversion: '{orig}'"))?;
        return Ok((sign * v) as i32);
    }
    let (reference, upper) = if first.is_ascii_uppercase() {
        (-(10i64 * 36i64.pow(n - 1) - 10i64.pow(n)), true)
    } else if first.is_ascii_lowercase() {
        (16i64 * 36i64.pow(n - 1) + 10i64.pow(n), false)
    } else {
        return Err(format!("invalid literal for hybrid-36 conversion: '{orig}'"));
    };
    for &b in &bytes[1..] {
        let ok = b.is_ascii_digit()
            || (upper && b.is_ascii_uppercase())
            || (!upper && b.is_ascii_lowercase());
        if !ok {
            return Err(format!("invalid literal for hybrid-36 conversion: '{orig}'"));
        }
    }
    let val = i64::from_str_radix(s, 36)
        .map_err(|_| format!("invalid literal for hybrid-36 conversion: '{orig}'"))?;
    Ok((sign * (val + reference)) as i32)
}
