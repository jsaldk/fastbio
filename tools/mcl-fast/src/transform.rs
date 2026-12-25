#[derive(Debug, Clone)]
pub enum ValueOp {
    Ceil(f64),
    Floor(f64),
    Gq(f64),
    Gt(f64),
    Lq(f64),
    Lt(f64),
    Add(f64),
    Mul(f64),
    Div(f64),
    Pow(f64),
    Abs,
    Log(Option<f64>),
    NegLog,
    NegLog10,
    Exp,
}

#[derive(Debug, Clone, Default)]
pub struct TransformSpec {
    pub ops: Vec<ValueOp>,
    pub knn: Option<usize>,
}

impl TransformSpec {
    pub fn parse(spec: &str) -> Result<Self, String> {
        let mut out = TransformSpec::default();
        for raw in spec.split(',') {
            let tok = raw.trim();
            if tok.is_empty() {
                continue;
            }
            if let Some(rest) = tok.strip_prefix('#') {
                if let Some(arg) = strip_call(rest, "knn") {
                    let k: usize = arg
                        .parse()
                        .map_err(|_| format!("invalid #knn argument '{}'", arg))?;
                    out.knn = Some(k);
                } else if rest == "max()" || rest == "add()" || rest == "min()" {
                    // Accepted symmetry directives; default undirected edge merge uses max.
                } else {
                    return Err(format!("unsupported matrix directive '#{}'", rest));
                }
                continue;
            }

            let op = if let Some(a) = strip_call(tok, "ceil") {
                ValueOp::Ceil(parse_f64_arg(a, "ceil")?)
            } else if let Some(a) = strip_call(tok, "floor") {
                ValueOp::Floor(parse_f64_arg(a, "floor")?)
            } else if let Some(a) = strip_call(tok, "min") {
                ValueOp::Ceil(parse_f64_arg(a, "min")?)
            } else if let Some(a) = strip_call(tok, "max") {
                ValueOp::Floor(parse_f64_arg(a, "max")?)
            } else if let Some(a) = strip_call(tok, "gq") {
                ValueOp::Gq(parse_f64_arg(a, "gq")?)
            } else if let Some(a) = strip_call(tok, "gt") {
                ValueOp::Gt(parse_f64_arg(a, "gt")?)
            } else if let Some(a) = strip_call(tok, "lq") {
                ValueOp::Lq(parse_f64_arg(a, "lq")?)
            } else if let Some(a) = strip_call(tok, "lt") {
                ValueOp::Lt(parse_f64_arg(a, "lt")?)
            } else if let Some(a) = strip_call(tok, "add") {
                ValueOp::Add(parse_f64_arg(a, "add")?)
            } else if let Some(a) = strip_call(tok, "mul") {
                ValueOp::Mul(parse_f64_arg(a, "mul")?)
            } else if let Some(a) = strip_call(tok, "scale") {
                ValueOp::Mul(parse_f64_arg(a, "scale")?)
            } else if let Some(a) = strip_call(tok, "div") {
                let d = parse_f64_arg(a, "div")?;
                if d == 0.0 {
                    return Err("div(0) in transform spec".to_string());
                }
                ValueOp::Div(d)
            } else if let Some(a) = strip_call(tok, "pow") {
                ValueOp::Pow(parse_f64_arg(a, "pow")?)
            } else if tok == "abs()" || tok == "abs" {
                ValueOp::Abs
            } else if tok == "exp()" || tok == "exp" {
                ValueOp::Exp
            } else if tok == "neglog()" || tok == "neglog" {
                ValueOp::NegLog
            } else if tok == "neglog10()" || tok == "neglog10" {
                ValueOp::NegLog10
            } else if tok == "log()" || tok == "log" {
                ValueOp::Log(None)
            } else if let Some(a) = strip_call(tok, "log") {
                if a.is_empty() {
                    ValueOp::Log(None)
                } else {
                    ValueOp::Log(Some(parse_f64_arg(a, "log")?))
                }
            } else {
                return Err(format!("unsupported transform op '{}'", tok));
            };
            out.ops.push(op);
        }
        Ok(out)
    }

    #[inline]
    pub fn apply(&self, mut v: f64) -> Option<f64> {
        for op in &self.ops {
            match *op {
                ValueOp::Ceil(c) => {
                    if v > c {
                        v = c;
                    }
                }
                ValueOp::Floor(f) => {
                    if v < f {
                        v = f;
                    }
                }
                ValueOp::Gq(t) => {
                    if v.is_nan() || v < t {
                        return None;
                    }
                }
                ValueOp::Gt(t) => {
                    if v.is_nan() || v <= t {
                        return None;
                    }
                }
                ValueOp::Lq(t) => {
                    if v.is_nan() || v > t {
                        return None;
                    }
                }
                ValueOp::Lt(t) => {
                    if v.is_nan() || v >= t {
                        return None;
                    }
                }
                ValueOp::Add(x) => v += x,
                ValueOp::Mul(x) => v *= x,
                ValueOp::Div(x) => v /= x,
                ValueOp::Pow(p) => v = v.powf(p),
                ValueOp::Abs => v = v.abs(),
                ValueOp::Log(base) => {
                    if v <= 0.0 {
                        return None;
                    }
                    v = match base {
                        Some(b) => v.ln() / b.ln(),
                        None => v.ln(),
                    };
                }
                ValueOp::NegLog => {
                    v = if v <= 0.0 { f64::INFINITY } else { -v.ln() };
                }
                ValueOp::NegLog10 => {
                    v = if v <= 0.0 { f64::INFINITY } else { -v.log10() };
                }
                ValueOp::Exp => v = v.exp(),
            }
        }
        if v.is_nan() {
            None
        } else {
            Some(v)
        }
    }
}

fn strip_call<'a>(tok: &'a str, name: &str) -> Option<&'a str> {
    let rest = tok.strip_prefix(name)?;
    let inner = rest.strip_prefix('(')?.strip_suffix(')')?;
    Some(inner.trim())
}

fn parse_f64_arg(s: &str, name: &str) -> Result<f64, String> {
    s.parse::<f64>()
        .map_err(|_| format!("invalid float argument '{}' for {}()", s, name))
}
