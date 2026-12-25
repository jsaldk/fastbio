use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceChoice {
    Cpu,
    Gpu,
    Auto,
}

impl DeviceChoice {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cpu" => Ok(Self::Cpu),
            "gpu" => Ok(Self::Gpu),
            "auto" => Ok(Self::Auto),
            other => Err(format!(
                "invalid --device value '{other}': expected cpu, gpu, or auto"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::Auto => "auto",
        }
    }
}

impl fmt::Display for DeviceChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceReport {
    pub requested: DeviceChoice,
    pub active: &'static str,
    pub fallback_used: bool,
    pub reason: &'static str,
}

impl DeviceReport {
    pub fn resolve(requested: DeviceChoice) -> Self {
        match requested {
            DeviceChoice::Cpu => Self {
                requested,
                active: "cpu",
                fallback_used: false,
                reason: "CPU backend explicitly selected.",
            },
            DeviceChoice::Gpu => Self {
                requested,
                active: "cpu",
                fallback_used: true,
                reason: "No CUDA backend compiled in this zero-dep std-only build; falling back to CPU.",
            },
            DeviceChoice::Auto => Self {
                requested,
                active: "cpu",
                fallback_used: false,
                reason: "CPU-only build selected CPU automatically.",
            },
        }
    }
}
