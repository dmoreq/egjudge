//! Device selection with an explicit, observable fallback.

use candle_core::Device;

use crate::error::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "cli", derive(clap::ValueEnum))]
pub enum DevicePreference {
    #[default]
    Auto,
    Cpu,
    Metal,
}

pub struct DeviceChoice {
    pub device: Device,
    pub name: &'static str,
    pub fallback_reason: Option<String>,
}

impl DeviceChoice {
    pub fn select(preference: DevicePreference) -> Result<Self> {
        match preference {
            DevicePreference::Cpu => Ok(Self {
                device: Device::Cpu,
                name: "cpu",
                fallback_reason: None,
            }),
            DevicePreference::Metal => Self::metal_or_fail(),
            DevicePreference::Auto => match Self::metal_or_warn() {
                Ok(choice) => Ok(choice),
                Err(reason) => Ok(Self {
                    device: Device::Cpu,
                    name: "cpu",
                    fallback_reason: Some(reason),
                }),
            },
        }
    }

    fn metal_or_fail() -> Result<Self> {
        Self::metal_or_warn().map_err(|_| {
            Error::Model("Metal device requested but unavailable in this build".to_string())
        })
    }

    #[cfg(target_os = "macos")]
    fn metal_or_warn() -> std::result::Result<Self, String> {
        match Device::new_metal(0) {
            Ok(device) => Ok(Self {
                device,
                name: "metal",
                fallback_reason: None,
            }),
            Err(err) => {
                eprintln!("eg-judge: Metal unavailable ({err}); continuing on CPU");
                Err(format!("metal_unavailable: {err}"))
            }
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn metal_or_warn() -> std::result::Result<Self, String> {
        eprintln!("eg-judge: Metal support is not compiled in; continuing on CPU");
        Err("metal_not_compiled".to_string())
    }
}
