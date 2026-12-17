//! Optional calibration recipe: decision threshold.

use std::path::Path;

use serde::Deserialize;

use crate::error::{CoreError, Result};
use crate::io::read_regular_capped;

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Recipe {
    #[serde(default)]
    pub threshold: Option<f32>,
}

impl Recipe {
    pub fn load(path: &Path) -> Result<Self> {
        let text = read_regular_capped(path, 256 * 1024)?;
        let recipe: Recipe = serde_json::from_str(&text)
            .map_err(|e| CoreError::Input(format!("{}: {e}", path.display())))?;
        if let Some(threshold) = recipe.threshold {
            if !(0.0..=1.0).contains(&threshold) {
                return Err(CoreError::Input(format!(
                    "{}: threshold must be in [0, 1], got {threshold}",
                    path.display()
                )));
            }
        }
        Ok(recipe)
    }
}
