use crate::hardware::Gpu;
use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    env,
    fs::{self, File},
    path::{Path, PathBuf},
};
use vision_core::fingerprint;

pub struct Cache {
    pub path: PathBuf,
    _lock: File,
    before: BTreeMap<String, String>,
}

fn artifacts(dir: &Path) -> Result<BTreeMap<String, String>> {
    let mut map = BTreeMap::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if matches!(
            path.extension().and_then(|ext| ext.to_str()),
            Some("engine" | "timing")
        ) {
            ensure!(
                entry.file_type()?.is_file(),
                "unexpected TensorRT cache entry"
            );
            map.insert(
                entry.file_name().to_string_lossy().into_owned(),
                fingerprint(&path)?,
            );
        }
    }
    Ok(map)
}
fn has_engine(map: &BTreeMap<String, String>) -> bool {
    map.keys().any(|k| k.ends_with(".engine"))
}
impl Cache {
    pub fn open(model: &str, gpu: &Gpu, trt: i32, dll: &Path) -> Result<Self> {
        let base = env::var_os("MUWEN_TRT_CACHE")
            .map(PathBuf::from)
            .or_else(|| env::var_os("LOCALAPPDATA").map(|p| PathBuf::from(p).join("Muwen/trt-v1")))
            .context("set MUWEN_TRT_CACHE")?;
        ensure!(base.is_absolute(), "MUWEN_TRT_CACHE must be absolute");
        let key = format!(
            "v1-{model}-{}-{}-{trt}-{}",
            gpu.uuid,
            gpu.driver,
            fingerprint(dll)?
        );
        Self::prepare(base.join(format!("{:x}", Sha256::digest(key))))
    }

    fn prepare(path: PathBuf) -> Result<Self> {
        fs::create_dir_all(&path)?;
        let lock = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path.join("build.lock"))?;
        lock.try_lock()
            .context("TensorRT cache is busy; retry when the other model finishes loading")?;
        let mut before = artifacts(&path)?;
        let stamp = path.join("verified.json");
        let valid = fs::read(&stamp)
            .ok()
            .and_then(|raw| serde_json::from_slice::<BTreeMap<String, String>>(&raw).ok());
        // A terminated build can leave a partial engine. Never load an unverified file.
        if valid.as_ref() != Some(&before) || !has_engine(&before) {
            for file in before.keys() {
                fs::remove_file(path.join(file))?;
            }
            before.clear();
        }
        Ok(Self {
            path,
            _lock: lock,
            before,
        })
    }

    pub fn finish(self) -> Result<&'static str> {
        let after = artifacts(&self.path)?;
        if !has_engine(&after) {
            return Ok("none");
        }
        if self.before == after {
            return Ok("hit");
        }
        fs::write(self.path.join("verified.json"), serde_json::to_vec(&after)?)?;
        Ok("built")
    }
}

#[test]
fn cache_integrity_and_lock() -> Result<()> {
    let path = env::temp_dir().join(format!(
        "muwen-cache-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    let new = || Cache::prepare(path.clone());
    let cache = new()?;
    assert!(new().is_err());
    let engine = path.join("a.engine");
    fs::write(&engine, b"engine")?;
    assert_eq!(cache.finish()?, "built");
    assert_eq!(new()?.finish()?, "hit");
    fs::write(&engine, b"bad")?;
    assert_eq!(new()?.finish()?, "none");
    assert!(!engine.exists());
    fs::remove_dir_all(path)?;
    Ok(())
}
