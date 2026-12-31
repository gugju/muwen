use anyhow::{ensure, Context, Result};
use libloading::Library;
use serde::Serialize;
use std::{env, ffi::CStr, path::Path};

#[derive(Serialize)]
pub struct Gpu {
    pub id: i32,
    pub name: String,
    pub uuid: String,
    pub driver: i32,
}

#[derive(Serialize, Default)]
pub struct Hardware {
    pub gpus: Vec<Gpu>,
    pub cuda: bool,
    pub tensorrt: Option<i32>,
    pub issues: Vec<String>,
}

pub fn configure_paths(dir: &Path, dll: &Path) -> Result<()> {
    let mut dirs = vec![
        dll.parent()
            .context("missing runtime directory")?
            .to_owned(),
        dir.join("tensorrt_libs"),
    ];
    if let Some(root) = env::var_os("TENSORRT_ROOT") {
        let p = std::path::PathBuf::from(root);
        if p.is_absolute() {
            dirs.extend([p.join("lib"), p.join("bin"), p.join("tensorrt_libs"), p]);
        }
    }
    dirs.extend(env::split_paths(&env::var_os("PATH").unwrap_or_default()));
    // This is done before creating any worker threads.
    env::set_var("PATH", env::join_paths(dirs)?);
    Ok(())
}

fn enumerate() -> Result<Vec<Gpu>> {
    let mut gpus = Vec::new();
    let mut count = 0;
    let mut driver = 0;
    // CUDA driver API. Each symbol is called while the library is alive, using its
    // Windows system ABI and caller-owned fixed-size buffers (CUuuid is 16 bytes).
    unsafe {
        let lib = Library::new("nvcuda.dll").context("NVIDIA driver unavailable")?;
        let init = lib.get::<unsafe extern "system" fn(u32) -> i32>(b"cuInit")?;
        let version =
            lib.get::<unsafe extern "system" fn(*mut i32) -> i32>(b"cuDriverGetVersion")?;
        let devices = lib.get::<unsafe extern "system" fn(*mut i32) -> i32>(b"cuDeviceGetCount")?;
        let get = lib.get::<unsafe extern "system" fn(*mut i32, i32) -> i32>(b"cuDeviceGet")?;
        let name =
            lib.get::<unsafe extern "system" fn(*mut i8, i32, i32) -> i32>(b"cuDeviceGetName")?;
        let uuid = lib.get::<unsafe extern "system" fn(*mut u8, i32) -> i32>(b"cuDeviceGetUuid")?;
        ensure!(
            init(0) == 0 && version(&mut driver) == 0 && devices(&mut count) == 0,
            "CUDA initialization failed"
        );
        for id in 0..count {
            let mut handle = 0;
            let mut buf = [0i8; 257];
            let mut bytes = [0; 16];
            if get(&mut handle, id) != 0
                || name(buf.as_mut_ptr(), 256, handle) != 0
                || uuid(bytes.as_mut_ptr(), handle) != 0
            {
                continue;
            }
            gpus.push(Gpu {
                id,
                driver,
                name: CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned(),
                uuid: bytes.iter().map(|b| format!("{b:02x}")).collect(),
            });
        }
    }
    Ok(gpus)
}

pub fn probe() -> Hardware {
    let mut h = Hardware::default();
    h.gpus = match enumerate() {
        Ok(g) => g,
        Err(e) => {
            h.issues.push(e.to_string());
            return h;
        }
    };
    if h.gpus.is_empty() {
        h.issues.push("No NVIDIA GPU".into());
        return h;
    }
    use ort::{
        execution_providers::{CUDAExecutionProvider, TensorRTExecutionProvider},
        session::Session,
    };
    // The provider bridge requires initialization by ONNX Runtime itself.
    let register = |ep| Session::builder()?.with_execution_providers([ep]);
    match register(CUDAExecutionProvider::default().build().error_on_failure()) {
        Ok(_) => h.cuda = true,
        Err(e) => h.issues.push(format!("CUDA: {e}")),
    }
    let trt = (|| -> Result<i32> {
        register(
            TensorRTExecutionProvider::default()
                .build()
                .error_on_failure(),
        )?;
        // Query the version of the same DLL loaded by the registered provider.
        unsafe {
            let core = Library::new("nvinfer_10.dll")?;
            let version = core.get::<unsafe extern "C" fn() -> i32>(b"getInferLibVersion")?;
            Ok(version())
        }
    })();
    match trt {
        Ok(v) => h.tensorrt = Some(v),
        Err(e) => h.issues.push(format!("TensorRT: {e:#}")),
    }
    h
}

impl Hardware {
    pub fn best(&self) -> String {
        if let Some(first) = self.gpus.first() {
            if self.tensorrt.is_some() {
                return format!("tensorrt:{}", first.id);
            }
            if self.cuda {
                return format!("cuda:{}", first.id);
            }
        }
        "cpu".into()
    }
}

#[test]
fn auto_uses_only_detected_providers() {
    let mut hw = Hardware::default();
    assert_eq!(hw.best(), "cpu");
    hw.gpus.push(Gpu {
        id: 1,
        name: "test".into(),
        driver: 1,
        uuid: "id".into(),
    });
    assert_eq!(hw.best(), "cpu");
    hw.cuda = true;
    assert_eq!(hw.best(), "cuda:1");
    hw.tensorrt = Some(101601);
    assert_eq!(hw.best(), "tensorrt:1");
}
