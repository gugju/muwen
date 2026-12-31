mod cache;
mod hardware;
mod yolo;
use anyhow::{ensure, Context, Result};
use image::RgbImage;
use ort::{
    execution_providers::{CUDAExecutionProvider, TensorRTExecutionProvider},
    session::Session,
    value::Tensor,
};
use serde::Deserialize;
use serde_json::json;
use std::{
    collections::HashMap,
    env, fs,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use yolo::{Head, Letterbox};

#[derive(Deserialize)]
struct Manifest {
    format: String,
    model: String,
    sha256: String,
    names: HashMap<String, String>,
    task: String,
    input: [usize; 4],
}

struct Engine {
    session: Session,
    meta: Manifest,
    conf: f32,
    device: String,
    cache: &'static str,
}
impl Engine {
    fn load(root: &Path, dll: &Path, device: String, conf: f32) -> Result<Self> {
        let meta: Manifest = serde_json::from_slice(&fs::read(root.join("manifest.json"))?)?;
        ensure!(
            meta.format == "onnx"
                && meta.model == "model.onnx"
                && matches!(meta.task.as_str(), "detect" | "segment"),
            "expected YOLO ONNX bundle"
        );
        let n = meta.input[3];
        ensure!(
            (32..=2048).contains(&n) && meta.input == [1, 3, n, n],
            "invalid input"
        );
        ensure!(
            !meta.names.is_empty()
                && (0..meta.names.len()).all(|i| meta.names.contains_key(&i.to_string())),
            "invalid class map"
        );
        let path = root.join(&meta.model);
        ensure!(
            vision_core::fingerprint(&path)? == meta.sha256,
            "model checksum mismatch"
        );
        ensure!(
            dll.is_absolute() && dll.is_file(),
            "onnxruntime.dll missing"
        );
        ort::init_from(dll.to_string_lossy()).commit()?;
        let hw = (device == "auto" || device.starts_with("tensorrt")).then(hardware::probe);
        let device = if device == "auto" {
            hw.as_ref().unwrap().best()
        } else {
            device
        };
        let mut cache = None;
        let mut builder = Session::builder()?.with_intra_threads(4)?;
        if device != "cpu" {
            let (kind, idx) = device.split_once(':').unwrap_or((&device, "0"));
            let id = idx.parse::<i32>()?;
            ensure!(id >= 0, "invalid GPU index");
            let ep = match kind {
                "cuda" => CUDAExecutionProvider::default().with_device_id(id).build(),
                "tensorrt" => {
                    let hw = hw.as_ref().context("missing GPU information")?;
                    let version = hw
                        .tensorrt
                        .with_context(|| format!("TensorRT unavailable: {:?}", hw.issues))?;
                    let gpu = hw
                        .gpus
                        .iter()
                        .find(|gpu| gpu.id == id)
                        .context("missing NVIDIA GPU")?;
                    let store = cache::Cache::open(&meta.sha256, gpu, version, dll)?;
                    let dir = store.path.to_string_lossy();
                    let ep = TensorRTExecutionProvider::default()
                        .with_device_id(id)
                        .with_max_workspace_size(1 << 30)
                        .with_engine_cache(true)
                        .with_engine_cache_path(&dir)
                        .with_timing_cache(true)
                        .with_timing_cache_path(&dir)
                        .build();
                    cache = Some(store);
                    ep
                }
                _ => anyhow::bail!("device must be cpu, cuda:N or tensorrt:N"),
            };
            builder = builder.with_execution_providers([ep.error_on_failure()])?;
        }
        let session = builder.commit_from_file(path)?;
        ensure!(
            session.inputs.len() == 1
                && session.outputs.len() == if meta.task == "segment" { 2 } else { 1 },
            "unexpected model outputs"
        );
        Ok(Self {
            session,
            meta,
            conf,
            device,
            cache: match cache {
                Some(c) => c.finish()?,
                None => "off",
            },
        })
    }

    fn predict(&mut self, img: &mut RgbImage, draw: bool) -> Result<serde_json::Value> {
        let start = Instant::now();
        let (lb, data) = Letterbox::prepare(img, self.meta.input[3]);
        let input = Tensor::from_array((self.meta.input, data))?;
        let before = Instant::now();
        let out = self.session.run(ort::inputs![input])?;
        let inference = before.elapsed().as_secs_f64() * 1000.;
        let (dims, data) = out[0].try_extract_tensor::<f32>()?;
        let proto = if out.len() == 2 {
            let (shape, values) = out[1].try_extract_tensor::<f32>()?;
            Some((&shape[..], values))
        } else {
            None
        };
        let head = Head {
            dims,
            data,
            proto,
            classes: self.meta.names.len(),
        };
        let detections = head.decode(&lb, self.conf, draw.then_some(img))?;
        Ok(
            json!({"detections":detections,"device":self.device,"inference_ms":inference,"total_ms":start.elapsed().as_secs_f64()*1000.}),
        )
    }
}

fn stream(mut engine: Engine) -> Result<()> {
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    writeln!(
        output,
        "{}",
        json!({"ready":true,"device":engine.device,"cache":engine.cache})
    )?;
    output.flush()?;
    loop {
        let mut header = [0; 8];
        if input.read(&mut header[..1])? == 0 {
            return Ok(());
        }
        input.read_exact(&mut header[1..])?;
        let w = u32::from_le_bytes(header[..4].try_into()?);
        let h = u32::from_le_bytes(header[4..].try_into()?);
        ensure!(
            w > 0 && h > 0 && w as u64 * h as u64 <= 34_000_000,
            "invalid frame dimensions"
        );
        let mut buf = vec![0; (w * h * 3) as usize];
        input.read_exact(&mut buf)?;
        for pixel in buf.chunks_exact_mut(3) {
            pixel.swap(0, 2);
        }
        let mut img = RgbImage::from_raw(w, h, buf).context("frame")?;
        writeln!(output, "{}", engine.predict(&mut img, false)?)?;
        output.flush()?;
    }
}

fn main() -> Result<()> {
    let exe = env::current_exe()?;
    let dir = exe.parent().context("missing executable directory")?;
    let mut root = dir.to_owned();
    let mut dll = dir.join("onnxruntime.dll");
    let mut stream_mode = false;
    let mut probe = false;
    let mut file = None;
    let mut conf = 0.25;
    let mut device = String::from("cpu");
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--probe" => probe = true,
            "--stream" => stream_mode = true,
            "--bundle" => root = PathBuf::from(args.next().context("missing bundle")?),
            "--ort" => dll = PathBuf::from(args.next().context("missing dll")?),
            "--conf" => conf = args.next().context("missing threshold")?.parse::<f32>()?,
            "--device" => device = args.next().context("missing device")?,
            _ if !arg.starts_with('-') && file.is_none() => file = Some(arg),
            _ => anyhow::bail!("unexpected argument {arg}"),
        }
    }
    hardware::configure_paths(dir, &dll)?;
    if probe {
        ensure!(dll.is_file(), "onnxruntime.dll missing");
        ort::init_from(dll.to_string_lossy()).commit()?;
        println!("{}", serde_json::to_string(&hardware::probe())?);
        return Ok(());
    }
    ensure!(conf > 0. && conf <= 1., "invalid threshold");
    ensure!(
        stream_mode != file.is_some(),
        "usage: vision-runtime.exe IMAGE [--conf 0.25] [--device auto|cpu|cuda:0|tensorrt:0]"
    );
    let mut engine = Engine::load(&root, &dll, device, conf)?;
    if stream_mode {
        return stream(engine);
    }
    let mut img = image::ImageReader::open(file.unwrap())?
        .with_guessed_format()?
        .decode()?
        .into_rgb8();
    let mut result = engine.predict(&mut img, true)?;
    result["cache"] = json!(engine.cache);
    result["names"] = json!(engine.meta.names);
    let output = root.join("predictions");
    fs::create_dir_all(&output)?;
    let name = format!(
        "run-{}-{}",
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos(),
        std::process::id()
    );
    let run = output.join(name);
    fs::create_dir(&run)?;
    img.save(run.join("preview.png"))?;
    fs::write(
        run.join("results.json"),
        serde_json::to_vec_pretty(&result)?,
    )?;
    println!("{}", run.display());
    Ok(())
}
