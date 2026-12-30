use sha2::{Digest, Sha256};
use std::fs::File;
use std::io;
use std::path::Path;

pub fn fingerprint(path: &Path) -> io::Result<String> {
    let mut hasher = Sha256::new();
    io::copy(&mut File::open(path)?, &mut hasher)?;
    Ok(format!("{:x}", hasher.finalize()))
}

use rayon::prelude::*;
use std::path::PathBuf;

// Indexed parallel iteration preserves the dataset's sort order, including failed rows.
pub type ScanRow = (Option<String>, Option<PathBuf>);

fn latest(path: &Path, labels: &Path) -> Option<PathBuf> {
    let mut latest = None;
    let mut best = None;
    for ext in ["txt", "xml", "json"] {
        let candidate = labels.join(path.with_extension(ext).file_name()?);
        if let Ok(info) = candidate.metadata() {
            let key = (info.modified().ok()?, ext == "json");
            if info.is_file() && Some(key) > best {
                latest = Some(candidate);
                best = Some(key);
            }
        }
    }
    latest
}

pub fn scan(paths: &[PathBuf], labels: &Path) -> Vec<ScanRow> {
    paths
        .par_iter()
        .map(|p| (fingerprint(p).ok(), latest(p, labels)))
        .collect()
}

pub fn label(line: &str) -> Option<(usize, Vec<f64>)> {
    let mut fields = line.split_whitespace();
    let id = fields.next()?.parse().ok()?;
    let coords: Vec<f64> = fields
        .map(|field| field.parse().ok())
        .collect::<Option<_>>()?;
    if coords.iter().all(|v| (0.0..=1.0).contains(v)) {
        Some((id, coords))
    } else {
        None
    }
}

pub fn thumbnail(path: &Path, w: u32, h: u32) -> image::ImageResult<image::RgbImage> {
    let img = image::ImageReader::open(path)?
        .with_guessed_format()?
        .decode()?;
    if img.width() <= w && img.height() <= h {
        return Ok(img.into_rgb8());
    }
    Ok(img.thumbnail(w, h).into_rgb8())
}

#[test]
fn test_labels() {
    assert_eq!(label("2 0 .8 1 1e-1"), Some((2, vec![0., 0.8, 1., 0.1])));
    assert_eq!(label("2 NaN"), None);
    assert_eq!(label("2 -0.1"), None);
}
