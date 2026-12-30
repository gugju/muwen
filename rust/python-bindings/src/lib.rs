use pyo3::prelude::*;
use std::path::PathBuf;

#[pyfunction]
fn fingerprint(py: Python<'_>, path: PathBuf) -> PyResult<String> {
    Ok(py.allow_threads(|| vision_core::fingerprint(&path))?)
}

#[pyfunction]
fn scan(py: Python<'_>, paths: Vec<PathBuf>, labels: PathBuf) -> Vec<vision_core::ScanRow> {
    py.allow_threads(|| vision_core::scan(&paths, &labels))
}

#[pyfunction]
fn label(line: &str) -> Option<(usize, Vec<f64>)> {
    vision_core::label(line)
}

#[pyfunction]
fn thumbnail(
    py: Python<'_>,
    path: PathBuf,
    w: u32,
    h: u32,
) -> PyResult<(u32, u32, Bound<'_, pyo3::types::PyBytes>)> {
    let img = py
        .allow_threads(|| vision_core::thumbnail(&path, w, h))
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok((
        img.width(),
        img.height(),
        pyo3::types::PyBytes::new(py, img.as_raw()),
    ))
}

#[pymodule]
fn vision_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("API_VERSION", 2)?;
    m.add_function(wrap_pyfunction!(fingerprint, m)?)?;
    m.add_function(wrap_pyfunction!(scan, m)?)?;
    m.add_function(wrap_pyfunction!(label, m)?)?;
    m.add_function(wrap_pyfunction!(thumbnail, m)?)?;
    Ok(())
}
