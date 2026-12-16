use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction]
fn rolling_mean_std<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    window: usize,
) -> PyResult<(&'py PyArray1<f64>, &'py PyArray1<f64>)> {
    if window == 0 {
        return Err(PyValueError::new_err("window must be >= 1"));
    }
    let values = x.as_array();
    let count = values.len();
    let mut means = vec![f64::NAN; count];
    let mut stds = vec![f64::NAN; count];
    if window <= count {
        let window_float = window as f64;
        for index in (window - 1)..count {
            let start = index + 1 - window;
            let mut total = 0.0f64;
            let mut valid = true;
            for offset in start..=index {
                let value = values[offset];
                if !value.is_finite() {
                    valid = false;
                    break;
                }
                total += value;
            }
            if !valid {
                continue;
            }
            let mean = total / window_float;
            let mut squared = 0.0f64;
            for offset in start..=index {
                let diff = values[offset] - mean;
                squared += diff * diff;
            }
            means[index] = mean;
            stds[index] = (squared / window_float).sqrt();
        }
    }
    Ok((means.into_pyarray(py), stds.into_pyarray(py)))
}

#[pymodule]
fn upwell_kernels(_py: Python<'_>, module: &PyModule) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(rolling_mean_std, module)?)?;
    module.add("__version__", "0.1.0")?;
    Ok(())
}
