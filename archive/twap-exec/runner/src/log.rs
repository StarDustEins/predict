use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use twap_engine::now_rfc3339;

static LOG_FILE: OnceLock<Mutex<File>> = OnceLock::new();

pub fn init(path: &Path) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let file = OpenOptions::new().create(true).append(true).open(path)?;
    let _ = LOG_FILE.set(Mutex::new(file));
    write_line(&format!("日志文件 {}", path.display()));
    Ok(())
}

pub fn write_line(message: &str) {
    let line = format!("{} {message}", now_rfc3339());
    println!("{line}");
    let Some(file) = LOG_FILE.get() else {
        return;
    };
    if let Ok(mut handle) = file.lock() {
        let _ = writeln!(handle, "{line}");
        let _ = handle.flush();
    }
}

#[macro_export]
macro_rules! logln {
    ($($arg:tt)*) => {{
        $crate::log::write_line(&format!($($arg)*));
    }};
}
