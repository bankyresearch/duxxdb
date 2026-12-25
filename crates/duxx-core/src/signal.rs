//! Waiting for a request to shut the process down.
//!
//! Servers stop on any of the ways an operator or a supervisor asks them
//! to, so the connection drain and the index save always run:
//!
//! - Unix: `SIGINT` (Ctrl+C) and `SIGTERM` (`docker stop`, systemd,
//!   Kubernetes pod termination, `kill`).
//! - Windows: Ctrl+C, Ctrl+Break, closing the console window, and system
//!   logoff or shutdown. Windows allows only a few seconds after a close or
//!   shutdown event, so a long drain may be cut short there.

/// Wait until the process is asked to shut down, and return the name of
/// the request (for example `"SIGTERM"`), for logging.
///
/// If a handler cannot be installed, that request is logged to stderr and
/// the others are still honoured.
pub async fn shutdown_signal() -> &'static str {
    imp::wait().await
}

#[cfg(unix)]
mod imp {
    use tokio::signal::unix::{signal, SignalKind};

    pub(super) async fn wait() -> &'static str {
        let mut term = match signal(SignalKind::terminate()) {
            Ok(s) => s,
            Err(e) => {
                eprintln!(
                    "duxx: cannot listen for SIGTERM ({e}); only Ctrl+C will stop gracefully"
                );
                let _ = tokio::signal::ctrl_c().await;
                return "SIGINT";
            }
        };
        tokio::select! {
            _ = tokio::signal::ctrl_c() => "SIGINT",
            _ = term.recv() => "SIGTERM",
        }
    }
}

#[cfg(windows)]
mod imp {
    use tokio::signal::windows;

    pub(super) async fn wait() -> &'static str {
        let mut brk = windows::ctrl_break().ok();
        let mut close = windows::ctrl_close().ok();
        let mut shutdown = windows::ctrl_shutdown().ok();
        let mut logoff = windows::ctrl_logoff().ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => "Ctrl+C",
            Some(_) = async { brk.as_mut()?.recv().await } => "Ctrl+Break",
            Some(_) = async { close.as_mut()?.recv().await } => "console close",
            Some(_) = async { shutdown.as_mut()?.recv().await } => "system shutdown",
            Some(_) = async { logoff.as_mut()?.recv().await } => "logoff",
        }
    }
}

#[cfg(not(any(unix, windows)))]
mod imp {
    pub(super) async fn wait() -> &'static str {
        let _ = tokio::signal::ctrl_c().await;
        "Ctrl+C"
    }
}
