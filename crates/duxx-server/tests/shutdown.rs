//! `duxx-server` shuts down cleanly on SIGTERM (`docker stop`, systemd,
//! Kubernetes), not only on Ctrl+C: it exits 0 and saves its indexes.

#![cfg(unix)]

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn connect(port: u16) -> TcpStream {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match TcpStream::connect(("127.0.0.1", port)) {
            Ok(s) => return s,
            Err(_) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(100)),
            Err(e) => panic!("server never accepted connections: {e}"),
        }
    }
}

fn send_term(child: &Child) {
    let status = Command::new("kill")
        .args(["-TERM", &child.id().to_string()])
        .status()
        .unwrap();
    assert!(status.success());
}

fn wait_exit(child: &mut Child) -> std::process::ExitStatus {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            return status;
        }
        if Instant::now() > deadline {
            child.kill().ok();
            panic!("server did not exit within 30s of SIGTERM");
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn has_file_ending(dir: &Path, suffix: &str) -> bool {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| {
            let p = e.path();
            if p.is_dir() {
                has_file_ending(&p, suffix)
            } else {
                p.to_string_lossy().ends_with(suffix)
            }
        })
}

#[test]
fn sigterm_drains_and_saves_indexes() {
    let data = tempfile::tempdir().unwrap();
    let port = free_port();
    let mut child = Command::new(env!("CARGO_BIN_EXE_duxx-server"))
        .args([
            "--addr",
            &format!("127.0.0.1:{port}"),
            "--storage",
            &format!("dir:{}", data.path().display()),
            "--drain-secs",
            "2",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();

    let mut conn = connect(port);
    conn.write_all(b"*3\r\n$8\r\nREMEMBER\r\n$5\r\nalice\r\n$5\r\nhello\r\n")
        .unwrap();
    let mut reply = [0u8; 16];
    let n = conn.read(&mut reply).unwrap();
    assert!(
        reply[..n].starts_with(b":"),
        "REMEMBER replied {:?}",
        &reply[..n]
    );
    drop(conn);

    send_term(&child);
    let status = wait_exit(&mut child);
    assert!(
        status.success(),
        "SIGTERM must trigger the graceful shutdown (exit 0), got {status:?}"
    );
    // The HNSW dump is written only on a graceful shutdown.
    assert!(
        has_file_ending(data.path(), ".hnsw.graph"),
        "vector index was not saved on SIGTERM"
    );
}
