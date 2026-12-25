//! `duxx-grpc` shuts down cleanly on SIGTERM (`docker stop`, systemd,
//! Kubernetes), not only on Ctrl+C.

#![cfg(unix)]

use std::net::{TcpListener, TcpStream};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[test]
fn sigterm_exits_cleanly() {
    let data = std::env::temp_dir().join(format!("duxx-grpc-sigterm-{}", std::process::id()));
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut child = Command::new(env!("CARGO_BIN_EXE_duxx-grpc"))
        .args([
            "--addr",
            &format!("127.0.0.1:{port}"),
            "--storage",
            &format!("dir:{}", data.display()),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();

    let deadline = Instant::now() + Duration::from_secs(30);
    while TcpStream::connect(("127.0.0.1", port)).is_err() {
        assert!(
            Instant::now() < deadline,
            "duxx-grpc never started listening"
        );
        std::thread::sleep(Duration::from_millis(100));
    }

    let kill = Command::new("kill")
        .args(["-TERM", &child.id().to_string()])
        .status()
        .unwrap();
    assert!(kill.success());

    let deadline = Instant::now() + Duration::from_secs(30);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if Instant::now() > deadline {
            child.kill().ok();
            panic!("duxx-grpc did not exit within 30s of SIGTERM");
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    std::fs::remove_dir_all(&data).ok();
    assert!(
        status.success(),
        "SIGTERM must trigger the graceful shutdown (exit 0), got {status:?}"
    );
}
