//! Cancelling, and the memory, thread and time limits.

mod common;

use common::*;
use duxx_analytics::{CancelHandle, Engine, Error, Limits, SearchSource, Spill};
use futures::StreamExt;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Hours of work, in one step that produces no rows until the end.
const ENDLESS: &str = "SELECT count(*) FROM generate_series(1, 10000000) a
                       CROSS JOIN generate_series(1, 10000000) b WHERE a.value % 7 = b.value % 5";
/// About 200 MB of distinct groups.
const HUNGRY: &str =
    "SELECT value, count(*) FROM generate_series(1, 4000000) GROUP BY value ORDER BY 2, 1";

fn limits() -> Limits {
    Limits {
        threads: 2,
        ..Limits::default()
    }
}

#[tokio::test]
async fn a_running_query_can_be_cancelled() {
    let f = fixture_with(limits()).await;
    let cancel = CancelHandle::new();
    let mut q = f.open().query_with(ENDLESS, &cancel).await.unwrap();
    assert_eq!(f.engine.active_queries(), 1);
    let canceller = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(200)).await;
        canceller.cancel();
    });
    let start = Instant::now();
    assert_eq!(q.next().await.unwrap().unwrap_err(), Error::Cancelled);
    assert!(start.elapsed() < Duration::from_secs(5));
    assert!(q.next().await.is_none());
    // The work itself ends, not only the stream.
    until_idle(&f.engine).await;
    // A used handle stops new queries at once.
    let e = f.open().query_with(ENDLESS, &cancel).await;
    match e {
        Err(e) => assert_eq!(e, Error::Cancelled),
        Ok(q) => assert_eq!(q.collect().await.unwrap_err(), Error::Cancelled),
    }
    until_idle(&f.engine).await;
}

#[tokio::test]
async fn cancelling_one_query_leaves_others_alone() {
    let f = fixture_with(limits()).await;
    let cancel = CancelHandle::new();
    let doomed = f.open().query_with(ENDLESS, &cancel).await.unwrap();
    let kept = f.open().query("SELECT count(*) FROM orders").await.unwrap();
    cancel.cancel();
    assert_eq!(doomed.collect().await.unwrap_err(), Error::Cancelled);
    assert_eq!(kept.collect().await.unwrap()[0].num_rows(), 1);
}

#[tokio::test]
async fn dropping_the_result_stops_the_work() {
    let f = fixture_with(limits()).await;
    let q = f.open().query(ENDLESS).await.unwrap();
    assert_eq!(f.engine.active_queries(), 1);
    drop(q);
    until_idle(&f.engine).await;
}

#[tokio::test]
async fn the_time_limit_ends_a_query() {
    let f = fixture_with(Limits {
        time: Some(Duration::from_millis(500)),
        threads: 1,
        ..limits()
    })
    .await;
    let start = Instant::now();
    assert_eq!(error(&f.open(), ENDLESS).await, Error::Timeout);
    let took = start.elapsed();
    assert!(took >= Duration::from_millis(450), "{took:?}");
    assert!(took < Duration::from_secs(5), "{took:?}");
    until_idle(&f.engine).await;
    // A reader that stalls runs into it as well.
    let mut q = f
        .open()
        .query("SELECT * FROM generate_series(1, 10000000)")
        .await
        .unwrap();
    q.next().await.unwrap().unwrap();
    tokio::time::sleep(Duration::from_millis(700)).await;
    assert_eq!(q.next().await.unwrap().unwrap_err(), Error::Timeout);
}

#[tokio::test]
async fn a_slow_embedding_does_not_outlast_the_time_limit() {
    let engine = Engine::new(Limits {
        time: Some(Duration::from_millis(300)),
        ..limits()
    })
    .unwrap();
    let slow = SearchSource::new(store(), |t: &str| {
        std::thread::sleep(Duration::from_secs(3));
        Ok(embed(t))
    });
    engine.register_search("slow", slow).unwrap();
    let s = engine
        .session(Arc::new(duxx_analytics::AllowAll))
        .with_agent_key("alice");
    let start = Instant::now();
    let e = error(&s, "SELECT * FROM search('slow', 'x', 3)").await;
    assert_eq!(e, Error::Timeout);
    assert!(start.elapsed() < Duration::from_secs(2));
}

#[tokio::test]
async fn the_memory_limit_ends_a_query_and_not_the_engine() {
    let f = fixture_with(Limits {
        memory_bytes: 20 << 20,
        ..limits()
    })
    .await;
    assert_eq!(error(&f.open(), HUNGRY).await, Error::MemoryLimit);
    until_idle(&f.engine).await;
    let n = "SELECT count(*) FROM generate_series(1, 4000000)";
    assert_eq!(cells(&f.open(), n).await, [["4000000"]]);
}

#[tokio::test]
async fn search_results_count_towards_the_memory_limit() {
    let f = fixture_with(Limits {
        memory_bytes: 512,
        ..limits()
    })
    .await;
    let e = error(&f.open(), "SELECT * FROM search('memories', 'refund', 30)").await;
    assert_eq!(e, Error::MemoryLimit);
}

#[tokio::test]
async fn spilling_needs_permission_and_stays_in_its_folder() {
    let dir = tempfile::tempdir().unwrap();
    let engine = Engine::new(Limits {
        memory_bytes: 40 << 20,
        spill: Some(Spill {
            directory: dir.path().to_path_buf(),
            max_bytes: 1 << 30,
        }),
        time: Some(Duration::from_secs(120)),
        ..limits()
    })
    .unwrap();
    let s = engine.session(Arc::new(duxx_analytics::AllowAll));
    let q = s.query(HUNGRY).await.unwrap();
    let (mut n, mut used_disk) = (0, false);
    let mut q = q;
    while let Some(b) = q.next().await {
        n += b.unwrap().num_rows();
        used_disk |= std::fs::read_dir(dir.path()).unwrap().next().is_some();
    }
    assert_eq!(n, 4_000_000);
    assert!(used_disk, "expected temporary files in the given folder");
}

#[test]
fn limits_of_zero_are_refused() {
    for bad in [
        Limits {
            threads: 0,
            ..limits()
        },
        Limits {
            memory_bytes: 0,
            ..limits()
        },
        Limits {
            search_rows: 0,
            ..limits()
        },
    ] {
        assert!(matches!(Engine::new(bad), Err(Error::Setup(_))));
    }
}

#[tokio::test]
async fn the_thread_limit_sets_how_far_a_query_is_split() {
    for threads in [1, 3] {
        let f = fixture_with(Limits {
            threads,
            ..limits()
        })
        .await;
        let plan = text(
            &f.open(),
            "EXPLAIN SELECT city, count(*) FROM orders GROUP BY city",
        )
        .await;
        let split = plan.contains(&format!("RoundRobinBatch({threads})"))
            || plan.contains(&format!("], {threads})"));
        assert_eq!(split, threads > 1, "{threads}: {plan}");
        assert!(!plan.contains("16"), "{plan}");
    }
}
