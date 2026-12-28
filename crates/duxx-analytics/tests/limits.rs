//! Cancelling, and the limits on memory, threads, time and queries at once.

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

/// A grouping below a sort must not take the memory that the sort needs to merge
/// its files.
#[tokio::test]
async fn a_sort_after_a_grouping_finds_memory_to_merge() {
    let dir = tempfile::tempdir().unwrap();
    let engine = Engine::new(Limits {
        memory_bytes: 64 << 20,
        threads: 4,
        spill: Some(Spill {
            directory: dir.path().to_path_buf(),
            max_bytes: 1 << 30,
        }),
        time: Some(Duration::from_secs(120)),
        ..limits()
    })
    .unwrap();
    let s = engine.session(Arc::new(duxx_analytics::AllowAll));
    let sql = "SELECT max(r) FROM (SELECT row_number() OVER (ORDER BY n, k) AS r FROM
               (SELECT k, count(*) AS n FROM (SELECT md5(value::text) AS k
               FROM generate_series(1, 250000)) GROUP BY k))";
    for _ in 0..8 {
        assert_eq!(cells(&s, sql).await, [["250000"]]);
        until_idle(&engine).await;
    }
}

/// The first half of a grouping stops collecting when that saves nothing, and
/// then holds no memory. The second half gets it before it turns to the disk.
#[tokio::test]
async fn a_grouping_that_fits_does_not_use_the_disk() {
    let dir = tempfile::tempdir().unwrap();
    let engine = Engine::new(Limits {
        memory_bytes: 256 << 20,
        threads: 4,
        spill: Some(Spill {
            directory: dir.path().to_path_buf(),
            max_bytes: 1,
        }),
        time: Some(Duration::from_secs(120)),
        ..limits()
    })
    .unwrap();
    let s = engine.session(Arc::new(duxx_analytics::AllowAll));
    // Far more rows than the first half looks at before it stops, and more
    // groups than fit into equal shares.
    let sql = "SELECT count(*) FROM (SELECT k, count(*) FROM (SELECT md5(value::text) AS k
               FROM generate_series(1, 800000)) GROUP BY k)";
    // On a busy computer the first half may still hold memory when the second
    // needs it, and then the disk is right. With equal shares it always is.
    for _ in 0..8 {
        let answer = match s.query(sql).await {
            Ok(q) => q.collect().await,
            Err(e) => Err(e),
        };
        match answer {
            Ok(_) => return,
            Err(e) => assert_eq!(e, Error::DiskLimit),
        }
        until_idle(&engine).await;
    }
    panic!("it asked for the disk every time");
}

#[tokio::test]
async fn too_little_room_on_the_disk_is_said() {
    let dir = tempfile::tempdir().unwrap();
    let engine = Engine::new(Limits {
        memory_bytes: 40 << 20,
        spill: Some(Spill {
            directory: dir.path().to_path_buf(),
            max_bytes: 4 << 20,
        }),
        time: Some(Duration::from_secs(120)),
        ..limits()
    })
    .unwrap();
    let s = engine.session(Arc::new(duxx_analytics::AllowAll));
    assert_eq!(error(&s, HUNGRY).await, Error::DiskLimit);
    until_idle(&engine).await;
}

/// A long text in one row is no larger than the statement itself.
#[tokio::test]
async fn a_long_text_can_be_written_where_it_comes_once() {
    let engine = Engine::new(Limits {
        memory_bytes: 40 << 20,
        ..limits()
    })
    .unwrap();
    let s = engine.session(Arc::new(duxx_analytics::AllowAll));
    let long = "x".repeat(200_000);
    for sql in [
        format!("SELECT length(a) FROM (SELECT '{long}' AS a)"),
        format!("SELECT length(column2) FROM (VALUES (1, '{long}'))"),
        format!("SELECT length(a) FROM (SELECT '{long}' AS a UNION ALL SELECT 'y') ORDER BY 1 DESC LIMIT 1"),
    ] {
        assert_eq!(cells(&s, &sql).await, [["200000"]], "{}", &sql[..40]);
    }
    let first = s.query(&format!("SELECT '{long}' AS a")).await.unwrap();
    assert_eq!(first.collect().await.unwrap()[0].num_rows(), 1);
    // The same text for each row of a table is still too much.
    for sql in [
        format!("SELECT '{long}' || value FROM generate_series(1, 100000)"),
        format!("SELECT max(a || value) FROM (SELECT '{long}' AS a), generate_series(1, 100000)"),
        format!(
            "SELECT min(CASE WHEN value > 5 THEN '{long}' END) FROM generate_series(1, 100000)"
        ),
    ] {
        assert_eq!(error(&s, &sql).await, Error::MemoryLimit, "{}", &sql[..40]);
    }
    until_idle(&engine).await;
}

#[test]
fn limits_of_zero_are_refused() {
    for bad in [
        Limits {
            threads: 0,
            ..limits()
        },
        Limits {
            queries: 0,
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

/// An engine on which one query runs at a time.
async fn one_at_a_time(time: Option<Duration>) -> Fixture {
    fixture_with(Limits {
        queries: 1,
        time,
        ..limits()
    })
    .await
}

#[tokio::test]
async fn queries_over_the_limit_wait_their_turn() {
    let f = one_at_a_time(None).await;
    let first = f.open().query(ENDLESS).await.unwrap();
    let (s, count) = (f.open(), "SELECT count(*) FROM orders");
    let second = tokio::spawn(async move { cells(&s, count).await });
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(!second.is_finished());
    assert_eq!(f.engine.active_queries(), 1);
    // Dropping the first makes room, without anyone asking again.
    drop(first);
    let second = tokio::time::timeout(Duration::from_secs(20), second).await;
    assert_eq!(second.unwrap().unwrap(), [["60"]]);
    until_idle(&f.engine).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn never_more_than_the_limit_at_once_and_all_get_through() {
    let f = fixture_with(Limits {
        queries: 3,
        ..limits()
    })
    .await;
    let all: Vec<_> = (0..40)
        .map(|i| {
            let s = f.open();
            tokio::spawn(async move {
                // Failing queries must give up their place too.
                let sql = match i % 4 {
                    0 => "SELECT nothing FROM orders",
                    1 => "SELECT 1 / (id - id) FROM orders",
                    _ => "SELECT count(*) FROM generate_series(1, 300000)",
                };
                match s.query(sql).await {
                    Ok(q) => q.collect().await.is_ok(),
                    Err(_) => false,
                }
            })
        })
        .collect();
    let mut most = 0;
    while !all.iter().all(|t| t.is_finished()) {
        most = most.max(f.engine.active_queries());
        tokio::time::sleep(Duration::from_micros(200)).await;
    }
    let mut worked = 0;
    for t in all {
        worked += usize::from(t.await.unwrap());
    }
    assert_eq!(worked, 20);
    assert!((2..=3).contains(&most), "{most} at once");
    until_idle(&f.engine).await;
}

#[tokio::test]
async fn waiting_counts_towards_the_time_limit() {
    let f = one_at_a_time(Some(Duration::from_secs(2))).await;
    // Rows that nobody reads hold a place, here until the 2 seconds are over.
    let held = f
        .open()
        .query("SELECT * FROM generate_series(1, 10000000)")
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_secs(1)).await;
    // This gets its turn after 1 second. If only running counted, it would
    // then have 2 more.
    let start = Instant::now();
    assert_eq!(error(&f.open(), ENDLESS).await, Error::Timeout);
    let took = start.elapsed();
    assert!(took >= Duration::from_millis(1900), "{took:?}");
    assert!(took < Duration::from_millis(2700), "{took:?}");
    drop(held);
    until_idle(&f.engine).await;
}

#[tokio::test]
async fn a_waiting_query_can_be_cancelled_or_dropped() {
    let f = one_at_a_time(None).await;
    let first = f.open().query(ENDLESS).await.unwrap();

    let cancel = CancelHandle::new();
    let (s, handle) = (f.open(), cancel.clone());
    let waiting = tokio::spawn(async move { s.query_with("SELECT 1", &handle).await.err() });
    // One the caller stops waiting for must not take a turn later.
    let short = Duration::from_millis(200);
    let given_up = tokio::time::timeout(short, async { f.open().query(ENDLESS).await.err() });
    assert!(given_up.await.is_err());
    assert!(!waiting.is_finished());
    cancel.cancel();
    assert_eq!(waiting.await.unwrap(), Some(Error::Cancelled));

    drop(first);
    assert_eq!(cells(&f.open(), "SELECT 1").await, [["1"]]);
    until_idle(&f.engine).await;
}

#[tokio::test]
async fn joins_that_give_out_rows_for_hours_can_be_stopped() {
    let f = fixture_with(limits()).await;
    for sql in [
        // One batch of the second side matches billions of rows of the first.
        ENDLESS,
        "SELECT count(*) FROM generate_series(1, 1000000) a CROSS JOIN generate_series(1, 10000000) b",
        "SELECT count(*) FROM generate_series(1, 1000000) a JOIN generate_series(1, 10000000) b
         ON a.value < b.value + 5000000",
        "SELECT count(a.value + b.value) FROM generate_series(1, 1000000) a
         LEFT JOIN generate_series(1, 10000000) b ON a.value % 3 = b.value % 3 AND a.value + b.value < 0",
        "SELECT count(*) FROM generate_series(1, 1000000) a
         JOIN generate_series(1, 10000000) b ON a.value * b.value < 0",
    ] {
        let q = f.open().query(sql).await.unwrap();
        // Long enough to be in the middle of the join.
        tokio::time::sleep(Duration::from_millis(1500)).await;
        assert_eq!(f.engine.active_queries(), 1, "{sql}");
        drop(q);
        let start = Instant::now();
        until_idle(&f.engine).await;
        println!("{:?} to stop {sql}", start.elapsed());
    }
}
