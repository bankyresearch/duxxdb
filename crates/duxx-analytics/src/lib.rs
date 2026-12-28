//! # duxx-analytics
//!
//! An **experimental** read-only SQL engine for DuxxDB, built on
//! [Apache DataFusion](https://datafusion.apache.org). It runs SQL over
//! Parquet files and rows that the host hands over, and lets a query join
//! them with DuxxDB's hybrid (vector plus keyword) memory search.
//!
//! Only its Python package depends on this crate; the memory store and its
//! servers are unaffected by it. The design and its limits are described in
//! `docs/ANALYTICS_ENGINE.md`.
//!
//! ```no_run
//! use duxx_analytics::{AllowList, Engine, Limits, SearchSource};
//! use duxx_memory::MemoryStore;
//! use futures::StreamExt;
//! use std::sync::Arc;
//!
//! # async fn demo(store: MemoryStore) -> Result<(), Box<dyn std::error::Error>> {
//! let engine = Engine::new(Limits::default())?;
//! engine.register_parquet("orders", "./data/orders").await?;
//! engine.register_search(
//!     "memories",
//!     SearchSource::new(store, |text: &str| Ok(vec![text.len() as f32; 128])),
//! )?;
//!
//! // The host decides what this caller may see and which agent they are.
//! let policy = AllowList::new().table("orders")?.search("memories")?;
//! let session = engine.session(Arc::new(policy)).with_agent_key("alice");
//!
//! let mut rows = session
//!     .query(
//!         "SELECT o.id, m.text, m.score
//!          FROM search('memories', 'late refund', 10) m
//!          JOIN orders o ON o.memory_id = m.id
//!          ORDER BY m.rank",
//!     )
//!     .await?;
//! while let Some(batch) = rows.next().await {
//!     println!("{} rows", batch?.num_rows());
//! }
//! # Ok(()) }
//! ```

mod catalog;
mod engine;
mod error;
mod memory;
mod name;
mod parquet;
mod policy;
mod pool;
mod query;
mod rows;
mod search;
mod statement;
mod store;
mod time;

/// The Arrow version whose types this crate's API uses.
pub use arrow;

pub use engine::{Engine, Limits, Session, Spill};
pub use error::{Error, Result};
pub use name::Name;
pub use policy::{AccessPolicy, AllowAll, AllowList, DenyAll, PolicyError, Resource};
pub use query::{CancelHandle, Query};
pub use rows::{Comparison, Condition, RowBatches, RowSource, RowsError};
pub use search::{EmbedError, SearchSource};
