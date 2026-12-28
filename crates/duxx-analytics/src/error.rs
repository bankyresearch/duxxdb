use datafusion::error::DataFusionError;

pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Why a call or a query failed.
///
/// Messages are safe to show to the person who wrote the SQL: they never hold
/// a path on the host or the text of a storage or embedding error. Those
/// details go to the `tracing` log instead.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The host passed something unusable (a bad name, a missing file, ...).
    #[error("{0}")]
    Setup(String),
    /// The statement is not a read-only query.
    #[error("not allowed: {0}")]
    Refused(String),
    /// The SQL is malformed, or names something that does not exist for this
    /// session.
    #[error("{0}")]
    Sql(String),
    /// The query started and then failed, for example on a bad cast.
    #[error("{0}")]
    Execution(String),
    /// Table data could not be read.
    #[error("could not read table data")]
    Storage,
    /// The search or the embedding of its text failed.
    #[error("search failed")]
    Search,
    /// The engine's memory limit was reached.
    #[error("the query needs more memory than the engine allows")]
    MemoryLimit,
    /// The query filled the room for temporary files,
    /// [`Spill::max_bytes`](crate::Spill::max_bytes).
    #[error("the query needs more temporary room on the disk than the engine allows")]
    DiskLimit,
    /// The time limit passed.
    #[error("the query took longer than the time limit")]
    Timeout,
    /// The query was cancelled through its [`CancelHandle`](crate::CancelHandle).
    #[error("the query was cancelled")]
    Cancelled,
    /// A bug in this crate or below it.
    #[error("internal error in the analytics engine")]
    Internal,
}

/// Marks a failure inside a search source on its way through DataFusion.
#[derive(Debug, thiserror::Error)]
#[error("search failed")]
pub(crate) struct SearchFailed;

/// Marks a failure of a host's own rows; becomes [`Error::Storage`].
#[derive(Debug, thiserror::Error)]
#[error("could not read table data")]
pub(crate) struct StorageFailed;

impl From<DataFusionError> for Error {
    fn from(e: DataFusionError) -> Self {
        let out = match e.find_root() {
            DataFusionError::ResourcesExhausted(_) => Error::MemoryLimit,
            DataFusionError::SQL(p, _) => Error::Sql(p.to_string()),
            DataFusionError::Plan(m) => Error::Sql(m.clone()),
            DataFusionError::SchemaError(s, _) => Error::Sql(s.to_string()),
            DataFusionError::NotImplemented(m) => Error::Sql(format!("not supported: {m}")),
            DataFusionError::Execution(m) => Error::Execution(m.clone()),
            DataFusionError::ArrowError(a, _) => Error::Execution(a.to_string()),
            DataFusionError::External(b) if b.is::<SearchFailed>() => Error::Search,
            // DataFusion has no kind of its own for this.
            DataFusionError::IoError(e)
                if e.to_string()
                    .contains("used disk space during the spilling") =>
            {
                Error::DiskLimit
            }
            DataFusionError::ObjectStore(_)
            | DataFusionError::IoError(_)
            | DataFusionError::ParquetError(_)
            | DataFusionError::External(_) => Error::Storage,
            _ => Error::Internal,
        };
        if matches!(
            out,
            Error::Storage | Error::Internal | Error::MemoryLimit | Error::DiskLimit
        ) {
            tracing::warn!(error = %e, "analytics query failed");
        }
        out
    }
}
