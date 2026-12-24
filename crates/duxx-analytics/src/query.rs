//! Running queries: the result stream, cancelling and the time limit.

use crate::{Error, Result};
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use futures::{FutureExt, Stream};
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use std::task::{ready, Context, Poll};
use tokio::sync::mpsc;
use tokio::task::AbortHandle;
use tokio_util::sync::{CancellationToken, WaitForCancellationFutureOwned};

/// Cancels the queries it was given to. Clones cancel the same queries.
#[derive(Debug, Clone, Default)]
pub struct CancelHandle(pub(crate) CancellationToken);

impl CancelHandle {
    pub fn new() -> Self {
        Self::default()
    }

    /// Stop the queries. They report [`Error::Cancelled`]. Queries started
    /// with this handle afterwards fail at once.
    pub fn cancel(&self) {
        self.0.cancel();
    }
}

/// Set once, when a query is stopped from outside.
#[derive(Debug, Clone, Default)]
pub(crate) struct Stop {
    reason: Arc<OnceLock<Error>>,
    token: CancellationToken,
}

impl Stop {
    pub(crate) fn set(&self, reason: Error) {
        let _ = self.reason.set(reason);
        self.token.cancel();
    }

    pub(crate) fn wait(&self) -> WaitForCancellationFutureOwned {
        self.token.clone().cancelled_owned()
    }

    pub(crate) fn token(&self) -> CancellationToken {
        self.token.clone()
    }

    pub(crate) fn reason(&self) -> Option<Error> {
        self.reason.get().cloned()
    }
}

/// Ends the work of a query when the result is finished or dropped.
#[derive(Debug)]
pub(crate) struct Running {
    pub task: AbortHandle,
    /// Tells the watcher that there is nothing left to watch.
    pub done: CancellationToken,
}

impl Drop for Running {
    fn drop(&mut self) {
        self.done.cancel();
        self.task.abort();
    }
}

/// What the query task sends. `End` tells a complete result from one cut
/// short by a crash, which must not look like success.
pub(crate) enum Message {
    Batch(RecordBatch),
    Failed(Error),
    End,
}

/// The rows of a query, as a stream of Arrow record batches.
///
/// After an error the stream ends. Dropping it stops the query.
pub struct Query {
    pub(crate) schema: SchemaRef,
    pub(crate) messages: mpsc::Receiver<Message>,
    pub(crate) stop: Stop,
    pub(crate) stopped: Pin<Box<WaitForCancellationFutureOwned>>,
    /// `None` once the stream has ended.
    pub(crate) running: Option<Running>,
    /// Keeps the engine's threads alive while rows are still being read.
    pub(crate) _engine: Arc<dyn std::any::Any + Send + Sync>,
}

impl Query {
    pub fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    /// Read every row into memory. The engine's memory limit does not cover
    /// rows it has handed over, so prefer the stream for large results.
    pub async fn collect(self) -> Result<Vec<RecordBatch>> {
        futures::TryStreamExt::try_collect(self).await
    }

    fn end(&mut self, last: Option<Error>) -> Poll<Option<Result<RecordBatch>>> {
        self.running = None;
        Poll::Ready(last.map(Err))
    }
}

impl Stream for Query {
    type Item = Result<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.running.is_none() {
            return Poll::Ready(None);
        }
        if self.stopped.poll_unpin(cx).is_ready() {
            let reason = self.stop.reason();
            return self.end(reason.or(Some(Error::Internal)));
        }
        match ready!(self.messages.poll_recv(cx)) {
            Some(Message::Batch(b)) => Poll::Ready(Some(Ok(b))),
            Some(Message::Failed(e)) => self.end(Some(e)),
            Some(Message::End) => self.end(None),
            None => {
                let reason = self.stop.reason();
                self.end(reason.or(Some(Error::Internal)))
            }
        }
    }
}

impl std::fmt::Debug for Query {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Query")
            .field("schema", &self.schema)
            .finish_non_exhaustive()
    }
}
