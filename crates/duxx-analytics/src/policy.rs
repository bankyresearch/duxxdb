use crate::{Name, Result};
use std::collections::BTreeSet;

/// Something a query can read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resource<'a> {
    Table(&'a Name),
    /// A source for the `search` table function.
    Search(&'a Name),
}

/// Any error a policy can hit while deciding. It counts as a refusal.
pub type PolicyError = Box<dyn std::error::Error + Send + Sync>;

/// Decides what one session may read.
///
/// The engine asks before it resolves a name. Anything other than `Ok(true)`
/// makes the name look as if it had never been registered: the same "not
/// found" error, and no trace of it in `information_schema`, `SHOW` or
/// `EXPLAIN`.
///
/// The call is made while a query is planned, so it should answer quickly and
/// from memory. It may be asked about the same name more than once.
pub trait AccessPolicy: Send + Sync {
    fn allows(&self, resource: Resource<'_>) -> Result<bool, PolicyError>;
}

/// The one place a policy is consulted, so that an error is always a refusal.
pub(crate) fn permits(policy: &dyn AccessPolicy, resource: Resource<'_>) -> bool {
    match policy.allows(resource) {
        Ok(allowed) => allowed,
        Err(e) => {
            tracing::warn!(error = %e, ?resource, "access policy failed; treating as denied");
            false
        }
    }
}

/// Allows nothing.
#[derive(Debug, Clone, Copy, Default)]
pub struct DenyAll;

impl AccessPolicy for DenyAll {
    fn allows(&self, _: Resource<'_>) -> Result<bool, PolicyError> {
        Ok(false)
    }
}

/// Allows everything registered with the engine. For tools with one user.
#[derive(Debug, Clone, Copy, Default)]
pub struct AllowAll;

impl AccessPolicy for AllowAll {
    fn allows(&self, _: Resource<'_>) -> Result<bool, PolicyError> {
        Ok(true)
    }
}

/// Allows the names it was given and nothing else.
#[derive(Debug, Clone, Default)]
pub struct AllowList {
    tables: BTreeSet<Name>,
    searches: BTreeSet<Name>,
}

impl AllowList {
    pub fn new() -> Self {
        Self::default()
    }

    /// A name without a schema is in `public`, also for an engine made with
    /// [`Engine::with_schema`](crate::Engine::with_schema): such a list refuses.
    pub fn table(mut self, name: &str) -> Result<Self> {
        self.tables.insert(Name::parse(name)?);
        Ok(self)
    }

    /// Names work as for [`AllowList::table`].
    pub fn search(mut self, name: &str) -> Result<Self> {
        self.searches.insert(Name::parse(name)?);
        Ok(self)
    }
}

impl AccessPolicy for AllowList {
    fn allows(&self, resource: Resource<'_>) -> Result<bool, PolicyError> {
        Ok(match resource {
            Resource::Table(n) => self.tables.contains(n),
            Resource::Search(n) => self.searches.contains(n),
        })
    }
}
