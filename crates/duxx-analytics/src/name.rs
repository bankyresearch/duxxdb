use crate::{Error, Result};
use std::fmt;

pub(crate) const DEFAULT_SCHEMA: &str = "public";

/// The name of a table or search source: `name` or `schema.name`.
///
/// Names ignore case and are kept in lower case, so two names that differ
/// only in case can never be registered side by side and then share, or
/// dodge, an access rule.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Name {
    schema: String,
    name: String,
}

impl Name {
    /// Parse `name` or `schema.name`. Each part is made of letters, digits
    /// and `_`. Without a schema the name is in `public`, whatever schema an
    /// engine was given with [`Engine::with_schema`](crate::Engine::with_schema).
    pub fn parse(text: &str) -> Result<Self> {
        Self::parse_in(DEFAULT_SCHEMA, text)
    }

    /// Like [`Name::parse`], with `schema` for a name without one.
    pub(crate) fn parse_in(schema: &str, text: &str) -> Result<Self> {
        let (schema, name) = text.split_once('.').unwrap_or((schema, text));
        let part = |p: &str| {
            let ok = !p.is_empty() && p.chars().all(|c| c.is_alphanumeric() || c == '_');
            ok.then(|| p.to_lowercase())
        };
        match (part(schema), part(name)) {
            (Some(schema), Some(name)) if schema != "information_schema" => {
                Ok(Self { schema, name })
            }
            _ => Err(Error::Setup(format!(
                "'{text}' is not a usable name: use name or schema.name, made of letters, digits and _"
            ))),
        }
    }

    pub fn schema(&self) -> &str {
        &self.schema
    }

    pub fn name(&self) -> &str {
        &self.name
    }
}

impl fmt::Display for Name {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.schema, self.name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_folded_and_checked() {
        assert_eq!(Name::parse("Orders").unwrap().to_string(), "public.orders");
        assert_eq!(Name::parse("Sales.Q1").unwrap().to_string(), "sales.q1");
        for bad in [
            "",
            ".",
            "a.",
            ".a",
            "a.b.c",
            "a b",
            "../x",
            "information_schema.tables",
        ] {
            assert!(Name::parse(bad).is_err(), "{bad:?} should be refused");
        }
    }
}
