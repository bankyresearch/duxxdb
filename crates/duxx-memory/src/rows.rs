//! The in-memory row map of a [`crate::MemoryStore`].
//!
//! Full rows live in a `BTreeMap<u64, Memory>`, ordered by id so keyset
//! scans and age-ordered purges walk rows in insertion order. Lean rows
//! (`DUXX_LEAN_ROWS`) need only each row's metadata, because the text and
//! the embedding are read from the row store for the rows a recall returns.
//! A map of `Memory` values still spends a few hundred bytes on such a row
//! (the `Memory` struct with its empty `String`/`Vec` headers, the key's own
//! allocation, and the map's node overhead), so lean rows are kept here in a
//! vector indexed by row id (ids are handed out in order, so the vector is
//! dense), with keys, kinds and tags interned once. A row without tags or
//! provenance takes 48 bytes.

use crate::Memory;
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::ops::Bound::{Excluded, Unbounded};
use std::sync::Arc;

/// Marks a vacant slot (never written, or forgotten), and a row with no kind.
const VACANT: u32 = u32::MAX;

/// Metadata most rows don't carry, boxed so it costs one pointer when absent.
#[derive(Clone, Default)]
struct LeanExtra {
    /// Interned tag ids.
    tags: Vec<u32>,
    provenance: Option<String>,
}

#[derive(Clone)]
struct LeanRow {
    key: u32,
    /// Interned kind, or [`VACANT`] for none.
    kind: u32,
    importance: f32,
    /// Unix nanoseconds; `u64` reaches the year 2554.
    created_at_unix_ns: u64,
    last_recalled_unix_ns: u64,
    access_count: u64,
    extra: Option<Box<LeanExtra>>,
}

const EMPTY: LeanRow = LeanRow {
    key: VACANT,
    kind: VACANT,
    importance: 0.0,
    created_at_unix_ns: 0,
    last_recalled_unix_ns: 0,
    access_count: 0,
    extra: None,
};

#[derive(Default)]
pub(crate) struct LeanRows {
    rows: Vec<LeanRow>,
    /// Interned strings: keys, kinds and tags share one table.
    strings: Vec<Arc<str>>,
    string_ids: HashMap<Arc<str>, u32>,
    live: usize,
}

fn ns_u64(ns: u128) -> u64 {
    u64::try_from(ns).unwrap_or(u64::MAX)
}

impl LeanRows {
    fn intern(&mut self, s: &str) -> u32 {
        if let Some(id) = self.string_ids.get(s) {
            return *id;
        }
        let id = self.strings.len() as u32;
        let k: Arc<str> = Arc::from(s);
        self.strings.push(k.clone());
        self.string_ids.insert(k, id);
        id
    }

    fn string(&self, id: u32) -> String {
        self.strings[id as usize].to_string()
    }

    fn get(&self, id: u64) -> Option<Memory> {
        let r = self.rows.get(usize::try_from(id).ok()?)?;
        if r.key == VACANT {
            return None;
        }
        let (tags, provenance) = match &r.extra {
            Some(e) => (
                e.tags.iter().map(|t| self.string(*t)).collect(),
                e.provenance.clone(),
            ),
            None => (Vec::new(), None),
        };
        Some(Memory {
            id,
            key: self.string(r.key),
            text: String::new(),
            embedding: Vec::new(),
            importance: r.importance,
            created_at_unix_ns: r.created_at_unix_ns as u128,
            kind: (r.kind != VACANT).then(|| self.string(r.kind)),
            tags,
            provenance,
            access_count: r.access_count,
            last_recalled_unix_ns: r.last_recalled_unix_ns as u128,
        })
    }

    fn insert(&mut self, m: &Memory) {
        let idx = usize::try_from(m.id).expect("row id fits in usize");
        if idx >= self.rows.len() {
            self.rows.resize(idx + 1, EMPTY);
        }
        let key = self.intern(&m.key);
        let kind = match &m.kind {
            Some(k) => self.intern(k),
            None => VACANT,
        };
        let extra = if m.tags.is_empty() && m.provenance.is_none() {
            None
        } else {
            Some(Box::new(LeanExtra {
                tags: m.tags.iter().map(|t| self.intern(t)).collect(),
                provenance: m.provenance.clone(),
            }))
        };
        if self.rows[idx].key == VACANT {
            self.live += 1;
        }
        self.rows[idx] = LeanRow {
            key,
            kind,
            importance: m.importance,
            created_at_unix_ns: ns_u64(m.created_at_unix_ns),
            last_recalled_unix_ns: ns_u64(m.last_recalled_unix_ns),
            access_count: m.access_count,
            extra,
        };
    }

    fn remove(&mut self, id: u64) -> bool {
        let Some(r) = usize::try_from(id).ok().and_then(|i| self.rows.get_mut(i)) else {
            return false;
        };
        if r.key == VACANT {
            return false;
        }
        *r = EMPTY;
        self.live -= 1;
        true
    }

    /// Live rows with an id greater than `after`, in id order.
    fn iter_after(&self, after: u64) -> impl Iterator<Item = Memory> + '_ {
        let start = usize::try_from(after.saturating_add(1)).unwrap_or(usize::MAX);
        (start..self.rows.len()).filter_map(|i| self.get(i as u64))
    }
}

/// Row map: full rows in an ordered map, or lean rows packed (see module docs).
pub(crate) enum RowMap {
    Full(BTreeMap<u64, Memory>),
    Lean(LeanRows),
}

impl RowMap {
    pub(crate) fn new(lean: bool, capacity: usize) -> Self {
        if lean {
            RowMap::Lean(LeanRows {
                rows: Vec::with_capacity(capacity),
                ..Default::default()
            })
        } else {
            RowMap::Full(BTreeMap::new())
        }
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            RowMap::Full(m) => m.len(),
            RowMap::Lean(l) => l.live,
        }
    }

    pub(crate) fn contains(&self, id: u64) -> bool {
        match self {
            RowMap::Full(m) => m.contains_key(&id),
            RowMap::Lean(l) => usize::try_from(id)
                .ok()
                .and_then(|i| l.rows.get(i))
                .is_some_and(|r| r.key != VACANT),
        }
    }

    /// The row; for lean rows text and embedding are empty. Full rows are
    /// borrowed, so checking a row's key or metadata never clones it.
    pub(crate) fn get(&self, id: u64) -> Option<Cow<'_, Memory>> {
        match self {
            RowMap::Full(m) => m.get(&id).map(Cow::Borrowed),
            RowMap::Lean(l) => l.get(id).map(Cow::Owned),
        }
    }

    /// Insert a row. A lean map keeps the metadata but not text or embedding.
    pub(crate) fn insert(&mut self, m: Memory) {
        match self {
            RowMap::Full(map) => {
                map.insert(m.id, m);
            }
            RowMap::Lean(l) => l.insert(&m),
        }
    }

    pub(crate) fn remove(&mut self, id: u64) -> bool {
        match self {
            RowMap::Full(m) => m.remove(&id).is_some(),
            RowMap::Lean(l) => l.remove(id),
        }
    }

    /// Change a row's metadata in place. Returns `false` if there is no such row.
    pub(crate) fn update(&mut self, id: u64, f: impl FnOnce(&mut Memory)) -> bool {
        match self {
            RowMap::Full(m) => match m.get_mut(&id) {
                Some(row) => {
                    f(row);
                    true
                }
                None => false,
            },
            RowMap::Lean(l) => match l.get(id) {
                Some(mut row) => {
                    f(&mut row);
                    l.insert(&row);
                    true
                }
                None => false,
            },
        }
    }

    /// Live rows with an id greater than `after`, in id order (lean rows
    /// without text or embedding). `iter_after(0)` walks every row.
    pub(crate) fn iter_after(&self, after: u64) -> Box<dyn Iterator<Item = Cow<'_, Memory>> + '_> {
        match self {
            RowMap::Full(m) => Box::new(
                m.range((Excluded(after), Unbounded))
                    .map(|(_, v)| Cow::Borrowed(v)),
            ),
            RowMap::Lean(l) => Box::new(l.iter_after(after).map(Cow::Owned)),
        }
    }

    /// Every live row, in id order.
    pub(crate) fn iter(&self) -> Box<dyn Iterator<Item = Cow<'_, Memory>> + '_> {
        self.iter_after(0)
    }

    /// Every live row as owned values, in id order.
    pub(crate) fn all(&self) -> Vec<Memory> {
        self.iter().map(Cow::into_owned).collect()
    }

    /// Bytes held by a lean map (`None` for full rows).
    pub(crate) fn lean_bytes(&self) -> Option<usize> {
        match self {
            RowMap::Full(_) => None,
            RowMap::Lean(l) => Some(
                l.rows.capacity() * std::mem::size_of::<LeanRow>()
                    + l.rows
                        .iter()
                        .filter_map(|r| r.extra.as_ref())
                        .map(|e| {
                            std::mem::size_of::<LeanExtra>()
                                + e.tags.capacity() * 4
                                + e.provenance.as_ref().map_or(0, |p| p.capacity())
                        })
                        .sum::<usize>()
                    + l.strings.iter().map(|k| k.len() + 40).sum::<usize>(),
            ),
        }
    }
}

impl std::fmt::Debug for RowMap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RowMap::Full(m) => f
                .debug_struct("RowMap::Full")
                .field("len", &m.len())
                .finish(),
            RowMap::Lean(l) => f
                .debug_struct("RowMap::Lean")
                .field("len", &l.live)
                .finish(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mem(id: u64, key: &str) -> Memory {
        Memory {
            id,
            key: key.into(),
            text: "some text".into(),
            embedding: vec![0.1, 0.2],
            importance: 0.5,
            created_at_unix_ns: 1_700_000_000_000_000_000,
            kind: None,
            tags: Vec::new(),
            provenance: None,
            access_count: 0,
            last_recalled_unix_ns: 0,
        }
    }

    #[test]
    fn lean_rows_keep_metadata_only() {
        let mut r = RowMap::new(true, 4);
        r.insert(mem(3, "agent"));
        let m = r.get(3).unwrap();
        assert_eq!((m.key.as_str(), m.importance), ("agent", 0.5));
        assert_eq!(m.created_at_unix_ns, 1_700_000_000_000_000_000);
        assert!(m.text.is_empty() && m.embedding.is_empty());
        assert!(r.get(2).is_none());
        assert_eq!(r.len(), 1);
    }

    #[test]
    fn lean_rows_keep_kind_tags_provenance_and_usage() {
        let mut r = RowMap::new(true, 4);
        let mut m = mem(1, "agent");
        m.kind = Some("fact".into());
        m.tags = vec!["billing".into(), "vip".into()];
        m.provenance = Some("ticket-42".into());
        r.insert(m);
        r.insert(mem(2, "agent"));
        assert!(r.update(1, |m| {
            m.access_count += 2;
            m.last_recalled_unix_ns = 7;
        }));
        let got = r.get(1).unwrap();
        assert_eq!(got.kind.as_deref(), Some("fact"));
        assert_eq!(got.tags, vec!["billing".to_string(), "vip".to_string()]);
        assert_eq!(got.provenance.as_deref(), Some("ticket-42"));
        assert_eq!((got.access_count, got.last_recalled_unix_ns), (2, 7));
        let plain = r.get(2).unwrap();
        assert!(plain.kind.is_none() && plain.tags.is_empty() && plain.provenance.is_none());
        assert!(!r.update(9, |_| {}));
        assert_eq!(r.len(), 2, "update must not change the live count");
    }

    #[test]
    fn iteration_is_in_id_order_and_skips_removed_rows() {
        for lean in [false, true] {
            let mut r = RowMap::new(lean, 0);
            for id in [5, 1, 3, 2] {
                r.insert(mem(id, "k"));
            }
            assert!(r.remove(3));
            assert!(!r.remove(3));
            let ids: Vec<u64> = r.iter().map(|m| m.id).collect();
            assert_eq!(ids, vec![1, 2, 5], "lean={lean}");
            let after: Vec<u64> = r.iter_after(1).map(|m| m.id).collect();
            assert_eq!(after, vec![2, 5], "lean={lean}");
            assert_eq!(r.len(), 3);
        }
    }

    #[test]
    fn lean_bytes_only_for_lean_maps() {
        let mut full = RowMap::new(false, 0);
        full.insert(mem(1, "k"));
        assert!(full.lean_bytes().is_none());
        let mut lean = RowMap::new(true, 0);
        lean.insert(mem(1, "k"));
        assert!(lean.lean_bytes().unwrap() > 0);
    }
}
