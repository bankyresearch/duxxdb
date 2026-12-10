# Documents

`DocumentStore` (crate `duxx-docs`) turns whole documents into
searchable chunks that remember where they came from. You give it a
document's text and its source URI; it splits the text into overlapping
chunks, embeds and indexes them for [hybrid recall](../concepts/hybrid-recall.md),
and returns search hits with a **citation** back to the source object,
its version and the chunk position.

DuxxDB does not store the original file. The bytes stay in your object
store or file system; DuxxDB keeps the chunks, embeddings and lineage.
It also does not extract text from PDFs, images or audio: extract the
text first and pass it in.

## Where it is available

| Surface | Available |
|---|---|
| Rust (`duxx-docs`) | yes, full API |
| RESP (`duxx-server`) | yes: `DOC.INGEST`, `DOC.SEARCH`, `DOC.LIST`, `DOC.DELETE` |
| Python, Node, gRPC, MCP | no |

The `DOC.*` commands are in releases 0.4.3 and 0.5.0. Document search runs across every document; it isn't affected by the key scoping that 0.5.0 added to memory recall.

## Data model

| Document field | Meaning |
|---|---|
| `id` | Derived from the URI, for example `doc_8c472d67309cd518`. The same URI always maps to the same id. |
| `uri` | Source object, for example `s3://kb/france.md`. Any string. |
| `content_type` | MIME type you supply, for example `text/markdown`. Informational. |
| `version` | Starts at 1. Ingesting the same URI again increments it and replaces the document's chunks. |
| `chunk_ids` | The indexed chunks. |

A search hit has the chunk `text`, a `score` and a citation:
`doc_id`, `uri`, `version` and `chunk_index`.

Chunks are 800 characters with 100 characters of overlap by default
(`with_chunking(chunk_chars, overlap)` changes this in Rust). Chunks are
kept in the document store's own index, separate from the agent
[memory](memory.md) store, so `RECALL` never returns document chunks.

## RESP

| Command | Reply |
|---|---|
| `DOC.INGEST uri content_type text...` | `[doc_id, version, chunk_count]` |
| `DOC.SEARCH query [k]` | per hit: `[text, score, uri, version, chunk_index]`; `k` defaults to 10 |
| `DOC.LIST` | per document: `[doc_id, uri, content_type, version, chunk_count]` |
| `DOC.DELETE doc_id` | `1` if the document existed, else `0` |

Like `REMEMBER`, `DOC.INGEST` joins every argument after the content
type with spaces. `DOC.DELETE` removes the chunks from the index only;
it never deletes the source object.

```text
> DOC.INGEST s3://kb/france.md text/markdown "Paris is the capital of France. The Seine runs through it."
1) "doc_8c472d67309cd518"
2) (integer) 1
3) (integer) 1
> DOC.SEARCH "capital of France" 2
1) 1) "Paris is the capital of France. The Seine runs through it."
   2) "0.032522"
   3) "s3://kb/france.md"
   4) (integer) 1
   5) (integer) 0
...
> DOC.LIST
1) 1) "doc_8c472d67309cd518"
   2) "s3://kb/france.md"
   3) "text/markdown"
   4) (integer) 1
   5) (integer) 1
> DOC.DELETE doc_8c472d67309cd518
(integer) 1
```

From Python, send these with any Redis client:

```python
import redis

r = redis.Redis(host="127.0.0.1", port=6379, decode_responses=True, protocol=2)
doc_id, version, chunks = r.execute_command(
    "DOC.INGEST", "s3://kb/france.md", "text/markdown",
    "Paris is the capital of France. The Seine runs through it.")
for text, score, uri, ver, idx in r.execute_command("DOC.SEARCH", "capital of France", 3):
    print(f"{text}  [{uri} v{ver} #{idx}]")
```

In `duxx-server` the document index lives in memory only. Neither
`--storage` nor `--phase7-storage` persists it, so re-ingest your
documents after a restart.

## Rust

```rust
use std::sync::Arc;
use duxx_docs::{DocumentStore, LocalFsConnector};
use duxx_embed::HashEmbedder;

let connector = Arc::new(LocalFsConnector::new("./objects"));
let docs = DocumentStore::new(connector, Arc::new(HashEmbedder::new(32)))
    .with_chunking(1200, 150);

// Text you already extracted:
let doc = docs.ingest_text("s3://kb/france.md", "text/markdown",
    "Paris is the capital of France. The Seine runs through it.")?;
let doc_id = doc.id.clone();
// Or let the connector read a UTF-8 text object:
docs.ingest("notes/today.md", "text/markdown")?;

for hit in docs.search("capital of France", 3)? {
    println!("{} [{} v{} #{}]", hit.text, hit.citation.uri,
             hit.citation.version, hit.citation.chunk_index);
}

let url = docs.source_url(&doc_id, 300)?;   // link for fetching the original
docs.delete(&doc_id, true)?;                // true also deletes the source object
```

`StorageConnector` is the trait that reads, writes, deletes and links to
source objects. The crate ships `LocalFsConnector`, which maps a URI
(scheme stripped) to a file under a root directory and returns
`file://` links. For S3, MinIO or another object store, implement the
trait yourself; no S3 connector is included.

`duxx-server` uses a `LocalFsConnector` rooted at its working directory,
but the `DOC.*` commands never read or delete objects through it.

## See also

- [Memory](memory.md) for short agent facts rather than documents
- [Hybrid recall](../concepts/hybrid-recall.md)
- [RESP commands](../reference/resp-commands.md)
