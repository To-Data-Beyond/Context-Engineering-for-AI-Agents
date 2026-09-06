# Research Agent Instructions

Use `workspace/` as curated application state. The session transcript and the
workspace are different stores: do not treat the transcript as the durable
research record.

## Research Compaction Instructions

When compacting, preserve:

- the original research question;
- unresolved questions;
- confirmed findings and their source URLs;
- contradictions between sources;
- important decisions and why they were made;
- the current research plan;
- the paths of workspace artifacts needed to continue.

Do not preserve raw search results or full fetched pages when a cited finding or
workspace path is sufficient.
