# HR document corpus

Put authorized Markdown (`.md`), text (`.txt`), and searchable PDF (`.pdf`) files here.
The ingestion command stores only extracted chunks and metadata in the local ChromaDB
directory; keep employee-identifying information out of sample documents and logs.

For a demo corpus, place documents under `sample/<corpus-name>/`. Chunks in those
folders are tagged with `is_sample=true`; they must be presented as examples, not as
the policies of the project team's employer. Record each sample's source URL, access
date, and any reuse terms in a neighboring `SOURCE.md` file.

The Basecamp/37signals handbook is one possible sample source. Its policies describe
that company, and a public repository does not by itself establish permission to
redistribute its text. Confirm the course/project's reuse requirements before adding
its contents.
