# Text embedding settings

These settings were checked against the archived preparation and encoding
scripts, run summaries, phase-vector summaries and locally cached model
configurations. Sanitized supporting records are in `evidence/`.

| Setting | Qwen3 | multilingual-E5-large | BGE-M3 |
| --- | --- | --- | --- |
| Model identifier | `Qwen/Qwen3-Embedding-0.6B` | `intfloat/multilingual-e5-large` | `BAAI/bge-m3` |
| Minimum retained text | 3 characters after stripping surrounding whitespace | Same input parts | Same input parts |
| Maximum sequence length in the archived run | 512 tokens | 512 tokens | 512 tokens |
| Text pooling in cached model configuration | Last token | Mean of tokens | CLS token |
| Added text prefix | Empty | `query: ` | Empty |
| Encoding normalization | `normalize_embeddings=True` | Same | Same |
| Stored vector dimension | 1024 | 1024 | 1024 |
| Stored dtype | float32 | float32 | float32 |
| Agent representation | Unweighted mean of retained text vectors within phase, followed by L2 normalization | Same | Same |

**Input filtering and phase assignment**

`embedding/01_build_embedding_inputs_parts.py` reads the archive's `text`
column, converts missing values to empty strings, strips surrounding
whitespace, removes missing author identifiers and invalid timestamps, and
retains strings of length at least 3. The run summary records 4,373,925
retained texts, comprising 2,894,570 posts and 1,479,355 comments in 44 parts.
The script uses the already prepared `text` column. Its upstream construction
is separate from this minimum-length filter.

Text embeddings are generated once for the retained input parts. Agent
aggregation uses a half-open UTC window with boundary
`2026-02-22T00:00:00Z`. The Early phase contains 1,753,446 retained texts,
and Development contains 2,620,479. Each text contributes equally to the
author's mean. Text vectors are normalized during encoding, and their mean
is L2-normalized before storage as an agent vector. Edge similarity is the
cosine between these phase-specific agent vectors.

**Truncation and pooling evidence**

The archived run summaries for all three models explicitly record
`max_seq_length = 512`. The Qwen phase summaries reference the text array
named in that 512-token run. Every one of the 557,593 deposited edge cosines
matches a fresh cosine calculation from the referenced phase vectors.
An additional script for a 1024-token Qwen run exists in the archive. The
phase summaries used by the deposited networks reference the 512-token
array.

The encoding scripts set `model.max_seq_length` and delegate tokenization
to SentenceTransformers. They supply each complete retained text as one
input string. Pooling comes from the model's SentenceTransformers modules.
The cached pooling configuration files are deposited for each encoder.
The Qwen configuration has no default instruction prompt, and its encoding
calls supply no prompt. The robustness script explicitly prepends `query: `
for E5 and an empty string for BGE-M3.

**Numerical checks and provenance limits**

All 138,466 Early and 419,127 Development edge cosines match the archived
Qwen agent arrays exactly in the verification calculation. Reconstructing
16 agents per phase reproduces their vectors within 8.35e-7 per coordinate.
The samples include 107,001 text vectors, with zero zero-vectors observed.
The largest sampled departure of a text-vector norm from 1 is 0.003882.
Normalization is requested before conversion to float32, so its stored
result retains model-precision rounding. The verification permits norm
error up to 0.01 and agent-coordinate error up to 2e-6.

If a CUDA out-of-memory error persists even for a single text, the archived
encoder writes a zero vector and logs the row. The sampled check reports
zero vectors separately. It does not enumerate all text-level failures.

Historical run summaries record model names and sequence limits, while
model revision hashes and package versions were not pinned in those logs.
`embedding_settings.json` labels the available cache revisions explicitly.
Cached configurations establish the locally available model settings.
They cannot independently establish the exact historical download revision.
The encoding scripts also inherit tokenizer truncation-side defaults, which
were not written into the historical run summaries.
The locally available Qwen tokenizer was inspected with Transformers and
reports right-side truncation and right-side padding. This inspection
describes the current cached tokenizer.

**Regenerate the embedding pipeline**

The preparation and agent-aggregation steps use NumPy, pandas and PyArrow.
Encoding additionally requires PyTorch and SentenceTransformers. Select a
PyTorch installation appropriate to the available compute hardware.
Use explicit input and output paths with the archived scripts.

```bash
python -m pip install -r analysis/embedding/requirements.txt
```

```bash
python analysis/embedding/01_build_embedding_inputs_parts.py --content-path /path/to/content.parquet --output-dir output/embeddings/inputs --logs-dir output/embeddings/logs
python analysis/embedding/04_embed_all_texts_qwen_memmap.py --input-dir output/embeddings/inputs --output-embeddings output/embeddings/text.npy --index-dir output/embeddings/index --logs-dir output/embeddings/logs --max-seq-length 512
python analysis/embedding/05_build_agent_embeddings_from_text_embeddings.py --text-embeddings output/embeddings/text.npy --index-dir output/embeddings/index --output-dir output/embeddings/early --logs-dir output/embeddings/logs --end-at 2026-02-22 --phase early
python analysis/embedding/05_build_agent_embeddings_from_text_embeddings.py --text-embeddings output/embeddings/text.npy --index-dir output/embeddings/index --output-dir output/embeddings/development --logs-dir output/embeddings/logs --start-at 2026-02-22 --phase development
python analysis/embedding/04_embed_all_texts_robustness_memmap.py --model e5_large --input-dir output/embeddings/inputs --output-root output/embeddings/e5 --max-seq-length 512
python analysis/embedding/04_embed_all_texts_robustness_memmap.py --model bge_m3 --input-dir output/embeddings/inputs --output-root output/embeddings/bge --max-seq-length 512
```

Pass each robustness model's text array and index directory to the same
agent-aggregation script, using the two phase windows above. Preserve the
resulting run summaries and record the resolved model revision and package
versions alongside any new run.
