# Third-party material

Two directories under `baselines/` contain **verbatim source excerpts from other
projects**, included so that the source-level claims in §VI of the paper can be
checked without cloning either repository. Each excerpt retains its original
content unedited; line ranges and revisions are recorded alongside.

## HIDA (`baselines/hida/`)

- Project: ScaleHLS-HIDA, `github.com/UIUC-ChenLab/ScaleHLS-HIDA`
- Revision examined: `fd79f6c946593c290d6d285c2a2efcab72fbe9c6` (24 Mar 2025)
- Copyright: The ScaleHLS Authors
- License: Apache License 2.0 with LLVM exceptions (as distributed by the
  project). The excerpt files retain their original copyright headers.

## Stream-HLS (`baselines/stream_hls/`)

- Project: Stream-HLS, `github.com/UCLA-VAST/Stream-HLS`
- Revision examined: `00c6219a82fc710492f4eb44e4f34836dfb19e08` (31 Jul 2025)
- License: MIT
- Provenance, including the exact file and line range of every excerpt, is in
  `baselines/stream_hls/PROVENANCE.txt`.

Neither project was built or run. The claims made about them are source-level
and scoped to the revisions above; the paper states this in §VI and in
Limitations.

## Everything else

All other material in this repository is the authors' own, released under the
Apache License 2.0 (`LICENSE`). No copyright holder is named while the
submission is under double-blind review; a `NOTICE` file will be added on
publication.
