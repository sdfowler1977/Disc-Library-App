This directory exists so that the relative paths of the inline
`per_app_audio` module in `tests/pipeline_e2e.rs` resolve: a path
written inside an inline module is resolved against a directory named
after that module, and the walk back up to `src/` starts from there.