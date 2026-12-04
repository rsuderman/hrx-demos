# Chat-template regression fixtures

These are frozen copies of model chat templates used as compiler, formatting,
and control-processing test inputs. Preserve their exact bytes when moving them;
the filenames identify the captured template revisions.

Production export reads the selected chat template from the input GGUF and
compiles it. These snapshots do not select or supply production model policies.

Tests depend on `//lib/text/testing/fixtures:chat_templates`. The shared corpus is
`testonly`; individual files are private to this package.
