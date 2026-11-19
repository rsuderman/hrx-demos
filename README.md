# Loomify

Loomify inspects supported GGUF checkpoints and assembles maintained numerical,
model, and text-control modules into Loom source, bytecode, and packages that
Loom Serve can load. It uses the HRX compiler/runtime pinned in `MODULE.bazel`.

The converter owns model configuration, assembly, token preparation, and package
publication. The upstream HRX project owns the runtime and server. Model weights,
tokenizers, generated packages, build outputs, and validation evidence stay outside
this checkout.

## Build and convert

Install the pinned Bazel version from `.bazelversion` and provision a compatible
ROCm development toolchain. Set `IREE_ROCM_PATH`, `CC`, and `CXX` for that toolchain,
or put explicit build settings in an ignored `.bazelrc.local`.

```sh
bazel build //:native
bazel-bin/tools/loom-model-inspect/loom-model-inspect --help
bazel-bin/tools/loomify-gguf/loomify-gguf --help
```

For configuration inspection without exporting a model:

```sh
bazel-bin/tools/loomify-gguf/loomify-gguf \
  --gguf=/absolute/model.gguf --configuration-output=/absolute/new-inspection
```

See the [GGUF export guide](lib/docs/gguf-export.md) for supported capabilities,
module and Serve-package export, the C++ API, and SOURCE/bytecode validation.
The [model inspector](tools/loom-model-inspect/README.md) reports checkpoint facts.

## Source map

| Location | Responsibility |
| --- | --- |
| `lib/loomify` | Public GGUF-to-module/package builder and admission policy |
| `lib/architectures`, `lib/programs`, `lib/kernels` | Model assembly, numerical programs, and kernels |
| `lib/jinja`, `lib/text`, `lib/serving`, `lib/loom` | Template/text compilation, generated request policy, and native linking |
| `tools/model` | Shared GGUF/tensor/model metadata readers |
| `tools/loomify-gguf`, `tools/loom-model-inspect` | Converter and inspection CLIs |
| `loom-pipeline` | Retained authored inputs for native model/contract tests |
| `loomcxx-pipeline`, `examples/loomcxx_import` | C++ numerical imports, ABI assembly, and consumers |
| `build_tools` | Shared build rules, formatting, benchmarks, and validation harnesses |

Start with the [library guide](lib/docs/README.md),
[component coverage](lib/docs/coverage.md), and
[LoomCXX pipeline guide](loomcxx-pipeline/README.md).

## Validate

```sh
python3 -m venv /absolute/external/loomify-test-venv
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
/absolute/external/loomify-test-venv/bin/python -m unittest discover -s build_tools -p '*_test.py'
/absolute/external/loomify-test-venv/bin/python -m unittest discover -s build_tools/performance -p '*_test.py'
bash build_tools/test-loomify.sh
```

The Bazel suite includes native/compiler and hardware tests. Provision its explicit
GGUF/tokenizer fixtures and GPU runtime before invoking hardware cases; an absent
fixture or device is not a passing model test. LoomCXX validation requires enabling
the upstream C++ importer as described in its guide.

For end-to-end generated-package validation, build the upstream server and pass
local inputs explicitly. The smoke runner exports both source and bytecode,
starts isolated owned servers, checks generation, and shuts them down:

```sh
bazel build //:loom-serve //:loomify-gguf
python3 build_tools/loomify-smoke.py \
  --converter=bazel-bin/tools/loomify-gguf/loomify-gguf \
  --serve=bazel-bin/external/hrx_system/loom/src/loom/tools/loom-serve/loom-serve \
  --gguf=/absolute/model.gguf --tokenizer=/absolute/tokenizer.json
```

Use `bazel cquery //:loom-serve --output=files` to locate the executable for your
Bazel repository layout, then pass that path with `--serve`. `--platform` selects
the export target; `--device` selects the runtime device. The optional `--recipe`
accepts existing pinned Hugging Face asset locators and checks the local cache
only; it does not download models. See [build and validation tools](build_tools/README.md)
for formatting, focused validation, and external state configuration.

The Bazel module retains the historical name `hrx_solutions`; renaming that module
and creating a separate repository are future migration steps. This source tree
has no Python serving distribution, control CLI, client integrations, or release
wheel. Loom Serve is an external runtime used to validate generated packages.
