# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Finite build-owned assembly joins; no numerical or text semantics."""

load("//build_tools:loom_merge.bzl", "loom_merge")

_PUBLICATIONS = {
    "eos": "kEos",
    "text_and_turn": "kTextAndTurn",
    "eos_and_turn": "kEosAndTurn",
    "three_stops": "kThreeStops",
    "host_managed": "kHostManaged",
}

# Ordinary admission bounds maxT at 512. The existing epoch covers maxT,
# including non-power-of-two maxima; singleton has its own existing root.
_SHAPE_ROWS = [2, 4, 8, 16, 32, 64, 128, 256]

def _shape_root(family, rows):
    return "generated." + family + "_t" + str(rows) + "_epoch"

def _shape_guard(entry):
    return "  %shape_flag = config.get @" + entry.family + ".model.specialized_shapes : index\n  %shape_zero = index.constant 0 : index\n  %shape_enabled = index.cmp ne, %shape_flag, %shape_zero : index\n"

def _identifier(value):
    if not value or value[0] not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_":
        fail("invalid assembly identifier: " + value)
    for c in value.elems():
        if c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789":
            fail("invalid assembly identifier: " + value)

def _loom_identity(value):
    # Loom symbols and architecture metadata allow hyphens; C++ names do not.
    _identifier(value.replace("-", "_"))
    if value.startswith("-"):
        fail("invalid assembly identity: " + value)

def _label(value):
    if not value.startswith("//") or ":" not in value or "\\" in value:
        fail("invalid assembly source/product label: " + value)
    for c in value.elems():
        if c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789/.:+-":
            fail("invalid assembly source/product label: " + value)
    for part in value.replace(":", "/").split("/")[2:]:
        if part in ["", ".", ".."]:
            fail("invalid assembly source/product path: " + value)

def ordinary_assembly(family, reader_symbol, emitter_symbol, resource_stem, publication, context_limit, required_operations, unsupported, runtime_pool_keys, architecture_srcs = [], implementation_srcs = [], publisher_symbol = None, source_facts_symbol = None, specialized_decode = True, specialized_shapes = False, execution_backbone = None, backbone_excluded_srcs = [], model_command_family = None):
    """Declare an existing ordinary seven-buffer boundary and its source closure."""
    return struct(
        family = family,
        runtime_pool_keys = runtime_pool_keys,
        reader_symbol = reader_symbol,
        emitter_symbol = emitter_symbol,
        resource_stem = resource_stem,
        architecture_srcs = architecture_srcs,
        implementation_srcs = implementation_srcs,
        execution_backbone = execution_backbone,
        model_command_family = model_command_family,
        backbone_excluded_srcs = backbone_excluded_srcs,
        publication = publication,
        context_limit = context_limit,
        required_operations = required_operations,
        unsupported = unsupported,
        publisher_symbol = publisher_symbol or family + "_publish_epoch_id",
        source_facts_symbol = source_facts_symbol,
        specialized_shapes = specialized_shapes,
        roots = ["generated." + family + "_epoch"] + (["generated." + family + "_decode_epoch"] if specialized_decode else []) + ([_shape_root(family, rows) for rows in _SHAPE_ROWS] if specialized_shapes else []),
        decode_root = "generated." + family + "_decode_epoch" if specialized_decode else None,
        products = ["//lib/architectures/" + family + ":" + name for name in ["implementation", "prepare_library", "execution"]],
        ordinary = True,
    )

def custom_assembly(family, reader_symbol, emitter_symbol, resource_stem, publication, context_limit, required_operations, roots, products, runtime_pool_keys = [], decode_root = None):
    """Register real custom products without generating their host/numerical ABI."""
    return struct(
        family = family,
        runtime_pool_keys = runtime_pool_keys,
        reader_symbol = reader_symbol,
        emitter_symbol = emitter_symbol,
        resource_stem = resource_stem,
        publication = publication,
        context_limit = context_limit,
        required_operations = required_operations,
        roots = roots,
        decode_root = decode_root,
        products = products,
        ordinary = False,
    )

def _model_command_family(entry):
    return entry.model_command_family or entry.execution_backbone or entry.family

def _validate_reuse(entry, families):
    if entry.execution_backbone != None and entry.model_command_family != None:
        fail("choose either execution_backbone or model_command_family: " + entry.family)
    target = families.get(_model_command_family(entry))
    if not target or not target.ordinary or target.family == entry.family or target.execution_backbone or target.model_command_family:
        fail("reuse requires a distinct ordinary family with its own model commands: " + entry.family)
    if entry.specialized_shapes or (entry.decode_root and not target.decode_root):
        fail("incompatible roots for reused model commands: " + entry.family)
    if entry.runtime_pool_keys != target.runtime_pool_keys:
        fail("incompatible runtime pool keys for reused model commands: " + entry.family)
    if entry.execution_backbone:
        if entry.architecture_srcs or entry.implementation_srcs or entry.backbone_excluded_srcs:
            fail("reused execution sources must come from the backbone: " + entry.family)
        if entry.publication != "text_and_turn":
            fail("incompatible publication policy for execution backbone: " + entry.family)

def validate_assemblies(entries):
    """Reject ambiguous finite membership before producing any generated source."""
    families = {}
    symbols = {}
    products = {}
    stems = {}
    for entry in entries:
        _loom_identity(entry.family)
        if len(entry.runtime_pool_keys) != len({key: True for key in entry.runtime_pool_keys}):
            fail("duplicate runtime pool key: " + entry.family)
        for key in entry.runtime_pool_keys:
            for part in key.split("."):
                _loom_identity(part)
        for value in [entry.reader_symbol, entry.emitter_symbol, entry.resource_stem] + entry.required_operations:
            _identifier(value)
        if entry.family in families:
            fail("duplicate assembly family: " + entry.family)
        families[entry.family] = entry
        for symbol in [entry.reader_symbol, entry.emitter_symbol]:
            if symbol in symbols:
                fail("duplicate assembly symbol: " + symbol)
            symbols[symbol] = True
        if entry.resource_stem in stems:
            fail("duplicate assembly output identity: " + entry.resource_stem)
        stems[entry.resource_stem] = True
        if entry.publication not in _PUBLICATIONS or entry.context_limit < 1 or len(entry.products) != 3 or not entry.roots:
            fail("invalid assembly policy/products: " + entry.family)
        if entry.decode_root and (entry.decode_root not in entry.roots or entry.decode_root == entry.roots[0]):
            fail("invalid assembly decode root: " + entry.family)
        for product in entry.products:
            _label(product)
            if product in products:
                fail("duplicate assembly product: " + product)
            products[product] = True
        if entry.ordinary:
            if entry.specialized_shapes and not entry.decode_root:
                fail("shape execution requires the singleton execution seam")
            _identifier(entry.publisher_symbol)
            if entry.publication == "host_managed":
                fail("host-managed assembly requires custom products")
            for src in entry.architecture_srcs + entry.implementation_srcs:
                _label(src)
            for src in entry.backbone_excluded_srcs:
                if src not in entry.architecture_srcs and src not in entry.implementation_srcs:
                    fail("backbone exclusion is absent from the owning sources: " + src)
    for entry in entries:
        if entry.ordinary and (entry.execution_backbone != None or entry.model_command_family != None):
            _validate_reuse(entry, families)

def logical_sources(entries):
    return ["//tools/model:architectures/" + entry.family + ".cc" for entry in entries]

def native_sources(entries):
    return ["//lib/loomify:architectures/" + entry.family + ".cc" for entry in entries]

def assembly_products(entries):
    return {entry.products[i]: "k" + entry.resource_stem + suffix for entry in entries for i, suffix in enumerate(["Implementation", "Preparation", "Execution"])}

def _write_sources_impl(ctx):
    ctx.actions.write(ctx.outputs.header, ctx.attr.header_content)
    ctx.actions.write(ctx.outputs.source, ctx.attr.source_content)
    return [DefaultInfo(files = depset([ctx.outputs.source]))]

_write_sources = rule(
    implementation = _write_sources_impl,
    attrs = {
        "header_content": attr.string(mandatory = True),
        "source_content": attr.string(mandatory = True),
        "header": attr.output(mandatory = True),
        "source": attr.output(mandatory = True),
    },
)

_BANNER = "// Generated from finite assembly declarations; do not edit.\n"

def logical_registry(name, entries):
    """Project logical membership without resolving any native product labels."""
    validate_assemblies(entries)
    header = _BANNER + '#pragma once\n#include "tools/model/architectures.h"\nnamespace hrx::model::internal {\n'
    header += "\n".join(["extern const ModelArchitecture " + e.reader_symbol + ";" for e in entries]) + "\n}\n"
    source = _BANNER + '#include "tools/model/assembly_registry.h"\nnamespace hrx::model::internal {\n'
    source += "const ModelArchitecture *SelectModelArchitecture(std::string_view family) {\n  static const ModelArchitecture *const entries[] = {\n"
    source += "\n".join(["    &" + e.reader_symbol + "," for e in entries])
    source += "\n  };\n  for (const auto *entry : entries)\n    if (family == entry->family) return entry;\n  return nullptr;\n}\n}\n"
    _write_sources(name = name, header = "assembly_registry.h", source = "assembly_registry.cc", header_content = header, source_content = source)

def native_registry(name, entries):
    """Emit the existing ArchitectureFiles selector; paths stay resource-owned."""
    validate_assemblies(entries)
    header = _BANNER + '#pragma once\n#include "lib/loomify/configuration.h"\nnamespace hrx::loomify_gguf::internal {\n'
    signature = "(const model::ModelDescriptor &, const std::string &, const ConfigurationSettings &, ConfigurationFacts *, std::string *);"
    header += "\n".join(["bool " + e.emitter_symbol + signature for e in entries]) + "\n"
    header += "\n".join(["bool " + e.source_facts_symbol + "(FILE *, uint64_t, model::ModelDescriptor *, std::string *);" for e in entries if getattr(e, "source_facts_symbol", None)]) + "\n"
    header += "\n".join([
        "inline constexpr char k" + e.resource_stem + "ExecutionBackbone[] = " + json.encode(_model_command_family(e)) + ";"
        for e in entries
        if getattr(e, "execution_backbone", None)
    ]) + "\n"
    header += "\n".join([
        "inline constexpr char k" + e.resource_stem + "ModelCommandFamily[] = " + json.encode(_model_command_family(e)) + ";"
        for e in entries
        if getattr(e, "model_command_family", None)
    ]) + "\n}\n"
    source = _BANNER + '#include "lib/loomify/architectures.h"\n#include "lib/loomify/assembly_registry.h"\n#include "lib/serving/library_resources.h"\nnamespace hrx::loomify_gguf {\n'
    source += "const ArchitectureFiles *SelectArchitecture(std::string_view family) {\n  static const ArchitectureFiles entries[] = {\n"
    for e in entries:
        resources = ["resources::k" + e.resource_stem + suffix for suffix in ["Implementation", "Preparation", "Execution"]]
        source += "    {" + ", ".join([json.encode(e.family)] + resources + ["resources::kWeights", json.encode("loomify-" + e.family), "{" + ", ".join([json.encode(root) for root in e.roots]) + "}", "{" + ", ".join(["RequiredOperation::" + op for op in e.required_operations]) + "}", "internal::" + e.emitter_symbol, "PublicationLayout::" + _PUBLICATIONS[e.publication], str(e.context_limit), json.encode(e.decode_root) if e.decode_root else "nullptr", "internal::" + e.source_facts_symbol if getattr(e, "source_facts_symbol", None) else "nullptr", "{" + ", ".join([json.encode(key) for key in e.runtime_pool_keys]) + "}"]) + "},\n"
    source += "  };\n  for (const auto &entry : entries)\n    if (family == entry.family) return &entry;\n  return nullptr;\n}\n}\n"
    _write_sources(name = name, header = "assembly_registry.h", source = "assembly_registry.cc", header_content = header, source_content = source)

def _write_loom_impl(ctx):
    ctx.actions.write(ctx.outputs.out, ctx.attr.content)
    return [DefaultInfo(files = depset([ctx.outputs.out]))]

_write_loom = rule(
    implementation = _write_loom_impl,
    attrs = {"content": attr.string(mandatory = True), "out": attr.output(mandatory = True)},
)

_PRINTABLE = " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~"
_HEX = "0123456789abcdef"

def _hex_ascii(value):
    result = ""
    for c in value.elems():
        number = _PRINTABLE.find(c) + 32
        if number < 32:
            fail("ordinary diagnostic/root must use printable ASCII")
        result += _HEX[number // 16] + _HEX[number % 16]
    return result

def _prepare(entry):
    binder = 'func.decl import("prepare") @config_i64(%stage: i32, %key: buffer, %value: i64)\n'
    for i, key in enumerate(entry.runtime_pool_keys):
        binder += "global.rodata.def @ordinary_pool_key_" + str(i) + ' = bytes("' + _hex_ascii(key) + '")\n'
    binder += "func.def public inline @ordinary.bind_pool(%stage: i32, %pool: i64) {\n"
    for i, _ in enumerate(entry.runtime_pool_keys):
        binder += "  %key" + str(i) + " = global.load @ordinary_pool_key_" + str(i) + " : buffer\n"
        binder += "  func.call @config_i64(%stage, %key" + str(i) + ", %pool) : (i32, buffer, i64)\n"
    binder += "  func.return\n}\n"
    source = binder + _BANNER + '''global.rodata.def @ordinary_root = bytes("ROOT_HEX")
global.rodata.def @ordinary_diagnostic = bytes("DIAGNOSTIC_HEX")
func.def public inline @ordinary.unsupported() -> (buffer) {
  %value = global.load @ordinary_diagnostic : buffer
  func.return %value : buffer
}
'''.replace("ROOT_HEX", _hex_ascii(entry.roots[0])).replace("DIAGNOSTIC_HEX", _hex_ascii(entry.unsupported))
    if entry.decode_root:
        source += '''config.decl @loomify.serving.token_capacity : index
global.rodata.def @ordinary_decode_root = bytes("DECODE_HEX")
func.def public inline @ordinary.epoch_root(%tokens: i64) -> (buffer) {
  %prefill = global.load @ordinary_root : buffer
  %decode = global.load @ordinary_decode_root : buffer
  %capacity = config.get @loomify.serving.token_capacity : index
  %one = index.constant 1 : index
  %one64 = scalar.constant 1 : i64
  %multiple = index.cmp ugt, %capacity, %one : index
  %singleton = scalar.cmpi eq, %tokens, %one64 : i64
  %specialized = scalar.andi %multiple, %singleton : i1
  %selected = scf.select %specialized, %decode, %prefill : buffer
  func.return %selected : buffer
}
'''.replace("DECODE_HEX", _hex_ascii(entry.decode_root))
    else:
        source += """func.def public inline @ordinary.epoch_root(%tokens: i64) -> (buffer) {
  %value = global.load @ordinary_root : buffer
  func.return %value : buffer
}
"""
    source += _shape_preparation(entry)
    return source

def _shape_preparation(entry):
    enabled = entry.specialized_shapes
    source = "func.decl @ordinary_declare_stage(%root: buffer, %tokens: i64, %weights: buffer, %pool: i64) -> (i32)\n"
    if enabled:
        source += "config.decl @" + entry.family + ".model.specialized_shapes : index\n"
    source += "func.def public inline @ordinary.state_bytes() -> (offset) {\n  %normal = index.constant 12 : offset\n"
    if enabled:
        source += _shape_guard(entry) + "  %expanded = index.constant 44 : offset\n  %bytes = scf.select %shape_enabled, %expanded, %normal : offset\n"
    else:
        source += "  %bytes = index.constant 12 : offset\n"
    source += "  func.return %bytes : offset\n}\n"
    for rows in _SHAPE_ROWS if enabled else []:
        source += "global.rodata.def @ordinary_shape_" + str(rows) + ' = bytes("' + _hex_ascii(_shape_root(entry.family, rows)) + '")\n'
    source += "func.def @ordinary.prepare_shapes(%state: buffer, %capacity: i64, %fallback: i32, %weights: buffer, %pool: i64) -> (i32) {\n  %count0 = scalar.constant 0 : i32\n"
    if enabled:
        source += _shape_guard(entry) + "  %total = scf.if %shape_enabled -> (i32) {\n"
        source += "  %origin = index.constant 0 : offset\n  %commands = buffer.view %state[%origin] : buffer -> view<11xi32>\n"
        for i, rows in enumerate(_SHAPE_ROWS):
            suffix = str(rows)
            source += "  %rows" + suffix + " = scalar.constant " + suffix + " : i64\n"
            source += "  %needed" + suffix + " = scalar.cmpi ult, %rows" + suffix + ", %capacity : i64\n"
            source += "  %stage" + suffix + " = scf.if %needed" + suffix + " -> (i32) {\n"
            source += "    %root = global.load @ordinary_shape_" + suffix + " : buffer\n"
            source += "    %stage = func.call @ordinary_declare_stage(%root, %rows" + suffix + ", %weights, %pool) : (buffer, i64, buffer, i64) -> (i32)\n    scf.yield %stage : i32\n  } else {\n    scf.yield %fallback : i32\n  }\n"
            source += "  %slot" + suffix + " = index.constant " + str(i + 3) + " : index\n"
            source += "  view.store %stage" + suffix + ", %commands[%slot" + suffix + "] : i32, view<11xi32>\n"
            source += "  %increment" + suffix + " = scalar.extui %needed" + suffix + " : i1 to i32\n"
            source += "  %count" + str(i + 1) + " = scalar.addi %count" + str(i) + ", %increment" + suffix + " : i32\n"
        source += "  scf.yield %count8 : i32\n  } else {\n    scf.yield %count0 : i32\n  }\n  func.return %total : i32\n}\n"
    else:
        source += "  func.return %count0 : i32\n}\n"
    return source

def _shape_epoch(entry, rows):
    return _BANNER + """config.decl @loomify.serving.token_capacity : index
config.decl @FAMILY.model.specialized_shapes : index
command.decl @loomify.FAMILY.execute(%rows: index) launch(%parameters: buffer, %residual: buffer, %epoch: buffer, %map: buffer, %cache: buffer, %input_ids: buffer, %selected_ids: buffer)
kernel.decl @PUBLISHER() launch(%epoch: buffer, %selected_ids: buffer, %output_ids: buffer)
command.def public @ROOT() launch(%parameters: buffer, %residual: buffer, %epoch: buffer, %map: buffer, %cache: buffer, %input_ids: buffer, %output_ids: buffer) {
  %capacity = config.get @loomify.serving.token_capacity : index
  %shape_flag = config.get @FAMILY.model.specialized_shapes : index
  %zero = index.constant 0 : index
  %eligible = index.cmp ne, %shape_flag, %zero : index
  %bucket = index.constant ROWS : index
  %bounded = index.cmp ult, %bucket, %capacity : index
  %fits = scalar.andi %eligible, %bounded : i1
  %rows = scf.select %fits, %bucket, %capacity : index
  %selected_bytes = index.constant 16 : offset
  %selected_ids = buffer.alloca<global> align(256) %selected_bytes : buffer
  command.launch @loomify.FAMILY.execute[%rows](%parameters, %residual, %epoch, %map, %cache, %input_ids, %selected_ids) : [index](buffer, buffer, buffer, buffer, buffer, buffer, buffer)
  kernel.launch @PUBLISHER(%epoch, %selected_ids, %output_ids) : (buffer, buffer, buffer)
  command.return
}
""".replace("FAMILY", entry.family).replace("PUBLISHER", entry.publisher_symbol).replace("ROOT", _shape_root(entry.family, rows)).replace("ROWS", str(rows))

def _shape_control(entry):
    source = "config.decl @" + entry.family + ".model.specialized_shapes : index\n" if entry.specialized_shapes else ""
    source += "func.def @ordinary.shape_stage(%state: buffer, %workload: i32, %fallback: i32) -> (i32) {\n"
    previous = "%fallback"
    if entry.specialized_shapes:
        source += _shape_guard(entry) + "  %result = scf.if %shape_enabled -> (i32) {\n"
        source += "  %origin = index.constant 0 : offset\n  %commands = buffer.view %state[%origin] : buffer -> view<11xi32>\n"
        for i in range(len(_SHAPE_ROWS) - 1, -1, -1):
            rows = str(_SHAPE_ROWS[i])
            source += "  %rows" + rows + " = scalar.constant " + rows + " : i32\n"
            source += "  %fits" + rows + " = scalar.cmpi ule, %workload, %rows" + rows + " : i32\n"
            source += "  %slot" + rows + " = index.constant " + str(i + 3) + " : index\n"
            source += "  %stage" + rows + " = view.load %commands[%slot" + rows + "] : view<11xi32> -> i32\n"
            source += "  %selected" + rows + " = scf.select %fits" + rows + ", %stage" + rows + ", " + previous + " : i32\n"
            previous = "%selected" + rows
        source += "  scf.yield " + previous + " : i32\n  } else {\n    scf.yield %fallback : i32\n  }\n"
        previous = "%result"
    return source + "  func.return " + previous + " : i32\n}\n"

def _epoch(entry, decode = False):
    model = "@loomify." + _model_command_family(entry) + (".decode_model" if decode else ".model")
    root = entry.decode_root if decode else entry.roots[0]
    return _BANNER + """command.decl MODEL() launch(%parameters: buffer, %residual: buffer, %epoch: buffer, %rows: buffer, %state: buffer, %input_ids: buffer, %selected_ids: buffer)
kernel.decl @PUBLISHER() launch(%epoch: buffer, %selected_ids: buffer, %output_ids: buffer)
command.def public @ROOT() launch(%parameters: buffer, %residual: buffer, %epoch: buffer, %rows: buffer, %state: buffer, %input_ids: buffer, %output_ids: buffer) {
  %selected_bytes = index.constant 16 : offset
  %selected_ids = buffer.alloca<global> align(256) %selected_bytes : buffer
  command.launch MODEL(%parameters, %residual, %epoch, %rows, %state, %input_ids, %selected_ids) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer)
  kernel.launch @PUBLISHER(%epoch, %selected_ids, %output_ids) : (buffer, buffer, buffer)
  command.return
}
""".replace("MODEL", model).replace("ROOT", root).replace("PUBLISHER", entry.publisher_symbol)

def _effective_stop_publisher(entry):
    return _BANNER + """config.decl @FAMILY.publication.end_text_id : i32
config.decl @FAMILY.publication.end_turn_id : i32
template.decl @llm.publication.epoch_effective_stops(%epoch: buffer, %selected_ids: buffer, %output_ids: buffer)
kernel.def @PUBLISHER() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%epoch: buffer, %selected_ids: buffer, %output_ids: buffer) {
  %first = config.get @FAMILY.publication.end_text_id : i32
  %second = config.get @FAMILY.publication.end_turn_id : i32
  template.apply<@llm.publication.epoch_effective_stops>(%epoch, %selected_ids, %output_ids) : (buffer, buffer, buffer)
  kernel.return
}
""".replace("FAMILY", entry.family).replace("PUBLISHER", entry.publisher_symbol)

def _control(entry):
    slots = {
        "eos": ["eos_id"],
        "text_and_turn": ["end_text_id", "end_turn_id"],
        "eos_and_turn": ["eos_id", "end_turn_id"],
        "three_stops": ["end_text_id", "end_message_id", "end_turn_id"],
    }[entry.publication]
    source = _BANNER
    prefix = entry.family + ".publication."
    for slot in slots:
        source += "config.decl @" + prefix + slot + " : i32\n"
    source += "config.decl @loomify.publication.terminal_id : i32\n"
    source += "func.def " + ("inline " if entry.publication == "three_stops" else "") + "@loomify.serving.terminal_id() -> (i32) {\n  %terminal = config.get @loomify.publication.terminal_id : i32\n  func.return %terminal : i32\n}\n"
    source += "func.decl pure @llm.publication.map_effective_stops(%token: i32, %terminal: i32) -> (i32)\n"
    source += "func.def public inline @loomify_serving_native_token(%token: i32, %terminal: i32) -> (i32) {\n  %mapped = func.call pure @llm.publication.map_effective_stops(%token, %terminal) : (i32, i32) -> (i32)\n  func.return %mapped : i32\n}\n"
    return source + _shape_control(entry)

def ordinary_products(entry, assemblies = []):
    """Generate only the existing ordinary shell; preserve authored model order."""
    if not entry.ordinary or native.package_name() != "lib/architectures/" + entry.family:
        fail("ordinary products must be declared in their owning architecture package")
    _write_loom(name = "ordinary_prepare_source", out = "generated_prepare.loom", content = _prepare(entry))
    _write_loom(name = "ordinary_epoch_source", out = "generated_epoch.loom", content = _epoch(entry))
    _write_loom(name = "ordinary_control_source", out = "generated_control_core.loom", content = _control(entry))
    backbone = {assembly.family: assembly for assembly in assemblies}[entry.execution_backbone] if entry.execution_backbone else entry
    excluded = backbone.backbone_excluded_srcs if entry.execution_backbone else []
    architecture_srcs = [src for src in backbone.architecture_srcs if src not in excluded]
    if entry.execution_backbone:
        _write_loom(name = "ordinary_publication_source", out = "generated_publication.loom", content = _effective_stop_publisher(entry))
        architecture_srcs.append(":ordinary_publication_source")
    architecture_srcs.append(":ordinary_epoch_source")
    if entry.decode_root:
        _write_loom(name = "ordinary_decode_epoch_source", out = "generated_decode_epoch.loom", content = _epoch(entry, decode = True))
        architecture_srcs.append(":ordinary_decode_epoch_source")
    if entry.specialized_shapes:
        for rows in _SHAPE_ROWS:
            name = "ordinary_t" + str(rows) + "_epoch_source"
            _write_loom(name = name, out = "generated_t" + str(rows) + "_epoch.loom", content = _shape_epoch(entry, rows))
            architecture_srcs.append(":" + name)
    native.filegroup(name = "architecture_sources", srcs = architecture_srcs)
    srcs = architecture_srcs + [src for src in backbone.implementation_srcs if src not in excluded]
    loom_merge(name = "implementation", srcs = srcs)
    loom_merge(name = "implementation_text", srcs = srcs, testonly = True, output_format = "text")
    loom_merge(name = "prepare_library", srcs = [":ordinary_prepare_source", "//lib/serving:ordinary_prepare.loom"])
    control_srcs = [":ordinary_control_source", "//loom-pipeline:llm/common/fixed_epoch_abi.loom", "//lib/serving:ordinary_control.loom", "//lib/serving:ordinary_plan.loom"]
    control_srcs.append("//lib/kernels/publication:two_stops.loom")
    loom_merge(name = "execution", srcs = control_srcs)
