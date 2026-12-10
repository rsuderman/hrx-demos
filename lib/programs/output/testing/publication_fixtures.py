# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Force raw/effective stop differences and guarded packet boundaries."""

from pathlib import Path
import sys

profile, provider, checks = sys.argv[1:]
raw, extra = ([73440], 2) if profile == "one" else ([1, 106], 50)
effective = sorted(set(raw + [extra]))
conventions = (
    "config.def @loomify.publication.stop_count = " + str(len(effective)) + " : index\n"
)
conventions += "".join(
    f"config.def @loomify.publication.stop_{i} = {effective[i] if i < len(effective) else 0} : i32\n"
    for i in range(64)
)
Path(provider).write_text(
    conventions + f"""config.def @loomify.serving.token_capacity = 8 : index
config.def @loomify.attention.cache_capacity = 64 : index
config.def @loomify.publication.raw_count = {len(raw)} : index
config.def @loomify.publication.raw_first = {raw[0]} : i32
config.def @loomify.publication.raw_second = {raw[1] if len(raw) == 2 else 0} : i32
kernel.decl @loomify_publish_valid_chunk_epoch_id() launch(%epoch: buffer, %winner: buffer, %output: buffer)
command.def @publication.actual() launch(%epoch: buffer, %winner: buffer, %output: buffer) {{
  kernel.launch @loomify_publish_valid_chunk_epoch_id(%epoch, %winner, %output) : (buffer, buffer, buffer)
  command.return
}}
"""
)
# Expected writes are fixed fixture data, independent of the production packet
# predicate and source-stop mapper. The packet terminal deliberately differs
# from every source stop and convention-only token.
cases = [(f"winner_{v}", v, 3, 7, 2, 1, 15, True) for v in raw + [extra, 17, 0]]
cases += [
    ("no_output", raw[0], 3, 7, 2, 0, -1, False),
    ("bad_slot", raw[0], 3, 7, 2, 1, 16, False),
    ("negative_begin", raw[0], 3, 7, -1, 1, 0, False),
    ("empty", raw[0], 0, 7, 0, 1, 0, False),
    ("too_many", raw[0], 9, 7, 0, 1, 0, False),
    ("row_tail", raw[0], 3, 7, 6, 1, 0, False),
    ("context_tail", raw[0], 2, 63, 0, 1, 0, False),
    ("legal_tail", raw[0], 3, 61, 5, 1, 0, True),
]
text = [
    "command.decl @publication.actual() launch(%epoch: buffer, %winner: buffer, %output: buffer)\n"
]
for name, winner, n, position, begin, output, slot, writes in cases:
    stores = "\n".join(
        f"  %v{i} = scalar.constant {value} : i32\n"
        f"  view.store %v{i}, %packet[{i}] : i32, view<520xi32>"
        for i, value in [
            (2, output),
            (3, n),
            (4, position),
            (5, begin),
            (7, slot),
            (515, 777),
        ]
    )
    expected = 777 if winner in raw else winner
    write = (
        f"  %out = buffer.view %output[%origin] : buffer -> view<16xi32>\n"
        f"  %value = scalar.constant {expected} : i32\n"
        f"  view.store %value, %out[{slot}] : i32, view<16xi32>\n"
        if writes
        else ""
    )
    text.append(f"""
func.def @publication.init_{name}(%epoch: buffer) {{
  %origin = index.constant 0 : offset
  %packet = buffer.view %epoch[%origin] : buffer -> view<520xi32>
{stores}
  func.return
}}
func.def @publication.expected_{name}(%epoch: buffer, %winner: buffer, %output: buffer) {{
  %origin = index.constant 0 : offset
{write}  func.return
}}
check.scenario @publication.{name} {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
    %epoch = check.generate.fill value(0) : tensor<520xi32>
    check.generate<@publication.init_{name}>(%epoch) : (tensor<520xi32>) -> ()
    %winner = check.generate.fill value({winner}) : tensor<4xi32>
    %storage = check.generate.fill value(-99) : tensor<24xi32>
    %output = check.tensor.view %storage offset(16) : tensor<24xi32> -> tensor<16xi32>
    check.compare<@publication.actual, @publication.expected_{name}>(%epoch, %winner, %output) : (tensor<520xi32>, tensor<4xi32>, tensor<16xi32>) -> () {{
      check.expect.bitwise actual(%storage) expected(%storage) : tensor<24xi32>
      check.expect.bitwise actual(%epoch) expected(%epoch) : tensor<520xi32>
      check.expect.bitwise actual(%winner) expected(%winner) : tensor<4xi32>
    }}
  }}
  check.return
}}
""")
Path(checks).write_text("".join(text))
