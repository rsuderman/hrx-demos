#!/usr/bin/env python3
# Copyright 2026 AMD ROCm Software
# SPDX-License-Identifier: MIT
"""Source-derived stop slots; never treat the Harmony channel end as EOS."""

from pathlib import Path
import sys

text = ["""config.def @gpt-oss.publication.end_text_id = 3 : i32
config.def @gpt-oss.publication.end_message_id = 2 : i32
kernel.decl @gpt_oss_publish_epoch_id() launch(%epoch: buffer, %selected_ids: buffer, %output_ids: buffer)
"""]
text.append("config.def @loomify.publication.terminal_id = 1 : i32\n")
text.append("config.def @loomify.publication.stop_count = 3 : index\n")
text.extend(
    f"config.def @loomify.publication.stop_{i} = {([3, 2, 1][i] if i < 3 else 0)} : i32\n"
    for i in range(64)
)
for serial, (token, selected, slot) in enumerate(
    [(3, 1, 0), (2, 1, 15), (1, 1, 7), (4, 1, 0), (17, 1, 15), (-99, 0, 7)]
):
    name = f"gptoss.publication.{serial}"
    expected = 1 if token in (3, 2) else token
    text.append(f"""func.def @{name}.init(%epoch: buffer, %selected: buffer) {{
  %zero = index.constant 0 : offset
  %e = buffer.view %epoch[%zero] : buffer -> view<520xi32>
  %s = buffer.view %selected[%zero] : buffer -> view<4xi32>
  %flag = scalar.constant {selected} : i32
  %slot = scalar.constant {slot} : i32
  %terminal = scalar.constant 1 : i32
  %token = scalar.constant {token} : i32
  view.store %flag, %e[2] : i32, view<520xi32>
  view.store %slot, %e[7] : i32, view<520xi32>
  view.store %terminal, %e[515] : i32, view<520xi32>
  view.store %token, %s[0] : i32, view<4xi32>
  func.return
}}
command.def @{name}.actual() launch(%epoch: buffer, %selected: buffer, %output: buffer) {{
  kernel.launch @gpt_oss_publish_epoch_id(%epoch, %selected, %output) : (buffer, buffer, buffer)
  command.return
}}
func.def @{name}.expected(%epoch: buffer, %selected: buffer, %output: buffer) {{
""")
    if selected:
        text.append(f"""  %zero = index.constant 0 : offset
  %out = buffer.view %output[%zero] : buffer -> view<16xi32>
  %value = scalar.constant {expected} : i32
  view.store %value, %out[{slot}] : i32, view<16xi32>
""")
    text.append(f"""  func.return
}}
check.scenario @{name}.witness {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
    %epoch = check.generate.fill value(99) : tensor<520xi32>
    %selected = check.generate.fill value(99) : tensor<4xi32>
    %owner = check.generate.fill value(-77) : tensor<24xi32>
    %output = check.tensor.view %owner offset(16) : tensor<24xi32> -> tensor<16xi32>
    check.generate<@{name}.init>(%epoch, %selected) : (tensor<520xi32>, tensor<4xi32>) -> ()
    check.compare<@{name}.actual, @{name}.expected>(%epoch, %selected, %output) : (tensor<520xi32>, tensor<4xi32>, tensor<16xi32>) -> () {{
      check.expect.bitwise actual(%owner) expected(%owner) : tensor<24xi32>
      check.expect.bitwise actual(%epoch) expected(%epoch) : tensor<520xi32>
      check.expect.bitwise actual(%selected) expected(%selected) : tensor<4xi32>
    }}
  }}
  check.return
}}
""")
Path(sys.argv[1]).write_text("".join(text))
