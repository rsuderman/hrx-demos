// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOMIFY_TEXT_TOOL_DIALECTS_FIXTURE_H_
#define LOOMIFY_TEXT_TOOL_DIALECTS_FIXTURE_H_
namespace hrx::text::serve {
inline constexpr char kToolDialectsFixture[] = R"JINJA(
{%- set wire = tool_call_format if tool_call_format is defined else 'xml' -%}
{%- for m in messages -%}
{%- if m.role == 'assistant' -%}
{{- '<assistant>' -}}
{%- if m.reasoning_content -%}{{- '<think>'+m.reasoning_content+'</think>' -}}{%- endif -%}
{%- if m.content -%}{{- m.content -}}{%- endif -%}
{%- if m.tool_calls -%}
{%- if wire == 'json' -%}
{%- for c in m.tool_calls -%}
{%- if (loop.first and m.content) or not loop.first -%}{{- '\n' -}}{%- endif -%}
{{- '<tool_call>{"name":"'+c.function.name+'","arguments":' -}}
{%- if c.function.arguments is string -%}{{- c.function.arguments -}}{%- else -%}{{- c.function.arguments|tojson -}}{%- endif -%}
{{- '}</tool_call>' -}}
{%- endfor -%}
{%- else -%}
{%- for c in m.tool_calls -%}
{%- if (loop.first and m.content) or not loop.first -%}{{- '\n' -}}{%- endif -%}
{{- '<tool_call>\n<function='+c.function.name+'>\n' -}}
{%- for key,value in c.function.arguments|items -%}
{{- '<parameter='+key+'>\n' -}}
{%- if value is string -%}{{- value -}}{%- else -%}{{- value|tojson -}}{%- endif -%}
{{- '\n</parameter>\n' -}}
{%- endfor -%}
{{- '</function>\n</tool_call>' -}}
{%- endfor -%}
{%- endif -%}
{%- endif -%}
{{- '</turn>' -}}
{%- else -%}{{- '<user>'+m.content+'</turn>' -}}{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<assistant>' -}}{%- endif -%}
)JINJA";
} // namespace hrx::text::serve
#endif
