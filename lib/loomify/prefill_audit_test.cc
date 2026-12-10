// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loomify/prefill_audit.h"
#include "loomc/context.h"
#include "loomc/result.h"
#include "loomc/source.h"
#include "loomc/workspace.h"
#include "gtest/gtest.h"
#include <memory>
namespace hrx::loomify_gguf {
namespace {
template <class T, void (*Release)(T *)>
using Owner = std::unique_ptr<T, decltype(Release)>;
bool Ok(loomc_status_t s) {
  bool ok = loomc_status_is_ok(s);
  if (!ok) {
    auto m = loomc_status_message(s);
    ADD_FAILURE() << std::string(m.data, m.size);
  }
  loomc_status_free(s);
  return ok;
}
class PrefillAuditTest : public ::testing::Test {
protected:
  Owner<loomc_context_t, loomc_context_release> context{nullptr,
                                                        loomc_context_release};
  Owner<loomc_workspace_t, loomc_workspace_release> workspace{
      nullptr, loomc_workspace_release};
  Owner<loomc_module_t, loomc_module_release> module{nullptr,
                                                     loomc_module_release};
  void SetUp() override {
    loomc_context_t *c = nullptr;
    ASSERT_TRUE(
        Ok(loomc_context_create(nullptr, loomc_allocator_system(), &c)));
    context.reset(c);
    loomc_workspace_t *w = nullptr;
    ASSERT_TRUE(
        Ok(loomc_workspace_create(nullptr, loomc_allocator_system(), &w)));
    workspace.reset(w);
  }
  void Parse(const std::string &text) {
    loomc_source_options_t options{};
    options.format = LOOMC_SOURCE_FORMAT_TEXT;
    options.storage = LOOMC_SOURCE_STORAGE_COPY;
    options.contents = loomc_make_byte_span(text.data(), text.size());
    loomc_source_t *s = nullptr;
    ASSERT_TRUE(
        Ok(loomc_source_create(&options, loomc_allocator_system(), &s)));
    Owner<loomc_source_t, loomc_source_release> source(s, loomc_source_release);
    loomc_module_t *m = nullptr;
    loomc_result_t *r = nullptr;
    ASSERT_TRUE(Ok(loomc_module_deserialize_from_source(
        context.get(), workspace.get(), s, nullptr, loomc_allocator_system(),
        &m, &r)));
    Owner<loomc_result_t, loomc_result_release> result(r, loomc_result_release);
    std::string diagnostics;
    for (size_t i = 0; r && i < loomc_result_diagnostic_count(r); ++i) {
      auto d = loomc_result_diagnostic_at(r, i);
      diagnostics.append(d->message.data, d->message.size).append("\n");
    }
    ASSERT_TRUE(r && loomc_result_succeeded(r)) << diagnostics << text;
    module.reset(m);
  }
  PrefillAuditReport Run(std::vector<PrefillAuditRoot> roots = {{"root", 128}},
                         PrefillAuditPolicy policy = {}) {
    PrefillAuditReport report;
    std::string error;
    EXPECT_TRUE(AuditPrefill(module.get(), roots, policy, &report, &error))
        << error;
    return report;
  }
  std::string Kernel(const std::string &name = "ggml_linear_q4k_q8_1_x4") {
    return "kernel.def @" + name + R"((%rows: index, %K: index, %N: index) {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%rows, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%x: buffer) { kernel.return }
)";
  }
  std::string Launch(const std::string &rows = "%rows",
                     const std::string &n = "%N") {
    return "kernel.launch @ggml_linear_q4k_q8_1_x4[" + rows + ", %K, " + n +
           "](%x) : (buffer)\n";
  }
  std::string Root(const std::string &body, const std::string &name = "root",
                   const std::string &rows = "17",
                   const std::string &n = "128") {
    return "command.def public @" + name + R"(() launch(%x: buffer) {
  %rows = index.constant )" +
           rows + R"( : index
  %K = index.constant 256 : index
  %N = index.constant )" +
           n + " : index\n" + body + "command.return\n}\n";
  }
};
TEST_F(PrefillAuditTest, InspectionLeavesProgramUnchanged) {
  Parse(Kernel() + Root(Launch()));
  auto text = [&]() {
    loomc_source_t *raw = nullptr;
    EXPECT_TRUE(Ok(loomc_module_print_text_to_source(
        module.get(), nullptr, loomc_allocator_system(), &raw)));
    Owner<loomc_source_t, loomc_source_release> source(raw,
                                                       loomc_source_release);
    const auto bytes = loomc_source_contents(source.get());
    return std::string(reinterpret_cast<const char *>(bytes.data),
                       bytes.data_length);
  };
  const auto before = text();
  const auto first = Run();
  const auto second = Run();
  EXPECT_EQ(PrefillAuditJson(first), PrefillAuditJson(second));
  EXPECT_EQ(text(), before);
}

TEST_F(PrefillAuditTest, ReportsWidePotentialAndBoundedJsonWithoutMutation) {
  Parse(Kernel() + Root(Launch()));
  auto r = Run();
  ASSERT_EQ(r.finding_count, 1u);
  EXPECT_EQ(r.verdict(), "fallback_detected");
  const auto &v = r.findings[0];
  EXPECT_EQ(v.root_capacity, 128);
  EXPECT_EQ(v.launch_rows, 17);
  EXPECT_EQ(v.k, 256);
  EXPECT_EQ(v.n, 128);
  EXPECT_FALSE(v.runtime_active_rows);
  EXPECT_NE(PrefillAuditJson(r).find("static_potential_routes"),
            std::string::npos);
  EXPECT_EQ(Run().finding_count, 1u);
}
TEST_F(PrefillAuditTest, WidthExemptionsAndSmallRowsAreExplicit) {
  for (auto n : {"32", "288", "128"}) {
    Parse(Kernel() +
          Root(Launch(), "root", n == std::string("128") ? "16" : "17", n));
    auto r = Run();
    ASSERT_EQ(r.exemption_count, 1u);
    EXPECT_EQ(r.finding_count, 0u);
    EXPECT_EQ(r.exemptions[0].classification,
              n == std::string("128") ? "outside_large_prefill_policy"
                                      : "narrow_unaligned_width");
  }
}
TEST_F(PrefillAuditTest, NestedTransitiveCallsSubstitutePerContextAndRoot) {
  auto child = R"(command.def @child(%r: index) launch(%x: buffer) {
 %K = index.constant 256 : index
 %N = index.constant 128 : index
 kernel.launch @ggml_linear_q4k_q8_1_x4[%r, %K, %N](%x) : (buffer)
 command.return
}
)";
  auto body = R"(  %one = index.constant 1 : index
  %yes = scalar.constant true : i1
  scf.if %yes {
    command.launch @child[%one](%x) : (buffer)
    command.launch @child[%rows](%x) : (buffer)
  }
)";
  Parse(Kernel() + child + Root(body) + Root(body, "other", "32"));
  auto r = Run({{"root", 17}, {"other", 32}});
  EXPECT_EQ(r.finding_count, 2u);
  EXPECT_EQ(r.exemption_count, 2u);
  ASSERT_EQ(r.findings.size(), 2u);
  EXPECT_NE(r.findings[0].path.find("child"), std::string::npos);
  EXPECT_EQ(r.findings[1].launch_rows, 32);
}
TEST_F(PrefillAuditTest, ConstantDeadRegionIgnoredDynamicRegionRetained) {
  auto body = std::string("%no = scalar.constant false : i1\nscf.if %no {\n") +
              Launch() + "}\n";
  Parse(Kernel() + Root(body));
  EXPECT_EQ(Run().finding_count, 0u);
  auto dynamic =
      "command.def public @root(%p: i1) launch(%x: buffer) {\n%rows = index.constant 17 : index\n%K = index.constant 256 : index\n%N = index.constant 128 : index\nscf.if %p {\n" +
      Launch() + "}\ncommand.return\n}\n";
  Parse(Kernel() + dynamic);
  auto r = Run();
  ASSERT_EQ(r.finding_count, 1u);
  EXPECT_TRUE(r.findings[0].dynamic_branch);
}
TEST_F(PrefillAuditTest, UnknownWidthsAndRowsNeverPass) {
  Parse(
      Kernel() +
      "command.def public @root(%N: index) launch(%x: buffer) {\n%rows = index.constant 17 : index\n%K = index.constant 256 : index\n" +
      Launch() + "command.return\n}\n");
  auto r = Run();
  EXPECT_EQ(r.verdict(), "incomplete");
  EXPECT_EQ(r.unresolved[0].classification, "unknown_projection_dimensions");
  Parse(
      Kernel() +
      "command.def public @root(%rows: index) launch(%x: buffer) {\n%N = index.constant 128 : index\n%K = index.constant 256 : index\n" +
      Launch() + "command.return\n}\n");
  EXPECT_EQ(Run().verdict(), "incomplete");
}
TEST_F(PrefillAuditTest, RecursionAndMissingRootsAreUnresolved) {
  Parse(
      "command.def public @root() launch() { command.launch @root[]() : () command.return }\n");
  auto r = Run();
  EXPECT_EQ(r.verdict(), "incomplete");
  EXPECT_EQ(r.unresolved[0].classification, "recursive_call");
  EXPECT_EQ(Run({{"absent", 17}}).verdict(), "incomplete");
}
TEST_F(PrefillAuditTest, BudgetsAreExplicitAndDoNotEraseVerdicts) {
  Parse(Kernel() + Root(Launch() + Launch() + Launch()));
  auto r = Run({{"root", 17}}, {17, 20000, 1});
  EXPECT_EQ(r.finding_count, 3u);
  EXPECT_EQ(r.findings.size(), 1u);
  EXPECT_TRUE(r.records_truncated);
  r = Run({{"root", 17}}, {17, 1, 64});
  EXPECT_EQ(r.verdict(), "incomplete");
}
TEST_F(PrefillAuditTest, AutomaticCustomRootsAreUninspected) {
  Parse(Kernel() + Root(Launch()));
  auto r = Run({});
  EXPECT_EQ(r.roots.size(), 1u);
  EXPECT_FALSE(r.roots[0].logical_rows);
  EXPECT_GT(r.unresolved_count, 0u);
}

TEST_F(PrefillAuditTest,
       RealClassifierSignaturesUseTheirOwnRowAndDimensionPositions) {
  struct Case {
    const char *name, *signature, *workloads, *category;
  };
  // Signatures are copied from maintained kernel definitions; distinct sentinel
  // extents catch accidental universal-first-workload and N/K swaps.
  for (
      auto c : {
          Case{"llm.projection.q4k_q8_pair", "%r: index, %k: index, %n: index",
               "%rows, %K, %N", "packed_pair_quad"},
          Case{"llm.projection.q5k_q8_quad", "%r: index, %k: index, %n: index",
               "%rows, %K, %N", "packed_pair_quad"},
          Case{"llm.projection.q6k_q8_quad", "%r: index, %k: index, %n: index",
               "%rows, %K, %N", "packed_pair_quad"},
          Case{"llm.projection.q1_0_cohort",
               "%c: index, %r: index, %k: index, %n: index",
               "%four, %rows, %K, %N", "packed_cohort"},
          Case{
              "llm.experts.indexed_swiglu_w2_small",
              "%gt: index, %ut: index, %n: index, %t: index, %k: index, %e: index, %f: index, %minimum: index, %control: view<3xi32>",
              "%four, %four, %N, %rows, %K, %four, %four, %four, %control",
              "indexed_expert"},
          Case{
              "llm.experts.indexed_swiglu_w4_small",
              "%gt: index, %ut: index, %n: index, %t: index, %k: index, %e: index, %f: index, %minimum: index, %control: view<3xi32>",
              "%four, %four, %N, %rows, %K, %four, %four, %four, %control",
              "indexed_expert"},
          Case{
              "llm.experts.indexed_gate_w4_small",
              "%tag: index, %n: index, %t: index, %k: index, %e: index, %f: index, %minimum: index, %control: view<3xi32>",
              "%four, %N, %rows, %K, %four, %four, %four, %control",
              "indexed_expert"},
          Case{
              "llm.experts.indexed_down_w2_small",
              "%tag: index, %n: index, %t: index, %k: index, %e: index, %f: index, %minimum: index, %control: view<3xi32>",
              "%four, %N, %rows, %K, %four, %four, %four, %control",
              "indexed_expert"},
          Case{"llm.experts.bf16_project",
               "%c: index, %g: index, %u: index, %gated: i1, %shared: i1",
               "%rows, %four, %four, %yes, %yes", "bf16_expert"},
          Case{
              "llm.experts.bf16_project",
              "%c: index, %g: index, %u: index, %gated: i1, %shared: i1, %control: view<3xi32>",
              "%rows, %four, %four, %yes, %yes, %control", "bf16_expert"},
          Case{
              "llm.experts.bf16_project",
              "%c: index, %g: index, %u: index, %gated: i1, %shared: i1, %control: view<3xi32>, %minimum: index",
              "%rows, %four, %four, %yes, %yes, %control, %four",
              "bf16_expert"},
          Case{
              "llm.experts.bf16_project",
              "%c: index, %g: index, %u: index, %gated: i1, %shared: i1, %control: view<3xi32>, %minimum: index, %singleton: i1",
              "%rows, %four, %four, %yes, %yes, %control, %four, %yes",
              "bf16_expert"},
          Case{"llm.decoder.attention_rows_h128",
               "%r: index, %q: index, %k: index", "%rows, %four, %four",
               "scalar_attention"},
          Case{"llama32_attention_rows", "%r: index", "%rows",
               "scalar_attention"},
          Case{"llm.platform.attention.h128_gqa2_rows_pair",
               "%c: index, %h: index", "%rows, %four", "scalar_attention"},
          Case{"llm.attention.attend_h256_scaled_rows", "%c: index, %h: index",
               "%rows, %four", "scalar_attention"},
          Case{"llm.attention.attend_h256_scaled_small", "%c: index, %h: index",
               "%rows, %four", "scalar_attention"},
          Case{"llm.attention.attend_padded_h256", "%c: index, %h: index",
               "%rows, %four", "scalar_attention"},
      }) {
    SCOPED_TRACE(c.name);
    std::string kernel =
        "kernel.def @" + std::string(c.name) + "(" + c.signature + R"() {
 %one = index.constant 1 : index
 kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%x: buffer) { kernel.return }
)";
    Parse(
        kernel +
        Root(
            "%four = index.constant 4 : index\n%yes = scalar.constant true : i1\n%origin = index.constant 0 : offset\n%control = buffer.view %x[%origin] : buffer -> view<3xi32>\nkernel.launch @" +
            std::string(c.name) + "[" + c.workloads + "](%x) : (buffer)\n"));
    auto r = Run();
    ASSERT_EQ(r.finding_count, 1u) << PrefillAuditJson(r);
    EXPECT_EQ(r.findings[0].operation_class, c.category);
    EXPECT_EQ(r.findings[0].launch_rows, 17);
    if (std::string(c.category) == "indexed_expert") {
      EXPECT_EQ(r.findings[0].k, 256);
      EXPECT_EQ(r.findings[0].n, 128);
    }
    if (std::string(c.category) != "scalar_attention") {
      EXPECT_TRUE(r.findings[0].k);
      EXPECT_TRUE(r.findings[0].n);
    }
  }
}
TEST_F(PrefillAuditTest, UnquantizedSignaturesKeepRuntimeCountSeparate) {
  for (const char *kind : {"f32", "f16", "bf16"}) {
    const std::string name =
        "llm.projection." + std::string(kind) + "_rows_kernel";
    auto kernel = "kernel.def @" + name + R"((%rows: index) {
 %one = index.constant 1 : index
 kernel.launch.config workgroups(%rows, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%K: index, %N: index, %fixed: i32, %offset: offset, %count: buffer, %input: buffer, %weight: buffer, %output: buffer) { kernel.return }
)";
    Parse(
        kernel +
        Root(
            "%fixed = scalar.constant -1 : i32\n%origin = index.constant 0 : offset\nkernel.launch @" +
            name +
            "[%rows](%K, %N, %fixed, %origin, %x, %x, %x, %x) : (index, index, i32, offset, buffer, buffer, buffer, buffer)\n"));
    auto r = Run();
    ASSERT_EQ(r.finding_count, 1u);
    EXPECT_EQ(r.findings[0].k, 256);
    EXPECT_EQ(r.findings[0].n, 128);
    EXPECT_FALSE(r.findings[0].runtime_active_rows);
  }
}
TEST_F(PrefillAuditTest, FunctionReturnConstantsAndArithmeticFlowIntoLaunches) {
  auto f = R"(func.def pure @width(%a: index, %b: index) -> (index) {
 %n = index.add %a, %b : index
 func.return %n : index
}
)";
  Parse(
      Kernel() + f +
      Root("%n = func.call pure @width(%N, %N) : (index, index) -> (index)\n" +
           Launch("%rows", "%n")));
  auto r = Run();
  ASSERT_EQ(r.finding_count, 1u);
  EXPECT_EQ(r.findings[0].n, 256);
}
TEST_F(PrefillAuditTest,
       NamesCannotExemptMultirowAndUnknownKernelsAreCoverageOnly) {
  Parse(Kernel() + Root(Launch(), "fake.lm_head"));
  EXPECT_EQ(Run({{"fake.lm_head", 128}}).finding_count, 1u);
  auto text = Kernel("unrelated") +
              Root("kernel.launch @unrelated[%rows, %K, %N](%x) : (buffer)\n");
  Parse(text);
  auto r = Run();
  EXPECT_EQ(r.unclassified_launches, 1u);
  EXPECT_EQ(r.verdict(), "pass");
}
TEST_F(PrefillAuditTest,
       AutomaticOrdinaryWrapperUsesVerifiedSevenBufferExecuteAbi) {
  auto execute =
      R"(command.def @loomify.example.execute(%rows: index) launch(%a: buffer, %b: buffer, %c: buffer, %d: buffer, %e: buffer, %f: buffer, %g: buffer) {
 %K = index.constant 256 : index
 %N = index.constant 128 : index
 kernel.launch @ggml_linear_q4k_q8_1_x4[%rows, %K, %N](%a) : (buffer)
 command.return
}
command.def public @root() launch(%a: buffer, %b: buffer, %c: buffer, %d: buffer, %e: buffer, %f: buffer, %g: buffer) {
 %rows = index.constant 32 : index
 command.launch @loomify.example.execute[%rows](%a, %b, %c, %d, %e, %f, %g) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer)
 command.return
}
)";
  Parse(Kernel() + execute);
  auto r = Run({});
  ASSERT_EQ(r.roots.size(), 1u);
  EXPECT_EQ(r.roots[0].logical_rows, 32);
  EXPECT_EQ(r.unresolved_count, 0u);
  ASSERT_EQ(r.findings.size(), 1u);
  EXPECT_EQ(r.findings[0].root_capacity, 32);
}

TEST_F(PrefillAuditTest,
       LogicalSmallRootIsOutsidePolicyEvenWithPaddedLaunchRows) {
  Parse(Kernel() + Root(Launch(), "root", "32"));
  auto r = Run({{"root", 16}});
  EXPECT_EQ(r.verdict(), "pass");
  ASSERT_EQ(r.exemptions.size(), 1u);
  EXPECT_EQ(r.exemptions[0].root_capacity, 16);
  EXPECT_EQ(r.exemptions[0].launch_rows, 32);
}
TEST_F(PrefillAuditTest, MalformedKnownAbiIsUnresolvedRatherThanAccepted) {
  auto kernel =
      R"(kernel.def @ggml_linear_q4k_q8_1_x4(%rows: index, %K: index) {
 %one = index.constant 1 : index
 kernel.launch.config workgroups(%rows, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%x: buffer) { kernel.return }
)";
  Parse(
      kernel +
      Root(
          "kernel.launch @ggml_linear_q4k_q8_1_x4[%rows, %K](%x) : (buffer)\n"));
  auto r = Run();
  EXPECT_EQ(r.verdict(), "incomplete");
  ASSERT_EQ(r.unresolved.size(), 1u);
  EXPECT_EQ(r.unresolved[0].classification, "malformed_classifier_abi");
}

TEST_F(PrefillAuditTest, NarrowingCastCannotHideReachableFallbackInElseArm) {
  Parse(
      Kernel() +
      Root(
          "%v = index.constant 256 : index\n%p = index.cast %v : index to i1\nscf.if %p {\n} else {\n" +
          Launch() + "}\n"));
  auto r = Run();
  ASSERT_EQ(r.finding_count, 1u);
  EXPECT_FALSE(
      r.findings[0].dynamic_branch); // low bit of256 is provably false.
}
TEST_F(PrefillAuditTest, NarrowingDimensionsAndAddressRoundTripsUseTypedBits) {
  Parse(
      Kernel() +
      Root(
          "%big = index.constant 273 : index\n%narrow = index.cast %big : index to i8\n%r = index.cast %narrow : i8 to index\n" +
          Launch("%r")));
  auto r = Run();
  ASSERT_EQ(r.finding_count, 1u);
  EXPECT_EQ(r.findings[0].launch_rows, 17);
  // i8 all-ones is sign-extended entering index but zero-extended entering
  // offset.
  Parse(
      Kernel() +
      Root(
          "%minus = scalar.constant -1 : i8\n%offset = index.cast %minus : i8 to offset\n%rows2 = index.cast %offset : offset to i16\n%r = index.cast %rows2 : i16 to index\n" +
          Launch("%r")));
  r = Run();
  ASSERT_EQ(r.finding_count, 1u);
  EXPECT_EQ(r.findings[0].launch_rows, 255);
}
} // namespace
} // namespace hrx::loomify_gguf
