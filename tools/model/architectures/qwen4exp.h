// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef HRX_SOLUTIONS_TOOLS_MODEL_ARCHITECTURES_QWEN4EXP_H_
#define HRX_SOLUTIONS_TOOLS_MODEL_ARCHITECTURES_QWEN4EXP_H_
#include "tools/model/model_descriptor.h"
namespace hrx::model {
// Bind the Qwen4Exp trunk and validate any trailing predictor tensors.
bool ReadQwen4ExpDescriptor(const GgufCatalog &, ModelDescriptor *,
                            std::string *);
// Derives the nonempty valid prefix from trailing UNUSED token types, borrowing
// only the primary admitted header. Failure preserves descriptor and file
// cursor.
bool ResolveQwen4ExpVocabulary(FILE *, const GgufCatalog &, ModelDescriptor *,
                               std::string *);
} // namespace hrx::model
#endif
