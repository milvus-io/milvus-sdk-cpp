// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <string>

#include "milvus/Export.h"

namespace milvus {

/**
 * @brief Row-level version comparison applied during an upsert.
 *
 * When set, the write only commits rows whose stored version satisfies the
 * comparison against the incoming value. The condition implies a partial
 * update: only the specified fields are updated while others remain unchanged.
 *
 * Requires a server whose serving Proxies support write conditions; old Milvus
 * Proxies silently ignore write_condition and perform an unconditional upsert,
 * so all serving Proxies must be upgraded before sending conditional traffic.
 *
 * Transport errors: the SDK's generic RPC retry does not replay a write after
 * a transport failure - only rate-limit responses are retried, so a write whose
 * response is lost (e.g. gRPC UNAVAILABLE) is surfaced to the caller as an
 * error with an unknown outcome. The row may already have been committed
 * server-side. When exactly-once semantics matter, verify the row state after
 * a transport error instead of relying on a replay.
 */
class MILVUS_SDK_API WriteCondition {
 public:
    /**
     * @brief Comparison operator applied to the version column.
     */
    enum class Op {
        /**
         * @brief Incoming value must be greater than the stored value.
         */
        GT,

        /**
         * @brief Incoming value must be greater than or equal to the stored value.
         */
        GTE,
    };

    /**
     * @brief Policy applied when the version column row is missing.
     */
    enum class MissingRowPolicy {
        /**
         * @brief Insert the row when it is missing (default).
         */
        INSERT_IF_MISSING,

        /**
         * @brief Skip the row when it is missing.
         */
        SKIP_IF_MISSING,

        /**
         * @brief Reject the missing row during preparation.
         */
        ERROR_IF_MISSING,
    };

    /**
     * @brief Constructor
     * @param [in] field the version column name.
     * @param [in] op the comparison operator. Defaults to Op::GT when omitted; the
     * comparison is then applied against the stored value without client-side
     * validation. Invalid fields or incompatible ops surface as server-side failures.
     */
    WriteCondition() = default;
    explicit WriteCondition(std::string field, Op op = Op::GT);

    /**
     * @brief Get the version column name.
     * @return the field.
     */
    const std::string&
    Field() const;

    /**
     * @brief Set the version column name.
     * @param [in] field the field.
     */
    void
    SetField(std::string field);

    /**
     * @brief Set the version column name and return this for chaining.
     * @param [in] field the field.
     */
    WriteCondition&
    WithField(std::string field);

    /**
     * @brief Get the comparison operator.
     * @return the op.
     */
    Op
    GetOp() const;

    /**
     * @brief Set the comparison operator.
     * @param [in] op the op.
     */
    void
    SetOp(Op op);

    /**
     * @brief Set the comparison operator and return this for chaining.
     * @param [in] op the op.
     */
    WriteCondition&
    WithOp(Op op);

    /**
     * @brief Get the policy for missing rows.
     * @return the on missing.
     */
    MissingRowPolicy
    OnMissing() const;

    /**
     * @brief Set the policy for missing rows.
     * @param [in] on_missing the on missing.
     */
    void
    SetOnMissing(MissingRowPolicy on_missing);

    /**
     * @brief Set the policy for missing rows and return this for chaining.
     * @param [in] on_missing the on missing.
     */
    WriteCondition&
    WithOnMissing(MissingRowPolicy on_missing);

 private:
    std::string field_;
    Op op_{Op::GT};
    MissingRowPolicy on_missing_{MissingRowPolicy::INSERT_IF_MISSING};
};

}  // namespace milvus
