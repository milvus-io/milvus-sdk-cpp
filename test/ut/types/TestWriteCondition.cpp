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

#include <gtest/gtest.h>

#include "milvus/types/WriteCondition.h"

class WriteConditionTest : public ::testing::Test {};

TEST_F(WriteConditionTest, ConstructorsAndAccessors) {
    milvus::WriteCondition condition;
    EXPECT_TRUE(condition.Field().empty());
    EXPECT_EQ(condition.GetOp(), milvus::WriteCondition::Op::GT);
    EXPECT_EQ(condition.OnMissing(), milvus::WriteCondition::MissingRowPolicy::INSERT_IF_MISSING);

    condition.SetField("version");
    condition.SetOp(milvus::WriteCondition::Op::GTE);
    condition.SetOnMissing(milvus::WriteCondition::MissingRowPolicy::ERROR_IF_MISSING);
    EXPECT_EQ(condition.Field(), "version");
    EXPECT_EQ(condition.GetOp(), milvus::WriteCondition::Op::GTE);
    EXPECT_EQ(condition.OnMissing(), milvus::WriteCondition::MissingRowPolicy::ERROR_IF_MISSING);

    auto& ref = condition.WithField("ver")
                    .WithOp(milvus::WriteCondition::Op::GT)
                    .WithOnMissing(milvus::WriteCondition::MissingRowPolicy::SKIP_IF_MISSING);
    EXPECT_EQ(&ref, &condition);
    EXPECT_EQ(condition.Field(), "ver");
    EXPECT_EQ(condition.GetOp(), milvus::WriteCondition::Op::GT);
    EXPECT_EQ(condition.OnMissing(), milvus::WriteCondition::MissingRowPolicy::SKIP_IF_MISSING);

    milvus::WriteCondition constructed("version", milvus::WriteCondition::Op::GTE);
    EXPECT_EQ(constructed.Field(), "version");
    EXPECT_EQ(constructed.GetOp(), milvus::WriteCondition::Op::GTE);
}
