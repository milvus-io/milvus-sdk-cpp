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

#include "milvus/types/WriteCondition.h"

#include <utility>

namespace milvus {

WriteCondition::WriteCondition(std::string field, Op op) : field_(std::move(field)), op_(op) {
}

const std::string&
WriteCondition::Field() const {
    return field_;
}

void
WriteCondition::SetField(std::string field) {
    field_ = std::move(field);
}

WriteCondition&
WriteCondition::WithField(std::string field) {
    SetField(std::move(field));
    return *this;
}

WriteCondition::Op
WriteCondition::GetOp() const {
    return op_;
}

void
WriteCondition::SetOp(Op op) {
    op_ = op;
}

WriteCondition&
WriteCondition::WithOp(Op op) {
    SetOp(op);
    return *this;
}

WriteCondition::MissingRowPolicy
WriteCondition::OnMissing() const {
    return on_missing_;
}

void
WriteCondition::SetOnMissing(MissingRowPolicy on_missing) {
    on_missing_ = on_missing;
}

WriteCondition&
WriteCondition::WithOnMissing(MissingRowPolicy on_missing) {
    SetOnMissing(on_missing);
    return *this;
}

}  // namespace milvus
