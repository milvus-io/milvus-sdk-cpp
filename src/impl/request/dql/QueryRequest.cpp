// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "milvus/request/dql/QueryRequest.h"

#include <memory>
#include <utility>

#include "../../utils/ExtraParamUtils.h"

namespace milvus {

const IDArray&
QueryRequest::IDs() const {
    return ids_;
}

void
QueryRequest::SetIDs(std::vector<int64_t>&& id_array) {
    ids_ = IDArray(std::move(id_array));
}

void
QueryRequest::SetIDs(std::vector<std::string>&& id_array) {
    ids_ = IDArray(std::move(id_array));
}

QueryRequest&
QueryRequest::WithIDs(std::vector<int64_t>&& id_array) {
    SetIDs(std::move(id_array));
    return *this;
}

QueryRequest&
QueryRequest::WithIDs(std::vector<std::string>&& id_array) {
    SetIDs(std::move(id_array));
    return *this;
}

const std::string&
QueryRequest::Filter() const {
    return filter_;
}

void
QueryRequest::SetFilter(std::string filter) {
    filter_ = std::move(filter);
}

QueryRequest&
QueryRequest::WithFilter(std::string filter) {
    SetFilter(std::move(filter));
    return *this;
}

const std::unordered_map<std::string, nlohmann::json>&
QueryRequest::FilterTemplates() const {
    return filter_templates_;
}

void
QueryRequest::SetFilterTemplates(std::unordered_map<std::string, nlohmann::json>&& filter_templates) {
    filter_templates_ = std::move(filter_templates);
}

QueryRequest&
QueryRequest::AddFilterTemplate(std::string key, const nlohmann::json& filter_template) {
    filter_templates_.emplace(std::move(key), filter_template);
    return *this;
}

QueryRequest&
QueryRequest::WithFilterTemplates(std::unordered_map<std::string, nlohmann::json>&& filter_templates) {
    SetFilterTemplates(std::move(filter_templates));
    return *this;
}

int64_t
QueryRequest::Limit() const {
    // for history reason, query() requires "limit", search() requires "topk"
    return GetExtraInt64(extra_params_, "limit", 0);
}

void
QueryRequest::SetLimit(int64_t limit) {
    // for history reason, query() requires "limit", search() requires "topk"
    SetExtraInt64(extra_params_, "limit", limit);
}

QueryRequest&
QueryRequest::WithLimit(int64_t limit) {
    SetLimit(limit);
    return *this;
}

int64_t
QueryRequest::Offset() const {
    return GetExtraInt64(extra_params_, "offset", 0);
}

void
QueryRequest::SetOffset(int64_t offset) {
    SetExtraInt64(extra_params_, "offset", offset);
}

QueryRequest&
QueryRequest::WithOffset(int64_t offset) {
    SetOffset(offset);
    return *this;
}

bool
QueryRequest::IgnoreGrowing() const {
    return GetExtraBool(extra_params_, "ignore_growing", false);
}

void
QueryRequest::SetIgnoreGrowing(bool ignore_growing) {
    SetExtraBool(extra_params_, "ignore_growing", ignore_growing);
}

QueryRequest&
QueryRequest::WithIgnoreGrowing(bool ignore_growing) {
    SetIgnoreGrowing(ignore_growing);
    return *this;
}

std::vector<std::string>
QueryRequest::GroupByFields() const {
    return SplitExtra(GetExtraStr(extra_params_, "group_by_fields", ""));
}

void
QueryRequest::SetGroupByFields(std::vector<std::string>&& group_by_fields) {
    if (group_by_fields.empty()) {
        extra_params_.erase("group_by_fields");
        return;
    }
    SetExtraStr(extra_params_, "group_by_fields", JoinExtra(group_by_fields));
}

QueryRequest&
QueryRequest::WithGroupByFields(std::vector<std::string>&& group_by_fields) {
    SetGroupByFields(std::move(group_by_fields));
    return *this;
}

QueryRequest&
QueryRequest::AddExtraParam(const std::string& key, const std::string& value) {
    ExtraParamsRequestBase::AddExtraParam(key, value);
    return *this;
}

std::string
QueryRequest::Timezone() const {
    return GetExtraStr(extra_params_, "timezone", "");
}

void
QueryRequest::SetTimezone(const std::string& timezone) {
    SetExtraStr(extra_params_, "timezone", timezone);
}

QueryRequest&
QueryRequest::WithTimezone(const std::string& timezone) {
    SetTimezone(timezone);
    return *this;
}

std::string
QueryRequest::TimeFields() const {
    return GetExtraStr(extra_params_, "time_fields", "");
}

void
QueryRequest::SetTimeFields(const std::string& time_fields) {
    if (time_fields.empty()) {
        extra_params_.erase("time_fields");
        return;
    }
    SetExtraStr(extra_params_, "time_fields", time_fields);
}

QueryRequest&
QueryRequest::WithTimeFields(const std::string& time_fields) {
    SetTimeFields(time_fields);
    return *this;
}

const std::vector<OrderByField>&
QueryRequest::OrderByFields() const {
    return order_by_fields_;
}

void
QueryRequest::SetOrderByFields(std::vector<OrderByField>&& order_by_fields) {
    order_by_fields_ = std::move(order_by_fields);
}

QueryRequest&
QueryRequest::WithOrderByFields(std::vector<OrderByField>&& order_by_fields) {
    SetOrderByFields(std::move(order_by_fields));
    return *this;
}

QueryRequest&
QueryRequest::AddOrderByField(OrderByField order_by_field) {
    order_by_fields_.emplace_back(std::move(order_by_field));
    return *this;
}

const std::vector<FunctionChain>&
QueryRequest::FunctionChains() const {
    return function_chains_;
}

void
QueryRequest::SetFunctionChains(std::vector<FunctionChain>&& function_chains) {
    function_chains_ = std::move(function_chains);
}

QueryRequest&
QueryRequest::WithFunctionChains(std::vector<FunctionChain>&& function_chains) {
    SetFunctionChains(std::move(function_chains));
    return *this;
}

QueryRequest&
QueryRequest::AddFunctionChain(const FunctionChain& function_chain) {
    function_chains_.push_back(function_chain);
    return *this;
}

}  // namespace milvus
