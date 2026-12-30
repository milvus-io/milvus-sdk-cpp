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

#include "DqlUtils.h"

#include <algorithm>
#include <cctype>
#include <set>
#include <string>
#include <type_traits>

#include "./Constants.h"
#include "./DmlUtils.h"
#include "./MiscUtils.h"
#include "./TypeUtils.h"
#include "./cache/CollectionTsCache.h"
#include "milvus/response/dql/ExecuteDqlResponse.h"
#include "milvus/response/dql/QueryResponse.h"
#include "milvus/response/dql/SearchResponse.h"
#include "milvus/types/Constants.h"
#include "milvus/utils/FP16.h"

namespace milvus {

bool
IsElementFilterExpr(const std::string& expr) {
    // Milvus's parser skips whitespace between tokens, so both `element_filter(...)` and
    // `element_filter (...)` are valid calls. Match the function token loosely (optional
    // whitespace before `(`). The token must be a standalone identifier: a preceding
    // identifier character (e.g. `myelement_filter(`) or a following identifier character
    // (e.g. `element_filtered(`) is rejected. String-literal contents are not inspected, so
    // `field == "element_filter(x)"` is conservatively classified as an element-filter expr;
    // this is harmless because the server only returns element_indices for genuine
    // element-level queries, so no resume params are sent for non-element-filter iterations.
    if (expr.empty()) {
        return false;
    }
    auto is_ident_char = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
    };
    std::string lower = expr;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    const std::string needle = "element_filter";
    auto search_from = lower.begin();
    while (true) {
        auto found = std::search(search_from, lower.end(), needle.begin(), needle.end());
        if (found == lower.end()) {
            return false;
        }
        auto after = found + needle.size();
        if (after != lower.end() && is_ident_char(*after)) {
            // `element_filtered_value` etc. are not the element_filter function
            search_from = after;
            continue;
        }
        if (found != lower.begin() && is_ident_char(*(found - 1))) {
            // `myelement_filter(...)` etc. are not the element_filter function
            search_from = after;
            continue;
        }
        auto probe = after;
        while (probe != lower.end() && std::isspace(static_cast<unsigned char>(*probe))) {
            ++probe;
        }
        if (probe != lower.end() && *probe == '(') {
            return true;
        }
        search_from = after;
    }
}

Status
ValidateFunctionChains(const std::vector<FunctionChain>& function_chains) {
    for (const auto& chain : function_chains) {
        if (chain.Stage() == FunctionChainStage::UNSPECIFIED) {
            return {StatusCode::INVALID_ARGUMENT, "UNSPECIFIED function chain stage is not supported"};
        }
        for (const auto& op : chain.Ops()) {
            if (op.Op() == "grep" && chain.Stage() != FunctionChainStage::QUERY_SCAN) {
                return {StatusCode::INVALID_ARGUMENT, "grep op is only supported in a QUERY_SCAN function chain"};
            }
        }
        if (!chain.OutputColumns().empty()) {
            if (chain.Stage() != FunctionChainStage::QUERY_SCAN || chain.Name().empty()) {
                return {StatusCode::INVALID_ARGUMENT,
                        "Function chain output_columns require a named QUERY_SCAN chain"};
            }
            std::set<std::string> output_column_names;
            for (const auto& output_column : chain.OutputColumns()) {
                if (output_column == "_original_idx") {
                    return {StatusCode::INVALID_ARGUMENT,
                            "Function chain output_columns contains reserved name: _original_idx"};
                }
                if (!output_column_names.insert(output_column).second) {
                    return {StatusCode::INVALID_ARGUMENT, "Function chain output_columns must be unique"};
                }
            }
        }
        // pymilvus only requires at least one op for QUERY chains and hybrid
        // sub-search chains; top-level Search/HybridSearch accept a stage-only
        // chain, so the at-least-one-op check lives on the query path.
        for (const auto& op : chain.Ops()) {
            if (op.Op().empty()) {
                return {StatusCode::INVALID_ARGUMENT, "Function chain op name cannot be empty"};
            }
            for (const auto& input : op.Inputs()) {
                if (input.empty()) {
                    return {StatusCode::INVALID_ARGUMENT, "Function chain op input column name cannot be empty"};
                }
            }
            for (const auto& output : op.Outputs()) {
                if (output.empty()) {
                    return {StatusCode::INVALID_ARGUMENT, "Function chain op output column name cannot be empty"};
                }
            }
            if (op.Op() == "limit") {
                auto limit_param = op.Params().find("limit");
                if (limit_param != op.Params().end() && limit_param->second.is_number_integer()) {
                    if (limit_param->second.get<int64_t>() <= 0) {
                        return {StatusCode::INVALID_ARGUMENT, "Function chain limit must be greater than 0"};
                    }
                }
                auto offset_param = op.Params().find("offset");
                if (offset_param != op.Params().end() && offset_param->second.is_number_integer()) {
                    if (offset_param->second.get<int64_t>() < 0) {
                        return {StatusCode::INVALID_ARGUMENT,
                                "Function chain offset must be greater than or equal to 0"};
                    }
                }
            }
            if (op.HasExpr()) {
                const auto& expr = op.Expr();
                if (expr.Name().empty()) {
                    return {StatusCode::INVALID_ARGUMENT, "Function chain expression name cannot be empty"};
                }
                for (const auto& arg : expr.Args()) {
                    if (arg.IsColumn() && arg.ColumnName().empty()) {
                        return {StatusCode::INVALID_ARGUMENT, "Function chain expression column name cannot be empty"};
                    }
                }
            }
        }
    }
    return Status::OK();
}

namespace {

Status
SetSearchHighlighter(const SearchRequest& request, proto::milvus::SearchRequest& rpc_request) {
    const auto& highlighter = request.GetHighlighter();
    if (highlighter == nullptr) {
        return Status::OK();
    }

    auto* rpc_highlighter = rpc_request.mutable_highlighter();
    const auto& highlight_type = highlighter->HighlightType();
    if (highlight_type == "Lexical") {
        rpc_highlighter->set_type(proto::common::HighlightType::Lexical);
    } else if (highlight_type == "Semantic") {
        rpc_highlighter->set_type(proto::common::HighlightType::Semantic);
    } else {
        return {StatusCode::INVALID_ARGUMENT, "Unknown highlighter type: " + highlight_type};
    }

    for (const auto& pair : highlighter->Params()) {
        auto* kv_pair = rpc_highlighter->add_params();
        kv_pair->set_key(pair.first);
        kv_pair->set_value(pair.second);
    }
    return Status::OK();
}

template <typename T>
Status
SetSearchHighlighter(const T&, proto::milvus::SearchRequest&) {
    return Status::OK();
}

template <typename T>
struct SupportsOrderByFields : std::integral_constant<bool, (std::is_base_of<QueryRequest, T>::value ||
                                                             std::is_base_of<SearchRequest, T>::value) &&
                                                                !std::is_base_of<IteratorArguments, T>::value> {};

template <typename T>
typename std::enable_if<SupportsOrderByFields<T>::value, const std::vector<OrderByField>&>::type
GetOrderByFields(const T& request) {
    return request.OrderByFields();
}

template <typename T>
typename std::enable_if<!SupportsOrderByFields<T>::value, const std::vector<OrderByField>&>::type
GetOrderByFields(const T&) {
    static const std::vector<OrderByField> empty;
    return empty;
}

Status
AppendOrderByFields(const std::vector<OrderByField>& order_by_fields,
                    ::google::protobuf::RepeatedPtrField<proto::common::KeyValuePair>* params) {
    if (order_by_fields.empty()) {
        return Status::OK();
    }

    std::string value;
    for (const auto& order_by_field : order_by_fields) {
        if (order_by_field.FieldName().empty()) {
            return {StatusCode::INVALID_ARGUMENT, "OrderByField field name cannot be empty"};
        }
        if (!value.empty()) {
            value += ',';
        }
        value += order_by_field.FieldName();
        value += order_by_field.Direction() == AggregationDirection::ASC ? ":asc" : ":desc";
    }

    auto* pair = params->Add();
    pair->set_key(ORDER_BY_FIELDS);
    pair->set_value(std::move(value));
    return Status::OK();
}

template <typename T>
struct SupportsRlsContext : std::integral_constant<bool, (std::is_base_of<QueryRequest, T>::value ||
                                                          std::is_base_of<SearchRequest, T>::value ||
                                                          std::is_base_of<HybridSearchRequest, T>::value)> {};

template <typename T, typename Proto>
typename std::enable_if<SupportsRlsContext<T>::value>::type
SetRlsContext(const T& request, Proto& rpc_request) {
    rpc_request.set_rls_principal(request.RLSPrincipal());
    rpc_request.set_skip_rls(request.SkipRLS());
}

template <typename T, typename Proto>
typename std::enable_if<!SupportsRlsContext<T>::value>::type
SetRlsContext(const T&, Proto&) {
}

}  // namespace

template <typename T>
void
FillResponseExtraInfo(const proto::common::Status& status, T& response) {
    response.SetCost(-1);
    response.SetScannedRemoteBytes(-1);
    response.SetScannedTotalBytes(-1);
    response.SetCacheHitRatio(-1.0f);

    const auto& extra_info = status.extra_info();

    const auto cost_it = extra_info.find("report_value");
    if (cost_it != extra_info.end()) {
        try {
            response.SetCost(std::stoll(cost_it->second));
        } catch (...) {
        }
    }

    const auto remote_bytes_it = extra_info.find("scanned_remote_bytes");
    if (remote_bytes_it != extra_info.end()) {
        try {
            response.SetScannedRemoteBytes(std::stoll(remote_bytes_it->second));
        } catch (...) {
        }
    }

    const auto total_bytes_it = extra_info.find("scanned_total_bytes");
    if (total_bytes_it != extra_info.end()) {
        try {
            response.SetScannedTotalBytes(std::stoll(total_bytes_it->second));
        } catch (...) {
        }
    }

    const auto cache_hit_ratio_it = extra_info.find("cache_hit_ratio");
    if (cache_hit_ratio_it != extra_info.end()) {
        float cache_hit_ratio = 0.0f;
        if (ParseFloatWithLocale(cache_hit_ratio_it->second, cache_hit_ratio, std::locale::classic())) {
            response.SetCacheHitRatio(cache_hit_ratio);
        }
    }
}

SparseFloatVecFieldData::ElementT
DecodeSparseFloatVector(const std::string& bytes) {
    if (bytes.size() % 8 != 0) {
        throw std::runtime_error("Unexpected binary string is received from server side!");
    }

    // indices are uint32_t type but the protobuf only has int32/int64, so we use int32 to store
    // the binary of uint32_t as both of them are 4 bits width.
    // value type is float 4 bits width, each pair of index/value is 8 bits, the binary length is N * 8 bits.
    size_t count = bytes.size() / 8;
    SparseFloatVecFieldData::ElementT sparse{};
    for (size_t i = 0; i < count; i++) {
        uint32_t index = 0;
        std::memcpy(&index, &bytes[i * 8], sizeof(uint32_t));
        float value = 0.0;
        std::memcpy(&value, &bytes[i * 8 + 4], sizeof(float));
        sparse.insert(std::make_pair(index, value));
    }

    return sparse;
}

std::vector<SparseFloatVecFieldData::ElementT>
BuildFieldDataSparseVectors(const google::protobuf::RepeatedPtrField<std::string>& vector_data, size_t offset,
                            size_t count) {
    std::vector<SparseFloatVecFieldData::ElementT> data{};
    if (vector_data.empty() || offset > vector_data.size() || count == 0) {
        return data;
    }
    if (offset + count > vector_data.size()) {
        count = vector_data.size() - offset;
    }
    data.reserve(count);
    auto cursor = vector_data.begin();
    std::advance(cursor, offset);
    auto end = cursor;
    std::advance(end, count);
    while (cursor != end) {
        const std::string& bytes = *cursor;
        data.emplace_back(DecodeSparseFloatVector(bytes));
        cursor++;
    }
    return data;
}

template <typename T, typename V>
std::vector<std::vector<T>>
BuildFieldDataVectors(size_t bytes_per_vec, const V* vectors_data, size_t data_len, size_t offset, size_t count) {
    std::vector<std::vector<T>> data{};
    if (bytes_per_vec == 0 || data_len == 0 || count == 0) {
        return data;
    }
    size_t data_cnt = data_len * sizeof(V) / bytes_per_vec;
    if (offset > data_cnt) {
        return data;
    }
    if (offset + count > data_cnt) {
        count = data_cnt - offset;
    }
    data.reserve(count);
    size_t t_len = bytes_per_vec / sizeof(T);
    size_t v_len = bytes_per_vec / sizeof(V);
    for (size_t i = offset; i < offset + count; i++) {
        std::vector<T> item{};
        item.resize(t_len);
        std::memcpy(item.data(), vectors_data + i * v_len, bytes_per_vec);
        data.emplace_back(std::move(item));
    }
    return data;
}

template <typename T, typename ScalarData>
std::vector<T>
BuildFieldDataScalars(const ScalarData& scalar_data, size_t offset, size_t count) {
    std::vector<T> data{};
    if (offset >= scalar_data.size()) {
        return data;
    }
    data.reserve(count);
    auto begin = scalar_data.begin();
    std::advance(begin, offset);
    auto end = begin;
    if (offset + count > scalar_data.size()) {
        count = scalar_data.size() - offset;
    }
    std::advance(end, count);
    std::copy(begin, end, std::back_inserter(data));
    return data;
}

template <typename T, typename ScalarData>
std::vector<T>
BuildFieldDataScalars(const ScalarData& scalar_data) {
    return BuildFieldDataScalars<T>(scalar_data, 0, scalar_data.size());
}

Status
BuildMilvusArrayFieldData(const std::string& name, const proto::schema::ArrayArray& array_field,
                          std::vector<bool>&& valid_data, size_t offset, size_t count, FieldDataPtr& field_data) {
    field_data = nullptr;
    const auto& scalars_data = array_field.data();
    const auto head = scalars_data.begin();
    const auto total = scalars_data.size();
    auto begin = scalars_data.begin();
    std::advance(begin, offset);
    auto end = begin;
    std::advance(end, count);

    std::string field_name = name;
    proto::schema::DataType element_type = array_field.element_type();
    switch (element_type) {
        case proto::schema::DataType::Bool: {
            std::vector<ArrayBoolFieldData::ElementT> arr;
            for (; begin != end && std::distance(head, begin) < total; begin++) {
                arr.emplace_back(std::move(BuildFieldDataScalars<bool>((*begin).bool_data().data())));
            }
            field_data =
                std::make_shared<ArrayBoolFieldData>(std::move(field_name), std::move(arr), std::move(valid_data));
            return Status::OK();
        }
        case proto::schema::DataType::Int8: {
            std::vector<ArrayInt8FieldData::ElementT> arr;
            for (; begin != end && std::distance(head, begin) < total; begin++) {
                arr.emplace_back(std::move(BuildFieldDataScalars<int8_t>((*begin).int_data().data())));
            }
            field_data =
                std::make_shared<ArrayInt8FieldData>(std::move(field_name), std::move(arr), std::move(valid_data));
            return Status::OK();
        }
        case proto::schema::DataType::Int16: {
            std::vector<ArrayInt16FieldData::ElementT> arr;
            for (; begin != end && std::distance(head, begin) < total; begin++) {
                arr.emplace_back(std::move(BuildFieldDataScalars<int16_t>((*begin).int_data().data())));
            }
            field_data =
                std::make_shared<ArrayInt16FieldData>(std::move(field_name), std::move(arr), std::move(valid_data));
            return Status::OK();
        }
        case proto::schema::DataType::Int32: {
            std::vector<ArrayInt32FieldData::ElementT> arr;
            for (; begin != end && std::distance(head, begin) < total; begin++) {
                arr.emplace_back(std::move(BuildFieldDataScalars<int32_t>((*begin).int_data().data())));
            }
            field_data =
                std::make_shared<ArrayInt32FieldData>(std::move(field_name), std::move(arr), std::move(valid_data));
            return Status::OK();
        }
        case proto::schema::DataType::Int64: {
            std::vector<ArrayInt64FieldData::ElementT> arr;
            for (; begin != end && std::distance(head, begin) < total; begin++) {
                arr.emplace_back(std::move(BuildFieldDataScalars<int64_t>((*begin).long_data().data())));
            }
            field_data =
                std::make_shared<ArrayInt64FieldData>(std::move(field_name), std::move(arr), std::move(valid_data));
            return Status::OK();
        }
        case proto::schema::DataType::Float: {
            std::vector<ArrayFloatFieldData::ElementT> arr;
            for (; begin != end && std::distance(head, begin) < total; begin++) {
                arr.emplace_back(std::move(BuildFieldDataScalars<float>((*begin).float_data().data())));
            }
            field_data =
                std::make_shared<ArrayFloatFieldData>(std::move(field_name), std::move(arr), std::move(valid_data));
            return Status::OK();
        }
        case proto::schema::DataType::Double: {
            std::vector<ArrayDoubleFieldData::ElementT> arr;
            for (; begin != end && std::distance(head, begin) < total; begin++) {
                arr.emplace_back(std::move(BuildFieldDataScalars<double>((*begin).double_data().data())));
            }
            field_data =
                std::make_shared<ArrayDoubleFieldData>(std::move(field_name), std::move(arr), std::move(valid_data));
            return Status::OK();
        }
        // TEXT array elements are decoded as strings (matching the pymilvus/Java SDKs).
        // NOTE: the current Milvus server rejects TEXT array elements at insert, so this
        // decode path is forward-looking (see DmlUtils::CreateProtoArrayField).
        case proto::schema::DataType::VarChar:
        case proto::schema::DataType::Text: {
            std::vector<ArrayVarCharFieldData::ElementT> arr;
            for (; begin != end && std::distance(head, begin) < total; begin++) {
                arr.emplace_back(std::move(BuildFieldDataScalars<std::string>((*begin).string_data().data())));
            }
            field_data =
                std::make_shared<ArrayVarCharFieldData>(std::move(field_name), std::move(arr), std::move(valid_data));
            return Status::OK();
        }
        default:
            return {StatusCode::NOT_SUPPORTED, "Unsupported array element type: " + std::to_string(element_type)};
    }
}

Status
GetValidData(const google::protobuf::RepeatedField<bool>& proto_valid, size_t offset, size_t count,
             std::vector<bool>& valid_data) {
    valid_data.clear();
    if (proto_valid.empty()) {
        return Status::OK();
    }
    const bool* valid_begin = proto_valid.data();
    if (valid_begin != nullptr && offset < proto_valid.size()) {
        if (offset + count > proto_valid.size()) {
            count = proto_valid.size() - offset;
        }
        valid_begin = valid_begin + offset;
        valid_data = std::vector<bool>(valid_begin, valid_begin + count);
    }
    return Status::OK();
}

void
GetNullableVectorRange(const google::protobuf::RepeatedField<bool>& proto_valid, size_t offset,
                       const std::vector<bool>& valid_data, size_t* packed_vector_offset, size_t& vector_offset,
                       size_t& vector_count) {
    vector_offset = offset;
    if (proto_valid.empty()) {
        return;
    }

    if (packed_vector_offset == nullptr) {
        const auto logical_offset = std::min(offset, static_cast<size_t>(proto_valid.size()));
        vector_offset =
            static_cast<size_t>(std::count(proto_valid.begin(), proto_valid.begin() + logical_offset, true));
    } else {
        vector_offset = *packed_vector_offset;
    }
    vector_count = static_cast<size_t>(std::count(valid_data.begin(), valid_data.end(), true));
    if (packed_vector_offset != nullptr) {
        *packed_vector_offset += vector_count;
    }
}

template <typename T>
Status
ExpandNullableVectorData(const std::string& field_name, const std::vector<bool>& valid_data, std::vector<T>& data) {
    if (valid_data.empty()) {
        return Status::OK();
    }

    const auto valid_count = static_cast<size_t>(std::count(valid_data.begin(), valid_data.end(), true));
    if (data.size() != valid_count) {
        return {StatusCode::UNKNOWN_ERROR,
                "The returned nullable vector data count does not match valid_data for field: " + field_name};
    }

    std::vector<T> expanded;
    expanded.reserve(valid_data.size());
    size_t data_index = 0;
    for (const auto valid : valid_data) {
        if (valid) {
            expanded.emplace_back(std::move(data[data_index++]));
        } else {
            expanded.emplace_back(T{});
        }
    }
    data = std::move(expanded);
    return Status::OK();
}

Status
CreateMilvusFieldDataImpl(const proto::schema::FieldData& proto_data, size_t offset, size_t count,
                          size_t* packed_vector_offset, FieldDataPtr& field_data) {
    field_data = nullptr;
    auto field_type = proto_data.type();
    std::string name = proto_data.field_name();
    const auto& proto_vectors = proto_data.vectors();
    const auto& proto_scalars = proto_data.scalars();
    const auto& proto_valid = proto_data.valid_data();
    std::vector<bool> valid_data;
    GetValidData(proto_valid, offset, count, valid_data);
    size_t vector_offset = offset;
    size_t vector_count = count;
    GetNullableVectorRange(proto_valid, offset, valid_data, packed_vector_offset, vector_offset, vector_count);

    switch (field_type) {
        case proto::schema::DataType::BinaryVector: {
            const auto& str = proto_vectors.binary_vector();
            std::vector<BinaryVecFieldData::ElementT> vectors = BuildFieldDataVectors<uint8_t, char>(
                proto_vectors.dim() / 8, str.data(), str.size(), vector_offset, vector_count);
            auto status = ExpandNullableVectorData(name, valid_data, vectors);
            if (!status.IsOk()) {
                return status;
            }
            field_data =
                std::make_shared<BinaryVecFieldData>(std::move(name), std::move(vectors), std::move(valid_data));
            return Status::OK();
        }
        case proto::schema::DataType::FloatVector: {
            const auto& floats = proto_vectors.float_vector().data();
            std::vector<FloatVecFieldData::ElementT> vectors = BuildFieldDataVectors<float, float>(
                proto_vectors.dim() * 4, floats.data(), floats.size(), vector_offset, vector_count);
            auto status = ExpandNullableVectorData(name, valid_data, vectors);
            if (!status.IsOk()) {
                return status;
            }
            field_data =
                std::make_shared<FloatVecFieldData>(std::move(name), std::move(vectors), std::move(valid_data));
            return Status::OK();
        }
        case proto::schema::DataType::Float16Vector: {
            const auto& str = proto_vectors.float16_vector();
            std::vector<Float16VecFieldData::ElementT> vectors = BuildFieldDataVectors<uint16_t, char>(
                proto_vectors.dim() * 2, str.data(), str.size(), vector_offset, vector_count);
            auto status = ExpandNullableVectorData(name, valid_data, vectors);
            if (!status.IsOk()) {
                return status;
            }
            field_data =
                std::make_shared<Float16VecFieldData>(std::move(name), std::move(vectors), std::move(valid_data));
            return Status::OK();
        }
        case proto::schema::DataType::BFloat16Vector: {
            const auto& str = proto_vectors.bfloat16_vector();
            std::vector<BFloat16VecFieldData::ElementT> vectors = BuildFieldDataVectors<uint16_t, char>(
                proto_vectors.dim() * 2, str.data(), str.size(), vector_offset, vector_count);
            auto status = ExpandNullableVectorData(name, valid_data, vectors);
            if (!status.IsOk()) {
                return status;
            }
            field_data =
                std::make_shared<BFloat16VecFieldData>(std::move(name), std::move(vectors), std::move(valid_data));
            return Status::OK();
        }
        case proto::schema::DataType::SparseFloatVector: {
            std::vector<SparseFloatVecFieldData::ElementT> vectors = BuildFieldDataSparseVectors(
                proto_vectors.sparse_float_vector().contents(), vector_offset, vector_count);
            auto status = ExpandNullableVectorData(name, valid_data, vectors);
            if (!status.IsOk()) {
                return status;
            }
            field_data =
                std::make_shared<SparseFloatVecFieldData>(std::move(name), std::move(vectors), std::move(valid_data));
            return Status::OK();
        }
        case proto::schema::DataType::Int8Vector: {
            const auto& str = proto_vectors.int8_vector();
            std::vector<Int8VecFieldData::ElementT> vectors = BuildFieldDataVectors<int8_t, char>(
                proto_vectors.dim(), str.data(), str.size(), vector_offset, vector_count);
            auto status = ExpandNullableVectorData(name, valid_data, vectors);
            if (!status.IsOk()) {
                return status;
            }
            field_data = std::make_shared<Int8VecFieldData>(std::move(name), std::move(vectors), std::move(valid_data));
            return Status::OK();
        }
        case proto::schema::DataType::Bool: {
            std::vector<BoolFieldData::ElementT> values =
                BuildFieldDataScalars<BoolFieldData::ElementT>(proto_scalars.bool_data().data(), offset, count);
            field_data = std::make_shared<BoolFieldData>(std::move(name), std::move(values), std::move(valid_data));
            return Status::OK();
        }
        case proto::schema::DataType::Int8: {
            std::vector<Int8FieldData::ElementT> values =
                BuildFieldDataScalars<Int8FieldData::ElementT>(proto_scalars.int_data().data(), offset, count);
            field_data = std::make_shared<Int8FieldData>(std::move(name), std::move(values), std::move(valid_data));
            return Status::OK();
        }
        case proto::schema::DataType::Int16: {
            std::vector<Int16FieldData::ElementT> values =
                BuildFieldDataScalars<Int16FieldData::ElementT>(proto_scalars.int_data().data(), offset, count);
            field_data = std::make_shared<Int16FieldData>(std::move(name), std::move(values), std::move(valid_data));
            return Status::OK();
        }
        case proto::schema::DataType::Int32: {
            std::vector<Int32FieldData::ElementT> values =
                BuildFieldDataScalars<Int32FieldData::ElementT>(proto_scalars.int_data().data(), offset, count);
            field_data = std::make_shared<Int32FieldData>(std::move(name), std::move(values), std::move(valid_data));
            return Status::OK();
        }
        case proto::schema::DataType::Int64: {
            std::vector<Int64FieldData::ElementT> values =
                BuildFieldDataScalars<Int64FieldData::ElementT>(proto_scalars.long_data().data(), offset, count);
            field_data = std::make_shared<Int64FieldData>(std::move(name), std::move(values), std::move(valid_data));
            return Status::OK();
        }
        case proto::schema::DataType::Float: {
            std::vector<FloatFieldData::ElementT> values =
                BuildFieldDataScalars<FloatFieldData::ElementT>(proto_scalars.float_data().data(), offset, count);
            field_data = std::make_shared<FloatFieldData>(std::move(name), std::move(values), std::move(valid_data));
            return Status::OK();
        }
        case proto::schema::DataType::Double: {
            std::vector<DoubleFieldData::ElementT> values =
                BuildFieldDataScalars<DoubleFieldData::ElementT>(proto_scalars.double_data().data(), offset, count);
            field_data = std::make_shared<DoubleFieldData>(std::move(name), std::move(values), std::move(valid_data));
            return Status::OK();
        }
        case proto::schema::DataType::VarChar:
        case proto::schema::DataType::Text:
        case proto::schema::DataType::Timestamptz: {
            std::vector<VarCharFieldData::ElementT> values =
                BuildFieldDataScalars<VarCharFieldData::ElementT>(proto_scalars.string_data().data(), offset, count);
            field_data = std::make_shared<VarCharFieldData>(std::move(name), std::move(values), std::move(valid_data));
            return Status::OK();
        }
        case proto::schema::DataType::Geometry: {
            std::vector<VarCharFieldData::ElementT> values = BuildFieldDataScalars<VarCharFieldData::ElementT>(
                proto_scalars.geometry_wkt_data().data(), offset, count);
            field_data = std::make_shared<VarCharFieldData>(std::move(name), std::move(values), std::move(valid_data));
            return Status::OK();
        }
        case proto::schema::DataType::JSON: {
            // Don't use BuildFieldDataScalars here: JSON requires json::parse() for each element,
            // so we parse only the [offset, end) range to avoid parsing all elements upfront.
            const auto& scalars_data = proto_scalars.json_data().data();
            auto total = static_cast<size_t>(scalars_data.size());
            if (offset >= total) {
                field_data = std::make_shared<JSONFieldData>(std::move(name), std::vector<JSONFieldData::ElementT>{},
                                                             std::move(valid_data));
                return Status::OK();
            }
            size_t end = (offset + count > total) ? total : offset + count;
            std::vector<JSONFieldData::ElementT> values;
            values.reserve(end - offset);
            for (size_t i = offset; i < end; ++i) {
                values.emplace_back(nlohmann::json::parse(scalars_data[static_cast<int>(i)]));
            }
            field_data = std::make_shared<JSONFieldData>(std::move(name), std::move(values), std::move(valid_data));
            return Status::OK();
        }
        case proto::schema::DataType::Array: {
            return BuildMilvusArrayFieldData(name, proto_scalars.array_data(), std::move(valid_data), offset, count,
                                             field_data);
        }
        case proto::schema::DataType::ArrayOfStruct: {
            return ConvertStructFieldData(proto_data, offset, count, field_data);
        }
        default:
            return {StatusCode::NOT_SUPPORTED, "Unsupported field type: " + std::to_string(field_type)};
    }
}

Status
CreateMilvusFieldData(const proto::schema::FieldData& proto_data, size_t offset, size_t count,
                      FieldDataPtr& field_data) {
    return CreateMilvusFieldDataImpl(proto_data, offset, count, nullptr, field_data);
}

Status
GetFieldDataRowCount(const proto::schema::FieldData& proto_data, size_t& row_count) {
    row_count = 0;
    if (!proto_data.valid_data().empty()) {
        row_count = static_cast<size_t>(proto_data.valid_data_size());
        return Status::OK();
    }
    auto field_type = proto_data.type();
    const auto& proto_vectors = proto_data.vectors();
    const auto& proto_scalars = proto_data.scalars();
    switch (field_type) {
        case proto::schema::DataType::BinaryVector: {
            size_t len = proto_vectors.dim() / 8;
            row_count = proto_vectors.binary_vector().size() / len;
            break;
        }
        case proto::schema::DataType::FloatVector: {
            size_t len = proto_vectors.dim();
            row_count = proto_vectors.float_vector().data().size() / len;
            break;
        }
        case proto::schema::DataType::Float16Vector: {
            size_t in_len = proto_vectors.dim() * 2;
            row_count = proto_vectors.float16_vector().size() / in_len;
            break;
        }
        case proto::schema::DataType::BFloat16Vector: {
            size_t in_len = proto_vectors.dim() * 2;
            row_count = proto_vectors.bfloat16_vector().size() / in_len;
            break;
        }
        case proto::schema::DataType::SparseFloatVector: {
            const auto& content = proto_vectors.sparse_float_vector().contents();
            row_count = content.size();
            break;
        }
        case proto::schema::DataType::Int8Vector: {
            size_t len = proto_vectors.dim();
            row_count = proto_vectors.int8_vector().size() / len;
            break;
        }
        case proto::schema::DataType::Bool: {
            row_count = proto_scalars.bool_data().data().size();
            break;
        }
        case proto::schema::DataType::Int8:
        case proto::schema::DataType::Int16:
        case proto::schema::DataType::Int32: {
            row_count = proto_scalars.int_data().data().size();
            break;
        }
        case proto::schema::DataType::Int64: {
            row_count = proto_scalars.long_data().data().size();
            break;
        }
        case proto::schema::DataType::Float: {
            row_count = proto_scalars.float_data().data().size();
            break;
        }
        case proto::schema::DataType::Double: {
            row_count = proto_scalars.double_data().data().size();
            break;
        }
        case proto::schema::DataType::VarChar:
        case proto::schema::DataType::Text:
        case proto::schema::DataType::Timestamptz: {
            row_count = proto_scalars.string_data().data().size();
            break;
        }
        case proto::schema::DataType::Geometry: {
            row_count = proto_scalars.geometry_wkt_data().data().size();
            break;
        }
        case proto::schema::DataType::JSON: {
            row_count = proto_scalars.json_data().data().size();
            break;
        }
        case proto::schema::DataType::Array: {
            row_count = proto_scalars.array_data().data().size();
            break;
        }
        case proto::schema::DataType::ArrayOfVector: {
            row_count = proto_vectors.vector_array().data_size();
            break;
        }
        case proto::schema::DataType::ArrayOfStruct: {
            const auto& struct_arrays = proto_data.struct_arrays();
            if (struct_arrays.fields_size() == 0) {
                return {StatusCode::UNKNOWN_ERROR, "The returned search result contains an empty StructArrayField"};
            }
            // prefer a sub-field carrying the shared row mask (its length is the logical row
            // count), reading FieldData.valid_data then the payload valid_data like
            // ConvertStructFieldData; fall back to the first sub-field with cells, so a leading
            // function-output sub-field (which carries no row mask) does not skew the count
            for (int i = 0; i < struct_arrays.fields_size(); ++i) {
                const auto& f = struct_arrays.fields(i);
                if (!f.valid_data().empty()) {
                    row_count = static_cast<size_t>(f.valid_data_size());
                    return Status::OK();
                }
                if (f.type() == proto::schema::DataType::Array) {
                    const auto& payload_valid = f.scalars().valid_data();
                    if (!payload_valid.empty()) {
                        row_count = static_cast<size_t>(payload_valid.size());
                        return Status::OK();
                    }
                } else if (f.type() == proto::schema::DataType::ArrayOfVector) {
                    const auto& payload_valid = f.vectors().valid_data();
                    if (!payload_valid.empty()) {
                        row_count = static_cast<size_t>(payload_valid.size());
                        return Status::OK();
                    }
                }
            }
            return GetFieldDataRowCount(struct_arrays.fields(0), row_count);
            break;
        }
        default:
            return {StatusCode::NOT_SUPPORTED, "Unsupported field type: " + std::to_string(field_type)};
    }
    return Status::OK();
}

Status
CreateMilvusFieldData(const proto::schema::FieldData& proto_data, FieldDataPtr& field_data) {
    auto field_type = proto_data.type();
    size_t row_count = 0;
    auto status = GetFieldDataRowCount(proto_data, row_count);
    if (!status.IsOk()) {
        return status;
    }

    if (field_type == proto::schema::DataType::ArrayOfStruct) {
        return ConvertStructFieldData(proto_data, 0, row_count, field_data);
    } else {
        return CreateMilvusFieldData(proto_data, 0, row_count, field_data);
    }
}

namespace {

// Expand a compact scalar payload into a dense JSON array, inserting null for every
// invalid element recorded in valid_data. The payload holds only non-null values while
// valid_data (when present) defines the logical length; when it is absent the payload is
// dense and used directly. Returns empty on success; the caller sets it to null when the
// whole row is invalid.
Status
DecodeStructScalarRow(const proto::schema::ScalarField& row, DataType element_type, std::vector<nlohmann::json>& out) {
    const auto& validity = row.valid_data();
    const bool has_validity = !validity.empty();

    // The server outputs element-nullable scalars DENSE (one value per element, a
    // zero/empty placeholder at each null position) with matching-length valid_data, while
    // older/compacted payloads store only valid values. Distinguish by length: dense when
    // payload length == validity length, compact when payload length == count(valid).
    size_t payload_len = 0;
    switch (element_type) {
        case DataType::BOOL:
            payload_len = row.bool_data().data().size();
            break;
        case DataType::INT8:
        case DataType::INT16:
        case DataType::INT32:
            payload_len = row.int_data().data().size();
            break;
        case DataType::INT64:
            payload_len = row.long_data().data().size();
            break;
        case DataType::FLOAT:
            payload_len = row.float_data().data().size();
            break;
        case DataType::DOUBLE:
            payload_len = row.double_data().data().size();
            break;
        case DataType::VARCHAR:
        case DataType::TEXT:
            payload_len = row.string_data().data().size();
            break;
        case DataType::ARRAY:
            payload_len = row.array_data().data().size();
            break;
        default:
            return {StatusCode::NOT_SUPPORTED, "Unsupported struct sub-field type: " + std::to_string(element_type)};
    }
    const bool dense = has_validity && payload_len == validity.size();
    const size_t logical_size = has_validity ? validity.size() : payload_len;

    out.clear();
    out.reserve(logical_size);
    size_t payload_index = 0;
    for (size_t logical_index = 0; logical_index < logical_size; ++logical_index) {
        if (has_validity && !validity.Get(logical_index)) {
            out.emplace_back(nullptr);
            continue;
        }
        // dense payloads index by logical position; compact payloads consume only valid values
        const size_t src_index = dense ? logical_index : payload_index;
        switch (element_type) {
            case DataType::BOOL: {
                if (src_index >= static_cast<size_t>(row.bool_data().data().size())) {
                    return {StatusCode::UNKNOWN_ERROR, "Struct scalar payload is shorter than valid_data"};
                }
                out.emplace_back(row.bool_data().data().Get(src_index));
                break;
            }
            case DataType::INT8:
            case DataType::INT16:
            case DataType::INT32: {
                if (src_index >= static_cast<size_t>(row.int_data().data().size())) {
                    return {StatusCode::UNKNOWN_ERROR, "Struct scalar payload is shorter than valid_data"};
                }
                out.emplace_back(row.int_data().data().Get(src_index));
                break;
            }
            case DataType::INT64: {
                if (src_index >= static_cast<size_t>(row.long_data().data().size())) {
                    return {StatusCode::UNKNOWN_ERROR, "Struct scalar payload is shorter than valid_data"};
                }
                out.emplace_back(row.long_data().data().Get(src_index));
                break;
            }
            case DataType::FLOAT: {
                if (src_index >= static_cast<size_t>(row.float_data().data().size())) {
                    return {StatusCode::UNKNOWN_ERROR, "Struct scalar payload is shorter than valid_data"};
                }
                out.emplace_back(row.float_data().data().Get(src_index));
                break;
            }
            case DataType::DOUBLE: {
                if (src_index >= static_cast<size_t>(row.double_data().data().size())) {
                    return {StatusCode::UNKNOWN_ERROR, "Struct scalar payload is shorter than valid_data"};
                }
                out.emplace_back(row.double_data().data().Get(src_index));
                break;
            }
            case DataType::VARCHAR:
            case DataType::TEXT: {
                if (src_index >= static_cast<size_t>(row.string_data().data().size())) {
                    return {StatusCode::UNKNOWN_ERROR, "Struct scalar payload is shorter than valid_data"};
                }
                out.emplace_back(row.string_data().data().Get(src_index));
                break;
            }
            case DataType::ARRAY: {
                // Nested Array sub-field: each logical element is one inner Array leaf.
                const auto& aa = row.array_data();
                DataType leaf_type = DataTypeCast(aa.element_type());
                if (src_index >= static_cast<size_t>(aa.data().size())) {
                    return {StatusCode::UNKNOWN_ERROR, "Struct Array payload is shorter than valid_data"};
                }
                std::vector<nlohmann::json> inner;
                auto status = DecodeStructScalarRow(aa.data().Get(src_index), leaf_type, inner);
                if (!status.IsOk()) {
                    return status;
                }
                out.emplace_back(std::move(inner));
                break;
            }
            default:
                return {StatusCode::NOT_SUPPORTED,
                        "Unsupported struct sub-field type: " + std::to_string(element_type)};
        }
        ++payload_index;
    }
    return Status::OK();
}

// Expand a compact vector payload into a dense JSON vector array, inserting null for every
// invalid element recorded in valid_data.
Status
DecodeStructVectorRow(const proto::schema::VectorField& row, proto::schema::DataType element_type,
                      std::vector<nlohmann::json>& out) {
    const auto& validity = row.valid_data();
    const bool has_validity = !validity.empty();

    std::vector<nlohmann::json> vectors;
    switch (element_type) {
        case proto::schema::DataType::FloatVector: {
            std::vector<std::vector<float>> vals = BuildFieldDataVectors<float, float>(
                row.dim() * sizeof(float), row.float_vector().data().data(), row.float_vector().data().size(), 0,
                row.float_vector().data().size());
            vectors.reserve(vals.size());
            for (auto& v : vals) {
                nlohmann::json json_vec = nlohmann::json::array();
                for (auto val : v) {
                    json_vec.emplace_back(val);
                }
                vectors.emplace_back(std::move(json_vec));
            }
            break;
        }
        case proto::schema::DataType::BinaryVector: {
            std::vector<std::vector<uint8_t>> vals = BuildFieldDataVectors<uint8_t, char>(
                row.dim() / 8, row.binary_vector().data(), row.binary_vector().size(), 0, row.binary_vector().size());
            vectors.reserve(vals.size());
            for (auto& v : vals) {
                nlohmann::json json_vec = nlohmann::json::array();
                for (auto val : v) {
                    json_vec.emplace_back(val);
                }
                vectors.emplace_back(std::move(json_vec));
            }
            break;
        }
        case proto::schema::DataType::Float16Vector: {
            std::vector<std::vector<uint16_t>> vals =
                BuildFieldDataVectors<uint16_t, char>(row.dim() * sizeof(uint16_t), row.float16_vector().data(),
                                                      row.float16_vector().size(), 0, row.float16_vector().size());
            vectors.reserve(vals.size());
            for (auto& v : vals) {
                nlohmann::json json_vec = nlohmann::json::array();
                for (auto val : v) {
                    json_vec.emplace_back(F16toF32(val));
                }
                vectors.emplace_back(std::move(json_vec));
            }
            break;
        }
        case proto::schema::DataType::BFloat16Vector: {
            std::vector<std::vector<uint16_t>> vals =
                BuildFieldDataVectors<uint16_t, char>(row.dim() * sizeof(uint16_t), row.bfloat16_vector().data(),
                                                      row.bfloat16_vector().size(), 0, row.bfloat16_vector().size());
            vectors.reserve(vals.size());
            for (auto& v : vals) {
                nlohmann::json json_vec = nlohmann::json::array();
                for (auto val : v) {
                    json_vec.emplace_back(BF16toF32(val));
                }
                vectors.emplace_back(std::move(json_vec));
            }
            break;
        }
        case proto::schema::DataType::Int8Vector: {
            std::vector<std::vector<int8_t>> vals = BuildFieldDataVectors<int8_t, char>(
                row.dim(), row.int8_vector().data(), row.int8_vector().size(), 0, row.int8_vector().size());
            vectors.reserve(vals.size());
            for (auto& v : vals) {
                nlohmann::json json_vec = nlohmann::json::array();
                for (auto val : v) {
                    json_vec.emplace_back(val);
                }
                vectors.emplace_back(std::move(json_vec));
            }
            break;
        }
        default:
            return {StatusCode::NOT_SUPPORTED,
                    "Unsupported struct vector sub-field type: " + std::to_string(element_type)};
    }

    // Logical length is valid_data length when present; the payload holds only valid vectors
    // (compact, per the server output contract). Guard against a dense layout change: the
    // payload must contain exactly count(valid) vectors, otherwise a placeholder would be
    // decoded at the wrong logical position (pymilvus raises the same kind of error).
    size_t logical_size = has_validity ? validity.size() : vectors.size();
    if (has_validity && static_cast<size_t>(std::count(validity.begin(), validity.end(), true)) != vectors.size()) {
        return {StatusCode::UNKNOWN_ERROR, "Struct vector payload and valid_data differ in length"};
    }
    out.clear();
    out.reserve(logical_size);
    size_t payload_index = 0;
    for (size_t logical_index = 0; logical_index < logical_size; ++logical_index) {
        if (has_validity && !validity.Get(logical_index)) {
            out.emplace_back(nullptr);
            continue;
        }
        if (payload_index >= vectors.size()) {
            return {StatusCode::UNKNOWN_ERROR, "Struct vector payload is shorter than valid_data"};
        }
        out.emplace_back(std::move(vectors[payload_index]));
        ++payload_index;
    }
    return Status::OK();
}

}  // namespace

Status
ConvertStructFieldData(const proto::schema::FieldData& proto_data, size_t offset, size_t count,
                       FieldDataPtr& field_data) {
    auto sturct_name = proto_data.field_name();
    std::vector<std::vector<nlohmann::json>> structs;
    structs.reserve(count);
    const auto& struct_array = proto_data.struct_arrays();

    // Whole-struct row nullability is dual-written by the server into every sub-field:
    // each sub-field's FieldData.valid_data and its scalars/vectors payload carry the
    // shared row mask. The struct-level FieldData.valid_data is cleared for struct
    // fields, so consult the first sub-field instead (matching pymilvus row_validity).
    // The server keeps a placeholder payload cell per row (dense layout), so logical rows
    // stay aligned; null rows are detected through the shared row mask.
    std::vector<bool> row_validity;
    const bool has_row_validity = [&]() {
        // the row mask is dual-written into every sub-field, but the write path skips
        // function-output sub-fields, so scan until the first sub-field that carries a mask
        for (int i = 0; i < struct_array.fields_size(); ++i) {
            const auto& f = struct_array.fields(i);
            if (!f.valid_data().empty()) {
                GetValidData(f.valid_data(), offset, count, row_validity);
            } else if (f.type() == proto::schema::DataType::Array) {
                GetValidData(f.scalars().valid_data(), offset, count, row_validity);
            } else if (f.type() == proto::schema::DataType::ArrayOfVector) {
                GetValidData(f.vectors().valid_data(), offset, count, row_validity);
            }
            if (!row_validity.empty()) {
                break;
            }
        }
        return !row_validity.empty();
    }();

    // dense logical rows: one entry per row, empty for null struct rows (the row mask marks
    // them null so output renders `null` instead of an empty struct list)
    structs.resize(count);
    if (has_row_validity && row_validity.size() < count) {
        row_validity.resize(count, true);
    }

    for (auto i = 0; i < struct_array.fields_size(); i++) {
        const auto& field_data = struct_array.fields(i);
        // expose the plain sub-field name as the struct element key: sub-fields added later
        // via add_collection_field keep the bracketed wire name "clips[note]", matching the
        // name the user writes on insert after describe strips it (create-time sub-fields
        // are already plain and pass through unchanged)
        auto sub_field_name = StripStructSubFieldName(sturct_name, field_data.field_name());
        auto field_type = field_data.type();
        switch (field_type) {
            case proto::schema::DataType::Array: {
                const auto& proto_scalars = field_data.scalars();
                const auto& proto_array = proto_scalars.array_data();
                DataType element_type = DataTypeCast(proto_array.element_type());

                for (size_t k = offset; k < proto_array.data_size() && (k - offset) < count; k++) {
                    size_t row = k - offset;
                    if (has_row_validity && row < row_validity.size() && !row_validity[row]) {
                        // whole struct row is null; structs[row] stays empty
                        continue;
                    }
                    const auto& row_payload = proto_array.data(k);
                    std::vector<nlohmann::json> values;
                    auto status = DecodeStructScalarRow(row_payload, element_type, values);
                    if (!status.IsOk()) {
                        return status;
                    }
                    if (structs[row].size() < values.size()) {
                        structs[row].resize(values.size());
                    }
                    for (auto j = 0; j < values.size(); j++) {
                        structs[row][j][sub_field_name] = std::move(values[j]);
                    }
                }
                break;
            }
            case proto::schema::DataType::ArrayOfVector: {
                const auto& vector_array = field_data.vectors().vector_array();
                auto element_type = vector_array.element_type();

                for (size_t k = offset; k < vector_array.data_size() && (k - offset) < count; k++) {
                    size_t row = k - offset;
                    if (has_row_validity && row < row_validity.size() && !row_validity[row]) {
                        // whole struct row is null; structs[row] stays empty
                        continue;
                    }
                    const auto& row_payload = vector_array.data(k);
                    std::vector<nlohmann::json> values;
                    auto status = DecodeStructVectorRow(row_payload, element_type, values);
                    if (!status.IsOk()) {
                        return status;
                    }
                    if (structs[row].size() < values.size()) {
                        structs[row].resize(values.size());
                    }
                    for (auto j = 0; j < values.size(); j++) {
                        structs[row][j][sub_field_name] = std::move(values[j]);
                    }
                }
                break;
            }
            default:
                return {StatusCode::NOT_SUPPORTED, "Unsupported field type: " + std::to_string(field_type)};
        }
    }

    if (has_row_validity) {
        field_data =
            std::make_shared<StructFieldData>(proto_data.field_name(), std::move(structs), std::move(row_validity));
    } else {
        field_data = std::make_shared<StructFieldData>(proto_data.field_name(), std::move(structs));
    }
    return Status::OK();
}

FieldDataPtr
CreateIDField(const std::string& name, const proto::schema::IDs& ids, size_t offset, size_t size) {
    if (ids.has_int_id()) {
        std::vector<int64_t> int_array;
        auto& int_ids = ids.int_id();
        int_array.reserve(size);
        auto it = int_ids.data().begin();
        std::advance(it, offset);
        auto it_end = it;
        std::advance(it_end, size);
        std::copy(it, it_end, std::back_inserter(int_array));
        return std::make_shared<Int64FieldData>(name, std::move(int_array));
    } else {
        std::vector<std::string> str_array;
        auto& str_ids = ids.str_id();
        str_array.reserve(size);
        auto it = str_ids.data().begin();
        std::advance(it, offset);
        auto it_end = it;
        std::advance(it_end, size);
        std::copy(it, it_end, std::back_inserter(str_array));
        return std::make_shared<VarCharFieldData>(name, std::move(str_array));
    }
}

FieldDataPtr
CreateScoreField(const std::string& name, const proto::schema::SearchResultData& data, size_t offset, size_t size) {
    const auto& scores = data.scores();
    std::vector<float> score_values;
    score_values.reserve(size);
    auto it = scores.begin();
    std::advance(it, offset);
    auto it_end = it;
    std::advance(it_end, size);
    std::copy(it, it_end, std::back_inserter(score_values));
    return std::make_shared<FloatFieldData>(name, std::move(score_values));
}

Status
SetTargetVectors(const FieldDataPtr& target, proto::milvus::SearchRequest* rpc_request) {
    // placeholders
    proto::common::PlaceholderGroup placeholder_group;
    auto& placeholder_value = *placeholder_group.add_placeholders();
    placeholder_value.set_tag("$0");
    if (target->Type() == DataType::BINARY_VECTOR) {
        // binary vector
        placeholder_value.set_type(proto::common::PlaceholderType::BinaryVector);
        auto& vectors = dynamic_cast<BinaryVecFieldData&>(*target);
        for (const auto& vector : vectors.Data()) {
            std::string placeholder_data(reinterpret_cast<const char*>(vector.data()), vector.size());
            placeholder_value.add_values(std::move(placeholder_data));
        }
        rpc_request->set_nq(static_cast<int64_t>(vectors.Count()));
    } else if (target->Type() == DataType::FLOAT_VECTOR) {
        // float vector
        placeholder_value.set_type(proto::common::PlaceholderType::FloatVector);
        auto& vectors = dynamic_cast<FloatVecFieldData&>(*target);
        for (const auto& vector : vectors.Data()) {
            std::string placeholder_data(reinterpret_cast<const char*>(vector.data()), vector.size() * sizeof(float));
            placeholder_value.add_values(std::move(placeholder_data));
        }
        rpc_request->set_nq(static_cast<int64_t>(vectors.Count()));
    } else if (target->Type() == DataType::SPARSE_FLOAT_VECTOR) {
        // sparse vector
        placeholder_value.set_type(proto::common::PlaceholderType::SparseFloatVector);
        auto& vectors = dynamic_cast<SparseFloatVecFieldData&>(*target);
        for (const auto& sparse : vectors.Data()) {
            std::string placeholder_data = EncodeSparseFloatVector(sparse);
            placeholder_value.add_values(std::move(placeholder_data));
        }
        rpc_request->set_nq(static_cast<int64_t>(vectors.Count()));
    } else if (target->Type() == DataType::FLOAT16_VECTOR) {
        // float16 vector
        placeholder_value.set_type(proto::common::PlaceholderType::Float16Vector);
        auto& vectors = dynamic_cast<Float16VecFieldData&>(*target);
        for (const auto& vector : vectors.Data()) {
            std::string placeholder_data(reinterpret_cast<const char*>(vector.data()),
                                         vector.size() * sizeof(uint16_t));
            placeholder_value.add_values(std::move(placeholder_data));
        }
        rpc_request->set_nq(static_cast<int64_t>(vectors.Count()));
    } else if (target->Type() == DataType::BFLOAT16_VECTOR) {
        // bfloat16 vector
        placeholder_value.set_type(proto::common::PlaceholderType::BFloat16Vector);
        auto& vectors = dynamic_cast<BFloat16VecFieldData&>(*target);
        for (const auto& vector : vectors.Data()) {
            std::string placeholder_data(reinterpret_cast<const char*>(vector.data()),
                                         vector.size() * sizeof(uint16_t));
            placeholder_value.add_values(std::move(placeholder_data));
        }
        rpc_request->set_nq(static_cast<int64_t>(vectors.Count()));
    } else if (target->Type() == DataType::INT8_VECTOR) {
        // int8 vector
        placeholder_value.set_type(proto::common::PlaceholderType::Int8Vector);
        auto& vectors = dynamic_cast<Int8VecFieldData&>(*target);
        for (const auto& vector : vectors.Data()) {
            std::string placeholder_data(reinterpret_cast<const char*>(vector.data()), vector.size() * sizeof(int8_t));
            placeholder_value.add_values(std::move(placeholder_data));
        }
        rpc_request->set_nq(static_cast<int64_t>(vectors.Count()));
    } else if (target->Type() == DataType::VARCHAR) {
        // BM25
        placeholder_value.set_type(proto::common::PlaceholderType::VarChar);
        auto& texts = dynamic_cast<VarCharFieldData&>(*target);
        for (std::string text : texts.Data()) {
            placeholder_value.add_values(std::move(text));
        }
        rpc_request->set_nq(static_cast<int64_t>(texts.Count()));
    } else {
        return {StatusCode::NOT_SUPPORTED, "Unsupported target type: " + std::to_string(target->Type())};
    }

    rpc_request->set_placeholder_group(std::move(placeholder_group.SerializeAsString()));
    return Status::OK();
}

Status
SetEmbeddingLists(const std::vector<EmbeddingList>& emb_lists, proto::milvus::SearchRequest* rpc_request) {
    // placeholders
    proto::common::PlaceholderGroup placeholder_group;
    auto& placeholder_value = *placeholder_group.add_placeholders();
    placeholder_value.set_tag("$0");

    proto::common::PlaceholderType placeholder_type = proto::common::PlaceholderType::None;
    for (const auto& emb_list : emb_lists) {
        auto target = emb_list.TargetVectors();
        if (target == nullptr || emb_list.Count() == 0) {
            return {StatusCode::INVALID_ARGUMENT, "Embedding list is empty"};
        }

        proto::common::PlaceholderType current_placeholder_type = proto::common::PlaceholderType::None;
        std::string content;
        if (target->Type() == DataType::FLOAT_VECTOR) {
            current_placeholder_type = proto::common::PlaceholderType::EmbListFloatVector;
            auto& vectors = dynamic_cast<FloatVecFieldData&>(*target);
            content.reserve(emb_list.Count() * emb_list.Dim() * sizeof(float));
            for (const auto& vector : vectors.Data()) {
                content.append(reinterpret_cast<const char*>(vector.data()), vector.size() * sizeof(float));
            }
        } else if (target->Type() == DataType::BINARY_VECTOR) {
            current_placeholder_type = proto::common::PlaceholderType::EmbListBinaryVector;
            auto& vectors = dynamic_cast<BinaryVecFieldData&>(*target);
            content.reserve(emb_list.Count() * emb_list.Dim() / 8);
            for (const auto& vector : vectors.Data()) {
                content.append(reinterpret_cast<const char*>(vector.data()), vector.size() * sizeof(uint8_t));
            }
        } else if (target->Type() == DataType::FLOAT16_VECTOR) {
            current_placeholder_type = proto::common::PlaceholderType::EmbListFloat16Vector;
            auto& vectors = dynamic_cast<Float16VecFieldData&>(*target);
            content.reserve(emb_list.Count() * emb_list.Dim() * sizeof(uint16_t));
            for (const auto& vector : vectors.Data()) {
                content.append(reinterpret_cast<const char*>(vector.data()), vector.size() * sizeof(uint16_t));
            }
        } else if (target->Type() == DataType::BFLOAT16_VECTOR) {
            current_placeholder_type = proto::common::PlaceholderType::EmbListBFloat16Vector;
            auto& vectors = dynamic_cast<BFloat16VecFieldData&>(*target);
            content.reserve(emb_list.Count() * emb_list.Dim() * sizeof(uint16_t));
            for (const auto& vector : vectors.Data()) {
                content.append(reinterpret_cast<const char*>(vector.data()), vector.size() * sizeof(uint16_t));
            }
        } else if (target->Type() == DataType::INT8_VECTOR) {
            current_placeholder_type = proto::common::PlaceholderType::EmbListInt8Vector;
            auto& vectors = dynamic_cast<Int8VecFieldData&>(*target);
            content.reserve(emb_list.Count() * emb_list.Dim() * sizeof(int8_t));
            for (const auto& vector : vectors.Data()) {
                content.append(reinterpret_cast<const char*>(vector.data()), vector.size() * sizeof(int8_t));
            }
        } else {
            return {StatusCode::NOT_SUPPORTED, "Unsupported embedding list type: " + std::to_string(target->Type())};
        }

        if (placeholder_type == proto::common::PlaceholderType::None) {
            placeholder_type = current_placeholder_type;
            placeholder_value.set_type(current_placeholder_type);
        } else if (placeholder_type != current_placeholder_type) {
            return {StatusCode::INVALID_ARGUMENT, "Embedding lists must use the same vector type"};
        }

        placeholder_value.add_values(std::move(content));
    }

    rpc_request->set_nq(static_cast<int64_t>(emb_lists.size()));
    rpc_request->set_placeholder_group(std::move(placeholder_group.SerializeAsString()));
    return Status::OK();
}

namespace {

Status
SetSearchTarget(const SearchRequestBase& request, proto::milvus::SearchRequest& rpc_request) {
    if (request.TargetVectors() != nullptr) {
        return SetTargetVectors(request.TargetVectors(), &rpc_request);
    }
    return SetEmbeddingLists(request.EmbeddingLists(), &rpc_request);
}

Status
SetSearchTarget(const SearchRequest& request, proto::milvus::SearchRequest& rpc_request) {
    const auto& ids = request.IDs();
    if (ids.GetRowCount() == 0) {
        return SetSearchTarget(static_cast<const SearchRequestBase&>(request), rpc_request);
    }

    auto* rpc_ids = rpc_request.mutable_ids();
    if (ids.IsIntegerID()) {
        auto* int_ids = rpc_ids->mutable_int_id();
        for (const auto id : ids.IntIDArray()) {
            int_ids->add_data(id);
        }
    } else {
        auto* str_ids = rpc_ids->mutable_str_id();
        for (const auto& id : ids.StrIDArray()) {
            str_ids->add_data(id);
        }
    }
    rpc_request.set_nq(static_cast<int64_t>(ids.GetRowCount()));
    return Status::OK();
}

}  // namespace

void
SetExtraParams(const std::unordered_map<std::string, std::string>& params,
               ::google::protobuf::RepeatedPtrField<proto::common::KeyValuePair>* kv_pairs) {
    // offet/radius/range_filter/nprobe etc.
    // in old milvus versions, all extra params are under "params"
    // in new milvus versions, all extra params are in the top level
    // the json_params is initialized as a dict, not a primitive or none
    nlohmann::json json_params = nlohmann::json::object();
    for (auto& pair : params) {
        if (pair.first == CLUSTER_ID) {
            continue;
        }
        proto::common::KeyValuePair kv_pair;
        kv_pair.set_key(pair.first);
        kv_pair.set_value(pair.second);
        kv_pairs->Add(std::move(kv_pair));

        // for radius/range, the value should be a numeric instead a string in the JSON string
        // for example:
        //   '{"radius": "2.5", "range_filter": "0.5"}' is illegal in the server-side
        //   '{"radius": 2.5, "range_filter": 0.5}' is ok
        if (pair.first == RADIUS || pair.first == RANGE_FILTER) {
            json_params[pair.first] = std::stod(pair.second);
        } else if (pair.first == "mh_search_with_jaccard") {
            json_params[pair.first] = pair.second == "true";
        } else if (pair.first == "refine_k") {
            json_params[pair.first] = std::stoll(pair.second);
        } else {
            json_params[pair.first] = pair.second;
        }
    }
    {
        proto::common::KeyValuePair kv_pair;
        kv_pair.set_key(PARAMS);
        kv_pair.set_value(json_params.dump());
        kv_pairs->Add(std::move(kv_pair));
    }
}

template <typename T>
std::function<nlohmann::json(size_t)>
GenGetter(const FieldDataPtr& field) {
    return [&field](size_t i) {
        std::shared_ptr<T> real_field = std::static_pointer_cast<T>(field);
        if (real_field->IsNull(i)) {
            return nlohmann::json();
        }
        // special process float16/bfloat16 vector to float arrays
        if (field->Type() == DataType::FLOAT16_VECTOR || field->Type() == DataType::BFLOAT16_VECTOR) {
            bool is_fp16 = (field->Type() == DataType::FLOAT16_VECTOR);
            const auto& f16_vec = is_fp16 ? std::static_pointer_cast<Float16VecFieldData>(field)->Data()[i]
                                          : std::static_pointer_cast<BFloat16VecFieldData>(field)->Data()[i];
            std::vector<float> f32_vec;
            f32_vec.reserve(f16_vec.size());
            std::transform(f16_vec.begin(), f16_vec.end(), std::back_inserter(f32_vec),
                           [&is_fp16](uint16_t val) { return is_fp16 ? F16toF32(val) : BF16toF32(val); });
            return nlohmann::json(f32_vec);
        } else {
            return nlohmann::json(real_field->Value(i));
        }
    };
}

std::map<std::string, std::function<nlohmann::json(size_t)>>
GenGetters(const std::vector<FieldDataPtr>& fields) {
    std::map<std::string, std::function<nlohmann::json(size_t)>> getters;
    for (const auto& field : fields) {
        DataType dt = field->Type();
        const std::string& name = field->Name();
        switch (dt) {
            case DataType::BOOL: {
                getters.insert(std::make_pair(name, std::move(GenGetter<BoolFieldData>(field))));
                break;
            }
            case DataType::INT8: {
                getters.insert(std::make_pair(name, std::move(GenGetter<Int8FieldData>(field))));
                break;
            }
            case DataType::INT16: {
                getters.insert(std::make_pair(name, std::move(GenGetter<Int16FieldData>(field))));
                break;
            }
            case DataType::INT32: {
                getters.insert(std::make_pair(name, std::move(GenGetter<Int32FieldData>(field))));
                break;
            }
            case DataType::INT64: {
                getters.insert(std::make_pair(name, std::move(GenGetter<Int64FieldData>(field))));
                break;
            }
            case DataType::FLOAT: {
                getters.insert(std::make_pair(name, std::move(GenGetter<FloatFieldData>(field))));
                break;
            }
            case DataType::DOUBLE: {
                getters.insert(std::make_pair(name, std::move(GenGetter<DoubleFieldData>(field))));
                break;
            }
            case DataType::VARCHAR:
            case DataType::GEOMETRY:
            case DataType::TEXT:
            case DataType::TIMESTAMPTZ: {
                getters.insert(std::make_pair(name, std::move(GenGetter<VarCharFieldData>(field))));
                break;
            }
            case DataType::JSON: {
                getters.insert(std::make_pair(name, std::move(GenGetter<JSONFieldData>(field))));
                break;
            }
            case DataType::ARRAY: {
                switch (field->ElementType()) {
                    case DataType::BOOL: {
                        getters.insert(std::make_pair(name, std::move(GenGetter<ArrayBoolFieldData>(field))));
                        break;
                    }
                    case DataType::INT8: {
                        getters.insert(std::make_pair(name, std::move(GenGetter<ArrayInt8FieldData>(field))));
                        break;
                    }
                    case DataType::INT16: {
                        getters.insert(std::make_pair(name, std::move(GenGetter<ArrayInt16FieldData>(field))));
                        break;
                    }
                    case DataType::INT32: {
                        getters.insert(std::make_pair(name, std::move(GenGetter<ArrayInt32FieldData>(field))));
                        break;
                    }
                    case DataType::INT64: {
                        getters.insert(std::make_pair(name, std::move(GenGetter<ArrayInt64FieldData>(field))));
                        break;
                    }
                    case DataType::FLOAT: {
                        getters.insert(std::make_pair(name, std::move(GenGetter<ArrayFloatFieldData>(field))));
                        break;
                    }
                    case DataType::DOUBLE: {
                        getters.insert(std::make_pair(name, std::move(GenGetter<ArrayDoubleFieldData>(field))));
                        break;
                    }
                    case DataType::VARCHAR:
                    case DataType::GEOMETRY:
                    case DataType::TEXT:
                    case DataType::TIMESTAMPTZ: {
                        getters.insert(std::make_pair(name, std::move(GenGetter<ArrayVarCharFieldData>(field))));
                        break;
                    }
                    case DataType::STRUCT: {
                        getters.insert(std::make_pair(name, std::move(GenGetter<StructFieldData>(field))));
                        break;
                    }
                    default:
                        // no need to return error here, for new unknown dat type, the data is not displayed,
                        // SearchResults::OutputFields/QueryResults::OutputFields can handle unknown dat types.
                        break;
                }
                break;
            }
            case DataType::BINARY_VECTOR: {
                getters.insert(std::make_pair(name, std::move(GenGetter<BinaryVecFieldData>(field))));
                break;
            }
            case DataType::FLOAT_VECTOR: {
                getters.insert(std::make_pair(name, std::move(GenGetter<FloatVecFieldData>(field))));
                break;
            }
            case DataType::FLOAT16_VECTOR: {
                getters.insert(std::make_pair(name, std::move(GenGetter<Float16VecFieldData>(field))));
                break;
            }
            case DataType::BFLOAT16_VECTOR: {
                getters.insert(std::make_pair(name, std::move(GenGetter<BFloat16VecFieldData>(field))));
                break;
            }
            case DataType::SPARSE_FLOAT_VECTOR: {
                getters.insert(std::make_pair(name, std::move(GenGetter<SparseFloatVecFieldData>(field))));
                break;
            }
            case DataType::INT8_VECTOR: {
                getters.insert(std::make_pair(name, std::move(GenGetter<Int8VecFieldData>(field))));
                break;
            }
            default:
                // no need to return error here, for new unknown dat type, the data is not displayed,
                // SearchResults::OutputFields/QueryResults::OutputFields can handle unknown dat types.
                break;
        }
    }
    return getters;
}

Status
GetRowCountOfFields(const std::vector<FieldDataPtr>& fields, size_t& count) {
    size_t first_cnt = 0;
    for (const auto& field : fields) {
        if (field != nullptr) {
            first_cnt = field->Count();
            break;
        }
    }
    for (const auto& field : fields) {
        if (field != nullptr && first_cnt != field->Count()) {
            return {StatusCode::INVALID_ARGUMENT, "Row numbers of fields are not equal"};
        }
    }
    count = first_cnt;
    return Status::OK();
}

void
SetOutputRow(std::map<std::string, std::function<nlohmann::json(size_t)>>& getters, size_t i,
             const std::set<std::string>& output_names, EntityRow& row) {
    for (auto& getter : getters) {
        if (getter.first == DYNAMIC_FIELD) {
            // dynamic field special name "$meta", the value is a JSON dict
            // the server returns entire value of "$meta", we only pick the keys in output_names into the row
            // if the output_names contains DYNAMIC_FIELD, that means all dynamic fields need to be output
            auto meta = getter.second(i);
            if (output_names.find(DYNAMIC_FIELD) != output_names.end()) {
                for (auto& pair : meta.items()) {
                    row[pair.key()] = pair.value();
                }
            } else {
                for (auto& pair : meta.items()) {
                    if (output_names.find(pair.key()) != output_names.end()) {
                        row[pair.key()] = pair.value();
                    }
                }
            }
        } else {
            // non-dynamic fields
            row[getter.first] = getter.second(i);
        }
    }
}

Status
GetRowsFromFieldsData(const std::vector<FieldDataPtr>& fields, const std::set<std::string>& output_names,
                      EntityRows& rows) {
    rows.clear();
    size_t count = 0;
    auto status = GetRowCountOfFields(fields, count);
    if (!status.IsOk()) {
        return status;
    }

    auto getters = GenGetters(fields);
    for (auto i = 0; i < count; i++) {
        EntityRow row;
        SetOutputRow(getters, i, output_names, row);
        rows.emplace_back(std::move(row));
    }
    return Status::OK();
}

Status
GetRowFromFieldsData(const std::vector<FieldDataPtr>& fields, size_t i, const std::set<std::string>& output_names,
                     EntityRow& row) {
    row.clear();
    size_t count = 0;
    auto status = GetRowCountOfFields(fields, count);
    if (!status.IsOk()) {
        return status;
    }

    if (i >= count) {
        return {StatusCode::INVALID_ARGUMENT, std::to_string(i) + " is out of bound: " + std::to_string(count)};
    }

    auto getters = GenGetters(fields);
    SetOutputRow(getters, i, output_names, row);
    return Status::OK();
}

uint64_t
DeduceGuaranteeTimestamp(const ConsistencyLevel& level, const std::string& endpoint, const std::string& db_name,
                         const std::string& collection_name) {
    if (level == ConsistencyLevel::NONE) {
        auto ts = CollectionTsCache::GetInstance().Get(endpoint, db_name, collection_name);
        return ts == 0 ? 1 : ts;
    }

    switch (level) {
        case ConsistencyLevel::STRONG:
            return 0;
        case ConsistencyLevel::SESSION: {
            auto ts = CollectionTsCache::GetInstance().Get(endpoint, db_name, collection_name);
            return ts == 0 ? 1 : ts;
        }
        case ConsistencyLevel::BOUNDED:
            return 2;  // let server side to determine the bounded time
        default:
            return 1;  // EVENTUALLY and others
    }
}

Status
DeduceTemplateArray(const nlohmann::json& array, proto::schema::TemplateArrayValue& rpc_array) {
    if (array.empty()) {
        return Status::OK();
    }
    const auto& first_ele = array.at(0);
    if (first_ele.is_boolean()) {
        for (const auto& ele : array) {
            if (!ele.is_boolean()) {
                return {StatusCode::INVALID_ARGUMENT,
                        "Filter expression template is a list, the first value is Boolean, but some elements are not "
                        "Boolean"};
            }
            rpc_array.mutable_bool_data()->add_data(ele.get<bool>());
        }
    } else if (first_ele.is_number_integer()) {
        for (const auto& ele : array) {
            if (!ele.is_number_integer()) {
                return {StatusCode::INVALID_ARGUMENT,
                        "Filter expression template is a list, the first value is Integer, but some elements are not "
                        "Integer"};
            }
            rpc_array.mutable_long_data()->add_data(ele.get<int64_t>());
        }
    } else if (first_ele.is_number_float()) {
        for (const auto& ele : array) {
            if (!ele.is_number_float()) {
                return {StatusCode::INVALID_ARGUMENT,
                        "Filter expression template is a list, the first value is Double, but some elements are not "
                        "Double"};
            }
            rpc_array.mutable_double_data()->add_data(ele.get<double>());
        }
    } else if (first_ele.is_string()) {
        for (const auto& ele : array) {
            if (!ele.is_string()) {
                return {StatusCode::INVALID_ARGUMENT,
                        "Filter expression template is a list, the first value is String, but some elements are not "
                        "String"};
            }
            rpc_array.mutable_string_data()->add_data(ele.get<std::string>());
        }
    } else if (first_ele.is_array()) {
        auto rpc_array_array = rpc_array.mutable_array_data()->add_data();
        for (const auto& ele : array) {
            if (!ele.is_array()) {
                return {
                    StatusCode::INVALID_ARGUMENT,
                    "Filter expression template is a list, the first value is List, but some elements are not List"};
            }

            auto sub_array = rpc_array_array->mutable_array_data()->add_data();
            auto status = DeduceTemplateArray(ele, *sub_array);
            if (!status.IsOk()) {
                return status;
            }
        }
    }

    return Status::OK();
}

Status
ConvertFilterTemplates(const std::unordered_map<std::string, nlohmann::json>& templates,
                       ::google::protobuf::Map<std::string, proto::schema::TemplateValue>* rpc_templates) {
    for (const auto& pair : templates) {
        proto::schema::TemplateArrayValue array;
        const auto& temp = pair.second;
        if (temp.is_array()) {
            auto status = DeduceTemplateArray(temp, array);
            if (!status.IsOk()) {
                return status;
            }
        } else if (!temp.is_boolean() && !temp.is_number_integer() && !temp.is_number_float() && !temp.is_string() &&
                   !temp.is_binary()) {
            return {StatusCode::INVALID_ARGUMENT, "Unsupported template type"};
        }

        // Fill the map-owned protobuf value to avoid copying populated messages across Windows DLL boundaries.
        auto result = rpc_templates->insert(std::make_pair(pair.first, proto::schema::TemplateValue{}));
        if (!result.second) {
            continue;
        }

        auto& value = result.first->second;
        if (temp.is_array()) {
            value.mutable_array_val()->Swap(&array);
        } else if (temp.is_boolean()) {
            value.set_bool_val(temp.get<bool>());
        } else if (temp.is_number_integer()) {
            value.set_int64_val(temp.get<int64_t>());
        } else if (temp.is_number_float()) {
            value.set_float_val(temp.get<double>());
        } else if (temp.is_binary()) {
            // A client pre-built filter blob (see BloomFilterBuilder and RoaringBitmapBuilder)
            // travels as raw bytes: the body is not valid UTF-8, and proto3 bytes carries no
            // UTF-8 constraint, so a multi-MB blob rides the wire with neither corruption nor
            // base64 inflation.
            const auto& binary = temp.get_binary();
            value.set_bytes_val(binary.data(), binary.size());
        } else {
            value.set_string_val(temp.get<std::string>());
        }
    }

    return Status::OK();
}

// current_db is the actual target db that the request is performed, for setting the GuaranteeTimestamp
// to compatible with old versions.
// for examples:
// - the MilvusClient connects to "my_db", the request.DatabaseName() is empty, target db is "my_db"
// - the MilvusClient connects to "", the request.DatabaseName() is empty, target db is "default"
// - the MilvusClient connects to "", the request.DatabaseName() is "my_db", target db is "my_db"
// - the MilvusClient connects to "db_1", the request.DatabaseName() is "db_2", target db is "db_2"
template <typename T>
Status
ConvertQueryRequest(const T& request, const std::string& current_db, proto::milvus::QueryRequest& rpc_request,
                    const std::string& cluster_id, const std::string& endpoint) {
    auto db_name = request.DatabaseName();
    if (!db_name.empty()) {
        rpc_request.set_db_name(db_name);
    }
    rpc_request.set_collection_name(request.CollectionName());
    for (const auto& partition_name : request.PartitionNames()) {
        rpc_request.add_partition_names(partition_name);
    }

    rpc_request.set_expr(request.Filter());
    if (!request.Filter().empty()) {
        auto rpc_templates = rpc_request.mutable_expr_template_values();
        const auto& templates = request.FilterTemplates();
        auto status = ConvertFilterTemplates(templates, rpc_templates);
        if (!status.IsOk()) {
            return status;
        }
    }

    for (const auto& field : request.OutputFields()) {
        rpc_request.add_output_fields(field);
    }

    // limit/offset etc. make a copy of params here to erase some keys, because they are handled separately
    auto extra_params = request.ExtraParams();
    extra_params.erase(CLUSTER_ID);
    extra_params.erase(ORDER_BY_FIELDS);
    for (auto& pair : extra_params) {
        auto kv_pair = rpc_request.add_query_params();
        kv_pair->set_key(pair.first);
        kv_pair->set_value(pair.second);
    }

    // order by fields
    const auto& order_by_fields = GetOrderByFields(request);
    auto status = AppendOrderByFields(order_by_fields, rpc_request.mutable_query_params());
    if (!status.IsOk()) {
        return status;
    }

    // cluster id
    if (!cluster_id.empty()) {
        auto kv_pair = rpc_request.add_query_params();
        kv_pair->set_key(CLUSTER_ID);
        kv_pair->set_value(cluster_id);
    }

    ConsistencyLevel level = request.GetConsistencyLevel();
    uint64_t guarantee_ts = DeduceGuaranteeTimestamp(level, endpoint, current_db, request.CollectionName());
    rpc_request.set_guarantee_timestamp(guarantee_ts);

    if (level == ConsistencyLevel::NONE) {
        rpc_request.set_use_default_consistency(true);
    } else {
        rpc_request.set_consistency_level(ConsistencyLevelCast(level));
    }
    SetRlsContext(request, rpc_request);
    return Status::OK();
}

Status
ConvertQueryResults(const proto::milvus::QueryResults& rpc_results, QueryResults& results) {
    std::vector<milvus::FieldDataPtr> return_fields{};
    return_fields.reserve(rpc_results.fields_data_size());
    for (const auto& field_data : rpc_results.fields_data()) {
        FieldDataPtr field_ptr;
        auto status = CreateMilvusFieldData(field_data, field_ptr);
        if (!status.IsOk()) {
            return status;
        }
        return_fields.emplace_back(std::move(field_ptr));
    }

    std::set<std::string> output_names;
    for (const auto& name : rpc_results.output_fields()) {
        output_names.insert(name);
    }

    results = QueryResults(std::move(return_fields), output_names);

    std::vector<std::vector<int64_t>> element_indices;
    element_indices.reserve(rpc_results.element_indices_size());
    for (const auto& rpc_element_indices : rpc_results.element_indices()) {
        std::vector<int64_t> indices;
        indices.reserve(rpc_element_indices.indices().data_size());
        for (auto index : rpc_element_indices.indices().data()) {
            indices.emplace_back(index);
        }
        element_indices.emplace_back(std::move(indices));
    }
    if (!element_indices.empty()) {
        // element-level responses must carry one index list per entity row; a mismatch would
        // silently misalign cursor tracking (the last row's element offset), so reject it
        if (element_indices.size() != results.GetRowCount()) {
            return {StatusCode::UNKNOWN_ERROR, "element_indices count (" + std::to_string(element_indices.size()) +
                                                   ") does not match the row count (" +
                                                   std::to_string(results.GetRowCount()) + ")"};
        }
        results.SetElementIndices(std::move(element_indices));
    }
    return Status::OK();
}

// current_db is the actual target db that the request is performed, for setting the GuaranteeTimestamp
// to compatible with old versions.
// for examples:
// - the MilvusClient connects to "my_db", the request.DatabaseName() is empty, target db is "my_db"
// - the MilvusClient connects to "", the request.DatabaseName() is empty, target db is "default"
// - the MilvusClient connects to "", the request.DatabaseName() is "my_db", target db is "my_db"
// - the MilvusClient connects to "db_1", the request.DatabaseName() is "db_2", target db is "db_2"
template <typename T>
Status
ConvertSearchRequest(const T& request, const std::string& current_db, proto::milvus::SearchRequest& rpc_request,
                     const std::string& cluster_id, const std::string& endpoint) {
    if (!current_db.empty()) {
        rpc_request.set_db_name(current_db);
    }
    rpc_request.set_collection_name(request.CollectionName());
    rpc_request.set_dsl_type(proto::common::DslType::BoolExprV1);
    if (!request.Filter().empty()) {
        rpc_request.set_dsl(request.Filter());

        auto rpc_templates = rpc_request.mutable_expr_template_values();
        const auto& templates = request.FilterTemplates();
        auto status = ConvertFilterTemplates(templates, rpc_templates);
        if (!status.IsOk()) {
            return status;
        }
    }
    for (const auto& partition_name : request.PartitionNames()) {
        rpc_request.add_partition_names(partition_name);
    }
    for (const auto& output_field : request.OutputFields()) {
        rpc_request.add_output_fields(output_field);
    }

    // set target vectors or primary keys
    auto target_status = SetSearchTarget(request, rpc_request);
    if (!target_status.IsOk()) {
        return target_status;
    }

    auto setParamFunc = [&rpc_request](const std::string& key, const std::string& value) {
        auto kv_pair = rpc_request.add_search_params();
        kv_pair->set_key(key);
        kv_pair->set_value(value);
    };

    // set anns field name, if the name is empty and the collection has only one vector field,
    // milvus server will use the vector field name as anns name. If the collection has multiple
    // vector fields, user needs to explicitly provide an anns field name.
    auto anns_field = request.AnnsField();
    if (!anns_field.empty()) {
        setParamFunc(milvus::ANNS_FIELD, anns_field);
    }

    // for history reason, query() requires "limit", search() requires "topk"
    setParamFunc(milvus::TOPK, std::to_string(request.Limit()));

    // set this value only when client specified, otherwise let server to get it from index parameters
    if (request.MetricType() != MetricType::DEFAULT) {
        setParamFunc(milvus::METRIC_TYPE, std::to_string(request.MetricType()));
    }

    // extra params offset/round_decimal/group_by/radius/range_filter/nprobe etc.
    // make a copy of params here to erase some keys, because they are handled separately
    auto extra_params = request.ExtraParams();
    extra_params.erase(CLUSTER_ID);
    extra_params.erase(ORDER_BY_FIELDS);
    SetExtraParams(extra_params, rpc_request.mutable_search_params());

    // order by fields
    const auto& order_by_fields = GetOrderByFields(request);
    auto order_by_status = AppendOrderByFields(order_by_fields, rpc_request.mutable_search_params());
    if (!order_by_status.IsOk()) {
        return order_by_status;
    }

    // cluster id
    if (!cluster_id.empty()) {
        setParamFunc(CLUSTER_ID, cluster_id);
    }

    auto highlighter_status = SetSearchHighlighter(request, rpc_request);
    if (!highlighter_status.IsOk()) {
        return highlighter_status;
    }

    // consistency level
    ConsistencyLevel level = request.GetConsistencyLevel();
    uint64_t guarantee_ts = DeduceGuaranteeTimestamp(level, endpoint, current_db, request.CollectionName());
    rpc_request.set_guarantee_timestamp(guarantee_ts);

    if (level == ConsistencyLevel::NONE) {
        rpc_request.set_use_default_consistency(true);
    } else {
        rpc_request.set_consistency_level(ConsistencyLevelCast(level));
    }
    SetRlsContext(request, rpc_request);
    return Status::OK();
}

void
ConvertSearchAggregation(const SearchAggregation& from, proto::common::SearchAggregationSpec& to) {
    for (const auto& field : from.Fields()) {
        to.add_fields(field);
    }
    to.set_size(from.Size());
    for (const auto& item : from.Metrics()) {
        auto& metric = (*to.mutable_metrics())[item.first];
        switch (item.second.op) {
            case AggregationMetricOp::AVG:
                metric.set_op("avg");
                break;
            case AggregationMetricOp::SUM:
                metric.set_op("sum");
                break;
            case AggregationMetricOp::COUNT:
                metric.set_op("count");
                break;
            case AggregationMetricOp::MIN:
                metric.set_op("min");
                break;
            case AggregationMetricOp::MAX:
                metric.set_op("max");
                break;
        }
        metric.set_field_name(item.second.field_name);
    }
    for (const auto& item : from.Orders()) {
        auto order = to.add_order();
        order->set_key(item.key);
        order->set_direction(item.direction == AggregationDirection::ASC ? "asc" : "desc");
        order->set_null_first(item.null_first);
    }
    if (from.TopHits() != nullptr) {
        auto top_hits = to.mutable_top_hits();
        top_hits->set_size(from.TopHits()->Size());
        for (const auto& item : from.TopHits()->Sorts()) {
            auto sort = top_hits->add_sort();
            sort->set_field_name(item.field_name);
            sort->set_direction(item.direction == AggregationDirection::ASC ? "asc" : "desc");
            sort->set_null_first(item.null_first);
        }
    }
    if (from.SubAggregation() != nullptr) {
        ConvertSearchAggregation(*from.SubAggregation(), *to.mutable_sub_aggregation());
    }
}

Status
ConvertSearchRequestWithExtras(const SearchRequest& request, const std::string& current_db,
                               proto::milvus::SearchRequest& rpc_request, const std::string& cluster_id,
                               const std::string& endpoint) {
    auto status = ConvertSearchRequest<SearchRequest>(request, current_db, rpc_request, cluster_id, endpoint);
    if (!status.IsOk()) {
        return status;
    }
    if (request.Rerank()) {
        auto function_score = rpc_request.mutable_function_score();
        ConvertFunctionScore(request.Rerank(), *function_score);
    }
    for (const auto& function_chain : request.FunctionChains()) {
        auto chain_status = ConvertFunctionChain(function_chain, *rpc_request.add_function_chains());
        if (!chain_status.IsOk()) {
            return chain_status;
        }
    }
    if (request.GetSearchAggregation() != nullptr) {
        ConvertSearchAggregation(*request.GetSearchAggregation(), *rpc_request.mutable_search_aggregation());
    }
    return Status::OK();
}

Status
ConvertSearchResults(const proto::milvus::SearchResults& rpc_results, const std::string& pk_name,
                     SearchResults& results) {
    const auto& result_data = rpc_results.results();
    const auto& ids = result_data.ids();
    const auto& fields_data = result_data.fields_data();
    std::set<std::string> output_names;
    for (const auto& name : result_data.output_fields()) {
        output_names.insert(name);
    }

    // in milvus version older than v2.4.20, the primary_field_name() is empty, we need to
    // get the primary key field name from collection schema
    // if no pk_name is inputed, use a hard-code name "pk"
    std::string real_pk_name = result_data.primary_field_name();
    real_pk_name = real_pk_name.empty() ? pk_name : real_pk_name;
    real_pk_name = real_pk_name.empty() ? "pk" : real_pk_name;

    auto num_of_queries = result_data.num_queries();
    std::vector<int> topks{};
    topks.reserve(result_data.topks_size());
    for (int i = 0; i < result_data.topks_size(); ++i) {
        topks.push_back(result_data.topks(i));
    }
    std::vector<SingleResult> single_results;
    single_results.reserve(num_of_queries);
    std::vector<size_t> packed_vector_offsets(fields_data.size(), 0);
    int offset{0};
    for (int i = 0; i < num_of_queries; ++i) {
        std::vector<FieldDataPtr> item_fields_data;
        item_fields_data.reserve(fields_data.size());
        if (i >= static_cast<int>(topks.size())) {
            if (result_data.agg_buckets_size() == 0) {
                return {StatusCode::UNKNOWN_ERROR, "Search results do not contain topk for every query"};
            }
            topks.push_back(0);
        }
        auto item_topk = topks[i];
        std::set<std::string> field_names;
        for (int field_index = 0; field_index < fields_data.size(); ++field_index) {
            const auto& field_data = fields_data.Get(field_index);
            FieldDataPtr field_ptr;
            auto status = CreateMilvusFieldDataImpl(field_data, offset, item_topk, &packed_vector_offsets[field_index],
                                                    field_ptr);
            if (!status.IsOk()) {
                return status;
            }
            item_fields_data.emplace_back(std::move(field_ptr));
            field_names.insert(field_data.field_name());
        }
        std::string score_name = SCORE;
        while (field_names.find(score_name) != field_names.end()) {
            score_name = "_" + score_name;
        }

        std::vector<HighlightResults> item_highlight_results;
        item_highlight_results.resize(item_topk);
        for (const auto& rpc_highlight_result : result_data.highlight_results()) {
            for (int j = 0; j < item_topk; ++j) {
                const auto data_index = offset + j;
                if (data_index >= rpc_highlight_result.datas_size()) {
                    continue;
                }
                HighlightResult item_highlight_result;
                item_highlight_result.field_name = rpc_highlight_result.field_name();
                const auto& rpc_highlight_data = rpc_highlight_result.datas(data_index);
                item_highlight_result.fragments.reserve(rpc_highlight_data.fragments_size());
                for (const auto& fragment : rpc_highlight_data.fragments()) {
                    item_highlight_result.fragments.push_back(fragment);
                }
                item_highlight_result.scores.reserve(rpc_highlight_data.scores_size());
                for (auto score : rpc_highlight_data.scores()) {
                    item_highlight_result.scores.push_back(score);
                }
                item_highlight_results.at(j)[item_highlight_result.field_name] = std::move(item_highlight_result);
            }
        }

        FieldDataPtr id_field = CreateIDField(real_pk_name, ids, offset, item_topk);
        FieldDataPtr score_field = CreateScoreField(score_name, result_data, offset, item_topk);
        item_fields_data.emplace_back(std::move(id_field));
        item_fields_data.emplace_back(std::move(score_field));

        // set element offset field for vector search with payload, the element offset is the position
        // of the returned vector in the original field data of the entity, which is useful for users to
        // retrieve the corresponding payload data. For non-vector search or vector search without payload,
        // the server will not return element offset, client will not set this field.
        if (result_data.has_element_indices()) {
            std::string element_offset_name = ELEMENT_OFFSET;
            while (field_names.find(element_offset_name) != field_names.end() || element_offset_name == score_name) {
                element_offset_name = "_" + element_offset_name;
            }
            output_names.insert(element_offset_name);

            const auto& element_indices = result_data.element_indices().data();
            std::vector<int64_t> element_offsets;
            element_offsets.reserve(item_topk);
            auto begin = element_indices.begin();
            std::advance(begin, offset);
            auto end = begin;
            std::advance(end, item_topk);
            std::copy(begin, end, std::back_inserter(element_offsets));
            item_fields_data.emplace_back(
                std::make_shared<Int64FieldData>(element_offset_name, std::move(element_offsets)));
        }
        // if the server return different length of ids, scores, this line will throw an exception
        // we never saw such bug, just keep a protection here in case if it happens.
        try {
            single_results.emplace_back(real_pk_name, score_name, std::move(item_fields_data), output_names);
            single_results.back().WithHighlightResults(std::move(item_highlight_results));
        } catch (const std::exception& e) {
            return {StatusCode::UNKNOWN_ERROR, "Not able to parse search results, error: " + std::string(e.what())};
        }
        offset += item_topk;
    }

    std::vector<float> recalls;
    for (auto recall : result_data.recalls()) {
        recalls.push_back(recall);
    }

    results = SearchResults(std::move(single_results)).WithRecalls(std::move(recalls));
    return Status::OK();
}

namespace {

nlohmann::json
ConvertAggregationMetricValue(const proto::schema::MetricValue& value) {
    switch (value.value_case()) {
        case proto::schema::MetricValue::kIntVal:
            return value.int_val();
        case proto::schema::MetricValue::kDoubleVal:
            return value.double_val();
        case proto::schema::MetricValue::kStringVal:
            return value.string_val();
        case proto::schema::MetricValue::kBoolVal:
            return value.bool_val();
        case proto::schema::MetricValue::VALUE_NOT_SET:
            return nullptr;
    }
    return nullptr;
}

nlohmann::json
ConvertAggregationKeyValue(const proto::schema::BucketKeyEntry& value) {
    switch (value.value_case()) {
        case proto::schema::BucketKeyEntry::kIntVal:
            return value.int_val();
        case proto::schema::BucketKeyEntry::kStringVal:
            return value.string_val();
        case proto::schema::BucketKeyEntry::kBoolVal:
            return value.bool_val();
        case proto::schema::BucketKeyEntry::VALUE_NOT_SET:
            return nullptr;
    }
    return nullptr;
}

nlohmann::json
ConvertAggregationHitFieldValue(const proto::schema::AggHitField& value) {
    switch (value.value_case()) {
        case proto::schema::AggHitField::kIntVal:
            return value.int_val();
        case proto::schema::AggHitField::kBoolVal:
            return value.bool_val();
        case proto::schema::AggHitField::kFloatVal:
            return value.float_val();
        case proto::schema::AggHitField::kDoubleVal:
            return value.double_val();
        case proto::schema::AggHitField::kStringVal:
            return value.string_val();
        case proto::schema::AggHitField::kBytesVal: {
            const auto& bytes = value.bytes_val();
            return nlohmann::json::binary(std::vector<std::uint8_t>(bytes.begin(), bytes.end()));
        }
        case proto::schema::AggHitField::VALUE_NOT_SET:
            return nullptr;
    }
    return nullptr;
}

AggregationHit
ConvertAggregationHit(const proto::schema::AggHit& rpc_hit) {
    AggregationHit hit;
    switch (rpc_hit.pk_case()) {
        case proto::schema::AggHit::kIntPk:
            hit.id = rpc_hit.int_pk();
            break;
        case proto::schema::AggHit::kStrPk:
            hit.id = rpc_hit.str_pk();
            break;
        case proto::schema::AggHit::PK_NOT_SET:
            hit.id = nullptr;
            break;
    }
    hit.score = rpc_hit.score();
    for (const auto& rpc_field : rpc_hit.fields()) {
        auto field_name =
            rpc_field.field_name().empty() ? std::to_string(rpc_field.field_id()) : rpc_field.field_name();
        hit.fields[field_name] = ConvertAggregationHitFieldValue(rpc_field);
        hit.field_ids[field_name] = rpc_field.field_id();
    }
    return hit;
}

AggregationBucket
ConvertAggregationBucket(const proto::schema::AggBucket& rpc_bucket) {
    AggregationBucket bucket;
    bucket.count = rpc_bucket.count();
    for (const auto& rpc_key : rpc_bucket.key()) {
        AggregationBucketKey key;
        key.field_id = rpc_key.field_id();
        key.field_name = rpc_key.field_name().empty() ? std::to_string(rpc_key.field_id()) : rpc_key.field_name();
        key.value = ConvertAggregationKeyValue(rpc_key);
        bucket.key.emplace_back(std::move(key));
    }
    for (const auto& item : rpc_bucket.metrics()) {
        bucket.metrics[item.first] = ConvertAggregationMetricValue(item.second);
    }
    for (const auto& rpc_hit : rpc_bucket.hits()) {
        bucket.hits.emplace_back(ConvertAggregationHit(rpc_hit));
    }
    for (const auto& rpc_sub_group : rpc_bucket.sub_groups()) {
        bucket.sub_groups.emplace_back(ConvertAggregationBucket(rpc_sub_group));
    }
    return bucket;
}

}  // namespace

Status
ConvertAggregationBuckets(const proto::milvus::SearchResults& rpc_results, AggregationBuckets& buckets) {
    buckets.clear();
    const auto& result_data = rpc_results.results();
    if (result_data.agg_buckets_size() == 0 && result_data.agg_topks_size() == 0) {
        return Status::OK();
    }

    if (result_data.agg_topks_size() != result_data.num_queries()) {
        return {StatusCode::INVALID_ARGUMENT, "Aggregation aggTopks count does not match the number of search queries"};
    }

    size_t total_buckets = 0;
    const auto bucket_count = static_cast<size_t>(result_data.agg_buckets_size());
    for (auto size : result_data.agg_topks()) {
        if (size < 0) {
            return {StatusCode::INVALID_ARGUMENT, "Aggregation bucket count cannot be negative"};
        }
        const auto query_bucket_count = static_cast<uint64_t>(size);
        if (query_bucket_count > bucket_count - total_buckets) {
            return {StatusCode::INVALID_ARGUMENT, "Aggregation aggTopks declares more buckets than were returned"};
        }
        total_buckets += static_cast<size_t>(query_bucket_count);
    }
    if (total_buckets != bucket_count) {
        return {StatusCode::INVALID_ARGUMENT, "Aggregation aggTopks does not account for every returned bucket"};
    }

    buckets.reserve(result_data.agg_topks_size());
    size_t offset = 0;
    for (auto size : result_data.agg_topks()) {
        const auto query_bucket_count = static_cast<size_t>(size);
        buckets.emplace_back();
        auto& query_buckets = buckets.back();
        query_buckets.reserve(query_bucket_count);
        for (size_t i = 0; i < query_bucket_count; ++i) {
            query_buckets.emplace_back(ConvertAggregationBucket(result_data.agg_buckets(static_cast<int>(offset + i))));
        }
        offset += query_bucket_count;
    }
    return Status::OK();
}

// current_db is the actual target db that the request is performed, for setting the GuaranteeTimestamp
// to compatible with old versions.
// for examples:
// - the MilvusClient connects to "my_db", the request.DatabaseName() is empty, target db is "my_db"
// - the MilvusClient connects to "", the request.DatabaseName() is empty, target db is "default"
// - the MilvusClient connects to "", the request.DatabaseName() is "my_db", target db is "my_db"
// - the MilvusClient connects to "db_1", the request.DatabaseName() is "db_2", target db is "db_2"
template <typename T>
Status
ConvertHybridSearchRequest(const T& request, const std::string& current_db,
                           proto::milvus::HybridSearchRequest& rpc_request, const std::string& cluster_id,
                           const std::string& endpoint) {
    auto db_name = request.DatabaseName();
    if (!db_name.empty()) {
        rpc_request.set_db_name(db_name);
    }
    rpc_request.set_collection_name(request.CollectionName());

    for (const auto& partition_name : request.PartitionNames()) {
        rpc_request.add_partition_names(partition_name);
    }
    for (const auto& output_field : request.OutputFields()) {
        rpc_request.add_output_fields(output_field);
    }

    for (const auto& sub_request : request.SubRequests()) {
        auto search_req = rpc_request.add_requests();
        if (sub_request->TargetVectors() != nullptr) {
            auto status = SetTargetVectors(sub_request->TargetVectors(), search_req);
            if (!status.IsOk()) {
                return status;
            }
        } else {
            auto status = SetEmbeddingLists(sub_request->EmbeddingLists(), search_req);
            if (!status.IsOk()) {
                return status;
            }
        }

        // set filter expression
        search_req->set_dsl_type(proto::common::DslType::BoolExprV1);
        if (!sub_request->Filter().empty()) {
            search_req->set_dsl(sub_request->Filter());

            auto rpc_templates = search_req->mutable_expr_template_values();
            const auto& templates = sub_request->FilterTemplates();
            auto status = ConvertFilterTemplates(templates, rpc_templates);
            if (!status.IsOk()) {
                return status;
            }
        }

        // set anns field name, if the name is empty and the collection has only one vector field,
        // milvus server will use the vector field name as anns name. If the collection has multiple
        // vector fields, user needs to explicitly provide an anns field name.
        auto anns_field = sub_request->AnnsField();
        if (!anns_field.empty()) {
            auto kv_pair = search_req->add_search_params();
            kv_pair->set_key(milvus::ANNS_FIELD);
            kv_pair->set_value(anns_field);
        }

        // for history reason, query() requires "limit", search() requires "topk"
        {
            auto kv_pair = search_req->add_search_params();
            kv_pair->set_key(milvus::TOPK);
            kv_pair->set_value(std::to_string(sub_request->Limit()));
        }

        // set this value only when client specified, otherwise let server to get it from index parameters
        if (sub_request->MetricType() != MetricType::DEFAULT) {
            auto kv_pair = search_req->add_search_params();
            kv_pair->set_key(milvus::METRIC_TYPE);
            kv_pair->set_value(std::to_string(sub_request->MetricType()));
        }

        // extra params offet/radius/range_filter/nprobe etc.
        SetExtraParams(sub_request->ExtraParams(), search_req->mutable_search_params());
    }

    auto setParamFunc = [&rpc_request](const std::string& key, const std::string& value) {
        auto kv_pair = rpc_request.add_rank_params();
        kv_pair->set_key(key);
        kv_pair->set_value(value);
    };

    // hybrid search is new interface, requires "limit"
    setParamFunc(LIMIT, std::to_string(request.Limit()));

    // extra params offset/round_decimal/group_by etc.
    for (auto& pair : request.ExtraParams()) {
        if (pair.first == CLUSTER_ID) {
            continue;
        }
        auto kv_pair = rpc_request.add_rank_params();
        kv_pair->set_key(pair.first);
        kv_pair->set_value(pair.second);
    }

    // set rerank
    auto reranker = request.Rerank();
    if (reranker != nullptr) {
        for (auto& pair : reranker->Params()) {
            if (pair.first == CLUSTER_ID) {
                continue;
            }
            setParamFunc(pair.first, pair.second);
        }
    }
    if (!cluster_id.empty()) {
        setParamFunc(CLUSTER_ID, cluster_id);
    }

    // consistancy level
    ConsistencyLevel level = request.GetConsistencyLevel();
    uint64_t guarantee_ts = DeduceGuaranteeTimestamp(level, endpoint, current_db, request.CollectionName());
    rpc_request.set_guarantee_timestamp(guarantee_ts);

    if (level == ConsistencyLevel::NONE) {
        rpc_request.set_use_default_consistency(true);
    } else {
        rpc_request.set_consistency_level(ConsistencyLevelCast(level));
    }
    SetRlsContext(request, rpc_request);
    return Status::OK();
}

template <typename T>
Status
CopyFieldDataRange(const FieldDataPtr& src, uint64_t from, uint64_t to, FieldDataPtr& target) {
    if (from >= to) {
        return {StatusCode::INVALID_ARGUMENT, "Illegal copy range"};
    }

    auto src_ptr = std::static_pointer_cast<T>(src);
    const auto& src_data = src_ptr->Data();
    if (from == 0 && to == src->Count()) {
        target = src;
    } else {
        std::vector<typename T::ElementT> target_data{};
        target_data.reserve(to - from);
        std::copy(src_data.begin() + from, src_data.begin() + to, std::back_inserter(target_data));
        std::vector<bool> target_valid_data;
        const auto& src_valid_data = src_ptr->ValidData();
        if (!src_valid_data.empty()) {
            target_valid_data.reserve(to - from);
            for (auto i = from; i < to; ++i) {
                target_valid_data.push_back(!src_ptr->IsNull(i));
            }
        }
        target = std::make_shared<T>(src->Name(), std::move(target_data), std::move(target_valid_data));
    }
    return Status::OK();
}

template <typename T>
Status
CopyFieldDataIndices(const FieldDataPtr& src, const std::vector<uint64_t>& indices, FieldDataPtr& target) {
    auto src_ptr = std::static_pointer_cast<T>(src);
    const auto& src_data = src_ptr->Data();

    std::vector<typename T::ElementT> target_data{};
    target_data.reserve(indices.size());
    const auto& src_valid_data = src_ptr->ValidData();
    std::vector<bool> target_valid_data;
    if (!src_valid_data.empty()) {
        target_valid_data.reserve(indices.size());
    }
    for (uint64_t idx : indices) {
        if (idx >= src->Count()) {
            return {StatusCode::INVALID_ARGUMENT, "row index out of bound"};
        }
        target_data.push_back(src_data.at(idx));
        if (!src_valid_data.empty()) {
            target_valid_data.push_back(!src_ptr->IsNull(idx));
        }
    }
    target = std::make_shared<T>(src->Name(), std::move(target_data), std::move(target_valid_data));
    return Status::OK();
}

Status
CopyFieldDataByIndices(const FieldDataPtr& src, const std::vector<uint64_t>& indices, FieldDataPtr& target) {
    if (src == nullptr) {
        return {StatusCode::INVALID_ARGUMENT, "Source field data is null pointer"};
    }

    switch (src->Type()) {
        case DataType::BOOL: {
            return CopyFieldDataIndices<BoolFieldData>(src, indices, target);
        }
        case DataType::INT8: {
            return CopyFieldDataIndices<Int8FieldData>(src, indices, target);
        }
        case DataType::INT16: {
            return CopyFieldDataIndices<Int16FieldData>(src, indices, target);
        }
        case DataType::INT32: {
            return CopyFieldDataIndices<Int32FieldData>(src, indices, target);
        }
        case DataType::INT64: {
            return CopyFieldDataIndices<Int64FieldData>(src, indices, target);
        }
        case DataType::FLOAT: {
            return CopyFieldDataIndices<FloatFieldData>(src, indices, target);
        }
        case DataType::DOUBLE: {
            return CopyFieldDataIndices<DoubleFieldData>(src, indices, target);
        }
        case DataType::VARCHAR:
        case DataType::GEOMETRY:
        case DataType::TEXT:
        case DataType::TIMESTAMPTZ: {
            return CopyFieldDataIndices<VarCharFieldData>(src, indices, target);
        }
        case DataType::JSON: {
            return CopyFieldDataIndices<JSONFieldData>(src, indices, target);
        }
        case DataType::ARRAY: {
            switch (src->ElementType()) {
                case DataType::BOOL: {
                    return CopyFieldDataIndices<ArrayBoolFieldData>(src, indices, target);
                }
                case DataType::INT8: {
                    return CopyFieldDataIndices<ArrayInt8FieldData>(src, indices, target);
                }
                case DataType::INT16: {
                    return CopyFieldDataIndices<ArrayInt16FieldData>(src, indices, target);
                }
                case DataType::INT32: {
                    return CopyFieldDataIndices<ArrayInt32FieldData>(src, indices, target);
                }
                case DataType::INT64: {
                    return CopyFieldDataIndices<ArrayInt64FieldData>(src, indices, target);
                }
                case DataType::FLOAT: {
                    return CopyFieldDataIndices<ArrayFloatFieldData>(src, indices, target);
                }
                case DataType::DOUBLE: {
                    return CopyFieldDataIndices<ArrayDoubleFieldData>(src, indices, target);
                }
                case DataType::VARCHAR:
                case DataType::GEOMETRY:
                case DataType::TEXT:
                case DataType::TIMESTAMPTZ: {
                    return CopyFieldDataIndices<ArrayVarCharFieldData>(src, indices, target);
                }
                case DataType::STRUCT: {
                    return CopyFieldDataIndices<StructFieldData>(src, indices, target);
                }
                default: {
                    std::string msg = "Unsupported element type: " + std::to_string(src->ElementType());
                    return {StatusCode::NOT_SUPPORTED, msg};
                }
            }
        }
        case DataType::BINARY_VECTOR: {
            return CopyFieldDataIndices<BinaryVecFieldData>(src, indices, target);
        }
        case DataType::FLOAT_VECTOR: {
            return CopyFieldDataIndices<FloatVecFieldData>(src, indices, target);
        }
        case DataType::FLOAT16_VECTOR: {
            return CopyFieldDataIndices<Float16VecFieldData>(src, indices, target);
        }
        case DataType::BFLOAT16_VECTOR: {
            return CopyFieldDataIndices<BFloat16VecFieldData>(src, indices, target);
        }
        case DataType::SPARSE_FLOAT_VECTOR: {
            return CopyFieldDataIndices<SparseFloatVecFieldData>(src, indices, target);
        }
        case DataType::INT8_VECTOR: {
            return CopyFieldDataIndices<Int8VecFieldData>(src, indices, target);
        }
        default: {
            return {StatusCode::NOT_SUPPORTED, "Unsupported field type: " + std::to_string(src->Type())};
        }
    }

    return Status::OK();
}

Status
CopyFieldData(const FieldDataPtr& src, uint64_t from, uint64_t to, FieldDataPtr& target) {
    if (src == nullptr) {
        return {StatusCode::INVALID_ARGUMENT, "Source field data is null pointer"};
    }
    if (from >= to || from >= src->Count()) {
        return {StatusCode::INVALID_ARGUMENT, "Invalid range to copy"};
    }
    if (to > src->Count()) {
        to = src->Count();
    }

    switch (src->Type()) {
        case DataType::BOOL: {
            return CopyFieldDataRange<BoolFieldData>(src, from, to, target);
        }
        case DataType::INT8: {
            return CopyFieldDataRange<Int8FieldData>(src, from, to, target);
        }
        case DataType::INT16: {
            return CopyFieldDataRange<Int16FieldData>(src, from, to, target);
        }
        case DataType::INT32: {
            return CopyFieldDataRange<Int32FieldData>(src, from, to, target);
        }
        case DataType::INT64: {
            return CopyFieldDataRange<Int64FieldData>(src, from, to, target);
        }
        case DataType::FLOAT: {
            return CopyFieldDataRange<FloatFieldData>(src, from, to, target);
        }
        case DataType::DOUBLE: {
            return CopyFieldDataRange<DoubleFieldData>(src, from, to, target);
        }
        case DataType::VARCHAR:
        case DataType::GEOMETRY:
        case DataType::TEXT:
        case DataType::TIMESTAMPTZ: {
            return CopyFieldDataRange<VarCharFieldData>(src, from, to, target);
        }
        case DataType::JSON: {
            return CopyFieldDataRange<JSONFieldData>(src, from, to, target);
        }
        case DataType::ARRAY: {
            switch (src->ElementType()) {
                case DataType::BOOL: {
                    return CopyFieldDataRange<ArrayBoolFieldData>(src, from, to, target);
                }
                case DataType::INT8: {
                    return CopyFieldDataRange<ArrayInt8FieldData>(src, from, to, target);
                }
                case DataType::INT16: {
                    return CopyFieldDataRange<ArrayInt16FieldData>(src, from, to, target);
                }
                case DataType::INT32: {
                    return CopyFieldDataRange<ArrayInt32FieldData>(src, from, to, target);
                }
                case DataType::INT64: {
                    return CopyFieldDataRange<ArrayInt64FieldData>(src, from, to, target);
                }
                case DataType::FLOAT: {
                    return CopyFieldDataRange<ArrayFloatFieldData>(src, from, to, target);
                }
                case DataType::DOUBLE: {
                    return CopyFieldDataRange<ArrayDoubleFieldData>(src, from, to, target);
                }
                case DataType::VARCHAR:
                case DataType::GEOMETRY:
                case DataType::TEXT:
                case DataType::TIMESTAMPTZ: {
                    return CopyFieldDataRange<ArrayVarCharFieldData>(src, from, to, target);
                }
                case DataType::STRUCT: {
                    return CopyFieldDataRange<StructFieldData>(src, from, to, target);
                }
                default: {
                    std::string msg = "Unsupported element type: " + std::to_string(src->ElementType());
                    return {StatusCode::NOT_SUPPORTED, msg};
                }
            }
        }
        case DataType::BINARY_VECTOR: {
            return CopyFieldDataRange<BinaryVecFieldData>(src, from, to, target);
        }
        case DataType::FLOAT_VECTOR: {
            return CopyFieldDataRange<FloatVecFieldData>(src, from, to, target);
        }
        case DataType::FLOAT16_VECTOR: {
            return CopyFieldDataRange<Float16VecFieldData>(src, from, to, target);
        }
        case DataType::BFLOAT16_VECTOR: {
            return CopyFieldDataRange<BFloat16VecFieldData>(src, from, to, target);
        }
        case DataType::SPARSE_FLOAT_VECTOR: {
            return CopyFieldDataRange<SparseFloatVecFieldData>(src, from, to, target);
        }
        case DataType::INT8_VECTOR: {
            return CopyFieldDataRange<Int8VecFieldData>(src, from, to, target);
        }
        default: {
            return {StatusCode::NOT_SUPPORTED, "Unsupported field type: " + std::to_string(src->Type())};
        }
    }

    return Status::OK();
}

Status
CopyFieldsData(const std::vector<FieldDataPtr>& src, uint64_t from, uint64_t to, std::vector<FieldDataPtr>& target) {
    target.clear();
    for (const auto& field : src) {
        FieldDataPtr new_field;
        auto status = CopyFieldData(field, from, to, new_field);
        if (!status.IsOk()) {
            return status;
        }
        target.emplace_back(std::move(new_field));
    }
    return Status::OK();
}

Status
ExpandElementRows(const QueryResults& src, const std::string& offset_name, QueryResults& target,
                  std::string* effective_offset_name) {
    if (effective_offset_name != nullptr) {
        *effective_offset_name = offset_name;
    }
    const auto& element_indices = src.ElementIndices();
    if (element_indices.empty()) {
        // not an element-level page: pass the entity rows through unchanged
        target = src;
        return Status::OK();
    }

    // Build the per-element gather indices: each entity row is repeated once per matched element,
    // in the same order the server reported the element_indices, and the element positions are
    // collected into the appended offset column.
    std::vector<uint64_t> expanded_indices;
    std::vector<int64_t> element_offsets;
    for (size_t i = 0; i < element_indices.size(); ++i) {
        for (auto offset : element_indices[i]) {
            expanded_indices.emplace_back(static_cast<uint64_t>(i));
            element_offsets.emplace_back(offset);
        }
    }

    std::vector<FieldDataPtr> fields;
    fields.reserve(src.OutputFields().size() + 1);
    for (const auto& field : src.OutputFields()) {
        FieldDataPtr gathered;
        auto status = CopyFieldDataByIndices(field, expanded_indices, gathered);
        if (!status.IsOk()) {
            return status;
        }
        fields.emplace_back(std::move(gathered));
    }

    // Avoid clashing with a real "offset" column the server may have returned -- either because the
    // user requested such a field or because output fields were unset and the collection schema has
    // one -- by falling back to "_offset", mirroring the C# SDK's schema-aware rename.
    std::string resolved_offset_name = offset_name;
    for (const auto& field : src.OutputFields()) {
        if (field->Name() == offset_name) {
            resolved_offset_name = "_offset";
            break;
        }
    }
    fields.emplace_back(std::make_shared<Int64FieldData>(resolved_offset_name, std::move(element_offsets)));

    if (effective_offset_name != nullptr) {
        *effective_offset_name = resolved_offset_name;
    }
    auto names = src.OutputFieldNames();
    names.insert(resolved_offset_name);
    target = QueryResults(std::move(fields), names);
    return Status::OK();
}

template <typename T>
Status
Append(const FieldDataPtr& src, FieldDataPtr& target) {
    auto src_ptr = std::static_pointer_cast<T>(src);
    auto target_ptr = std::static_pointer_cast<T>(target);
    const auto& src_data = src_ptr->Data();
    auto code = target_ptr->Append(src_data, src_ptr->ValidData());
    if (code != StatusCode::OK) {
        return {code, "Not able to append field validity metadata"};
    }
    return Status::OK();
}

Status
AppendFieldData(const FieldDataPtr& from, FieldDataPtr& to) {
    if (from == nullptr || to == nullptr) {
        return {StatusCode::INVALID_ARGUMENT, "Field data is null pointer"};
    }
    if ((from->Type() != to->Type()) || (from->ElementType() != to->ElementType())) {
        return {StatusCode::INVALID_ARGUMENT, "Not able to append data, type mismatch"};
    }
    switch (from->Type()) {
        case DataType::BOOL: {
            return Append<BoolFieldData>(from, to);
        }
        case DataType::INT8: {
            return Append<Int8FieldData>(from, to);
        }
        case DataType::INT16: {
            return Append<Int16FieldData>(from, to);
        }
        case DataType::INT32: {
            return Append<Int32FieldData>(from, to);
        }
        case DataType::INT64: {
            return Append<Int64FieldData>(from, to);
        }
        case DataType::FLOAT: {
            return Append<FloatFieldData>(from, to);
        }
        case DataType::DOUBLE: {
            return Append<DoubleFieldData>(from, to);
        }
        case DataType::VARCHAR:
        case DataType::GEOMETRY:
        case DataType::TEXT:
        case DataType::TIMESTAMPTZ: {
            return Append<VarCharFieldData>(from, to);
        }
        case DataType::JSON: {
            return Append<JSONFieldData>(from, to);
        }
        case DataType::ARRAY: {
            switch (from->ElementType()) {
                case DataType::BOOL: {
                    return Append<ArrayBoolFieldData>(from, to);
                }
                case DataType::INT8: {
                    return Append<ArrayInt8FieldData>(from, to);
                }
                case DataType::INT16: {
                    return Append<ArrayInt16FieldData>(from, to);
                }
                case DataType::INT32: {
                    return Append<ArrayInt32FieldData>(from, to);
                }
                case DataType::INT64: {
                    return Append<ArrayInt64FieldData>(from, to);
                }
                case DataType::FLOAT: {
                    return Append<ArrayFloatFieldData>(from, to);
                }
                case DataType::DOUBLE: {
                    return Append<ArrayDoubleFieldData>(from, to);
                }
                case DataType::VARCHAR:
                case DataType::GEOMETRY:
                case DataType::TEXT:
                case DataType::TIMESTAMPTZ: {
                    return Append<ArrayVarCharFieldData>(from, to);
                }
                case DataType::STRUCT: {
                    return Append<StructFieldData>(from, to);
                }
                default: {
                    std::string msg = "Unsupported element type: " + std::to_string(from->ElementType());
                    return {StatusCode::NOT_SUPPORTED, msg};
                }
            }
        }
        case DataType::BINARY_VECTOR: {
            return Append<BinaryVecFieldData>(from, to);
        }
        case DataType::FLOAT_VECTOR: {
            return Append<FloatVecFieldData>(from, to);
        }
        case DataType::FLOAT16_VECTOR: {
            return Append<Float16VecFieldData>(from, to);
        }
        case DataType::BFLOAT16_VECTOR: {
            return Append<BFloat16VecFieldData>(from, to);
        }
        case DataType::SPARSE_FLOAT_VECTOR: {
            return Append<SparseFloatVecFieldData>(from, to);
        }
        case DataType::INT8_VECTOR: {
            return Append<Int8VecFieldData>(from, to);
        }
        default: {
            return {StatusCode::NOT_SUPPORTED, "Unsupported field type: " + std::to_string(from->Type())};
        }
    }
    return Status::OK();
}

Status
AppendSearchResult(const SingleResult& from, SingleResult& to) {
    if (to.GetRowCount() == 0) {
        // target is empty, no need to copy, just return the souce
        to = SingleResult(from);
        return Status::OK();
    }

    const auto& from_fields = from.OutputFields();
    for (const auto& from_field : from_fields) {
        auto to_field = to.OutputField(from_field->Name());
        if (to_field == nullptr) {
            // if the target doesn't have this field, skip without error in case if collection schema
            // have been changed during iteration
            continue;
        }
        auto status = AppendFieldData(from_field, to_field);
        if (!status.IsOk()) {
            return status;
        }
    }
    return Status::OK();
}

Status
IsAmbiguousParam(const std::string& key) {
    static std::set<std::string> s_ambiguous = {PARAMS, TOPK, ANNS_FIELD, METRIC_TYPE, CLUSTER_ID};
    if (s_ambiguous.find(key) != s_ambiguous.end()) {
        return Status{StatusCode::INVALID_ARGUMENT,
                      "Ambiguous parameter: not allow to set '" + key + "' in extra params"};
    }
    return Status::OK();
}

//////////////////////////////////////////////////////////////////////////////////////////////////////////////
// explicitly instantiation of template methods to avoid link error
// query
template Status
ConvertQueryRequest<QueryIteratorArguments>(const QueryIteratorArguments&, const std::string&,
                                            proto::milvus::QueryRequest&, const std::string&, const std::string&);

template Status
ConvertQueryRequest<QueryArguments>(const QueryArguments&, const std::string&, proto::milvus::QueryRequest&,
                                    const std::string&, const std::string&);

template Status
ConvertQueryRequest<QueryIteratorRequest>(const QueryIteratorRequest&, const std::string&, proto::milvus::QueryRequest&,
                                          const std::string&, const std::string&);

template Status
ConvertQueryRequest<QueryRequest>(const QueryRequest&, const std::string&, proto::milvus::QueryRequest&,
                                  const std::string&, const std::string&);

// search
template Status
ConvertSearchRequest<SearchIteratorArguments>(const SearchIteratorArguments&, const std::string&,
                                              proto::milvus::SearchRequest&, const std::string&, const std::string&);

template Status
ConvertSearchRequest<SearchArguments>(const SearchArguments&, const std::string&, proto::milvus::SearchRequest&,
                                      const std::string&, const std::string&);

template Status
ConvertSearchRequest<SearchIteratorRequest>(const SearchIteratorRequest&, const std::string&,
                                            proto::milvus::SearchRequest&, const std::string&, const std::string&);

template Status
ConvertSearchRequest<SearchRequest>(const SearchRequest&, const std::string&, proto::milvus::SearchRequest&,
                                    const std::string&, const std::string&);

// hybrid search
template Status
ConvertHybridSearchRequest<HybridSearchArguments>(const HybridSearchArguments&, const std::string&,
                                                  proto::milvus::HybridSearchRequest&, const std::string&,
                                                  const std::string&);

template Status
ConvertHybridSearchRequest<HybridSearchRequest>(const HybridSearchRequest&, const std::string&,
                                                proto::milvus::HybridSearchRequest&, const std::string&,
                                                const std::string&);

// response extra info
template void
FillResponseExtraInfo<SearchResponse>(const proto::common::Status&, SearchResponse&);

template void
FillResponseExtraInfo<QueryResponse>(const proto::common::Status&, QueryResponse&);

template void
FillResponseExtraInfo<DqlResult>(const proto::common::Status&, DqlResult&);

}  // namespace milvus
