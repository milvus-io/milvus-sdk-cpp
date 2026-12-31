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

#include "TypeUtils.h"

#include <cstdint>
#include <limits>
#include <regex>

#include "./Constants.h"
#include "milvus/types/CompactionState.h"
#include "milvus/types/Constants.h"

namespace milvus {

proto::schema::DataType
DataTypeCast(DataType type) {
    switch (type) {
        case DataType::BOOL:
            return proto::schema::DataType::Bool;
        case DataType::INT8:
            return proto::schema::DataType::Int8;
        case DataType::INT16:
            return proto::schema::DataType::Int16;
        case DataType::INT32:
            return proto::schema::DataType::Int32;
        case DataType::INT64:
            return proto::schema::DataType::Int64;
        case DataType::FLOAT:
            return proto::schema::DataType::Float;
        case DataType::DOUBLE:
            return proto::schema::DataType::Double;
        case DataType::VARCHAR:
            return proto::schema::DataType::VarChar;
        case DataType::JSON:
            return proto::schema::DataType::JSON;
        case DataType::ARRAY:
            return proto::schema::DataType::Array;
        case DataType::GEOMETRY:
            return proto::schema::DataType::Geometry;
        case DataType::TEXT:
            return proto::schema::DataType::Text;
        case DataType::TIMESTAMPTZ:
            return proto::schema::DataType::Timestamptz;
        case DataType::BINARY_VECTOR:
            return proto::schema::DataType::BinaryVector;
        case DataType::FLOAT_VECTOR:
            return proto::schema::DataType::FloatVector;
        case DataType::SPARSE_FLOAT_VECTOR:
            return proto::schema::DataType::SparseFloatVector;
        case DataType::FLOAT16_VECTOR:
            return proto::schema::DataType::Float16Vector;
        case DataType::BFLOAT16_VECTOR:
            return proto::schema::DataType::BFloat16Vector;
        case DataType::INT8_VECTOR:
            return proto::schema::DataType::Int8Vector;
        case DataType::STRUCT:
            return proto::schema::DataType::Struct;
        default:
            return proto::schema::DataType::None;
    }
}

DataType
DataTypeCast(proto::schema::DataType type) {
    switch (type) {
        case proto::schema::DataType::Bool:
            return DataType::BOOL;
        case proto::schema::DataType::Int8:
            return DataType::INT8;
        case proto::schema::DataType::Int16:
            return DataType::INT16;
        case proto::schema::DataType::Int32:
            return DataType::INT32;
        case proto::schema::DataType::Int64:
            return DataType::INT64;
        case proto::schema::DataType::Float:
            return DataType::FLOAT;
        case proto::schema::DataType::Double:
            return DataType::DOUBLE;
        case proto::schema::DataType::VarChar:
            return DataType::VARCHAR;
        case proto::schema::DataType::JSON:
            return DataType::JSON;
        case proto::schema::DataType::Array:
            return DataType::ARRAY;
        case proto::schema::DataType::Geometry:
            return DataType::GEOMETRY;
        case proto::schema::DataType::Text:
            return DataType::TEXT;
        case proto::schema::DataType::Timestamptz:
            return DataType::TIMESTAMPTZ;
        case proto::schema::DataType::BinaryVector:
            return DataType::BINARY_VECTOR;
        case proto::schema::DataType::FloatVector:
            return DataType::FLOAT_VECTOR;
        case proto::schema::DataType::SparseFloatVector:
            return DataType::SPARSE_FLOAT_VECTOR;
        case proto::schema::DataType::Float16Vector:
            return DataType::FLOAT16_VECTOR;
        case proto::schema::DataType::BFloat16Vector:
            return DataType::BFLOAT16_VECTOR;
        case proto::schema::DataType::Int8Vector:
            return DataType::INT8_VECTOR;
        case proto::schema::DataType::Struct:
            return DataType::STRUCT;
        default:
            return DataType::UNKNOWN;
    }
}

proto::schema::FunctionType
FunctionTypeCast(FunctionType type) {
    switch (type) {
        case FunctionType::BM25:
            return proto::schema::FunctionType::BM25;
        case FunctionType::TEXTEMBEDDING:
            return proto::schema::FunctionType::TextEmbedding;
        case FunctionType::RERANK:
            return proto::schema::FunctionType::Rerank;
        case FunctionType::MINHASH:
            return proto::schema::FunctionType::MinHash;
        case FunctionType::MOLFINGERPRINT:
            return proto::schema::FunctionType::MolFingerprint;
        default:
            return proto::schema::FunctionType::Unknown;
    }
}

FunctionType
FunctionTypeCast(proto::schema::FunctionType type) {
    switch (type) {
        case proto::schema::FunctionType::BM25:
            return FunctionType::BM25;
        case proto::schema::FunctionType::TextEmbedding:
            return FunctionType::TEXTEMBEDDING;
        case proto::schema::FunctionType::Rerank:
            return FunctionType::RERANK;
        case proto::schema::FunctionType::MinHash:
            return FunctionType::MINHASH;
        case proto::schema::FunctionType::MolFingerprint:
            return FunctionType::MOLFINGERPRINT;
        default:
            return FunctionType::UNKNOWN;
    }
}

proto::schema::FieldPartialUpdateOp::OpType
FieldPartialUpdateOpTypeCast(FieldPartialUpdateOp::OpType type) {
    switch (type) {
        case FieldPartialUpdateOp::OpType::REPLACE:
            return proto::schema::FieldPartialUpdateOp::REPLACE;
        case FieldPartialUpdateOp::OpType::ARRAY_APPEND:
            return proto::schema::FieldPartialUpdateOp::ARRAY_APPEND;
        case FieldPartialUpdateOp::OpType::ARRAY_REMOVE:
            return proto::schema::FieldPartialUpdateOp::ARRAY_REMOVE;
        case FieldPartialUpdateOp::OpType::PATH_REPLACE:
            return proto::schema::FieldPartialUpdateOp::PATH_REPLACE;
        default:
            return static_cast<proto::schema::FieldPartialUpdateOp::OpType>(static_cast<int>(type));
    }
}

proto::milvus::WriteCondition::Op
WriteConditionOpCast(WriteCondition::Op op) {
    switch (op) {
        case WriteCondition::Op::GT:
            return proto::milvus::WriteCondition::GT;
        case WriteCondition::Op::GTE:
            return proto::milvus::WriteCondition::GTE;
        default:
            return static_cast<proto::milvus::WriteCondition::Op>(static_cast<int>(op));
    }
}

proto::milvus::WriteCondition::MissingRowPolicy
WriteConditionMissingRowPolicyCast(WriteCondition::MissingRowPolicy on_missing) {
    switch (on_missing) {
        case WriteCondition::MissingRowPolicy::INSERT_IF_MISSING:
            return proto::milvus::WriteCondition::INSERT_IF_MISSING;
        case WriteCondition::MissingRowPolicy::SKIP_IF_MISSING:
            return proto::milvus::WriteCondition::SKIP_IF_MISSING;
        case WriteCondition::MissingRowPolicy::ERROR_IF_MISSING:
            return proto::milvus::WriteCondition::ERROR_IF_MISSING;
        default:
            return static_cast<proto::milvus::WriteCondition::MissingRowPolicy>(static_cast<int>(on_missing));
    }
}

MetricType
MetricTypeCast(const std::string& type) {
    if (type == "L2") {
        return MetricType::L2;
    }
    if (type == "IP") {
        return MetricType::IP;
    }
    if (type == "COSINE") {
        return MetricType::COSINE;
    }
    if (type == "HAMMING") {
        return MetricType::HAMMING;
    }
    if (type == "JACCARD") {
        return MetricType::JACCARD;
    }
    if (type == "MHJACCARD") {
        return MetricType::MHJACCARD;
    }
    if (type == "BM25") {
        return MetricType::BM25;
    }
    if (type == "MAX_SIM_COSINE") {
        return MetricType::MAX_SIM_COSINE;
    }
    if (type == "MAX_SIM_IP") {
        return MetricType::MAX_SIM_IP;
    }
    if (type == "MAX_SIM_L2") {
        return MetricType::MAX_SIM_L2;
    }
    if (type == "MAX_SIM_JACCARD") {
        return MetricType::MAX_SIM_JACCARD;
    }
    if (type == "MAX_SIM_HAMMING") {
        return MetricType::MAX_SIM_HAMMING;
    }
    return MetricType::DEFAULT;
}

IndexType
IndexTypeCast(const std::string& type) {
    if (type == "FLAT") {
        return IndexType::FLAT;
    }
    if (type == "IVF_FLAT") {
        return IndexType::IVF_FLAT;
    }
    if (type == "IVF_SQ8") {
        return IndexType::IVF_SQ8;
    }
    if (type == "IVF_PQ") {
        return IndexType::IVF_PQ;
    }
    if (type == "HNSW") {
        return IndexType::HNSW;
    }
    if (type == "HNSW_SQ") {
        return IndexType::HNSW_SQ;
    }
    if (type == "HNSW_PQ") {
        return IndexType::HNSW_PQ;
    }
    if (type == "HNSW_PRQ") {
        return IndexType::HNSW_PRQ;
    }
    if (type == "DISKANN") {
        return IndexType::DISKANN;
    }
    if (type == "AUTOINDEX") {
        return IndexType::AUTOINDEX;
    }
    if (type == "SCANN") {
        return IndexType::SCANN;
    }
    if (type == "IVF_RABITQ") {
        return IndexType::IVF_RABITQ;
    }
    if (type == "AISAQ") {
        return IndexType::AISAQ;
    }
    if (type == "GPU_IVF_FLAT") {
        return IndexType::GPU_IVF_FLAT;
    }
    if (type == "GPU_IVF_PQ") {
        return IndexType::GPU_IVF_PQ;
    }
    if (type == "GPU_BRUTE_FORCE") {
        return IndexType::GPU_BRUTE_FORCE;
    }
    if (type == "GPU_CAGRA") {
        return IndexType::GPU_CAGRA;
    }
    if (type == "BIN_FLAT") {
        return IndexType::BIN_FLAT;
    }
    if (type == "BIN_IVF_FLAT") {
        return IndexType::BIN_IVF_FLAT;
    }
    if (type == "MINHASH_LSH") {
        return IndexType::MINHASH_LSH;
    }
    if (type == "Trie") {
        return IndexType::TRIE;
    }
    if (type == "STL_SORT") {
        return IndexType::STL_SORT;
    }
    if (type == "INVERTED") {
        return IndexType::INVERTED;
    }
    if (type == "BITMAP") {
        return IndexType::BITMAP;
    }
    if (type == "NGRAM") {
        return IndexType::NGRAM;
    }
    if (type == "FMINDEX") {
        return IndexType::FMINDEX;
    }
    if (type == "RTREE") {
        return IndexType::RTREE;
    }
    if (type == "SPARSE_INVERTED_INDEX") {
        return IndexType::SPARSE_INVERTED_INDEX;
    }
    if (type == "SPARSE_WAND") {
        return IndexType::SPARSE_WAND;
    }
    return IndexType::INVALID;
}

LoadState
LoadStateCast(proto::common::LoadState state) {
    switch (state) {
        case proto::common::LoadState::LoadStateNotExist:
            return LoadState::LOAD_STATE_NOT_EXIST;
        case proto::common::LoadState::LoadStateNotLoad:
            return LoadState::LOAD_STATE_NOT_LOAD;
        case proto::common::LoadState::LoadStateLoading:
            return LoadState::LOAD_STATE_LOADING;
        case proto::common::LoadState::LoadStateLoaded:
            return LoadState::LOAD_STATE_LOADED;
        default:
            return LoadState::LOAD_STATE_NOT_EXIST;
    }
}

RestoreSnapshotStateCode
RestoreSnapshotStateCast(proto::milvus::RestoreSnapshotState state) {
    switch (state) {
        case proto::milvus::RestoreSnapshotState::RestoreSnapshotPending:
            return RestoreSnapshotStateCode::PENDING;
        case proto::milvus::RestoreSnapshotState::RestoreSnapshotExecuting:
            return RestoreSnapshotStateCode::EXECUTING;
        case proto::milvus::RestoreSnapshotState::RestoreSnapshotCompleted:
            return RestoreSnapshotStateCode::COMPLETED;
        case proto::milvus::RestoreSnapshotState::RestoreSnapshotFailed:
            return RestoreSnapshotStateCode::FAILED;
        default:
            return RestoreSnapshotStateCode::UNKNOWN;
    }
}

RefreshExternalCollectionStateCode
RefreshExternalCollectionStateCast(proto::milvus::RefreshExternalCollectionState state) {
    switch (state) {
        case proto::milvus::RefreshExternalCollectionState::RefreshPending:
            return RefreshExternalCollectionStateCode::PENDING;
        case proto::milvus::RefreshExternalCollectionState::RefreshInProgress:
            return RefreshExternalCollectionStateCode::IN_PROGRESS;
        case proto::milvus::RefreshExternalCollectionState::RefreshCompleted:
            return RefreshExternalCollectionStateCode::COMPLETED;
        case proto::milvus::RefreshExternalCollectionState::RefreshFailed:
            return RefreshExternalCollectionStateCode::FAILED;
        default:
            return RefreshExternalCollectionStateCode::PENDING;
    }
}

RestoreSnapshotJobInfo
ConvertRestoreSnapshotJobInfo(const proto::milvus::RestoreSnapshotInfo& rpc_info) {
    RestoreSnapshotJobInfo info;
    info.SetJobID(rpc_info.job_id());
    info.SetSnapshotName(rpc_info.snapshot_name());
    info.SetDatabaseName(rpc_info.db_name());
    info.SetCollectionName(rpc_info.collection_name());
    info.SetState(RestoreSnapshotStateCast(rpc_info.state()));
    info.SetProgress(rpc_info.progress());
    info.SetReason(rpc_info.reason());
    info.SetStartTime(rpc_info.start_time());
    info.SetTimeCost(rpc_info.time_cost());
    return info;
}

Status
ConvertRefreshExternalCollectionJobInfo(const proto::milvus::RefreshExternalCollectionJobInfo& rpc_info,
                                        RefreshExternalCollectionJobInfo& info) {
    info.SetJobID(rpc_info.job_id());
    info.SetCollectionName(rpc_info.collection_name());
    info.SetState(RefreshExternalCollectionStateCast(rpc_info.state()));
    info.SetProgress(static_cast<int32_t>(rpc_info.progress()));
    info.SetReason(rpc_info.reason());
    info.SetExternalSource(rpc_info.external_source());
    info.SetStartTime(static_cast<uint64_t>(rpc_info.start_time()));
    info.SetEndTime(static_cast<uint64_t>(rpc_info.end_time()));
    if (rpc_info.external_spec().empty()) {
        info.SetExternalSpec(nullptr);
        return Status::OK();
    }
    try {
        info.SetExternalSpec(nlohmann::json::parse(rpc_info.external_spec()));
    } catch (const nlohmann::json::parse_error& e) {
        return {StatusCode::SERVER_FAILED, "Invalid external_spec: " + std::string(e.what())};
    }
    return Status::OK();
}

FileResourceInfo
ConvertFileResourceInfo(const proto::milvus::FileResourceInfo& rpc_info) {
    FileResourceInfo info;
    info.SetName(rpc_info.name());
    info.SetPath(rpc_info.path());
    return info;
}

////////////////////////////////////////////////////////////////////////////////////////
// methods for schema types converting
void
ConvertValueFieldSchema(const proto::schema::ValueField& value_field, DataType type, nlohmann::json& val) {
    switch (type) {
        case DataType::BOOL:
            if (value_field.has_bool_data()) {
                val = value_field.bool_data();
            }
            return;
        case DataType::INT8:
        case DataType::INT16:
        case DataType::INT32:
            if (value_field.has_int_data()) {
                val = value_field.int_data();
            }
            return;
        case DataType::INT64:
            if (value_field.has_long_data()) {
                val = value_field.long_data();
            }
            return;
        case DataType::FLOAT:
            if (value_field.has_float_data()) {
                val = value_field.float_data();
            }
            return;
        case DataType::DOUBLE:
            if (value_field.has_double_data()) {
                val = value_field.double_data();
            }
            return;
        case DataType::VARCHAR:
        case DataType::GEOMETRY:
        case DataType::TEXT:
        case DataType::TIMESTAMPTZ:
            if (value_field.has_string_data()) {
                val = value_field.string_data();
            }
            return;
        case DataType::JSON:
            if (value_field.has_string_data()) {
                val = nlohmann::json::parse(value_field.string_data());
            }
            return;
        default:
            return;
    }
}

void
ConvertFieldSchema(const proto::schema::FieldSchema& proto_schema, FieldSchema& field_schema) {
    field_schema.SetName(proto_schema.name());
    field_schema.SetDescription(proto_schema.description());
    field_schema.SetPrimaryKey(proto_schema.is_primary_key());
    field_schema.SetPartitionKey(proto_schema.is_partition_key());
    field_schema.SetClusteringKey(proto_schema.is_clustering_key());
    field_schema.SetAutoID(proto_schema.autoid());
    DataType type = DataTypeCast(proto_schema.data_type());
    field_schema.SetDataType(type);
    field_schema.SetElementType(DataTypeCast(proto_schema.element_type()));
    field_schema.SetNullable(proto_schema.nullable());
    field_schema.SetElementNullable(proto_schema.element_nullable());

    nlohmann::json default_value;
    ConvertValueFieldSchema(proto_schema.default_value(), type, default_value);
    if (!default_value.is_null()) {
        field_schema.SetDefaultValue(default_value);
    }

    std::map<std::string, std::string> params;
    for (int k = 0; k < proto_schema.type_params_size(); ++k) {
        auto& kv = proto_schema.type_params(k);
        params.emplace(kv.key(), kv.value());
    }
    field_schema.SetTypeParams(std::move(params));
    field_schema.SetExternalField(proto_schema.external_field());
}

std::string
StripStructSubFieldName(const std::string& struct_name, const std::string& field_name) {
    const std::string prefix = struct_name + "[";
    if (field_name.size() > prefix.size() && field_name.compare(0, prefix.size(), prefix) == 0 &&
        field_name.back() == ']') {
        return field_name.substr(prefix.size(), field_name.size() - prefix.size() - 1);
    }
    return field_name;
}

namespace {

// Deserialize a struct sub-field. On the wire every sub-field is an Array (scalar) or
// ArrayOfVector (vector); a nested Array sub-field also carries a recursive type_schema.
void
ConvertStructSubFieldSchema(const proto::schema::FieldSchema& proto_field, const std::string& struct_name,
                            FieldSchema& sub_field, int64_t& struct_max_capacity) {
    sub_field.SetName(StripStructSubFieldName(struct_name, proto_field.name()));
    sub_field.SetDescription(proto_field.description());
    sub_field.SetExternalField(proto_field.external_field());

    DataType element_type = DataTypeCast(proto_field.element_type());
    if (element_type == DataType::ARRAY && proto_field.has_type_schema()) {
        // Nested Array sub-field: the SDK field is ARRAY with leaf type, inner capacity,
        // inner-array nullability and leaf nullability recovered from type_schema.
        const auto& root = proto_field.type_schema();
        if (!root.has_array_element()) {
            sub_field.SetDataType(DataType::UNKNOWN);
            return;
        }
        const auto& inner = root.array_element();
        if (!inner.has_array_element()) {
            sub_field.SetDataType(DataType::UNKNOWN);
            return;
        }
        const auto& leaf = inner.array_element();
        sub_field.SetDataType(DataType::ARRAY);
        sub_field.SetElementType(DataTypeCast(leaf.leaf_type()));
        // wire element_nullable is the inner Array's nullability; leaf.nullable is the leaves'
        sub_field.SetNullable(proto_field.element_nullable());
        sub_field.SetElementNullable(leaf.nullable());
        std::map<std::string, std::string> params;
        for (int k = 0; k < leaf.type_params_size(); ++k) {
            params.emplace(leaf.type_params(k).key(), leaf.type_params(k).value());
        }
        for (int k = 0; k < inner.type_params_size(); ++k) {
            params.emplace(inner.type_params(k).key(), inner.type_params(k).value());
        }
        if (params.find(MAX_CAPACITY) != params.end()) {
            sub_field.SetMaxCapacity(static_cast<uint32_t>(std::strtol(params.at(MAX_CAPACITY).c_str(), nullptr, 10)));
            params.erase(MAX_CAPACITY);
        }
        sub_field.SetTypeParams(std::move(params));
        // the struct's row-level capacity is carried on the type_schema root
        for (int k = 0; k < root.type_params_size(); ++k) {
            if (root.type_params(k).key() == MAX_CAPACITY) {
                struct_max_capacity = std::strtol(root.type_params(k).value().c_str(), nullptr, 10);
                break;
            }
        }
    } else {
        // Plain scalar or vector sub-field.
        sub_field.SetDataType(element_type);
        sub_field.SetNullable(proto_field.element_nullable());
        std::map<std::string, std::string> params;
        for (int k = 0; k < proto_field.type_params_size(); ++k) {
            auto& kv = proto_field.type_params(k);
            if (kv.key() == MAX_CAPACITY) {
                struct_max_capacity = std::strtol(kv.value().c_str(), nullptr, 10);
                continue;
            }
            params.emplace(kv.key(), kv.value());
        }
        sub_field.SetTypeParams(std::move(params));
    }
}

}  // namespace

Status
ValidateStructSubFieldSchema(const FieldSchema& sub_field) {
    if (sub_field.IsElementNullable() && sub_field.FieldDataType() != DataType::ARRAY) {
        return {StatusCode::INVALID_ARGUMENT, "element_nullable requires an Array sub-field: " + sub_field.Name()};
    }
    // Sparse vectors are not supported as struct sub-fields (pymilvus rejects them at
    // encode time, and the SDK cannot decode them), so reject at schema validation to avoid
    // creating a collection whose struct field cannot be read back.
    if (sub_field.FieldDataType() == DataType::SPARSE_FLOAT_VECTOR) {
        return {StatusCode::INVALID_ARGUMENT, "Struct sub field does not support sparse vector: " + sub_field.Name()};
    }
    if (sub_field.FieldDataType() == DataType::ARRAY) {
        if (sub_field.MaxCapacity() <= 0) {
            return {StatusCode::INVALID_ARGUMENT, "Struct Array sub field requires max_capacity: " + sub_field.Name()};
        }
        switch (sub_field.ElementType()) {
            case DataType::BOOL:
            case DataType::INT8:
            case DataType::INT16:
            case DataType::INT32:
            case DataType::INT64:
            case DataType::FLOAT:
            case DataType::DOUBLE:
            case DataType::VARCHAR:
                break;
            default:
                return {StatusCode::INVALID_ARGUMENT,
                        "Struct Array sub field requires a scalar element type: " + sub_field.Name()};
        }
    }
    return Status::OK();
}

void
ConvertStructFieldSchema(const proto::schema::StructArrayFieldSchema& proto_schema, StructFieldSchema& field_schema) {
    field_schema.SetName(proto_schema.name());
    field_schema.SetDescription(proto_schema.description());
    field_schema.SetNullable(proto_schema.nullable());
    field_schema.SetExternalField(proto_schema.external_field());

    std::map<std::string, std::string> params;
    for (int k = 0; k < proto_schema.type_params_size(); ++k) {
        auto& kv = proto_schema.type_params(k);
        params.emplace(kv.key(), kv.value());
    }
    field_schema.SetTypeParams(std::move(params));

    int64_t struct_max_capacity = 0;
    for (auto i = 0; i < proto_schema.fields_size(); i++) {
        const auto& proto_field = proto_schema.fields(i);

        FieldSchema sub_field;
        ConvertStructSubFieldSchema(proto_field, proto_schema.name(), sub_field, struct_max_capacity);
        field_schema.AddField(sub_field);
    }
    if (struct_max_capacity > 0) {
        field_schema.SetMaxCapacity(struct_max_capacity);
    }
}

void
ConvertFunctionSchema(const proto::schema::FunctionSchema& proto_function, FunctionPtr& function_schema) {
    function_schema = std::make_shared<Function>();
    function_schema->SetName(proto_function.name());
    function_schema->SetDescription(proto_function.description());
    function_schema->SetFunctionType(FunctionTypeCast(proto_function.type()));

    for (const auto& name : proto_function.input_field_names()) {
        function_schema->AddInputFieldName(name);
    }
    for (const auto& name : proto_function.output_field_names()) {
        function_schema->AddOutputFieldName(name);
    }

    for (const auto& kv : proto_function.params()) {
        function_schema->AddParam(kv.key(), kv.value());
    }
}

Status
ConvertCollectionSchema(const proto::schema::CollectionSchema& proto_schema, CollectionSchema& schema) {
    schema.SetName(proto_schema.name());
    schema.SetDescription(proto_schema.description());
    schema.SetEnableDynamicField(proto_schema.enable_dynamic_field());
    schema.SetExternalSource(proto_schema.external_source());
    if (proto_schema.external_spec().empty()) {
        schema.SetExternalSpec(nullptr);
    } else {
        try {
            schema.SetExternalSpec(nlohmann::json::parse(proto_schema.external_spec()));
        } catch (const nlohmann::json::parse_error& e) {
            return {StatusCode::SERVER_FAILED, "Invalid external_spec in collection schema: " + std::string(e.what())};
        }
    }

    for (int i = 0; i < proto_schema.fields_size(); ++i) {
        auto& proto_field = proto_schema.fields(i);
        FieldSchema field_schema;
        ConvertFieldSchema(proto_field, field_schema);
        schema.AddField(std::move(field_schema));
    }

    for (int i = 0; i < proto_schema.struct_array_fields_size(); ++i) {
        auto& proto_field = proto_schema.struct_array_fields(i);
        StructFieldSchema field_schema;
        ConvertStructFieldSchema(proto_field, field_schema);
        schema.AddStructField(std::move(field_schema));
    }

    for (int i = 0; i < proto_schema.functions_size(); ++i) {
        auto& proto_function = proto_schema.functions(i);
        FunctionPtr function_schema;
        ConvertFunctionSchema(proto_function, function_schema);
        schema.AddFunction(function_schema);
    }
    return Status::OK();
}

Status
ConvertDescribeCollectionResponse(const proto::milvus::DescribeCollectionResponse& rpc_response,
                                  CollectionDesc& collection_desc) {
    const auto& status = rpc_response.status();
    auto legacy_code = status.error_code();
    if (status.code() != 0 || legacy_code != proto::common::ErrorCode::Success) {
        return {StatusCode::SERVER_FAILED, status.reason(), 0, status.code(), legacy_code};
    }

    CollectionSchema schema;
    auto convert_status = ConvertCollectionSchema(rpc_response.schema(), schema);
    if (!convert_status.IsOk()) {
        return convert_status;
    }
    schema.SetShardsNum(rpc_response.shards_num());

    collection_desc.SetSchema(std::move(schema));
    collection_desc.SetID(rpc_response.collectionid());
    collection_desc.SetCreatedTime(rpc_response.created_timestamp());
    collection_desc.SetUpdateTime(rpc_response.update_timestamp());
    collection_desc.SetConsistencyLevel(ConsistencyLevelCast(rpc_response.consistency_level()));
    collection_desc.SetNumPartitions(rpc_response.num_partitions());

    std::vector<std::string> aliases;
    aliases.reserve(rpc_response.aliases_size());
    aliases.insert(aliases.end(), rpc_response.aliases().begin(), rpc_response.aliases().end());
    collection_desc.SetAlias(std::move(aliases));

    std::unordered_map<std::string, std::string> properties;
    for (int i = 0; i < rpc_response.properties_size(); i++) {
        const auto& prop = rpc_response.properties(i);
        properties[prop.key()] = prop.value();
    }
    collection_desc.SetProperties(std::move(properties));
    collection_desc.SetExternalSource(rpc_response.schema().external_source());
    collection_desc.SetExternalSpec(collection_desc.Schema().ExternalSpec());

    return Status::OK();
}

Status
CheckDefaultValue(const FieldSchema& schema) {
    const nlohmann::json& val = schema.DefaultValue();
    if (val.is_null()) {
        // default value is not set, return ok
        return Status::OK();
    }

    DataType type = schema.FieldDataType();
    switch (type) {
        case DataType::BOOL:
            if (!val.is_boolean()) {
                return {StatusCode::INVALID_ARGUMENT, "Field type is BOOL but default value is not boolean"};
            }
            break;
        case DataType::INT8:
        case DataType::INT16:
        case DataType::INT32:
        case DataType::INT64:
            // TODO: check ranges?
            if (!val.is_number_integer() && !val.is_number_unsigned()) {
                return {StatusCode::INVALID_ARGUMENT, "Field type is INT but default value is not integer"};
            }
            break;
        case DataType::FLOAT:
        case DataType::DOUBLE:
            if (!val.is_number()) {
                return {StatusCode::INVALID_ARGUMENT, "Field type is FLOAT/DOUBLE but default value is not number"};
            }
            break;
        case DataType::VARCHAR:
        case DataType::GEOMETRY:
        case DataType::TEXT:
        case DataType::TIMESTAMPTZ:
            if (!val.is_string()) {
                return {StatusCode::INVALID_ARGUMENT,
                        "Field type is " + std::to_string(type) + " but default value is not string"};
            }
            break;
        case DataType::JSON:
            return Status::OK();
        default:
            return {StatusCode::INVALID_ARGUMENT, "Not allow to set default value for " + std::to_string(type)};
    }

    return Status::OK();
}

void
ConvertValueFieldSchema(const nlohmann::json& val, DataType type, proto::schema::ValueField& value_field) {
    // we suppose the val has been verified by CheckDefaultValue
    if (val.is_null()) {
        return;
    }
    switch (type) {
        case DataType::BOOL:
            value_field.set_bool_data(val.get<bool>());
            return;
        case DataType::INT8:
        case DataType::INT16:
        case DataType::INT32:
            value_field.set_int_data(val.get<int32_t>());
            return;
        case DataType::INT64:
            value_field.set_long_data(val.get<int64_t>());
            return;
        case DataType::FLOAT:
            value_field.set_float_data(val.get<float>());
            return;
        case DataType::DOUBLE:
            value_field.set_double_data(val.get<double>());
            return;
        case DataType::VARCHAR:
        case DataType::GEOMETRY:
        case DataType::TEXT:
        case DataType::TIMESTAMPTZ:
            value_field.set_string_data(val.get<std::string>());
            return;
        case DataType::JSON:
            value_field.set_string_data(val.dump());
            return;
        default:
            return;
    }
}

void
ConvertFieldSchema(const FieldSchema& schema, proto::schema::FieldSchema& proto_schema) {
    proto_schema.set_name(schema.Name());
    proto_schema.set_description(schema.Description());
    proto_schema.set_is_primary_key(schema.IsPrimaryKey());
    proto_schema.set_is_partition_key(schema.IsPartitionKey());
    proto_schema.set_is_clustering_key(schema.IsClusteringKey());
    proto_schema.set_autoid(schema.AutoID());
    proto_schema.set_data_type(DataTypeCast(schema.FieldDataType()));
    proto_schema.set_nullable(schema.IsNullable());
    proto_schema.set_element_nullable(schema.IsElementNullable());

    if (!schema.DefaultValue().is_null()) {
        ConvertValueFieldSchema(schema.DefaultValue(), schema.FieldDataType(), *proto_schema.mutable_default_value());
    }

    if (schema.FieldDataType() == DataType::ARRAY) {
        proto_schema.set_element_type(DataTypeCast(schema.ElementType()));
    }

    for (auto& kv : schema.TypeParams()) {
        auto pair = proto_schema.add_type_params();
        pair->set_key(kv.first);
        pair->set_value(kv.second);
    }
    proto_schema.set_external_field(schema.ExternalField());
}

namespace {

// Serialize one struct sub-field. On the wire every sub-field is an Array (scalar) or
// ArrayOfVector (vector); a nested Array sub-field also carries a recursive type_schema.
// row_nullable is the parent struct's row nullability and max_capacity its element cap.
void
ConvertStructSubFieldSchema(const FieldSchema& field, bool row_nullable, int64_t max_capacity,
                            proto::schema::FieldSchema& proto_field) {
    proto_field.set_name(field.Name());
    proto_field.set_description(field.Description());
    proto_field.set_nullable(row_nullable);
    proto_field.set_element_type(DataTypeCast(field.FieldDataType()));
    proto_field.set_external_field(field.ExternalField());

    std::map<std::string, std::string> params = field.TypeParams();
    proto_field.set_data_type(IsVectorType(field.FieldDataType()) ? proto::schema::DataType::ArrayOfVector
                                                                  : proto::schema::DataType::Array);

    if (field.FieldDataType() == DataType::ARRAY) {
        // Nested Array sub-field: leaf describes the inner value, inner the array itself.
        // Wire element_nullable is the inner Array's nullability; the leaves use type_schema.
        proto_field.set_element_nullable(field.IsNullable());
        auto it_capacity = params.find(MAX_CAPACITY);
        if (it_capacity == params.end()) {
            return;  // the SDK validation rejects a nested Array sub-field without max_capacity
        }
        auto inner_capacity = std::strtol(it_capacity->second.c_str(), nullptr, 10);
        params.erase(it_capacity);

        proto::schema::TypeSchema leaf;
        leaf.set_leaf_type(DataTypeCast(field.ElementType()));
        leaf.set_nullable(field.IsElementNullable());
        auto it_max_length = params.find(MAX_LENGTH);
        if (it_max_length != params.end()) {
            auto kv = leaf.add_type_params();
            kv->set_key(it_max_length->first);
            kv->set_value(it_max_length->second);
            params.erase(it_max_length);
        }

        proto::schema::TypeSchema inner;
        inner.set_nullable(field.IsNullable());
        *inner.mutable_array_element() = std::move(leaf);
        auto kv = inner.add_type_params();
        kv->set_key(MAX_CAPACITY);
        kv->set_value(std::to_string(inner_capacity));

        auto* root = proto_field.mutable_type_schema();
        root->set_nullable(row_nullable);
        *root->mutable_array_element() = std::move(inner);
        if (max_capacity > 0) {
            auto kv2 = root->add_type_params();
            kv2->set_key(MAX_CAPACITY);
            kv2->set_value(std::to_string(max_capacity));
        }
    } else {
        // Plain scalar/vector sub-field: wire element_nullable is the element nullability.
        // The public create/add paths reject element_nullable on a non-Array sub-field, so
        // this is effectively IsNullable(); the OR with IsElementNullable() is a defensive
        // fallback for directly constructed schemas, keeping the encoder consistent with the
        // DML gate.
        proto_field.set_element_nullable(field.IsNullable() || field.IsElementNullable());
    }

    if (max_capacity > 0) {
        params[MAX_CAPACITY] = std::to_string(max_capacity);
    }
    for (const auto& pair : params) {
        auto kv = proto_field.add_type_params();
        kv->set_key(pair.first);
        kv->set_value(pair.second);
    }
}

}  // namespace

void
ConvertStructFieldSchema(const StructFieldSchema& schema, proto::schema::StructArrayFieldSchema& proto_schema) {
    proto_schema.set_name(schema.Name());
    proto_schema.set_description(schema.Description());
    proto_schema.set_nullable(schema.IsNullable());
    proto_schema.set_external_field(schema.ExternalField());

    for (const auto& pair : schema.TypeParams()) {
        auto kv = proto_schema.add_type_params();
        kv->set_key(pair.first);
        kv->set_value(pair.second);
    }

    for (auto& field : schema.Fields()) {
        auto proto_field = proto_schema.add_fields();
        ConvertStructSubFieldSchema(field, schema.IsNullable(), schema.MaxCapacity(), *proto_field);
    }
}

bool
IsStructSubFieldPath(const std::string& field_name) {
    // matches "struct[subfield]" with no nesting
    static const std::regex kSubFieldRegex(R"(^[A-Za-z_][A-Za-z_0-9]*\[[A-Za-z_][A-Za-z_0-9]*\]$)");
    return std::regex_match(field_name, kSubFieldRegex);
}

void
ConvertAddStructSubFieldSchema(const FieldSchema& field, proto::schema::FieldSchema& proto_field) {
    ConvertStructSubFieldSchema(field, false, 0, proto_field);
}

void
ConvertFunctionSchema(const FunctionPtr& function_schema, proto::schema::FunctionSchema& proto_function) {
    if (function_schema == nullptr) {
        return;
    }
    proto_function.set_name(function_schema->Name());
    proto_function.set_description(function_schema->Description());
    proto_function.set_type(FunctionTypeCast(function_schema->GetFunctionType()));

    for (const auto& input_field : function_schema->InputFieldNames()) {
        proto_function.add_input_field_names(input_field);
    }
    for (const auto& output_field : function_schema->OutputFieldNames()) {
        proto_function.add_output_field_names(output_field);
    }

    for (const auto& pair : function_schema->Params()) {
        auto kv = proto_function.add_params();
        kv->set_key(pair.first);
        kv->set_value(pair.second);
    }
}

void
ConvertFunctionScore(const FunctionScorePtr& function_score, proto::schema::FunctionScore& proto_score) {
    if (function_score == nullptr) {
        return;
    }

    const auto& functions = function_score->Functions();
    for (const auto& function : functions) {
        auto proto_function = proto_score.add_functions();
        ConvertFunctionSchema(function, *proto_function);
    }

    const auto& params = function_score->Params();
    for (const auto& param : params) {
        auto kv = proto_score.add_params();
        kv->set_key(param.first);
        kv->set_value(param.second.dump());
    }
}

namespace {

Status
ConvertFunctionParamValue(const nlohmann::json& value, proto::schema::FunctionParamValue& proto_value) {
    if (value.is_null()) {
        return {StatusCode::INVALID_ARGUMENT, "Function chain parameters do not support null"};
    }
    if (value.is_boolean()) {
        proto_value.set_bool_value(value.get<bool>());
    } else if (value.is_number_unsigned()) {
        auto unsigned_value = value.get<uint64_t>();
        if (unsigned_value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return {StatusCode::INVALID_ARGUMENT, "Function chain unsigned parameter exceeds int64 range"};
        }
        proto_value.set_int64_value(static_cast<int64_t>(unsigned_value));
    } else if (value.is_number_integer()) {
        proto_value.set_int64_value(value.get<int64_t>());
    } else if (value.is_number_float()) {
        proto_value.set_double_value(value.get<double>());
    } else if (value.is_string()) {
        proto_value.set_string_value(value.get<std::string>());
    } else if (value.is_array()) {
        auto array_value = proto_value.mutable_array_value();
        for (const auto& item : value) {
            auto status = ConvertFunctionParamValue(item, *array_value->add_values());
            if (!status.IsOk()) {
                return status;
            }
        }
    } else if (value.is_object()) {
        auto object_value = proto_value.mutable_object_value();
        for (auto it = value.begin(); it != value.end(); ++it) {
            auto status = ConvertFunctionParamValue(it.value(), (*object_value->mutable_fields())[it.key()]);
            if (!status.IsOk()) {
                return status;
            }
        }
    } else {
        return {StatusCode::INVALID_ARGUMENT, "Unsupported function chain parameter type"};
    }
    return Status::OK();
}

}  // namespace

Status
ConvertFunctionChain(const FunctionChain& function_chain, proto::schema::FunctionChain& proto_chain) {
    proto_chain.set_name(function_chain.Name());
    proto_chain.set_stage(static_cast<proto::schema::FunctionChainStage>(static_cast<int>(function_chain.Stage())));

    for (const auto& output : function_chain.OutputColumns()) {
        proto_chain.add_output_columns(output);
    }

    for (const auto& op : function_chain.Ops()) {
        auto proto_op = proto_chain.add_ops();
        proto_op->set_op(op.Op());

        for (const auto& input : op.Inputs()) {
            proto_op->add_inputs(input);
        }
        for (const auto& output : op.Outputs()) {
            proto_op->add_outputs(output);
        }
        for (const auto& param : op.Params()) {
            auto status = ConvertFunctionParamValue(param.second, (*proto_op->mutable_params())[param.first]);
            if (!status.IsOk()) {
                return status;
            }
        }

        if (op.HasExpr()) {
            const auto& expr = op.Expr();
            auto proto_expr = proto_op->mutable_expr();
            proto_expr->set_name(expr.Name());
            for (const auto& arg : expr.Args()) {
                auto proto_arg = proto_expr->add_args();
                if (arg.IsColumn()) {
                    proto_arg->mutable_column()->set_name(arg.ColumnName());
                } else {
                    auto status = ConvertFunctionParamValue(arg.Literal(), *proto_arg->mutable_literal());
                    if (!status.IsOk()) {
                        return status;
                    }
                }
            }
            for (const auto& param : expr.Params()) {
                auto status = ConvertFunctionParamValue(param.second, (*proto_expr->mutable_params())[param.first]);
                if (!status.IsOk()) {
                    return status;
                }
            }
        }
    }
    return Status::OK();
}

void
ConvertCollectionSchema(const CollectionSchema& schema, proto::schema::CollectionSchema& proto_schema) {
    proto_schema.set_name(schema.Name());
    proto_schema.set_description(schema.Description());
    proto_schema.set_enable_dynamic_field(schema.EnableDynamicField());
    proto_schema.set_external_source(schema.ExternalSource());
    proto_schema.set_external_spec(schema.ExternalSpec().is_null() ? "" : schema.ExternalSpec().dump());

    for (const auto& field : schema.Fields()) {
        auto proto_field = proto_schema.add_fields();
        ConvertFieldSchema(field, *proto_field);
    }

    for (const auto& field : schema.StructFields()) {
        auto proto_field = proto_schema.add_struct_array_fields();
        ConvertStructFieldSchema(field, *proto_field);
    }

    for (const auto& function : schema.Functions()) {
        auto proto_function = proto_schema.add_functions();
        ConvertFunctionSchema(function, *proto_function);
    }
}

SegmentState
SegmentStateCast(proto::common::SegmentState state) {
    switch (state) {
        case proto::common::SegmentState::Dropped:
            return SegmentState::DROPPED;
        case proto::common::SegmentState::Flushed:
            return SegmentState::FLUSHED;
        case proto::common::SegmentState::Flushing:
            return SegmentState::FLUSHING;
        case proto::common::SegmentState::Growing:
            return SegmentState::GROWING;
        case proto::common::SegmentState::NotExist:
            return SegmentState::NOT_EXIST;
        case proto::common::SegmentState::Sealed:
            return SegmentState::SEALED;
        default:
            return SegmentState::UNKNOWN;
    }
}

proto::common::SegmentState
SegmentStateCast(SegmentState state) {
    switch (state) {
        case SegmentState::DROPPED:
            return proto::common::SegmentState::Dropped;
        case SegmentState::FLUSHED:
            return proto::common::SegmentState::Flushed;
        case SegmentState::FLUSHING:
            return proto::common::SegmentState::Flushing;
        case SegmentState::GROWING:
            return proto::common::SegmentState::Growing;
        case SegmentState::NOT_EXIST:
            return proto::common::SegmentState::NotExist;
        case SegmentState::SEALED:
            return proto::common::SegmentState::Sealed;
        default:
            return proto::common::SegmentState::SegmentStateNone;
    }
}

SegmentLevel
SegmentLevelCast(proto::common::SegmentLevel level) {
    switch (level) {
        case proto::common::SegmentLevel::Legacy:
            return SegmentLevel::LEGACY;
        case proto::common::SegmentLevel::L0:
            return SegmentLevel::L0;
        case proto::common::SegmentLevel::L1:
            return SegmentLevel::L1;
        case proto::common::SegmentLevel::L2:
            return SegmentLevel::L2;
        default:
            return SegmentLevel::UNKNOWN;
    }
}

proto::common::SegmentLevel
SegmentLevelCast(SegmentLevel level) {
    switch (level) {
        case SegmentLevel::LEGACY:
            return proto::common::SegmentLevel::Legacy;
        case SegmentLevel::L0:
            return proto::common::SegmentLevel::L0;
        case SegmentLevel::L1:
            return proto::common::SegmentLevel::L1;
        case SegmentLevel::L2:
            return proto::common::SegmentLevel::L2;
        default:
            return static_cast<proto::common::SegmentLevel>(-1);
    }
}

IndexStateCode
IndexStateCast(proto::common::IndexState state) {
    switch (state) {
        case proto::common::IndexState::IndexStateNone:
            return IndexStateCode::NONE;
        case proto::common::IndexState::Unissued:
            return IndexStateCode::UNISSUED;
        case proto::common::IndexState::InProgress:
            return IndexStateCode::IN_PROGRESS;
        case proto::common::IndexState::Finished:
            return IndexStateCode::FINISHED;
        default:
            return IndexStateCode::FAILED;
    }
}

bool
IsVectorType(DataType type) {
    return (DataType::BINARY_VECTOR == type || DataType::FLOAT_VECTOR == type ||
            DataType::SPARSE_FLOAT_VECTOR == type || DataType::FLOAT16_VECTOR == type ||
            DataType::BFLOAT16_VECTOR == type || DataType::INT8_VECTOR == type);
}

std::string
Base64Encode(const std::string& val) {
    const char* base64_chars = {
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "abcdefghijklmnopqrstuvwxyz"
        "0123456789"
        "+/"};

    auto len = val.size();
    auto len_encoded = (len + 2) / 3 * 4;
    std::string ret;
    ret.reserve(len_encoded);

    size_t pos = 0;

    while (pos < len) {
        ret.push_back(base64_chars[(val[pos + 0] & 0xfc) >> 2]);

        if (pos + 1 < len) {
            ret.push_back(base64_chars[((val[pos + 0] & 0x03) << 4) + ((val[pos + 1] & 0xf0) >> 4)]);

            if (pos + 2 < len) {
                ret.push_back(base64_chars[((val[pos + 1] & 0x0f) << 2) + ((val[pos + 2] & 0xc0) >> 6)]);
                ret.push_back(base64_chars[val[pos + 2] & 0x3f]);
            } else {
                ret.push_back(base64_chars[(val[pos + 1] & 0x0f) << 2]);
                ret.push_back('=');
            }
        } else {
            ret.push_back(base64_chars[(val[pos + 0] & 0x03) << 4]);
            ret.push_back('=');
            ret.push_back('=');
        }

        pos += 3;
    }

    return ret;
}

proto::common::ConsistencyLevel
ConsistencyLevelCast(const ConsistencyLevel& level) {
    switch (level) {
        case ConsistencyLevel::STRONG:
            return proto::common::ConsistencyLevel::Strong;
        case ConsistencyLevel::SESSION:
            return proto::common::ConsistencyLevel::Session;
        case ConsistencyLevel::EVENTUALLY:
            return proto::common::ConsistencyLevel::Eventually;
        default:
            return proto::common::ConsistencyLevel::Bounded;
    }
}

ConsistencyLevel
ConsistencyLevelCast(const proto::common::ConsistencyLevel& level) {
    switch (level) {
        case proto::common::ConsistencyLevel::Strong:
            return ConsistencyLevel::STRONG;
        case proto::common::ConsistencyLevel::Session:
            return ConsistencyLevel::SESSION;
        case proto::common::ConsistencyLevel::Eventually:
            return ConsistencyLevel::EVENTUALLY;
        default:
            return ConsistencyLevel::BOUNDED;
    }
}

void
ConvertResourceGroupConfig(const ResourceGroupConfig& config, proto::rg::ResourceGroupConfig* rpc_config) {
    rpc_config->mutable_requests()->set_node_num(static_cast<int32_t>(config.Requests()));
    rpc_config->mutable_limits()->set_node_num(static_cast<int32_t>(config.Limits()));

    for (const auto& name : config.TransferFromGroups()) {
        proto::rg::ResourceGroupTransfer transfer;
        transfer.set_resource_group(name);
        rpc_config->mutable_transfer_from()->Add(std::move(transfer));
    }
    for (const auto& name : config.TransferToGroups()) {
        proto::rg::ResourceGroupTransfer transfer;
        transfer.set_resource_group(name);
        rpc_config->mutable_transfer_to()->Add(std::move(transfer));
    }
    for (const auto& pair : config.NodeFilters()) {
        auto kv = rpc_config->mutable_node_filter()->add_node_labels();
        kv->set_key(pair.first);
        kv->set_value(pair.second);
    }
}

void
ConvertResourceGroupConfig(const proto::rg::ResourceGroupConfig& rpc_config, ResourceGroupConfig& config) {
    config.SetRequests(static_cast<uint32_t>(rpc_config.requests().node_num()));
    config.SetLimits(static_cast<uint32_t>(rpc_config.limits().node_num()));

    for (const auto& transfer : rpc_config.transfer_from()) {
        config.AddTransferFromGroup(transfer.resource_group());
    }
    for (const auto& transfer : rpc_config.transfer_to()) {
        config.AddTransferToGroup(transfer.resource_group());
    }
    for (const auto& kv : rpc_config.node_filter().node_labels()) {
        config.AddNodeFilter(kv.key(), kv.value());
    }
}

void
ConvertReplicateConfiguration(const ReplicateConfiguration& configuration,
                              proto::common::ReplicateConfiguration* rpc_config) {
    rpc_config->Clear();
    rpc_config->mutable_clusters()->Reserve(configuration.Clusters().size());
    rpc_config->mutable_cross_cluster_topology()->Reserve(configuration.CrossClusterTopologies().size());

    for (const auto& cluster : configuration.Clusters()) {
        auto rpc_cluster = rpc_config->add_clusters();
        rpc_cluster->set_cluster_id(cluster.ClusterID());
        auto connection_param = rpc_cluster->mutable_connection_param();
        connection_param->set_uri(cluster.Uri());
        connection_param->set_token(cluster.Token());
        rpc_cluster->mutable_pchannels()->Reserve(cluster.PChannels().size());
        for (const auto& pchannel : cluster.PChannels()) {
            rpc_cluster->add_pchannels(pchannel);
        }
    }

    for (const auto& topology : configuration.CrossClusterTopologies()) {
        auto rpc_topology = rpc_config->add_cross_cluster_topology();
        rpc_topology->set_source_cluster_id(topology.SourceClusterID());
        rpc_topology->set_target_cluster_id(topology.TargetClusterID());
    }
}

void
ConvertReplicateConfiguration(const proto::common::ReplicateConfiguration& rpc_config,
                              ReplicateConfiguration& configuration) {
    std::vector<MilvusCluster> clusters;
    clusters.reserve(rpc_config.clusters_size());
    for (const auto& rpc_cluster : rpc_config.clusters()) {
        MilvusCluster cluster;
        cluster.SetClusterID(rpc_cluster.cluster_id());
        cluster.SetUri(rpc_cluster.connection_param().uri());
        cluster.SetToken(rpc_cluster.connection_param().token());
        std::vector<std::string> pchannels;
        pchannels.reserve(rpc_cluster.pchannels_size());
        for (const auto& pchannel : rpc_cluster.pchannels()) {
            pchannels.push_back(pchannel);
        }
        cluster.SetPChannels(std::move(pchannels));
        clusters.emplace_back(std::move(cluster));
    }
    configuration.SetClusters(std::move(clusters));

    std::vector<CrossClusterTopology> topologies;
    topologies.reserve(rpc_config.cross_cluster_topology_size());
    for (const auto& rpc_topology : rpc_config.cross_cluster_topology()) {
        CrossClusterTopology topology;
        topology.SetSourceClusterID(rpc_topology.source_cluster_id());
        topology.SetTargetClusterID(rpc_topology.target_cluster_id());
        topologies.emplace_back(std::move(topology));
    }
    configuration.SetCrossClusterTopologies(std::move(topologies));
}

void
ConvertReplicateCheckpoint(const proto::common::ReplicateCheckpoint& rpc_checkpoint, ReplicateCheckpoint& checkpoint) {
    checkpoint.SetClusterID(rpc_checkpoint.cluster_id());
    checkpoint.SetPChannel(rpc_checkpoint.pchannel());
    checkpoint.SetTimeTick(rpc_checkpoint.time_tick());

    ReplicateMessageID message_id;
    if (rpc_checkpoint.has_message_id()) {
        message_id.SetID(rpc_checkpoint.message_id().id());
        message_id.SetWalName(proto::common::WALName_Name(rpc_checkpoint.message_id().wal_name()));
    }
    checkpoint.SetMessageID(std::move(message_id));
}

void
ConvertImmutableMessage(const proto::common::ImmutableMessage& rpc_message, DumpedMessage& message) {
    ReplicateMessageID message_id;
    if (rpc_message.has_id()) {
        message_id.SetID(rpc_message.id().id());
        message_id.SetWalName(proto::common::WALName_Name(rpc_message.id().wal_name()));
    }
    message.SetMessageID(std::move(message_id));
    message.SetPayload(rpc_message.payload());

    std::unordered_map<std::string, std::string> properties;
    for (const auto& pair : rpc_message.properties()) {
        properties.emplace(pair.first, pair.second);
    }
    message.SetProperties(std::move(properties));
}

bool
IsValidTemplate(const nlohmann::json& filter_template) {
    // is_binary() covers a client pre-built filter blob (see BloomFilterBuilder and
    // RoaringBitmapBuilder). It has to be accepted here and not only in ConvertFilterTemplates:
    // AddFilterTemplate validates through this before it ever stores the value, so rejecting
    // binary here drops the blob at the setter and the conversion never sees it.
    return filter_template.is_boolean() || filter_template.is_number() || filter_template.is_string() ||
           filter_template.is_binary();
}

}  // namespace milvus

namespace std {
std::string
to_string(milvus::MetricType metric_type) {
    switch (metric_type) {
        case milvus::MetricType::L2:
            return "L2";
        case milvus::MetricType::IP:
            return "IP";
        case milvus::MetricType::COSINE:
            return "COSINE";
        case milvus::MetricType::HAMMING:
            return "HAMMING";
        case milvus::MetricType::JACCARD:
            return "JACCARD";
        case milvus::MetricType::MHJACCARD:
            return "MHJACCARD";
        case milvus::MetricType::BM25:
            return "BM25";
        case milvus::MetricType::MAX_SIM_COSINE:
            return "MAX_SIM_COSINE";
        case milvus::MetricType::MAX_SIM_IP:
            return "MAX_SIM_IP";
        case milvus::MetricType::MAX_SIM_L2:
            return "MAX_SIM_L2";
        case milvus::MetricType::MAX_SIM_JACCARD:
            return "MAX_SIM_JACCARD";
        case milvus::MetricType::MAX_SIM_HAMMING:
            return "MAX_SIM_HAMMING";
        default:
            return "DEFAULT";
    }
}
std::string
to_string(milvus::IndexType index_type) {
    switch (index_type) {
        case milvus::IndexType::FLAT:
            return "FLAT";
        case milvus::IndexType::IVF_FLAT:
            return "IVF_FLAT";
        case milvus::IndexType::IVF_PQ:
            return "IVF_PQ";
        case milvus::IndexType::IVF_SQ8:
            return "IVF_SQ8";
        case milvus::IndexType::HNSW:
            return "HNSW";
        case milvus::IndexType::HNSW_SQ:
            return "HNSW_SQ";
        case milvus::IndexType::HNSW_PQ:
            return "HNSW_PQ";
        case milvus::IndexType::HNSW_PRQ:
            return "HNSW_PRQ";
        case milvus::IndexType::DISKANN:
            return "DISKANN";
        case milvus::IndexType::AUTOINDEX:
            return "AUTOINDEX";
        case milvus::IndexType::SCANN:
            return "SCANN";
        case milvus::IndexType::IVF_RABITQ:
            return "IVF_RABITQ";
        case milvus::IndexType::AISAQ:
            return "AISAQ";
        case milvus::IndexType::GPU_IVF_FLAT:
            return "GPU_IVF_FLAT";
        case milvus::IndexType::GPU_IVF_PQ:
            return "GPU_IVF_PQ";
        case milvus::IndexType::GPU_BRUTE_FORCE:
            return "GPU_BRUTE_FORCE";
        case milvus::IndexType::GPU_CAGRA:
            return "GPU_CAGRA";
        case milvus::IndexType::BIN_FLAT:
            return "BIN_FLAT";
        case milvus::IndexType::BIN_IVF_FLAT:
            return "BIN_IVF_FLAT";
        case milvus::IndexType::MINHASH_LSH:
            return "MINHASH_LSH";
        case milvus::IndexType::TRIE:
            return "Trie";
        case milvus::IndexType::STL_SORT:
            return "STL_SORT";
        case milvus::IndexType::INVERTED:
            return "INVERTED";
        case milvus::IndexType::BITMAP:
            return "BITMAP";
        case milvus::IndexType::NGRAM:
            return "NGRAM";
        case milvus::IndexType::FMINDEX:
            return "FMINDEX";
        case milvus::IndexType::RTREE:
            return "RTREE";
        case milvus::IndexType::SPARSE_INVERTED_INDEX:
            return "SPARSE_INVERTED_INDEX";
        case milvus::IndexType::SPARSE_WAND:
            return "SPARSE_WAND";
        default:
            return "INVALID";
    }
}

std::string
to_string(milvus::DataType data_type) {
    static const std::map<milvus::DataType, std::string> name_map = {
        {milvus::DataType::BOOL, "BOOL"},
        {milvus::DataType::INT8, "INT8"},
        {milvus::DataType::INT16, "INT8"},
        {milvus::DataType::INT32, "INT32"},
        {milvus::DataType::INT64, "INT64"},
        {milvus::DataType::FLOAT, "FLOAT"},
        {milvus::DataType::DOUBLE, "DOUBLE"},
        {milvus::DataType::VARCHAR, "VARCHAR"},
        {milvus::DataType::JSON, "JSON"},
        {milvus::DataType::ARRAY, "ARRAY"},
        {milvus::DataType::GEOMETRY, "GEOMETRY"},
        {milvus::DataType::TEXT, "TEXT"},
        {milvus::DataType::TIMESTAMPTZ, "TIMESTAMPTZ"},
        {milvus::DataType::BINARY_VECTOR, "BINARY_VECTOR"},
        {milvus::DataType::FLOAT_VECTOR, "FLOAT_VECTOR"},
        {milvus::DataType::FLOAT16_VECTOR, "FLOAT16_VECTOR"},
        {milvus::DataType::BFLOAT16_VECTOR, "BFLOAT16_VECTOR"},
        {milvus::DataType::SPARSE_FLOAT_VECTOR, "SPARSE_FLOAT_VECTOR"},
        {milvus::DataType::INT8_VECTOR, "INT8_VECTOR"},
    };
    auto it = name_map.find(data_type);
    if (it == name_map.end()) {
        return "Unknow DataType";
    }
    return it->second;
}

std::string
to_string(milvus::FunctionType function_type) {
    switch (function_type) {
        case milvus::FunctionType::BM25:
            return "BM25";
        case milvus::FunctionType::TEXTEMBEDDING:
            return "TEXTEMBEDDING";
        case milvus::FunctionType::RERANK:
            return "RERANK";
        case milvus::FunctionType::MINHASH:
            return "MINHASH";
        case milvus::FunctionType::MOLFINGERPRINT:
            return "MOLFINGERPRINT";
        default:
            return "UNKNOWN";
    }
}

std::string
to_string(milvus::IndexStateCode index_state) {
    switch (index_state) {
        case milvus::IndexStateCode::UNISSUED:
            return "UNISSUED";
        case milvus::IndexStateCode::IN_PROGRESS:
            return "IN_PROGRESS";
        case milvus::IndexStateCode::FINISHED:
            return "FINISHED";
        case milvus::IndexStateCode::FAILED:
            return "FAILED";
        case milvus::IndexStateCode::RETRY:
            return "RETRY";
        default:
            return "UNKNOWN";
    }
}

std::string
to_string(milvus::LoadState load_state) {
    switch (load_state) {
        case milvus::LoadState::LOAD_STATE_NOT_EXIST:
            return "NOT_EXIST";
        case milvus::LoadState::LOAD_STATE_NOT_LOAD:
            return "NOT_LOAD";
        case milvus::LoadState::LOAD_STATE_LOADING:
            return "LOADING";
        case milvus::LoadState::LOAD_STATE_LOADED:
            return "LOADED";
        default:
            return "UNKNOWN";
    }
}

std::string
to_string(milvus::ConsistencyLevel level) {
    switch (level) {
        case milvus::ConsistencyLevel::STRONG:
            return "STRONG";
        case milvus::ConsistencyLevel::SESSION:
            return "SESSION";
        case milvus::ConsistencyLevel::BOUNDED:
            return "BOUNDED";
        case milvus::ConsistencyLevel::EVENTUALLY:
            return "EVENTUALLY";
        default:
            return "UNKNOWN";
    }
}

std::string
to_string(milvus::CompactionStateCode state) {
    switch (state) {
        case milvus::CompactionStateCode::EXECUTING:
            return "EXECUTING";
        case milvus::CompactionStateCode::COMPLETED:
            return "COMPLETED";
        default:
            return "UNKNOWN";
    }
}

}  // namespace std
