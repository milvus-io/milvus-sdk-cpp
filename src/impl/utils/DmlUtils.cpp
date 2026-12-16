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

#include "DmlUtils.h"

#include <algorithm>
#include <limits>
#include <regex>
#include <set>

#include "./Constants.h"
#include "./TypeUtils.h"
#include "milvus/types/Constants.h"
#include "milvus/types/DmlResults.h"
#include "milvus/utils/FP16.h"

namespace {

template <typename V, typename T>
milvus::Status
CheckValueRange(V val, const std::string& field_name) {
    T min = std::numeric_limits<T>::lowest();
    T max = std::numeric_limits<T>::max();
    V v_max = static_cast<V>(max);
    V v_min = static_cast<V>(min);

    if (val < v_min || val > v_max) {
        std::string err_msg = "Value " + std::to_string(val) + " should be in range [" + std::to_string(v_min) + ", " +
                              std::to_string(v_max) + "]";
        if (!field_name.empty()) {
            err_msg += (" for field: " + field_name);
        }
        return {milvus::StatusCode::INVALID_ARGUMENT, err_msg};
    }
    return milvus::Status::OK();
}

void
GetOutputFields(const milvus::CollectionSchema& schema, std::set<std::string>& names) {
    for (const auto& function : schema.Functions()) {
        if (function) {
            for (const auto& name : function->OutputFieldNames()) {
                names.insert(name);
            }
        }
    }
}

std::string
CombineStructFieldName(const std::string& struct_name, const std::string& sub_field_name) {
    return struct_name + "[" + sub_field_name + "]";
}

// Scalar string-backed types are carried as std::string FieldData (VarCharFieldData and its
// aliases GeometryFieldData/TextFieldData/TimestamptzFieldData). A VARCHAR column is therefore
// compatible with any of these schema field types, and the wire type is derived from the schema.
bool
IsStringBackedType(milvus::DataType type) {
    return type == milvus::DataType::VARCHAR || type == milvus::DataType::GEOMETRY || type == milvus::DataType::TEXT ||
           type == milvus::DataType::TIMESTAMPTZ;
}

// Array element types that are carried as strings. TEXT is supported as an ARRAY element
// (matching pymilvus and the Java SDK); GEOMETRY/TIMESTAMPTZ array elements are not supported.
bool
IsArrayStringBackedElementType(milvus::DataType type) {
    return type == milvus::DataType::VARCHAR || type == milvus::DataType::TEXT;
}

// Shared validation for string-backed scalar values (VARCHAR/TEXT/TIMESTAMPTZ/GEOMETRY):
// the value must be a string and optionally fit within the field's max_length, then it is
// appended to the target repeated-string container (string_data or geometry_wkt_data).
milvus::Status
CheckAndSetStringScalarValue(const nlohmann::json& obj, const milvus::FieldSchema& fs,
                             google::protobuf::RepeatedPtrField<std::string>* data, const std::string& msg_prefix,
                             bool check_max_length) {
    if (!obj.is_string()) {
        return {milvus::StatusCode::INVALID_ARGUMENT, msg_prefix + "string"};
    }
    auto ss = obj.get<std::string>();
    if (check_max_length && ss.size() > fs.MaxLength()) {
        return {milvus::StatusCode::INVALID_ARGUMENT, "Exceeds max length of field: " + fs.Name()};
    }
    data->Add(std::move(ss));
    return milvus::Status::OK();
}

}  // namespace

namespace milvus {

bool
IsInputField(const FieldSchema& field_schema, bool is_upsert) {
    // in v2.4, all the fields except the auto-id field are required for insert()
    // but in upsert(), all the fields including the auto-id field are requred to input
    if (field_schema.IsPrimaryKey() && field_schema.AutoID()) {
        return is_upsert;
    }
    // dynamic field is optional, not required by force
    if (field_schema.Name() == DYNAMIC_FIELD) {
        return false;
    }
    return true;
}

// The returned status error code affects the collection schema cache in MilvusClientImpl,
// carefully return the error code for different cases.
// DATA_UNMATCH_SCHEMA will tell the MilvusClientImpl to update collection schema cache,
// and call CheckInsertInput() to check the input again.
// Other error codes will be treated as failure immediatelly.
Status
CheckInsertInput(const CollectionDescPtr& collection_desc, const std::vector<FieldDataPtr>& columns, bool is_upsert,
                 bool partial_upsert) {
    bool enable_dynamic_field = collection_desc->Schema().EnableDynamicField();
    const auto& normal_fields = collection_desc->Schema().Fields();
    const auto& struct_fields = collection_desc->Schema().StructFields();

    std::set<std::string> output_fields;
    GetOutputFields(collection_desc->Schema(), output_fields);

    size_t column_count = 0;
    bool has_column_count = false;

    // this loop is for "are there any redundant data?"
    for (const auto& column : columns) {
        if (column == nullptr) {
            return {StatusCode::INVALID_ARGUMENT, "Null pointer field is not allowed"};
        }

        if (!has_column_count) {
            column_count = column->Count();
            has_column_count = true;
        } else if (column->Count() != column_count) {
            return {StatusCode::INVALID_ARGUMENT, "The row count of input fields is inconsistent"};
        }

        const auto& column_name = column->Name();
        auto column_type = column->Type();
        if (column_name == DYNAMIC_FIELD) {
            // if dynamic field is not JSON type, no need to update collection schema cache
            if (column_type != DataType::JSON) {
                return {StatusCode::INVALID_ARGUMENT, "Require JSON data for dynamic field: " + column_name};
            }
            // if has dynamic field data but enable_dynamic_field is false, maybe the schema cache is out of date
            if (!enable_dynamic_field) {
                return {StatusCode::DATA_UNMATCH_SCHEMA, "Not a valid field: " + column_name};
            }
            // enable_dynamic_field is true and has dynamic field data
            // maybe the schema cache is out of date(enable_dynamic_field from true to false)
            // but we don't know, just pass the data to the server to check
            continue;
        }

        auto it_normal = std::find_if(normal_fields.begin(), normal_fields.end(),
                                      [&column](const FieldSchema& schema) { return schema.Name() == column->Name(); });
        if (it_normal != normal_fields.end()) {
            // some fields are filled by functions, no need to input
            if (output_fields.find(column_name) != output_fields.end()) {
                return {StatusCode::DATA_UNMATCH_SCHEMA, column_name + " is function output, no need to provide"};
            }

            // the provided field is not consistent with the schema
            if (column_type != it_normal->FieldDataType()) {
                // a VARCHAR column is compatible with any string-backed schema field type
                if (!(IsStringBackedType(column_type) && IsStringBackedType(it_normal->FieldDataType()))) {
                    return {StatusCode::DATA_UNMATCH_SCHEMA, "Field data type mismatch for field: " + column_name};
                }
            } else if (column_type == DataType::ARRAY && column->ElementType() != it_normal->ElementType()) {
                // a VARCHAR-typed array column is compatible with VARCHAR/TEXT array element types
                if (!(IsArrayStringBackedElementType(column->ElementType()) &&
                      IsArrayStringBackedElementType(it_normal->ElementType()))) {
                    return {StatusCode::DATA_UNMATCH_SCHEMA,
                            "Element data type mismatch for array field: " + column_name};
                }
            }
            // accept it
            continue;
        }

        auto it_struct =
            std::find_if(struct_fields.begin(), struct_fields.end(),
                         [&column](const StructFieldSchema& schema) { return schema.Name() == column->Name(); });
        if (it_struct != struct_fields.end()) {
            // the provided field is not consistent with the schema
            if (column_type != DataType::ARRAY) {
                return {StatusCode::DATA_UNMATCH_SCHEMA, "Field data type mismatch for struct field: " + column_name};
            } else if (column->ElementType() != DataType::STRUCT) {
                return {StatusCode::DATA_UNMATCH_SCHEMA, "Element data type mismatch for struct field: " + column_name};
            }
            // accept it
            continue;
        }

        // redundant fields, maybe the schema has been changed(some fields added)
        // tell the MilvusClientImpl to update collection schema cache
        return {StatusCode::DATA_UNMATCH_SCHEMA, std::string(column_name + " is not a valid field")};
    }

    // this loop is for "are there any data missed?"
    for (const auto& normal_field : normal_fields) {
        auto it = std::find_if(columns.begin(), columns.end(), [&normal_field](const FieldDataPtr& field) {
            return field->Name() == normal_field.Name();
        });

        if (it != columns.end()) {
            continue;
        }

        // Function output fields are generated by the server and must not be supplied by users.
        if (output_fields.find(normal_field.Name()) != output_fields.end()) {
            continue;
        }

        // A partial upsert can omit unchanged non-primary fields, but the primary key is required to identify rows.
        if (partial_upsert && !normal_field.IsPrimaryKey()) {
            continue;
        }

        // nullable field can be ignored
        if (normal_field.IsNullable()) {
            continue;
        }

        // the field has default value can be ignored
        if (!normal_field.DefaultValue().is_null()) {
            continue;
        }

        // some required fields are not provided, maybe the schema has been changed(some fields deleted)
        // tell the MilvusClientImpl to update collection schema cache
        if (IsInputField(normal_field, is_upsert)) {
            return {StatusCode::DATA_UNMATCH_SCHEMA, "Data is missed for field: " + normal_field.Name()};
        }
    }

    // this loop is for "are there any data missed?"
    for (const auto& struct_field : struct_fields) {
        auto it = std::find_if(columns.begin(), columns.end(), [&struct_field](const FieldDataPtr& field) {
            return field->Name() == struct_field.Name();
        });

        if (it == columns.end() && !partial_upsert) {
            return {StatusCode::DATA_UNMATCH_SCHEMA, "Data is missed for field: " + struct_field.Name()};
        }
    }

    return Status::OK();
}

bool
IsRealFailure(const proto::common::Status& status) {
    // error_code() is legacy code, deprecated in v2.4, code() is new code returned by higher version milvus
    // both error_code() == RateLimit or code() == 8 means rate limit error
    auto legacy_code = status.error_code();  // compile warning at this line since proto deprecates this method
    return ((legacy_code != proto::common::ErrorCode::RateLimit) &&
            (legacy_code != proto::common::ErrorCode::Success)) ||
           (status.code() != 0 && status.code() != 8);
}

std::string
EncodeSparseFloatVector(const SparseFloatVecFieldData::ElementT& sparse) {
    // Milvus server requires sparse vector to be transferred in little endian.
    // For each index-value pair, the first 4 bytes is a binary of unsigned int32,
    // the next 4 bytes is a binary of float32.
    // Each sparse is transfered with a binary of (8 * sparse.size()) bytes.
    std::vector<uint8_t> bytes(8 * sparse.size());
    int count = 0;
    for (const auto& pair : sparse) {
        int k = count * 8;
        uint32_t index = pair.first;
        bytes[k] = index & 0xFF;
        bytes[k + 1] = (index >> 8) & 0xFF;
        bytes[k + 2] = (index >> 16) & 0xFF;
        bytes[k + 3] = (index >> 24) & 0xFF;

        float value = pair.second;
        std::memcpy(&bytes[k + 4], &value, sizeof(float));
        count++;
    }

    return std::string{bytes.begin(), bytes.end()};
}

// We support two patterns of sparse vector:
// 1. a json dict like {"1": 0.1, "5": 0.2, "8": 0.15}
// 2. a json dict like {"indices": [1, 5, 8], "values": [0.1, 0.2, 0.15]}
Status
ParseSparseFloatVector(const nlohmann::json& obj, const std::string& field_name, std::map<uint32_t, float>& pairs) {
    if (!obj.is_object()) {
        std::string err_msg = "Value type should be a dict for field: " + field_name;
        return {StatusCode::INVALID_ARGUMENT, err_msg};
    }

    // parse indices/values from json
    std::vector<uint32_t> indices_vec;
    std::vector<float> values_vec;
    if (obj.contains(SPARSE_INDICES) && obj.contains(SPARSE_VALUES)) {
        const auto& indices = obj[SPARSE_INDICES];
        const auto& values = obj[SPARSE_VALUES];
        if (!indices.is_array() || !values.is_array()) {
            std::string err_msg = "Sparse indices or values must be array for field: " + field_name;
            return {StatusCode::INVALID_ARGUMENT, err_msg};
        }
        for (const auto& index : indices) {
            if (index.is_number_integer() || index.is_number_unsigned()) {
                auto val = index.get<int64_t>();
                auto status = CheckValueRange<int64_t, uint32_t>(val, field_name);
                if (!status.IsOk()) {
                    return status;
                }
                indices_vec.push_back(static_cast<uint32_t>(val));
            } else {
                std::string err_msg = "Indices array should be integer values for field: " + field_name;
                return {StatusCode::INVALID_ARGUMENT, err_msg};
            }
        }
        for (const auto& val : values) {
            if (val.is_number()) {
                values_vec.push_back(val.get<float>());
            } else {
                std::string err_msg = "Values array should be numeric values for field: " + field_name;
                return {StatusCode::INVALID_ARGUMENT, err_msg};
            }
        }
    } else {
        for (const auto& pair : obj.items()) {
            try {
                auto index = static_cast<int64_t>(std::stoll(pair.key()));
                auto status = CheckValueRange<int64_t, uint32_t>(index, field_name);
                if (!status.IsOk()) {
                    return status;
                }
                indices_vec.push_back(static_cast<uint32_t>(index));
            } catch (...) {
                std::string err_msg = "Failed to parse index value'" + pair.key() + "' for field: " + field_name;
                return {StatusCode::INVALID_ARGUMENT, err_msg};
            }

            auto val = pair.value();
            if (val.is_number()) {
                values_vec.push_back(val.get<float>());
            } else {
                std::string err_msg = "Values array should be numeric values for field: " + field_name;
                return {StatusCode::INVALID_ARGUMENT, err_msg};
            }
        }
    }

    // avoid illegal input
    if (indices_vec.size() != values_vec.size()) {
        std::string err_msg = "Indices length(" + std::to_string(indices_vec.size()) +
                              ") is not equal to values length(" + std::to_string(values_vec.size()) +
                              ") for field: " + field_name;
        return {StatusCode::INVALID_ARGUMENT, err_msg};
    }

    // the indices must be in accending order, and not allowed duplicated indices
    pairs.clear();
    for (auto i = 0; i < indices_vec.size(); i++) {
        pairs.insert(std::make_pair(indices_vec[i], values_vec[i]));
    }
    if (pairs.size() != indices_vec.size()) {
        return {StatusCode::INVALID_ARGUMENT, "Duplicated indices for field: " + field_name};
    }

    return Status::OK();
}

////////////////////////////////////////////////////////////////////////////////////////
// methods to convert SDK field types to proto field types
template <typename T>
void
CopyValidData(const Field& field, proto::schema::FieldData& proto_field);

template <typename T>
Status
CheckValidDataSize(const Field& field) {
    const auto& actual_field = dynamic_cast<const T&>(field);
    const auto& valid_data = actual_field.ValidData();
    if (!valid_data.empty() && valid_data.size() != actual_field.Count()) {
        return {StatusCode::INVALID_ARGUMENT,
                "The valid data count does not match the row count for field: " + field.Name()};
    }
    return Status::OK();
}

template <typename T>
Status
CheckDenseVectorDimensions(const Field& field, bool nullable, int64_t schema_dim, size_t dimension_multiplier = 1) {
    const auto& actual_field = dynamic_cast<const T&>(field);
    const auto& data = actual_field.Data();
    auto expected_dim = schema_dim;
    for (size_t i = 0; i < actual_field.Count(); ++i) {
        if (nullable && actual_field.IsNull(i)) {
            continue;
        }
        const auto item_dim = static_cast<int64_t>(data[i].size() * dimension_multiplier);
        if (item_dim == 0) {
            return {StatusCode::INVALID_ARGUMENT, "Vector data cannot be empty for field: " + field.Name()};
        }
        if (expected_dim == 0) {
            expected_dim = item_dim;
        } else if (item_dim != expected_dim) {
            return {StatusCode::DIMENSION_NOT_EQUAL,
                    "Vector dimension does not match the schema dimension for field: " + field.Name()};
        }
    }
    return Status::OK();
}

proto::schema::VectorField*
CreateProtoVectorField(const BinaryVecFieldData& field, bool nullable, int64_t schema_dim) {
    auto ret = new proto::schema::VectorField{};
    auto& data = field.Data();
    auto dim = schema_dim;
    auto& vectors_data = *(ret->mutable_binary_vector());
    for (size_t i = 0; i < data.size(); ++i) {
        if (nullable && field.IsNull(i)) {
            continue;
        }
        const auto& item = data[i];
        if (dim == 0) {
            dim = static_cast<int64_t>(item.size() * 8);
        }
        std::copy(item.begin(), item.end(), std::back_inserter(vectors_data));
    }
    ret->set_dim(dim);
    return ret;
}

proto::schema::VectorField*
CreateProtoVectorField(const FloatVecFieldData& field, bool nullable, int64_t schema_dim) {
    auto ret = new proto::schema::VectorField{};
    auto& data = field.Data();
    auto dim = schema_dim;
    auto& vectors_data = *(ret->mutable_float_vector()->mutable_data());
    auto packed_row_count = data.size();
    const auto& valid_data = field.ValidData();
    if (nullable && !valid_data.empty()) {
        packed_row_count = static_cast<size_t>(std::count(valid_data.begin(), valid_data.end(), true));
    }
    if (dim > 0 && packed_row_count > 0) {
        vectors_data.Reserve(static_cast<int>(packed_row_count * dim));
    }
    for (size_t i = 0; i < data.size(); ++i) {
        if (nullable && field.IsNull(i)) {
            continue;
        }
        const auto& item = data[i];
        if (dim == 0) {
            dim = static_cast<int64_t>(item.size());
        }
        vectors_data.Add(item.begin(), item.end());
    }
    ret->set_dim(dim);
    return ret;
}

proto::schema::VectorField*
CreateProtoVectorField(const SparseFloatVecFieldData& field, bool nullable, int64_t schema_dim) {
    auto ret = new proto::schema::VectorField{};
    auto& data = field.Data();
    auto& vectors_data = *(ret->mutable_sparse_float_vector()->mutable_contents());
    vectors_data.Reserve(static_cast<int>(data.size()));
    auto max_dim = static_cast<size_t>(schema_dim);
    for (size_t i = 0; i < data.size(); ++i) {
        if (nullable && field.IsNull(i)) {
            continue;
        }
        const auto& item = data[i];
        vectors_data.Add(EncodeSparseFloatVector(item));
        max_dim = item.size() > max_dim ? item.size() : max_dim;
    }
    ret->set_dim(static_cast<int64_t>(max_dim));
    return ret;
}

proto::schema::VectorField*
CreateProtoVectorField(const Float16VecFieldData& field, bool nullable, int64_t schema_dim) {
    auto ret = new proto::schema::VectorField{};
    auto& data = field.Data();
    auto dim = schema_dim;
    auto& vectors_data = *(ret->mutable_float16_vector());
    for (size_t i = 0; i < data.size(); i++) {
        if (nullable && field.IsNull(i)) {
            continue;
        }
        const auto& item = data[i];
        if (dim == 0) {
            dim = static_cast<int64_t>(item.size());
        }
        vectors_data.append(reinterpret_cast<const char*>(item.data()), item.size() * sizeof(uint16_t));
    }
    ret->set_dim(dim);
    return ret;
}

proto::schema::VectorField*
CreateProtoVectorField(const BFloat16VecFieldData& field, bool nullable, int64_t schema_dim) {
    auto ret = new proto::schema::VectorField{};
    auto& data = field.Data();
    auto dim = schema_dim;
    auto& vectors_data = *(ret->mutable_bfloat16_vector());
    for (size_t i = 0; i < data.size(); i++) {
        if (nullable && field.IsNull(i)) {
            continue;
        }
        const auto& item = data[i];
        if (dim == 0) {
            dim = static_cast<int64_t>(item.size());
        }
        vectors_data.append(reinterpret_cast<const char*>(item.data()), item.size() * sizeof(uint16_t));
    }
    ret->set_dim(dim);
    return ret;
}

proto::schema::VectorField*
CreateProtoVectorField(const Int8VecFieldData& field, bool nullable, int64_t schema_dim) {
    auto ret = new proto::schema::VectorField{};
    auto& data = field.Data();
    auto dim = schema_dim;
    auto& vectors_data = *(ret->mutable_int8_vector());
    for (size_t i = 0; i < data.size(); ++i) {
        if (nullable && field.IsNull(i)) {
            continue;
        }
        const auto& item = data[i];
        if (dim == 0) {
            dim = static_cast<int64_t>(item.size());
        }
        std::copy(item.begin(), item.end(), std::back_inserter(vectors_data));
    }
    ret->set_dim(dim);
    return ret;
}

template <typename T>
void
CopyValidData(const Field& field, proto::schema::FieldData& proto_field) {
    auto actual_field = dynamic_cast<const T&>(field);
    const auto& valid_data = actual_field.ValidData();
    if (!valid_data.empty()) {
        auto ret = proto_field.mutable_valid_data();
        ret->Add(valid_data.begin(), valid_data.end());
    }
}

template <typename V, typename T>
T*
CreateProtoScalars(const Field& field, proto::schema::FieldData& proto_field, bool nullable) {
    auto actual_field = dynamic_cast<const V&>(field);
    const auto& data = actual_field.Data();
    auto ret = new T{};
    if (nullable) {
        CopyValidData<V>(field, proto_field);
        for (auto i = 0; i < actual_field.Count(); i++) {
            if (!actual_field.IsNull(i)) {
                ret->add_data(actual_field.Value(i));
            }
        }
    } else {
        ret->mutable_data()->Add(data.begin(), data.end());
    }
    return ret;
}

template <>
proto::schema::JSONArray*
CreateProtoScalars<JSONFieldData, proto::schema::JSONArray>(const Field& field, proto::schema::FieldData& proto_field,
                                                            bool nullable) {
    auto actual_field = dynamic_cast<const JSONFieldData&>(field);
    const auto& data = actual_field.Data();
    auto ret = new proto::schema::JSONArray{};
    if (nullable) {
        CopyValidData<JSONFieldData>(field, proto_field);
        for (auto i = 0; i < actual_field.Count(); i++) {
            if (!actual_field.IsNull(i)) {
                ret->mutable_data()->Add(actual_field.Value(i).dump());
            }
        }
    } else {
        for (const auto& item : data) {
            ret->add_data(item.dump());
        }
    }
    return ret;
}

Status
CreateProtoArrayField(const FieldDataSchema& data_schema, proto::schema::FieldData& proto_field) {
    const Field& field = *(data_schema.Data());
    const FieldSchemaPtr schema = data_schema.Schema();
    bool nullable_default = schema ? (schema->IsNullable() || !schema->DefaultValue().is_null()) : false;

    auto ret = proto_field.mutable_scalars();
    auto& array_data = *(ret->mutable_array_data());
    auto element_type = field.ElementType();
    // derive the wire element type from the schema for string-backed elements: a VARCHAR-typed
    // array column may target an array of VARCHAR/TEXT (GEOMETRY/TIMESTAMPTZ are not supported
    // as array element types, matching pymilvus)
    if (schema != nullptr && IsArrayStringBackedElementType(element_type) &&
        IsArrayStringBackedElementType(schema->ElementType())) {
        element_type = schema->ElementType();
    }
    array_data.set_element_type(DataTypeCast(element_type));

    switch (element_type) {
        case DataType::BOOL: {
            if (nullable_default) {
                CopyValidData<ArrayBoolFieldData>(field, proto_field);
            }
            const auto& actual_field = dynamic_cast<const ArrayBoolFieldData&>(field);
            for (auto i = 0; i < actual_field.Count(); i++) {
                if (!actual_field.IsNull(i)) {
                    auto row = actual_field.Value(i);
                    auto& scalar_field = *(array_data.add_data());
                    auto& scalars_data = *(scalar_field.mutable_bool_data()->mutable_data());
                    scalars_data.Add(row.begin(), row.end());
                }
            }
            break;
        }
        case DataType::INT8: {
            if (nullable_default) {
                CopyValidData<ArrayInt8FieldData>(field, proto_field);
            }
            const auto& actual_field = dynamic_cast<const ArrayInt8FieldData&>(field);
            for (auto i = 0; i < actual_field.Count(); i++) {
                if (!actual_field.IsNull(i)) {
                    auto row = actual_field.Value(i);
                    auto& scalar_field = *(array_data.add_data());
                    auto& scalars_data = *(scalar_field.mutable_int_data()->mutable_data());
                    scalars_data.Add(row.begin(), row.end());
                }
            }
            break;
        }
        case DataType::INT16: {
            if (nullable_default) {
                CopyValidData<ArrayInt16FieldData>(field, proto_field);
            }
            const auto& actual_field = dynamic_cast<const ArrayInt16FieldData&>(field);
            for (auto i = 0; i < actual_field.Count(); i++) {
                if (!actual_field.IsNull(i)) {
                    auto row = actual_field.Value(i);
                    auto& scalar_field = *(array_data.add_data());
                    auto& scalars_data = *(scalar_field.mutable_int_data()->mutable_data());
                    scalars_data.Add(row.begin(), row.end());
                }
            }
            break;
        }
        case DataType::INT32: {
            if (nullable_default) {
                CopyValidData<ArrayInt32FieldData>(field, proto_field);
            }
            const auto& actual_field = dynamic_cast<const ArrayInt32FieldData&>(field);
            for (auto i = 0; i < actual_field.Count(); i++) {
                if (!actual_field.IsNull(i)) {
                    auto row = actual_field.Value(i);
                    auto& scalar_field = *(array_data.add_data());
                    auto& scalars_data = *(scalar_field.mutable_int_data()->mutable_data());
                    scalars_data.Add(row.begin(), row.end());
                }
            }
            break;
        }
        case DataType::INT64: {
            if (nullable_default) {
                CopyValidData<ArrayInt64FieldData>(field, proto_field);
            }
            const auto& actual_field = dynamic_cast<const ArrayInt64FieldData&>(field);
            for (auto i = 0; i < actual_field.Count(); i++) {
                if (!actual_field.IsNull(i)) {
                    auto row = actual_field.Value(i);
                    auto& scalar_field = *(array_data.add_data());
                    auto& scalars_data = *(scalar_field.mutable_long_data()->mutable_data());
                    scalars_data.Add(row.begin(), row.end());
                }
            }
            break;
        }
        case DataType::FLOAT: {
            if (nullable_default) {
                CopyValidData<ArrayFloatFieldData>(field, proto_field);
            }
            const auto& actual_field = dynamic_cast<const ArrayFloatFieldData&>(field);
            for (auto i = 0; i < actual_field.Count(); i++) {
                if (!actual_field.IsNull(i)) {
                    auto row = actual_field.Value(i);
                    auto& scalar_field = *(array_data.add_data());
                    auto& scalars_data = *(scalar_field.mutable_float_data()->mutable_data());
                    scalars_data.Add(row.begin(), row.end());
                }
            }
            break;
        }
        case DataType::DOUBLE: {
            if (nullable_default) {
                CopyValidData<ArrayDoubleFieldData>(field, proto_field);
            }
            const auto& actual_field = dynamic_cast<const ArrayDoubleFieldData&>(field);
            for (auto i = 0; i < actual_field.Count(); i++) {
                if (!actual_field.IsNull(i)) {
                    auto row = actual_field.Value(i);
                    auto& scalar_field = *(array_data.add_data());
                    auto& scalars_data = *(scalar_field.mutable_double_data()->mutable_data());
                    scalars_data.Add(row.begin(), row.end());
                }
            }
            break;
        }
        // TEXT array elements are carried as strings (matching the scalar TEXT field and the
        // pymilvus/Java SDKs). NOTE: the current Milvus server rejects TEXT array elements at
        // insert (proxy verifyCapacityPerRow: "array element type: X is not supported"), so this
        // branch is forward-looking.
        case DataType::VARCHAR:
        case DataType::TEXT: {
            if (nullable_default) {
                CopyValidData<ArrayVarCharFieldData>(field, proto_field);
            }
            const auto& actual_field = dynamic_cast<const ArrayVarCharFieldData&>(field);
            for (auto i = 0; i < actual_field.Count(); i++) {
                if (!actual_field.IsNull(i)) {
                    auto row = actual_field.Value(i);
                    auto& scalar_field = *(array_data.add_data());
                    auto& scalars_data = *(scalar_field.mutable_string_data()->mutable_data());
                    scalars_data.Add(row.begin(), row.end());
                }
            }
            break;
        }
        default:
            return {StatusCode::NOT_SUPPORTED, "Unsupported array element type: " + std::to_string(element_type)};
    }
    return Status::OK();
}

Status
ProcessNormalFieldValues(const EntityRow& row, const std::vector<FieldSchema>& normal_fields,
                         const std::set<std::string>& output_fields, bool is_upsert, bool partial_upsert,
                         std::map<std::string, proto::schema::FieldData>& proto_fields) {
    for (const auto& field_schema : normal_fields) {
        const std::string& name = field_schema.Name();
        nlohmann::json field_value;
        if (row.contains(name)) {
            field_value = row[name];
        } else {
            // if the field is an output field of doc-in-doc-out, no need to provide value
            if (output_fields.find(name) != output_fields.end()) {
                continue;
            }

            // Insert doesn't require an auto-id primary key, while upsert does.
            if (!IsInputField(field_schema, is_upsert)) {
                continue;
            }

            // Partial upsert can omit unchanged non-primary fields, but every upsert must provide the primary key.
            if (partial_upsert && !field_schema.IsPrimaryKey()) {
                continue;
            }

            // if the field doesn't have default value and is not nullable, require user to provide the value
            if (!field_schema.IsNullable() && field_schema.DefaultValue().is_null()) {
                return {StatusCode::INVALID_ARGUMENT, "The field: " + name + " is not provided."};
            }
        }

        // Milvus allows auto-id primary key values for upsert. Insert can also provide them when the collection has
        // "allow_insert_auto_id" enabled, so provided values are serialized and left for the server to validate.

        proto::schema::FieldData& fd = proto_fields[name];
        auto status = CheckAndSetFieldValue(field_value, field_schema, fd);
        if (!status.IsOk()) {
            return status;
        }
    }
    return Status::OK();
}

Status
ProcessStructFieldValues(const EntityRow& row, const std::vector<StructFieldSchema>& struct_fields,
                         const std::set<std::string>& output_fields, bool partial_upsert,
                         std::map<std::string, proto::schema::FieldData>& proto_fields,
                         const std::map<std::string, std::set<std::string>>* sub_field_whitelist) {
    for (const auto& struct_schema : struct_fields) {
        const std::string& name = struct_schema.Name();
        const bool is_path_replace =
            sub_field_whitelist != nullptr && sub_field_whitelist->find(name) != sub_field_whitelist->end();
        if (!row.contains(name)) {
            // PATH_REPLACE requires an operand in every row; a missing parent would
            // silently degrade into a no-op, so reject it.
            if (is_path_replace) {
                return {StatusCode::INVALID_ARGUMENT, "PATH_REPLACE requires an operand for struct field '" + name +
                                                          "' in every row, got a null or missing value"};
            }
            if (partial_upsert) {
                continue;
            }
            if (!struct_schema.IsNullable()) {
                return {StatusCode::INVALID_ARGUMENT, "The struct field: " + name + " is not provided."};
            }
            // a nullable struct with a missing key writes a whole null struct row
            auto status = AppendStructNullRow(struct_schema, output_fields, proto_fields);
            if (!status.IsOk()) {
                return status;
            }
            continue;
        }

        const auto& field_value = row[name];
        if (field_value.is_null()) {
            // PATH_REPLACE operands must be single-element arrays; a null parent is rejected
            // so the operation does not silently degrade into a null struct row.
            if (is_path_replace) {
                return {StatusCode::INVALID_ARGUMENT, "PATH_REPLACE requires an operand for struct field '" + name +
                                                          "' in every row, got a null or missing value"};
            }
            if (!struct_schema.IsNullable()) {
                return {StatusCode::INVALID_ARGUMENT, "The value of struct field: " + name + " cannot be null."};
            }
            // an explicit null writes a whole null struct row (like a nullable scalar field)
            auto status = AppendStructNullRow(struct_schema, output_fields, proto_fields);
            if (!status.IsOk()) {
                return status;
            }
            continue;
        }
        if (!field_value.is_array()) {
            return {StatusCode::INVALID_ARGUMENT, "The value of struct field: " + name + " is not a JSON array."};
        }

        auto dict_list = field_value.get<std::vector<nlohmann::json>>();
        const std::set<std::string>* whitelist = nullptr;
        if (is_path_replace) {
            auto it = sub_field_whitelist->find(name);
            // PATH_REPLACE operand: exactly one struct element per row, and a child
            // path operand must explicitly carry every selected child key.
            if (dict_list.size() != 1) {
                return {StatusCode::INVALID_ARGUMENT,
                        "PATH_REPLACE requires exactly one element for struct field '" + name + "' in every row"};
            }
            for (const auto& child : it->second) {
                if (!dict_list.front().is_object() || !dict_list.front().contains(child)) {
                    return {StatusCode::INVALID_ARGUMENT, "PATH_REPLACE operand for struct field '" + name +
                                                              "' must explicitly contain child '" + child + "'"};
                }
            }
            whitelist = &it->second;
        }
        auto status = FillStructProtoFields(dict_list, struct_schema, output_fields, proto_fields, whitelist);
        if (!status.IsOk()) {
            return status;
        }
    }
    return Status::OK();
}

Status
CreateProtoFieldData(const FieldDataSchema& data_schema, proto::schema::FieldData& field_data) {
    const Field& field = *(data_schema.Data());
    const FieldSchemaPtr schema = data_schema.Schema();
    bool nullable_default = schema ? (schema->IsNullable() || !schema->DefaultValue().is_null()) : false;

    auto scalar = field_data.mutable_scalars();
    auto field_type = field.Type();
    // derive the wire type from the schema for string-backed fields: a string-backed column may
    // target any string-backed schema field type (VARCHAR/GEOMETRY/TEXT/TIMESTAMPTZ), so the proto
    // type must follow the schema
    if (schema != nullptr && IsStringBackedType(field_type) && IsStringBackedType(schema->FieldDataType())) {
        field_type = schema->FieldDataType();
    }
    field_data.set_field_name(field.Name());
    field_data.set_type(DataTypeCast(field_type));
    auto schema_dim = schema ? schema->Dimension() : 0;

    switch (field_type) {
        case DataType::BINARY_VECTOR: {
            auto status = CheckValidDataSize<BinaryVecFieldData>(field);
            if (!status.IsOk()) {
                return status;
            }
            status = CheckDenseVectorDimensions<BinaryVecFieldData>(field, nullable_default, schema_dim, 8);
            if (!status.IsOk()) {
                return status;
            }
            if (nullable_default) {
                CopyValidData<BinaryVecFieldData>(field, field_data);
            }
            field_data.set_allocated_vectors(
                CreateProtoVectorField(dynamic_cast<const BinaryVecFieldData&>(field), nullable_default, schema_dim));
            break;
        }
        case DataType::FLOAT_VECTOR: {
            auto status = CheckValidDataSize<FloatVecFieldData>(field);
            if (!status.IsOk()) {
                return status;
            }
            status = CheckDenseVectorDimensions<FloatVecFieldData>(field, nullable_default, schema_dim);
            if (!status.IsOk()) {
                return status;
            }
            if (nullable_default) {
                CopyValidData<FloatVecFieldData>(field, field_data);
            }
            field_data.set_allocated_vectors(
                CreateProtoVectorField(dynamic_cast<const FloatVecFieldData&>(field), nullable_default, schema_dim));
            break;
        }
        case DataType::SPARSE_FLOAT_VECTOR: {
            auto status = CheckValidDataSize<SparseFloatVecFieldData>(field);
            if (!status.IsOk()) {
                return status;
            }
            if (nullable_default) {
                CopyValidData<SparseFloatVecFieldData>(field, field_data);
            }
            field_data.set_allocated_vectors(CreateProtoVectorField(dynamic_cast<const SparseFloatVecFieldData&>(field),
                                                                    nullable_default, schema_dim));
            break;
        }
        case DataType::FLOAT16_VECTOR: {
            auto status = CheckValidDataSize<Float16VecFieldData>(field);
            if (!status.IsOk()) {
                return status;
            }
            status = CheckDenseVectorDimensions<Float16VecFieldData>(field, nullable_default, schema_dim);
            if (!status.IsOk()) {
                return status;
            }
            if (nullable_default) {
                CopyValidData<Float16VecFieldData>(field, field_data);
            }
            field_data.set_allocated_vectors(
                CreateProtoVectorField(dynamic_cast<const Float16VecFieldData&>(field), nullable_default, schema_dim));
            break;
        }
        case DataType::BFLOAT16_VECTOR: {
            auto status = CheckValidDataSize<BFloat16VecFieldData>(field);
            if (!status.IsOk()) {
                return status;
            }
            status = CheckDenseVectorDimensions<BFloat16VecFieldData>(field, nullable_default, schema_dim);
            if (!status.IsOk()) {
                return status;
            }
            if (nullable_default) {
                CopyValidData<BFloat16VecFieldData>(field, field_data);
            }
            field_data.set_allocated_vectors(
                CreateProtoVectorField(dynamic_cast<const BFloat16VecFieldData&>(field), nullable_default, schema_dim));
            break;
        }
        case DataType::INT8_VECTOR: {
            auto status = CheckValidDataSize<Int8VecFieldData>(field);
            if (!status.IsOk()) {
                return status;
            }
            status = CheckDenseVectorDimensions<Int8VecFieldData>(field, nullable_default, schema_dim);
            if (!status.IsOk()) {
                return status;
            }
            if (nullable_default) {
                CopyValidData<Int8VecFieldData>(field, field_data);
            }
            field_data.set_allocated_vectors(
                CreateProtoVectorField(dynamic_cast<const Int8VecFieldData&>(field), nullable_default, schema_dim));
            break;
        }
        case DataType::BOOL:
            scalar->set_allocated_bool_data(
                CreateProtoScalars<BoolFieldData, proto::schema::BoolArray>(field, field_data, nullable_default));
            break;
        case DataType::INT8:
            scalar->set_allocated_int_data(
                CreateProtoScalars<Int8FieldData, proto::schema::IntArray>(field, field_data, nullable_default));
            break;
        case DataType::INT16:
            scalar->set_allocated_int_data(
                CreateProtoScalars<Int16FieldData, proto::schema::IntArray>(field, field_data, nullable_default));
            break;
        case DataType::INT32:
            scalar->set_allocated_int_data(
                CreateProtoScalars<Int32FieldData, proto::schema::IntArray>(field, field_data, nullable_default));
            break;
        case DataType::INT64:
            scalar->set_allocated_long_data(
                CreateProtoScalars<Int64FieldData, proto::schema::LongArray>(field, field_data, nullable_default));
            break;
        case DataType::FLOAT:
            scalar->set_allocated_float_data(
                CreateProtoScalars<FloatFieldData, proto::schema::FloatArray>(field, field_data, nullable_default));
            break;
        case DataType::DOUBLE:
            scalar->set_allocated_double_data(
                CreateProtoScalars<DoubleFieldData, proto::schema::DoubleArray>(field, field_data, nullable_default));
            break;
        case DataType::VARCHAR:
        case DataType::TEXT:
        case DataType::TIMESTAMPTZ:
            scalar->set_allocated_string_data(
                CreateProtoScalars<VarCharFieldData, proto::schema::StringArray>(field, field_data, nullable_default));
            break;
        case DataType::GEOMETRY:
            // geometry is serialized as geometry_wkt_data, matching the row-based path and the
            // server expectation (the decode side reads geometry_wkt_data as well)
            scalar->set_allocated_geometry_wkt_data(
                CreateProtoScalars<VarCharFieldData, proto::schema::GeometryWktArray>(field, field_data,
                                                                                      nullable_default));
            break;
        case DataType::JSON:
            scalar->set_allocated_json_data(
                CreateProtoScalars<JSONFieldData, proto::schema::JSONArray>(field, field_data, nullable_default));
            break;
        case DataType::ARRAY:
            return CreateProtoArrayField(data_schema, field_data);
        default:
            return {StatusCode::NOT_SUPPORTED, "Unsupported field type: " + std::to_string(field_type)};
    }

    return Status::OK();
}

// StructFieldData's data is std::vector<std::vector<nlohmann::json>>
// Each nlohmann::json represents a struct/dict. each std::vector<nlohmann::json> is a row(a list of structs/dicts)
// All the nlohmann::json must be consistent with the StructFieldSchema.
// For example, a struct field schema is ["A":Varchar, "B":FloatVector(dim=3)]
// The input StructFieldData has 2 rows, the first row has 2 dicts, the second row has 1 dict
// [
//    [{"A":"x", "B":[0.1, 0.1, 0.1]}, {"A":"y", "B":[0.2, 0.2, 0.3]}],
//    [{"A":"z", "B":[0.3, 0.3, 0.3]}],
// ]
//
// The "field_data" will contains a proto::schema::StructArrayField, and the StructArrayField contains
// a list of proto::schema::FieldData, each proto::schema::FieldData represents a sub field of the struct.
// FieldData {
//   StructArrayField {
//     FieldData "A" {
//       ScalarField { ArrayArray{StringArray["x", "y"], StringArray["z"]}}
//     },
//     FieldData "B" {
//       ScalarField { VectorArray{VectorField[0.1, 0.1, 0.1, 0.2, 0.2, 0.3], VectorField[0.3, 0.3, 0.3]} }
//     }
//   }
// }
namespace {

// Ensure a nested-Array sub-field's inner-leaf cell carries a typed payload (defined below
// and used by CheckAndSetStructScalarValue).
void
EnsureStructScalarLeafPayload(const FieldSchema& sub_schema, proto::schema::ScalarField* leaf);

// Struct sub-fields are serialized as ARRAY/ArrayOfVector elements; JSON/GEOMETRY/TIMESTAMPTZ
// are not supported element types (matching pymilvus and the server). Single source of truth
// for the allowed sub-field type set, used by every encode path.
bool
IsUnsupportedStructSubFieldType(DataType type) {
    switch (type) {
        case DataType::JSON:
        case DataType::GEOMETRY:
        case DataType::TIMESTAMPTZ:
            return true;
        default:
            return false;
    }
}

// Append one vector value (or nothing for null) into the target vector field, dispatching
// by the sub-field vector type.
Status
CheckAndSetVectorValue(const nlohmann::json& obj, const FieldSchema& fs, proto::schema::VectorField* vf) {
    switch (fs.FieldDataType()) {
        case DataType::BINARY_VECTOR:
            return CheckAndSetBinaryVector(obj, fs, vf);
        case DataType::FLOAT_VECTOR:
            return CheckAndSetFloatVector(obj, fs, vf);
        case DataType::SPARSE_FLOAT_VECTOR:
            return CheckAndSetSparseFloatVector(obj, fs, vf);
        case DataType::FLOAT16_VECTOR:
        case DataType::BFLOAT16_VECTOR:
            return CheckAndSetFloat16Vector(obj, fs, vf);
        case DataType::INT8_VECTOR:
            return CheckAndSetInt8Vector(obj, fs, vf);
        default:
            return {StatusCode::NOT_SUPPORTED, "Unsupported vector type: " + std::to_string(fs.FieldDataType())};
    }
}

// Append one scalar value (or nothing for null) into the target scalar field. Nulls are
// accepted only where the schema permits them: array_nullable for a whole inner Array
// value, leaf_nullable for a scalar leaf. When the value is null the corresponding
// valid_data bit is false and nothing is appended; otherwise valid_data is true and the
// value is serialized. A nested Array sub-field is encoded recursively.
Status
CheckAndSetStructScalarValue(const nlohmann::json& obj, const FieldSchema& fs, proto::schema::ScalarField* sf,
                             bool array_nullable, bool leaf_nullable) {
    if (obj.is_null()) {
        if (!array_nullable) {
            return {StatusCode::INVALID_ARGUMENT,
                    "Field '" + fs.Name() + "' is not element-nullable but the input value is null"};
        }
        sf->mutable_valid_data()->Add(false);
        return Status::OK();
    }
    if (array_nullable) {
        sf->mutable_valid_data()->Add(true);
    }
    if (fs.FieldDataType() == DataType::ARRAY) {
        // Nested Array sub-field: the value is a list whose elements follow fs.ElementType().
        if (!obj.is_array()) {
            return {StatusCode::INVALID_ARGUMENT, "Value type should be array for field: " + fs.Name()};
        }
        if (obj.size() > static_cast<std::size_t>(fs.MaxCapacity())) {
            return {StatusCode::INVALID_ARGUMENT,
                    "Array length " + std::to_string(obj.size()) + " exceeds max capacity of field: " + fs.Name()};
        }
        auto aa = sf->mutable_array_data();
        if (aa->element_type() == proto::schema::DataType::None) {
            aa->set_element_type(DataTypeCast(fs.ElementType()));
        }
        // Each inner value is one leaf; null leaves are permitted when leaf_nullable.
        auto leaf = aa->add_data();
        for (const auto& ele : obj) {
            if (ele.is_null()) {
                if (!leaf_nullable) {
                    return {StatusCode::INVALID_ARGUMENT,
                            "Field '" + fs.Name() + "' is not element-nullable but the input value is null"};
                }
                leaf->mutable_valid_data()->Add(false);
                continue;
            }
            if (leaf_nullable) {
                leaf->mutable_valid_data()->Add(true);
            }
            auto status = CheckAndSetScalar(ele, fs, leaf, true);
            if (!status.IsOk()) {
                return status;
            }
        }
        // an all-null or empty inner array must still carry a typed leaf payload
        EnsureStructScalarLeafPayload(fs, leaf);
        return Status::OK();
    }
    return CheckAndSetScalar(obj, fs, sf, false);
}

// Append one vector value (or nothing for null) into the target vector field. Element-null
// vectors are compacted with valid_data only when the sub-field is element-nullable;
// otherwise nulls are rejected and valid_data is not written.
Status
CheckAndSetStructVectorValue(const nlohmann::json& obj, const FieldSchema& fs, proto::schema::VectorField* vf,
                             bool element_nullable) {
    if (obj.is_null()) {
        if (!element_nullable) {
            return {StatusCode::INVALID_ARGUMENT,
                    "Field '" + fs.Name() + "' is not element-nullable but the input value is null"};
        }
        vf->mutable_valid_data()->Add(false);
        return Status::OK();
    }
    if (element_nullable) {
        vf->mutable_valid_data()->Add(true);
    }
    return CheckAndSetVectorValue(obj, fs, vf);
}

// Initialize the sub-field proto FieldData skeleton (name, Array/ArrayOfVector type,
// element type and dimension). Idempotent across rows of the same sub-field.
void
InitStructSubFieldProto(const FieldSchema& sub_schema, proto::schema::FieldData& proto_field) {
    proto_field.set_field_name(sub_schema.Name());
    if (IsVectorType(sub_schema.FieldDataType())) {
        proto_field.set_type(proto::schema::DataType::ArrayOfVector);
        auto* vectors = proto_field.mutable_vectors();
        vectors->set_dim(static_cast<int64_t>(sub_schema.Dimension()));
        auto* vector_array = vectors->mutable_vector_array();
        vector_array->set_element_type(DataTypeCast(sub_schema.FieldDataType()));
        vector_array->set_dim(sub_schema.Dimension());
    } else {
        proto_field.set_type(proto::schema::DataType::Array);
        proto_field.mutable_scalars()->mutable_array_data()->set_element_type(DataTypeCast(sub_schema.FieldDataType()));
    }
}

// Append one bit of the shared struct row mask to the sub-field FieldData and to the
// payload, matching the pymilvus/Java dual-write row-validity layout.
void
AppendStructSubFieldRowMask(bool valid, bool is_vector_type, proto::schema::FieldData& proto_field) {
    proto_field.mutable_valid_data()->Add(valid);
    if (is_vector_type) {
        proto_field.mutable_vectors()->mutable_valid_data()->Add(valid);
    } else {
        proto_field.mutable_scalars()->mutable_valid_data()->Add(valid);
    }
}

// Ensure the row cell's typed payload message exists. The server rejects a cell whose
// oneof payload is nil ("nil array data"), even when the cell is empty (an empty struct
// array row, or a row whose element-nullable sub-field value is null everywhere), so the
// typed payload must be created regardless of the element count.
void
EnsureStructScalarCellPayload(const FieldSchema& sub_schema, proto::schema::ScalarField* sf) {
    switch (sub_schema.FieldDataType()) {
        case DataType::BOOL:
            sf->mutable_bool_data();
            break;
        case DataType::INT8:
        case DataType::INT16:
        case DataType::INT32:
            sf->mutable_int_data();
            break;
        case DataType::INT64:
            sf->mutable_long_data();
            break;
        case DataType::FLOAT:
            sf->mutable_float_data();
            break;
        case DataType::DOUBLE:
            sf->mutable_double_data();
            break;
        case DataType::VARCHAR:
        case DataType::TEXT:
            sf->mutable_string_data();
            break;
        case DataType::ARRAY: {
            auto* aa = sf->mutable_array_data();
            aa->set_element_type(DataTypeCast(sub_schema.ElementType()));
            break;
        }
        default:
            break;
    }
}

// Ensure a nested-Array sub-field's inner-leaf cell carries a typed payload. The server
// rejects a validity-carrying leaf whose oneof payload is nil ("Array validity has no
// typed payload"), so an all-null or empty inner array must still materialize the typed
// message, matching pymilvus payload.SetInParent().
void
EnsureStructScalarLeafPayload(const FieldSchema& sub_schema, proto::schema::ScalarField* leaf) {
    switch (sub_schema.ElementType()) {
        case DataType::BOOL:
            leaf->mutable_bool_data();
            break;
        case DataType::INT8:
        case DataType::INT16:
        case DataType::INT32:
            leaf->mutable_int_data();
            break;
        case DataType::INT64:
            leaf->mutable_long_data();
            break;
        case DataType::FLOAT:
            leaf->mutable_float_data();
            break;
        case DataType::DOUBLE:
            leaf->mutable_double_data();
            break;
        case DataType::VARCHAR:
        case DataType::TEXT:
            leaf->mutable_string_data();
            break;
        default:
            break;
    }
}

void
EnsureStructVectorCellPayload(const FieldSchema& sub_schema, proto::schema::VectorField* vf) {
    switch (sub_schema.FieldDataType()) {
        case DataType::FLOAT_VECTOR:
            vf->mutable_float_vector();
            break;
        case DataType::BINARY_VECTOR:
            vf->mutable_binary_vector();
            break;
        case DataType::FLOAT16_VECTOR:
            vf->mutable_float16_vector();
            break;
        case DataType::BFLOAT16_VECTOR:
            vf->mutable_bfloat16_vector();
            break;
        case DataType::INT8_VECTOR:
            vf->mutable_int8_vector();
            break;
        case DataType::SPARSE_FLOAT_VECTOR:
            vf->mutable_sparse_float_vector();
            break;
        default:
            break;
    }
}

// Ensure the row-based payload message exists for a nullable scalar field. The
// server normalizes the validity bitmap and discards it when the field oneof is
// nil, so an all-null batch must still materialize the typed empty payload,
// matching pymilvus payload.SetInParent().
void
EnsureNullableScalarPayload(const FieldSchema& fs, proto::schema::ScalarField* sf) {
    switch (fs.FieldDataType()) {
        case DataType::BOOL:
            sf->mutable_bool_data();
            break;
        case DataType::INT8:
        case DataType::INT16:
        case DataType::INT32:
            sf->mutable_int_data();
            break;
        case DataType::INT64:
            sf->mutable_long_data();
            break;
        case DataType::FLOAT:
            sf->mutable_float_data();
            break;
        case DataType::DOUBLE:
            sf->mutable_double_data();
            break;
        case DataType::VARCHAR:
        case DataType::TEXT:
        case DataType::TIMESTAMPTZ:
            sf->mutable_string_data();
            break;
        case DataType::GEOMETRY:
            sf->mutable_geometry_wkt_data();
            break;
        case DataType::JSON:
            sf->mutable_json_data();
            break;
        case DataType::ARRAY:
            sf->mutable_array_data()->set_element_type(DataTypeCast(fs.ElementType()));
            break;
        default:
            break;
    }
}

}  // namespace

Status
AppendStructNullRow(const StructFieldSchema& struct_schema, const std::set<std::string>& output_fields,
                    std::map<std::string, proto::schema::FieldData>& proto_sub_fields) {
    for (const auto& sub_schema : struct_schema.Fields()) {
        const auto& sub_name = sub_schema.Name();
        std::string combine_name = CombineStructFieldName(struct_schema.Name(), sub_name);
        if (output_fields.find(combine_name) != output_fields.end()) {
            continue;
        }

        if (IsUnsupportedStructSubFieldType(sub_schema.FieldDataType())) {
            return {StatusCode::NOT_SUPPORTED,
                    "Unsupported struct sub-field type: " + std::to_string(sub_schema.FieldDataType())};
        }

        auto& proto_field = proto_sub_fields[combine_name];
        InitStructSubFieldProto(sub_schema, proto_field);
        AppendStructSubFieldRowMask(false, IsVectorType(sub_schema.FieldDataType()), proto_field);
    }
    return Status::OK();
}

Status
BuildStructSubFieldWhitelist(const std::vector<FieldPartialUpdateOp>* field_ops,
                             std::map<std::string, std::set<std::string>>& whitelist) {
    if (field_ops == nullptr) {
        return Status::OK();
    }
    // A struct field can carry at most one PATH_REPLACE op, which cannot be combined with
    // any other op on the same field, and a non-PATH_REPLACE op must not carry a path
    // (mirroring Java DataUtils.convertFieldOps / pymilvus, which keys field ops by field
    // name). A PATH_REPLACE op targeting a non-struct field is forwarded to the server.
    std::set<std::string> path_replace_fields;
    std::set<std::string> non_path_replace_fields;
    for (const auto& op : *field_ops) {
        const auto& field_name = op.FieldName();
        if (op.GetOpType() == FieldPartialUpdateOp::OpType::PATH_REPLACE) {
            if (!path_replace_fields.insert(field_name).second) {
                return {StatusCode::INVALID_ARGUMENT, "Only one PATH_REPLACE op is supported per field: " + field_name};
            }
            if (non_path_replace_fields.find(field_name) != non_path_replace_fields.end()) {
                return {StatusCode::INVALID_ARGUMENT,
                        "PATH_REPLACE cannot be combined with another op on the same field: " + field_name};
            }
            // Parse [index] or [index][child]; the child group is optional. The index itself
            // is validated by the server; here we only select the operand columns.
            static const std::regex kPathRegex(R"(\[(?:0|[1-9][0-9]*)\](?:\[([^\[\]\s]+)\])?)");
            std::smatch match;
            if (!std::regex_match(op.Path(), match, kPathRegex)) {
                return {StatusCode::INVALID_ARGUMENT,
                        "PATH_REPLACE on struct '" + field_name + "' requires [index] or [index][child]"};
            }
            auto& child_list = whitelist[field_name];
            if (match[1].matched) {
                // a child path selects that child column
                child_list.insert(match[1].str());
            }
            // a whole-element path ([index]) keeps every sub-field: the empty set signals
            // "keep all" to FillStructProtoFields
        } else {
            if (path_replace_fields.find(field_name) != path_replace_fields.end()) {
                return {StatusCode::INVALID_ARGUMENT,
                        "PATH_REPLACE cannot be combined with another op on the same field: " + field_name};
            }
            if (!op.Path().empty()) {
                return {StatusCode::INVALID_ARGUMENT,
                        "path is only supported for PATH_REPLACE on field: " + field_name};
            }
            non_path_replace_fields.insert(field_name);
        }
    }
    return Status::OK();
}

Status
ValidateStructSubFieldWhitelist(const std::vector<StructFieldSchema>& struct_fields,
                                const std::map<std::string, std::set<std::string>>& whitelist) {
    for (const auto& entry : whitelist) {
        if (entry.second.empty()) {
            continue;  // a whole-element [index] path needs no child validation
        }
        auto it = std::find_if(struct_fields.begin(), struct_fields.end(),
                               [&entry](const StructFieldSchema& s) { return s.Name() == entry.first; });
        if (it == struct_fields.end()) {
            continue;  // a PATH_REPLACE op targeting a non-struct field is forwarded to the server
        }
        for (const auto& child : entry.second) {
            if (std::none_of(it->Fields().begin(), it->Fields().end(),
                             [&child](const FieldSchema& f) { return f.Name() == child; })) {
                return {StatusCode::INVALID_ARGUMENT,
                        "PATH_REPLACE child '" + child + "' not found in '" + entry.first + "'"};
            }
        }
    }
    return Status::OK();
}

Status
FillStructProtoFields(const std::vector<nlohmann::json>& dict_list, const StructFieldSchema& struct_schema,
                      const std::set<std::string>& output_fields,
                      std::map<std::string, proto::schema::FieldData>& proto_sub_fields,
                      const std::set<std::string>* sub_field_whitelist) {
    if (dict_list.size() > static_cast<std::size_t>(struct_schema.MaxCapacity())) {
        std::string error_msg = "Array length " + std::to_string(dict_list.size()) + " exceeds max capacity " +
                                std::to_string(struct_schema.MaxCapacity()) +
                                " of struct field: " + struct_schema.Name();
        return {StatusCode::INVALID_ARGUMENT, error_msg};
    }

    // Assume a struct field is named "st", sub fields are "name" and "vector", the vector field could be BM25 output.
    // The output_fields contains "st[vector]" means this vector field is no need to be inputed by insert().
    // proto_sub_fields contains a key "st[vector]", value is proto::schema::FieldData
    for (const auto& sub_schema : struct_schema.Fields()) {
        const auto& sub_name = sub_schema.Name();
        // PATH_REPLACE child operands only carry the selected child column; an empty
        // whitelist means a whole-element path ([index]) that keeps every sub-field.
        if (sub_field_whitelist != nullptr && !sub_field_whitelist->empty() &&
            sub_field_whitelist->find(sub_name) == sub_field_whitelist->end()) {
            continue;
        }
        std::string combine_name = CombineStructFieldName(struct_schema.Name(), sub_name);
        if (output_fields.find(combine_name) != output_fields.end()) {
            continue;
        }

        if (IsUnsupportedStructSubFieldType(sub_schema.FieldDataType())) {
            return {StatusCode::NOT_SUPPORTED,
                    "Unsupported struct sub-field type: " + std::to_string(sub_schema.FieldDataType())};
        }

        bool isVectorType = IsVectorType(sub_schema.FieldDataType());
        bool element_nullable = sub_schema.IsElementNullable() || sub_schema.IsNullable();

        proto::schema::FieldData fd;
        if (isVectorType) {
            auto* vf = fd.mutable_vectors();
            vf->set_dim(static_cast<int64_t>(sub_schema.Dimension()));
            for (const auto& dict : dict_list) {
                nlohmann::json field_value;
                if (dict.contains(sub_name)) {
                    field_value = dict[sub_name];
                }
                auto status = CheckAndSetStructVectorValue(field_value, sub_schema, vf, element_nullable);
                if (!status.IsOk()) {
                    return status;
                }
            }
            EnsureStructVectorCellPayload(sub_schema, vf);
        } else {
            auto* sf = fd.mutable_scalars();
            const bool is_array_subfield = sub_schema.FieldDataType() == DataType::ARRAY;
            // For a nested Array sub-field the value itself may be null (array_nullable) and its
            // leaves may be null (leaf_nullable). For plain scalar sub-fields element nullability
            // is the sub-field's nullable flag.
            const bool array_nullable = is_array_subfield ? sub_schema.IsNullable() : element_nullable;
            const bool leaf_nullable = is_array_subfield ? sub_schema.IsElementNullable() : element_nullable;
            for (const auto& dict : dict_list) {
                nlohmann::json field_value;
                if (dict.contains(sub_name)) {
                    field_value = dict[sub_name];
                }
                auto status = CheckAndSetStructScalarValue(field_value, sub_schema, sf, array_nullable, leaf_nullable);
                if (!status.IsOk()) {
                    return status;
                }
            }
            EnsureStructScalarCellPayload(sub_schema, sf);
        }

        proto::schema::FieldData& proto_field = proto_sub_fields[combine_name];
        InitStructSubFieldProto(sub_schema, proto_field);
        if (struct_schema.IsNullable()) {
            // nullable struct: every sub-field carries the shared row mask, even when no
            // row is null, matching the pymilvus/Java write layout
            AppendStructSubFieldRowMask(true, isVectorType, proto_field);
        }
        if (isVectorType) {
            proto_field.mutable_vectors()->mutable_vector_array()->add_data()->CopyFrom(fd.vectors());
        } else {
            proto_field.mutable_scalars()->mutable_array_data()->add_data()->CopyFrom(fd.scalars());
        }
    }

    return Status::OK();
}

Status
CreateProtoStructData(const FieldDataPtr& column, const StructFieldSchema& struct_schema,
                      const std::set<std::string>& output_fields, proto::schema::FieldData& field_data,
                      const std::map<std::string, std::set<std::string>>* sub_field_whitelist) {
    auto actual_data = std::dynamic_pointer_cast<StructFieldData>(column);
    if (actual_data == nullptr) {
        return {StatusCode::INVALID_ARGUMENT, "Illegal null pointer for field: " + struct_schema.Name()};
    }

    const auto& rows = actual_data->Data();
    const std::set<std::string>* whitelist = nullptr;
    if (sub_field_whitelist != nullptr) {
        auto it = sub_field_whitelist->find(struct_schema.Name());
        if (it != sub_field_whitelist->end()) {
            // a PATH_REPLACE op targets this struct: reject null/missing operand rows so the
            // operation does not silently degrade into a null struct row
            whitelist = &it->second;
        }
    }
    std::map<std::string, proto::schema::FieldData> proto_fields;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (actual_data->IsNull(i)) {
            if (whitelist != nullptr) {
                return {StatusCode::INVALID_ARGUMENT, "PATH_REPLACE requires an operand for struct field '" +
                                                          struct_schema.Name() + "' in every row, got a null value"};
            }
            if (!struct_schema.IsNullable()) {
                return {StatusCode::INVALID_ARGUMENT,
                        "The value of struct field: " + struct_schema.Name() + " cannot be null."};
            }
            // a whole null struct row: mark the shared row mask and add no data cell
            auto status = AppendStructNullRow(struct_schema, output_fields, proto_fields);
            if (!status.IsOk()) {
                return status;
            }
            continue;
        }
        if (whitelist != nullptr) {
            // a PATH_REPLACE operand is a single-element array (both [index] and
            // [index][child]); a child path must also explicitly carry every selected child
            // key, mirroring the row-based upsert path
            const auto& operand = rows[i];
            if (operand.size() != 1) {
                return {StatusCode::INVALID_ARGUMENT, "PATH_REPLACE requires exactly one element for struct field '" +
                                                          struct_schema.Name() + "' in every row"};
            }
            for (const auto& child : *whitelist) {
                if (!operand.front().is_object() || !operand.front().contains(child)) {
                    return {StatusCode::INVALID_ARGUMENT, "PATH_REPLACE operand for struct field '" +
                                                              struct_schema.Name() +
                                                              "' must explicitly contain child '" + child + "'"};
                }
            }
        }
        auto status = FillStructProtoFields(rows[i], struct_schema, output_fields, proto_fields, whitelist);
        if (!status.IsOk()) {
            return status;
        }
    }

    field_data.set_field_name(struct_schema.Name());
    field_data.set_type(proto::schema::DataType::ArrayOfStruct);
    auto struct_array = field_data.mutable_struct_arrays();
    for (const auto& sub_schema : struct_schema.Fields()) {
        std::string combine_name = CombineStructFieldName(struct_schema.Name(), sub_schema.Name());
        auto it = proto_fields.find(combine_name);
        if (it != proto_fields.end()) {
            struct_array->add_fields()->CopyFrom(it->second);
        }
    }

    return Status::OK();
}

Status
CreateProtoFieldDatas(const CollectionSchema& collection_schema, const std::vector<FieldDataPtr>& columns,
                      std::vector<proto::schema::FieldData>& rpc_fields,
                      const std::vector<FieldPartialUpdateOp>* field_ops) {
    std::map<std::string, FieldSchema> normal_fields;
    for (const auto& schema : collection_schema.Fields()) {
        normal_fields.insert(std::make_pair(schema.Name(), schema));
    }
    std::map<std::string, StructFieldSchema> struct_fields;
    for (const auto& schema : collection_schema.StructFields()) {
        struct_fields.insert(std::make_pair(schema.Name(), schema));
    }

    std::set<std::string> output_fields;
    GetOutputFields(collection_schema, output_fields);

    // a PATH_REPLACE child path selects only the targeted child column; the whitelist is
    // shared with the row-based upsert path
    std::map<std::string, std::set<std::string>> sub_field_whitelist;
    auto status = BuildStructSubFieldWhitelist(field_ops, sub_field_whitelist);
    if (!status.IsOk()) {
        return status;
    }
    std::vector<StructFieldSchema> struct_field_list;
    struct_field_list.reserve(struct_fields.size());
    for (const auto& pair : struct_fields) {
        struct_field_list.push_back(pair.second);
    }
    status = ValidateStructSubFieldWhitelist(struct_field_list, sub_field_whitelist);
    if (!status.IsOk()) {
        return status;
    }

    auto enable_dynamic_field = collection_schema.EnableDynamicField();
    for (const auto& column : columns) {
        if (output_fields.find(column->Name()) != output_fields.end()) {
            continue;  // function output fields, ignore
        }

        auto it_normal = normal_fields.find(column->Name());
        if (it_normal != normal_fields.end()) {
            FieldSchemaPtr schema_ptr = std::make_shared<FieldSchema>(it_normal->second);  // this is a schema copy
            FieldDataSchema bridge(column, schema_ptr);
            proto::schema::FieldData proto_data;
            status = CreateProtoFieldData(bridge, proto_data);
            if (!status.IsOk()) {
                return status;
            }
            if (enable_dynamic_field && column->Name() == DYNAMIC_FIELD) {
                proto_data.set_is_dynamic(true);
            }
            rpc_fields.emplace_back(std::move(proto_data));
            continue;
        }

        auto it_struct = struct_fields.find(column->Name());
        if (it_struct != struct_fields.end()) {
            proto::schema::FieldData proto_data;
            status = CreateProtoStructData(column, it_struct->second, output_fields, proto_data, &sub_field_whitelist);
            if (!status.IsOk()) {
                return status;
            }
            rpc_fields.emplace_back(std::move(proto_data));
            continue;
        }
    }

    return Status::OK();
}

IDArray
CreateIDArray(const proto::schema::IDs& ids) {
    if (ids.has_int_id()) {
        std::vector<int64_t> int_array;
        auto& int_ids = ids.int_id();
        int_array.reserve(int_ids.data_size());
        std::copy(int_ids.data().begin(), int_ids.data().end(), std::back_inserter(int_array));
        return IDArray(int_array);
    } else {
        std::vector<std::string> str_array;
        auto& str_ids = ids.str_id();
        str_array.reserve(str_ids.data_size());
        std::copy(str_ids.data().begin(), str_ids.data().end(), std::back_inserter(str_array));
        return IDArray(str_array);
    }
}

Status
CheckAndSetBinaryVector(const nlohmann::json& obj, const FieldSchema& fs, proto::schema::VectorField* vf) {
    if (!obj.is_array()) {
        std::string err_msg = "Value type should be array for field: " + fs.Name();
        return {StatusCode::INVALID_ARGUMENT, err_msg};
    }
    if (obj.size() * 8 != static_cast<std::size_t>(fs.Dimension())) {
        std::string err_msg = "Array length is not equal to dimension/8 for field: " + fs.Name();
        return {StatusCode::INVALID_ARGUMENT, err_msg};
    }

    vf->set_dim(fs.Dimension());
    auto data = vf->mutable_binary_vector();
    for (const auto& ele : obj) {
        if (ele.is_number_integer() || ele.is_number_unsigned()) {
            auto val = ele.get<int64_t>();
            auto status = CheckValueRange<int64_t, uint8_t>(val, fs.Name());
            if (!status.IsOk()) {
                return status;
            }
            data->push_back(static_cast<uint8_t>(val));
        } else {
            std::string err_msg = "Value should be int8 for field: " + fs.Name();
            return {StatusCode::INVALID_ARGUMENT, err_msg};
        }
    }
    return Status::OK();
}

Status
CheckAndSetFloatVector(const nlohmann::json& obj, const FieldSchema& fs, proto::schema::VectorField* vf) {
    if (!obj.is_array()) {
        std::string err_msg = "Value type should be array for field: " + fs.Name();
        return {StatusCode::INVALID_ARGUMENT, err_msg};
    }
    if (obj.size() != static_cast<std::size_t>(fs.Dimension())) {
        std::string err_msg = "Array length is not equal to dimension for field: " + fs.Name();
        return {StatusCode::INVALID_ARGUMENT, err_msg};
    }

    vf->set_dim(fs.Dimension());
    auto data = vf->mutable_float_vector()->mutable_data();
    for (const auto& ele : obj) {
        if (!ele.is_number_float()) {
            std::string err_msg = "Element value should be float for field: " + fs.Name();
            return {StatusCode::INVALID_ARGUMENT, err_msg};
        }
        data->Add(ele.get<float>());
    }
    return Status::OK();
}

Status
CheckAndSetSparseFloatVector(const nlohmann::json& obj, const FieldSchema& fs, proto::schema::VectorField* vf) {
    std::map<uint32_t, float> pairs;
    auto status = ParseSparseFloatVector(obj, fs.Name(), pairs);
    if (!status.IsOk()) {
        return status;
    }

    // convert indices/values to binary
    // indices are uint32_t type but the protobuf only has int32/int64, so we use int32 to store
    // the binary of uint32_t as both of them are 4 bits width.
    // value type is float 4 bits width, each pair of index/value is 8 bits, the binary length is N * 8 bits.
    auto contents = vf->mutable_sparse_float_vector()->add_contents();
    contents->reserve(pairs.size() * 8);
    for (auto& pair : pairs) {
        auto p1 = reinterpret_cast<const char*>(&pair.first);
        contents->append(p1, sizeof(uint32_t));

        auto p2 = reinterpret_cast<const char*>(&pair.second);
        contents->append(p2, sizeof(float));
    }

    return Status::OK();
}

Status
CheckAndSetFloat16Vector(const nlohmann::json& obj, const FieldSchema& fs, proto::schema::VectorField* vf) {
    if (!obj.is_array()) {
        std::string err_msg = "Value type should be array for field: " + fs.Name();
        return {StatusCode::INVALID_ARGUMENT, err_msg};
    }
    if (obj.size() != static_cast<std::size_t>(fs.Dimension())) {
        std::string err_msg = "Array length is not equal to dimension for field: " + fs.Name();
        return {StatusCode::INVALID_ARGUMENT, err_msg};
    }

    bool is_bf16 = (fs.FieldDataType() == DataType::BFLOAT16_VECTOR);
    vf->set_dim(fs.Dimension());
    auto data = is_bf16 ? vf->mutable_bfloat16_vector() : vf->mutable_float16_vector();
    data->reserve(fs.Dimension() * 2);
    for (const auto& ele : obj) {
        if (!ele.is_number_float()) {
            std::string err_msg = "Element value should be float for field: " + fs.Name();
            return {StatusCode::INVALID_ARGUMENT, err_msg};
        }

        float fval = ele.get<float>();
        // check value range
        // float16, the range is [-65504, +65504]
        // bfloat16, the range is almost equal to float32, no need to check
        if (!is_bf16 && (fval < -65504.0 || fval > 65504.0)) {
            std::string err_msg = "Value should be in range [-65504, 65504] for field: " + fs.Name();
            return {StatusCode::INVALID_ARGUMENT, err_msg};
        }
        uint16_t val = is_bf16 ? F32toBF16(fval) : F32toF16(fval);
        auto p = reinterpret_cast<int8_t*>(&val);
        data->push_back(p[0]);
        data->push_back(p[1]);
    }
    return Status::OK();
}

Status
CheckAndSetInt8Vector(const nlohmann::json& obj, const FieldSchema& fs, proto::schema::VectorField* vf) {
    if (!obj.is_array()) {
        std::string err_msg = "Value type should be array for field: " + fs.Name();
        return {StatusCode::INVALID_ARGUMENT, err_msg};
    }
    if (obj.size() != static_cast<std::size_t>(fs.Dimension())) {
        std::string err_msg = "Array length is not equal to dimension for field: " + fs.Name();
        return {StatusCode::INVALID_ARGUMENT, err_msg};
    }

    vf->set_dim(fs.Dimension());
    auto data = vf->mutable_int8_vector();
    data->reserve(fs.Dimension());
    for (const auto& ele : obj) {
        if (!ele.is_number_integer() && !ele.is_number_unsigned()) {
            std::string err_msg = "Element value should be integer for field: " + fs.Name();
            return {StatusCode::INVALID_ARGUMENT, err_msg};
        }

        auto val = ele.get<int16_t>();  // get as int16_t to cover int8/uint8
        // check value range
        // int8, the range is [-128, +127]
        if (val < -128 || val > 127) {
            std::string err_msg = "Value should be in range [-128, 127] for field: " + fs.Name();
            return {StatusCode::INVALID_ARGUMENT, err_msg};
        }
        data->push_back(static_cast<int8_t>(val));
    }
    return Status::OK();
}

Status
CheckAndSetArray(const nlohmann::json& obj, const FieldSchema& fs, proto::schema::ArrayArray* aa) {
    if (!obj.is_array()) {
        return {StatusCode::INVALID_ARGUMENT, "Value type should be array for field: " + fs.Name()};
    }
    if (obj.size() > static_cast<std::size_t>(fs.MaxCapacity())) {
        std::string error_msg =
            "Array length " + std::to_string(obj.size()) + " exceeds max capacity of field: " + fs.Name();
        return {StatusCode::INVALID_ARGUMENT, error_msg};
    }
    if (aa->element_type() == proto::schema::DataType::None) {
        aa->set_element_type(DataTypeCast(fs.ElementType()));
    }
    auto scalars = aa->add_data();
    for (const auto& ele : obj) {
        auto status = CheckAndSetScalar(ele, fs, scalars, true);
        if (!status.IsOk()) {
            return status;
        }
    }
    return Status::OK();
}

Status
CheckAndSetNullableDefaultScalar(const nlohmann::json& obj, const FieldSchema& fs, proto::schema::FieldData& fd) {
    // nullable and default value check
    // 1. if the field is nullable, user can input json_null/json_object(for row-based insert)
    //    1) if user input json_null, this value is replaced by default value
    //    2) if user input json_object, infer this value by type
    // 2. if the field is not nullable, user can input json_null/json_object(for row-based insert)
    //    1) if user input json_null, and default value is null, throw error
    //    2) if user input json_null, and default value is not null, this value is replaced by default value
    //    3) if user input json_object, infer this value by type
    nlohmann::json temp_obj = obj;
    if (fs.IsNullable()) {
        if (temp_obj.is_null()) {
            temp_obj = fs.DefaultValue();  // 1.1
        }
    } else {
        if (temp_obj.is_null()) {
            if (fs.DefaultValue().is_null()) {
                std::string msg = "Field " + fs.Name() + " is not nullable but the input value is null";
                return {StatusCode::INVALID_ARGUMENT, msg};  // 2.1
            } else {
                temp_obj = fs.DefaultValue();  // 2.2
            }
        }
    }

    // assume we have a value list [1, 2, null, 3, null, 4]
    // the fd.valid_data is [true, true, false, true, false, true]
    // the fd.scalars is [1, 2, 3, 4]
    bool valid = !temp_obj.is_null();
    fd.mutable_valid_data()->Add(valid);

    // the fd.scalars only stores non-null values
    if (temp_obj.is_null()) {
        // an all-null batch must still carry the typed empty payload, otherwise
        // the server discards the validity bitmap and rejects the write with 1100
        EnsureNullableScalarPayload(fs, fd.mutable_scalars());
        return Status::OK();
    }

    return CheckAndSetScalar(temp_obj, fs, fd.mutable_scalars(), false);
}

Status
CheckAndSetScalar(const nlohmann::json& obj, const FieldSchema& fs, proto::schema::ScalarField* sf, bool is_array) {
    DataType dt = is_array ? fs.ElementType() : fs.FieldDataType();
    const std::string msg_prefix =
        is_array ? fs.Name() + " element type should be " : fs.Name() + " value type should be ";
    switch (dt) {
        case DataType::BOOL: {
            auto scalars = sf->mutable_bool_data()->mutable_data();
            if (!obj.is_boolean()) {
                return {StatusCode::INVALID_ARGUMENT, msg_prefix + "bool"};
            }
            scalars->Add(obj.get<bool>());
            break;
        }
        case DataType::INT8:
        case DataType::INT16:
        case DataType::INT32: {
            if (!obj.is_number_integer() && !obj.is_number_unsigned()) {
                return {StatusCode::INVALID_ARGUMENT, msg_prefix + "integer"};
            }
            auto val = obj.get<int64_t>();
            auto scalars = sf->mutable_int_data()->mutable_data();
            if (dt == DataType::INT8) {
                auto status = CheckValueRange<int64_t, int8_t>(val, fs.Name());
                if (!status.IsOk()) {
                    return status;
                }
                scalars->Add(static_cast<int8_t>(val));
            } else if (dt == DataType::INT16) {
                auto status = CheckValueRange<int64_t, int16_t>(val, fs.Name());
                if (!status.IsOk()) {
                    return status;
                }
                scalars->Add(static_cast<int16_t>(val));
            } else if (dt == DataType::INT32) {
                auto status = CheckValueRange<int64_t, int32_t>(val, fs.Name());
                if (!status.IsOk()) {
                    return status;
                }
                scalars->Add(static_cast<int32_t>(val));
            }
            break;
        }
        case DataType::INT64: {
            if (!obj.is_number_integer() && !obj.is_number_unsigned()) {
                return {StatusCode::INVALID_ARGUMENT, msg_prefix + "integer"};
            }
            auto scalars = sf->mutable_long_data()->mutable_data();
            scalars->Add(obj.get<int64_t>());
            break;
        }
        case DataType::FLOAT: {
            if (!obj.is_number()) {
                return {StatusCode::INVALID_ARGUMENT, msg_prefix + "numeric"};
            }
            auto val = obj.get<double>();
            auto scalars = sf->mutable_float_data()->mutable_data();
            auto status = CheckValueRange<double, float>(val, fs.Name());
            if (!status.IsOk()) {
                return status;
            }
            scalars->Add(obj.get<float>());
            break;
        }
        case DataType::DOUBLE: {
            if (!obj.is_number()) {
                return {StatusCode::INVALID_ARGUMENT, msg_prefix + "numeric"};
            }
            auto scalars = sf->mutable_double_data()->mutable_data();
            scalars->Add(obj.get<double>());
            break;
        }
        case DataType::VARCHAR:
            return CheckAndSetStringScalarValue(obj, fs, sf->mutable_string_data()->mutable_data(), msg_prefix, true);
        case DataType::TIMESTAMPTZ:
            // TIMESTAMPTZ is a scalar string-backed type but is not supported as an ARRAY element
            if (is_array) {
                return {StatusCode::NOT_SUPPORTED, "TIMESTAMPTZ is not supported as an array element"};
            }
            return CheckAndSetStringScalarValue(obj, fs, sf->mutable_string_data()->mutable_data(), msg_prefix, true);
        case DataType::GEOMETRY:
            // GEOMETRY is a scalar string-backed type but is not supported as an ARRAY element
            if (is_array) {
                return {StatusCode::NOT_SUPPORTED, "GEOMETRY is not supported as an array element"};
            }
            return CheckAndSetStringScalarValue(obj, fs, sf->mutable_geometry_wkt_data()->mutable_data(), msg_prefix,
                                                true);
        case DataType::TEXT:
            // Text field value type must be String, without max_length restriction
            return CheckAndSetStringScalarValue(obj, fs, sf->mutable_string_data()->mutable_data(), msg_prefix, false);
        case DataType::JSON: {
            if (!obj.is_object() && !obj.is_array() && !obj.is_primitive()) {
                return {StatusCode::INVALID_ARGUMENT, msg_prefix + "JSON"};
            }
            // for dynamic field, the json must be a dict
            // for the case user explicitly input $meta like {"id": 1, "vector": [], "$meta": {}}
            if (fs.Name() == DYNAMIC_FIELD && !obj.is_object()) {
                return {StatusCode::INVALID_ARGUMENT, "'$meta' value must be a JSON dict"};
            }
            auto scalars = sf->mutable_json_data()->mutable_data();
            scalars->Add(obj.dump());
            break;
        }
        case DataType::ARRAY: {
            if (is_array) {
                return {StatusCode::INVALID_ARGUMENT, "Not allow nested array for field: " + fs.Name()};
            }
            auto status = CheckAndSetArray(obj, fs, sf->mutable_array_data());
            if (!status.IsOk()) {
                return status;
            }
            break;
        }
        default: {
            std::string type_name = std::to_string(static_cast<int>(dt));
            std::string err_msg = is_array ? type_name + " is not supportted for field " + fs.Name()
                                           : type_name + " is not supportted in collection schema";
            return {StatusCode::INVALID_ARGUMENT, err_msg};
        }
    }
    return Status::OK();
}

Status
CheckAndSetFieldValue(const nlohmann::json& obj, const FieldSchema& fs, proto::schema::FieldData& fd) {
    DataType dt = fs.FieldDataType();
    fd.set_field_name(fs.Name());
    fd.set_type(DataTypeCast(dt));
    if (IsVectorType(dt) && fs.IsNullable()) {
        const bool valid = !obj.is_null();
        fd.mutable_valid_data()->Add(valid);
        if (!valid) {
            fd.mutable_vectors()->set_dim(fs.Dimension());
            return Status::OK();
        }
    }
    switch (dt) {
        case DataType::BINARY_VECTOR: {
            auto status = CheckAndSetBinaryVector(obj, fs, fd.mutable_vectors());
            if (!status.IsOk()) {
                return status;
            }
            break;
        }
        case DataType::FLOAT_VECTOR: {
            auto status = CheckAndSetFloatVector(obj, fs, fd.mutable_vectors());
            if (!status.IsOk()) {
                return status;
            }
            break;
        }
        case DataType::SPARSE_FLOAT_VECTOR: {
            auto status = CheckAndSetSparseFloatVector(obj, fs, fd.mutable_vectors());
            if (!status.IsOk()) {
                return status;
            }
            break;
        }
        case DataType::FLOAT16_VECTOR:
        case DataType::BFLOAT16_VECTOR: {
            auto status = CheckAndSetFloat16Vector(obj, fs, fd.mutable_vectors());
            if (!status.IsOk()) {
                return status;
            }
            break;
        }
        case DataType::INT8_VECTOR: {
            auto status = CheckAndSetInt8Vector(obj, fs, fd.mutable_vectors());
            if (!status.IsOk()) {
                return status;
            }
            break;
        }
        default:
            if (fs.IsNullable() || !fs.DefaultValue().is_null()) {
                return CheckAndSetNullableDefaultScalar(obj, fs, fd);
            } else {
                return CheckAndSetScalar(obj, fs, fd.mutable_scalars(), false);
            }
    }
    return Status::OK();
}

Status
CheckAndSetRowData(const EntityRows& rows, const CollectionSchema& schema, bool is_upsert, bool partial_upsert,
                   std::vector<proto::schema::FieldData>& rpc_fields,
                   const std::vector<FieldPartialUpdateOp>* field_ops) {
    std::set<std::string> output_fields;
    GetOutputFields(schema, output_fields);

    const std::vector<StructFieldSchema>& struct_fields = schema.StructFields();

    // Build a per-struct sub-field whitelist from PATH_REPLACE ops: a child path
    // ([index][child]) sends only the selected child column, while a whole-element
    // path ([index]) keeps every sub-field. The index itself is validated by the
    // server; here we only select the operand columns and validate the operand shape.
    std::map<std::string, std::set<std::string>> path_replace_whitelist;
    auto status = BuildStructSubFieldWhitelist(field_ops, path_replace_whitelist);
    if (!status.IsOk()) {
        return status;
    }
    status = ValidateStructSubFieldWhitelist(struct_fields, path_replace_whitelist);
    if (!status.IsOk()) {
        return status;
    }

    const std::vector<FieldSchema>& normal_fields = schema.Fields();
    std::set<std::string> field_names;
    for (const auto& field_schema : normal_fields) {
        field_names.insert(field_schema.Name());
    }
    for (const auto& field_schema : struct_fields) {
        field_names.insert(field_schema.Name());
    }
    std::map<std::string, proto::schema::FieldData> proto_fields;
    std::map<std::string, size_t> field_counts;

    // add a dynamic field into the output list if it is enabled
    if (schema.EnableDynamicField()) {
        proto::schema::FieldData dy;
        dy.set_field_name(DYNAMIC_FIELD);
        dy.set_type(proto::schema::DataType::JSON);
        dy.set_is_dynamic(true);
        proto_fields[DYNAMIC_FIELD] = dy;
    }

    for (auto i = 0; i < rows.size(); i++) {
        const auto& row = rows[i];
        if (!row.is_object()) {
            return {StatusCode::INVALID_ARGUMENT,
                    "The No." + std::to_string(i) + " input row is not a JSON dict object"};
        }

        for (auto it = row.begin(); it != row.end(); ++it) {
            const auto& name = it.key();
            if (output_fields.find(name) != output_fields.end()) {
                return {StatusCode::DATA_UNMATCH_SCHEMA, "Function output field cannot be provided: " + name};
            }
            if (field_names.find(name) == field_names.end()) {
                if (partial_upsert) {
                    for (const auto& struct_schema : struct_fields) {
                        const auto is_sub_field = std::any_of(
                            struct_schema.Fields().begin(), struct_schema.Fields().end(),
                            [&name, &struct_schema](const FieldSchema& sub_schema) {
                                return name == CombineStructFieldName(struct_schema.Name(), sub_schema.Name());
                            });
                        if (is_sub_field) {
                            return {StatusCode::INVALID_ARGUMENT,
                                    "Partial struct update is not supported for struct sub-field: " + name};
                        }
                    }
                }
                if (!schema.EnableDynamicField()) {
                    return {StatusCode::DATA_UNMATCH_SCHEMA, "Not a valid field: " + name};
                }
                continue;
            }
            ++field_counts[name];
        }

        // process values for normal fields
        auto status =
            ProcessNormalFieldValues(row, normal_fields, output_fields, is_upsert, partial_upsert, proto_fields);
        if (!status.IsOk()) {
            return status;
        }

        // process values for struct fields
        status = ProcessStructFieldValues(row, struct_fields, output_fields, partial_upsert, proto_fields,
                                          &path_replace_whitelist);
        if (!status.IsOk()) {
            return status;
        }

        // process values for dynamic fields
        if (schema.EnableDynamicField()) {
            nlohmann::json dynamic = nlohmann::json::object();
            for (auto it = row.begin(); it != row.end(); ++it) {
                if (field_names.find(it.key()) == field_names.end()) {
                    dynamic[it.key()] = it.value();
                }
            }
            auto sf = proto_fields[DYNAMIC_FIELD].mutable_scalars();
            auto scalars = sf->mutable_json_data()->mutable_data();
            scalars->Add(dynamic.dump());
        }
    }

    if (!is_upsert) {
        for (const auto& field_schema : normal_fields) {
            if (!field_schema.IsPrimaryKey() || !field_schema.AutoID()) {
                continue;
            }
            auto it = field_counts.find(field_schema.Name());
            if (it != field_counts.end() && it->second != rows.size()) {
                return {StatusCode::INVALID_ARGUMENT, "The row count of input fields is inconsistent"};
            }
        }
    }

    if (partial_upsert) {
        for (const auto& pair : field_counts) {
            if (pair.second != rows.size()) {
                return {StatusCode::INVALID_ARGUMENT, "The row count of partial update fields is inconsistent"};
            }
        }
    }

    // the proto_fields contains FieldData of normal fields and sub fields of struct fields, and dynamic field.
    // put normal fields and struct fields respectively
    for (const auto& field_schema : normal_fields) {
        auto it = proto_fields.find(field_schema.Name());
        if (it != proto_fields.end()) {
            rpc_fields.emplace_back(std::move(it->second));
        }
    }
    for (const auto& struct_schema : struct_fields) {
        // a nullable struct whose key is missing in every row still writes null rows, so
        // emit the struct field when any sub-field accumulated data even if the name was
        // never present in the input rows
        bool emitted = field_counts.find(struct_schema.Name()) != field_counts.end();
        if (!emitted) {
            for (const auto& sub_schema : struct_schema.Fields()) {
                if (proto_fields.find(CombineStructFieldName(struct_schema.Name(), sub_schema.Name())) !=
                    proto_fields.end()) {
                    emitted = true;
                    break;
                }
            }
        }
        if (!emitted) {
            continue;
        }
        proto::schema::FieldData field_data;
        field_data.set_field_name(struct_schema.Name());
        field_data.set_type(proto::schema::DataType::ArrayOfStruct);
        auto struct_array = field_data.mutable_struct_arrays();
        for (const auto& sub_schema : struct_schema.Fields()) {
            std::string combine_name = CombineStructFieldName(struct_schema.Name(), sub_schema.Name());
            auto it = proto_fields.find(combine_name);
            if (it != proto_fields.end()) {
                struct_array->add_fields()->CopyFrom(it->second);
            }
        }
        rpc_fields.emplace_back(std::move(field_data));
    }

    if (proto_fields.find(DYNAMIC_FIELD) != proto_fields.end()) {
        rpc_fields.emplace_back(std::move(proto_fields[DYNAMIC_FIELD]));
    }

    return Status::OK();
}

void
FillDmlCost(const proto::common::Status& status, DmlResults& results) {
    const auto& extra_info = status.extra_info();
    const auto cost_it = extra_info.find("report_value");
    if (cost_it == extra_info.end()) {
        return;
    }
    try {
        results.SetCost(std::stoll(cost_it->second));
    } catch (...) {
    }
}

}  // namespace milvus
