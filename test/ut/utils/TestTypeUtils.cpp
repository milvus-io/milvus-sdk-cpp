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

#include <gmock/gmock.h>

#include <cstdint>
#include <vector>

#include "milvus/types/CompactionState.h"
#include "utils/CompareUtils.h"
#include "utils/DmlUtils.h"
#include "utils/DqlUtils.h"
#include "utils/TypeUtils.h"

using ::testing::ElementsAre;

class TypeUtilsTest : public ::testing::Test {};

TEST_F(TypeUtilsTest, FieldPartialUpdateOpTypeCast) {
    using OpType = milvus::FieldPartialUpdateOp::OpType;
    using ProtoOp = milvus::proto::schema::FieldPartialUpdateOp;

    EXPECT_EQ(milvus::FieldPartialUpdateOpTypeCast(OpType::REPLACE), ProtoOp::REPLACE);
    EXPECT_EQ(milvus::FieldPartialUpdateOpTypeCast(OpType::ARRAY_APPEND), ProtoOp::ARRAY_APPEND);
    EXPECT_EQ(milvus::FieldPartialUpdateOpTypeCast(OpType::ARRAY_REMOVE), ProtoOp::ARRAY_REMOVE);
    EXPECT_EQ(static_cast<int>(milvus::FieldPartialUpdateOpTypeCast(static_cast<OpType>(99))), 99);
}

TEST_F(TypeUtilsTest, WriteConditionCast) {
    using Op = milvus::WriteCondition::Op;
    using ProtoOp = milvus::proto::milvus::WriteCondition;
    using Missing = milvus::WriteCondition::MissingRowPolicy;

    EXPECT_EQ(milvus::WriteConditionOpCast(Op::GT), ProtoOp::GT);
    EXPECT_EQ(milvus::WriteConditionOpCast(Op::GTE), ProtoOp::GTE);
    EXPECT_EQ(static_cast<int>(milvus::WriteConditionOpCast(static_cast<Op>(99))), 99);

    EXPECT_EQ(milvus::WriteConditionMissingRowPolicyCast(Missing::INSERT_IF_MISSING), ProtoOp::INSERT_IF_MISSING);
    EXPECT_EQ(milvus::WriteConditionMissingRowPolicyCast(Missing::SKIP_IF_MISSING), ProtoOp::SKIP_IF_MISSING);
    EXPECT_EQ(milvus::WriteConditionMissingRowPolicyCast(Missing::ERROR_IF_MISSING), ProtoOp::ERROR_IF_MISSING);
    EXPECT_EQ(static_cast<int>(milvus::WriteConditionMissingRowPolicyCast(static_cast<Missing>(99))), 99);
}

TEST_F(TypeUtilsTest, BoolFieldCompare) {
    const std::string field_name = "foo";
    milvus::BoolFieldData bool_field{field_name, std::vector<bool>{false, true}};
    milvus::proto::schema::FieldData proto_field;
    proto_field.set_type(milvus::proto::schema::DataType::Bool);
    proto_field.set_field_name("_");
    EXPECT_FALSE(proto_field == bool_field);

    proto_field.set_field_name(field_name);
    proto_field.mutable_vectors();
    EXPECT_FALSE(proto_field == bool_field);

    auto scalars = proto_field.mutable_scalars();
    scalars->mutable_float_data();
    EXPECT_FALSE(proto_field == bool_field);

    auto bool_scalars = scalars->mutable_bool_data();
    bool_scalars->add_data(false);
    EXPECT_FALSE(proto_field == bool_field);

    bool_scalars->add_data(true);
    EXPECT_TRUE(proto_field == bool_field);
}

TEST_F(TypeUtilsTest, Int8FieldCompare) {
    const std::string field_name = "foo";
    milvus::Int8FieldData int8_field{field_name, std::vector<int8_t>{1, 2}};
    milvus::proto::schema::FieldData proto_field;
    proto_field.set_type(milvus::proto::schema::DataType::Int8);
    proto_field.set_field_name("_");
    EXPECT_FALSE(proto_field == int8_field);

    proto_field.set_field_name(field_name);
    proto_field.mutable_vectors();
    EXPECT_FALSE(proto_field == int8_field);

    auto scalars = proto_field.mutable_scalars();
    scalars->mutable_float_data();
    EXPECT_FALSE(proto_field == int8_field);

    auto int_scalars = scalars->mutable_int_data();
    int_scalars->add_data(1);
    EXPECT_FALSE(proto_field == int8_field);

    int_scalars->add_data(2);
    EXPECT_TRUE(proto_field == int8_field);
}

TEST_F(TypeUtilsTest, Int16FieldCompare) {
    const std::string field_name = "foo";
    milvus::Int16FieldData int16_field{field_name, std::vector<int16_t>{1, 2}};
    milvus::proto::schema::FieldData proto_field;
    proto_field.set_type(milvus::proto::schema::DataType::Int16);
    proto_field.set_field_name("_");
    EXPECT_FALSE(proto_field == int16_field);

    proto_field.set_field_name(field_name);
    proto_field.mutable_vectors();
    EXPECT_FALSE(proto_field == int16_field);

    auto scalars = proto_field.mutable_scalars();
    scalars->mutable_float_data();
    EXPECT_FALSE(proto_field == int16_field);

    auto int_scalars = scalars->mutable_int_data();
    int_scalars->add_data(1);
    EXPECT_FALSE(proto_field == int16_field);

    int_scalars->add_data(2);
    EXPECT_TRUE(proto_field == int16_field);
}

TEST_F(TypeUtilsTest, Int32FieldCompare) {
    const std::string field_name = "foo";
    milvus::Int32FieldData int32_field{field_name, std::vector<int32_t>{1, 2}};
    milvus::proto::schema::FieldData proto_field;
    proto_field.set_type(milvus::proto::schema::DataType::Int32);
    proto_field.set_field_name("_");
    EXPECT_FALSE(proto_field == int32_field);

    proto_field.set_field_name(field_name);
    proto_field.mutable_vectors();
    EXPECT_FALSE(proto_field == int32_field);

    auto scalars = proto_field.mutable_scalars();
    scalars->mutable_float_data();
    EXPECT_FALSE(proto_field == int32_field);

    auto int_scalars = scalars->mutable_int_data();
    int_scalars->add_data(1);
    EXPECT_FALSE(proto_field == int32_field);

    int_scalars->add_data(2);
    EXPECT_TRUE(proto_field == int32_field);
}

TEST_F(TypeUtilsTest, Int64FieldCompare) {
    const std::string field_name = "foo";
    milvus::Int64FieldData int64_field{field_name, std::vector<int64_t>{1, 2}};
    milvus::proto::schema::FieldData proto_field;
    proto_field.set_type(milvus::proto::schema::DataType::Int64);
    proto_field.set_field_name("_");
    EXPECT_FALSE(proto_field == int64_field);

    proto_field.set_field_name(field_name);
    proto_field.mutable_vectors();
    EXPECT_FALSE(proto_field == int64_field);

    auto scalars = proto_field.mutable_scalars();
    scalars->mutable_float_data();
    EXPECT_FALSE(proto_field == int64_field);

    auto int_scalars = scalars->mutable_long_data();
    int_scalars->add_data(1);
    EXPECT_FALSE(proto_field == int64_field);

    int_scalars->add_data(2);
    EXPECT_TRUE(proto_field == int64_field);
}

TEST_F(TypeUtilsTest, FloatFieldCompare) {
    const std::string field_name = "foo";
    milvus::FloatFieldData float_field{field_name, std::vector<float>{1.0f, 2.0f}};
    milvus::proto::schema::FieldData proto_field;
    proto_field.set_type(milvus::proto::schema::DataType::Float);
    proto_field.set_field_name("_");
    EXPECT_FALSE(proto_field == float_field);

    proto_field.set_field_name(field_name);
    proto_field.mutable_vectors();
    EXPECT_FALSE(proto_field == float_field);

    auto scalars = proto_field.mutable_scalars();
    scalars->mutable_int_data();
    EXPECT_FALSE(proto_field == float_field);

    auto float_scalars = scalars->mutable_float_data();
    float_scalars->add_data(1.0);
    EXPECT_FALSE(proto_field == float_field);

    float_scalars->add_data(2.0);
    EXPECT_TRUE(proto_field == float_field);
}

TEST_F(TypeUtilsTest, DoubleFieldCompare) {
    const std::string field_name = "foo";
    milvus::DoubleFieldData double_field{field_name, std::vector<double>{1.0, 2.0}};
    milvus::proto::schema::FieldData proto_field;
    proto_field.set_type(milvus::proto::schema::DataType::Double);
    proto_field.set_field_name("_");
    EXPECT_FALSE(proto_field == double_field);

    proto_field.set_field_name(field_name);
    proto_field.mutable_vectors();
    EXPECT_FALSE(proto_field == double_field);

    auto scalars = proto_field.mutable_scalars();
    scalars->mutable_int_data();
    EXPECT_FALSE(proto_field == double_field);

    auto double_scalars = scalars->mutable_double_data();
    double_scalars->add_data(1.0);
    EXPECT_FALSE(proto_field == double_field);

    double_scalars->add_data(2.0);
    EXPECT_TRUE(proto_field == double_field);
}

TEST_F(TypeUtilsTest, StringFieldCompare) {
    const std::string field_name = "foo";
    milvus::VarCharFieldData string_field{field_name, std::vector<std::string>{"a", "b"}};
    milvus::proto::schema::FieldData proto_field;
    proto_field.set_type(milvus::proto::schema::DataType::VarChar);
    proto_field.set_field_name("_");
    EXPECT_FALSE(proto_field == string_field);

    proto_field.set_field_name(field_name);
    proto_field.mutable_vectors();
    EXPECT_FALSE(proto_field == string_field);

    auto scalars = proto_field.mutable_scalars();
    scalars->mutable_int_data();
    EXPECT_FALSE(proto_field == string_field);

    auto str_scalars = scalars->mutable_string_data();
    str_scalars->add_data("a");
    EXPECT_FALSE(proto_field == string_field);

    str_scalars->add_data("b");
    EXPECT_TRUE(proto_field == string_field);
}

TEST_F(TypeUtilsTest, JSONFieldCompare) {
    const std::string field_name = "foo";
    auto values = std::vector<nlohmann::json>{nlohmann::json::parse(R"({"name":"aaa","age":18,"score":88})")};
    milvus::JSONFieldData json_field{field_name, values};
    milvus::proto::schema::FieldData proto_field;
    proto_field.set_type(milvus::proto::schema::DataType::JSON);
    proto_field.set_field_name("_");
    EXPECT_FALSE(proto_field == json_field);

    proto_field.set_field_name(field_name);
    proto_field.mutable_vectors();
    EXPECT_FALSE(proto_field == json_field);

    auto scalars = proto_field.mutable_scalars();
    scalars->mutable_int_data();
    EXPECT_FALSE(proto_field == json_field);

    auto json_scalars = scalars->mutable_json_data();
    json_scalars->add_data(values.at(0).dump());
    EXPECT_TRUE(proto_field == json_field);

    auto a1 = nlohmann::json::parse(R"({"name":"aaa","age":18,"score":88})");
    auto a2 = nlohmann::json::parse(R"({"name":"aaa","age":17,"score":77})");
    json_field.Add(a1);
    json_scalars->add_data(a2.dump());
    EXPECT_FALSE(proto_field == json_field);
}

TEST_F(TypeUtilsTest, BinaryVecFieldCompare) {
    const std::string field_name = "foo";
    milvus::BinaryVecFieldData bins_field{"foo", std::vector<std::vector<uint8_t>>{
                                                     std::vector<uint8_t>{1, 2},
                                                     std::vector<uint8_t>{3, 4},
                                                 }};
    milvus::proto::schema::FieldData proto_field;
    proto_field.set_type(milvus::proto::schema::DataType::BinaryVector);
    proto_field.set_field_name("_");
    EXPECT_FALSE(proto_field == bins_field);

    proto_field.set_field_name(field_name);
    proto_field.mutable_scalars();
    EXPECT_FALSE(proto_field == bins_field);

    auto scalars = proto_field.mutable_vectors();
    scalars->mutable_float_vector();
    EXPECT_FALSE(proto_field == bins_field);

    auto bins_scalars = scalars->mutable_binary_vector();
    bins_scalars->push_back(static_cast<char>(1));
    bins_scalars->push_back(static_cast<char>(2));
    EXPECT_FALSE(proto_field == bins_field);

    bins_scalars->push_back(static_cast<char>(3));
    bins_scalars->push_back(static_cast<char>(4));
    EXPECT_TRUE(proto_field == bins_field);
}

TEST_F(TypeUtilsTest, FloatVecFieldCompare) {
    const std::string field_name = "foo";
    milvus::FloatVecFieldData floats_field{"foo", std::vector<std::vector<float>>{
                                                      std::vector<float>{0.1f, 0.2f},
                                                      std::vector<float>{0.3f, 0.4f},
                                                  }};
    milvus::proto::schema::FieldData proto_field;
    proto_field.set_type(milvus::proto::schema::DataType::FloatVector);
    proto_field.set_field_name("_");
    EXPECT_FALSE(proto_field == floats_field);

    proto_field.set_field_name(field_name);
    proto_field.mutable_scalars();
    EXPECT_FALSE(proto_field == floats_field);

    auto scalars = proto_field.mutable_vectors();
    scalars->mutable_binary_vector();
    EXPECT_FALSE(proto_field == floats_field);

    auto floats_scalars = scalars->mutable_float_vector();
    floats_scalars->add_data(0.1f);
    floats_scalars->add_data(0.2f);
    EXPECT_FALSE(proto_field == floats_field);

    floats_scalars->add_data(0.3f);
    floats_scalars->add_data(0.4f);
    EXPECT_TRUE(proto_field == floats_field);
}

TEST_F(TypeUtilsTest, MetricTypeCastTest) {
    for (const auto& name : {"DEFAULT", "IP", "L2", "COSINE", "HAMMING", "JACCARD", "MHJACCARD", "BM25",
                             "MAX_SIM_COSINE", "MAX_SIM_IP", "MAX_SIM_L2", "MAX_SIM_JACCARD", "MAX_SIM_HAMMING"}) {
        EXPECT_EQ(std::to_string(milvus::MetricTypeCast(name)), name);
    }
}

TEST_F(TypeUtilsTest, IndexTypeCastTest) {
    for (const auto& name : {"INVALID",
                             "FLAT",
                             "IVF_FLAT",
                             "IVF_SQ8",
                             "IVF_PQ",
                             "HNSW",
                             "HNSW_SQ",
                             "HNSW_PQ",
                             "HNSW_PRQ",
                             "IVF_RABITQ",
                             "AISAQ",
                             "DISKANN",
                             "AUTOINDEX",
                             "SCANN",
                             "GPU_IVF_FLAT",
                             "GPU_IVF_PQ",
                             "GPU_BRUTE_FORCE",
                             "GPU_CAGRA",
                             "BIN_FLAT",
                             "BIN_IVF_FLAT",
                             "MINHASH_LSH",
                             "Trie",
                             "STL_SORT",
                             "INVERTED",
                             "BITMAP",
                             "NGRAM",
                             "FMINDEX",
                             "RTREE",
                             "SPARSE_INVERTED_INDEX",
                             "SPARSE_WAND"}) {
        EXPECT_EQ(std::to_string(milvus::IndexTypeCast(name)), name);
    }
}

TEST_F(TypeUtilsTest, DataTypeCast) {
    const std::vector<std::pair<milvus::DataType, milvus::proto::schema::DataType>> data_types = {
        {milvus::DataType::UNKNOWN, milvus::proto::schema::DataType::None},
        {milvus::DataType::BOOL, milvus::proto::schema::DataType::Bool},
        {milvus::DataType::INT8, milvus::proto::schema::DataType::Int8},
        {milvus::DataType::INT16, milvus::proto::schema::DataType::Int16},
        {milvus::DataType::INT32, milvus::proto::schema::DataType::Int32},
        {milvus::DataType::INT64, milvus::proto::schema::DataType::Int64},
        {milvus::DataType::FLOAT, milvus::proto::schema::DataType::Float},
        {milvus::DataType::DOUBLE, milvus::proto::schema::DataType::Double},
        {milvus::DataType::VARCHAR, milvus::proto::schema::DataType::VarChar},
        {milvus::DataType::JSON, milvus::proto::schema::DataType::JSON},
        {milvus::DataType::GEOMETRY, milvus::proto::schema::DataType::Geometry},
        {milvus::DataType::TEXT, milvus::proto::schema::DataType::Text},
        {milvus::DataType::TIMESTAMPTZ, milvus::proto::schema::DataType::Timestamptz},
        {milvus::DataType::ARRAY, milvus::proto::schema::DataType::Array},
        {milvus::DataType::FLOAT_VECTOR, milvus::proto::schema::DataType::FloatVector},
        {milvus::DataType::BINARY_VECTOR, milvus::proto::schema::DataType::BinaryVector},
        {milvus::DataType::FLOAT16_VECTOR, milvus::proto::schema::DataType::Float16Vector},
        {milvus::DataType::BFLOAT16_VECTOR, milvus::proto::schema::DataType::BFloat16Vector},
        {milvus::DataType::SPARSE_FLOAT_VECTOR, milvus::proto::schema::DataType::SparseFloatVector},
        {milvus::DataType::INT8_VECTOR, milvus::proto::schema::DataType::Int8Vector}};
    {
        for (auto& pair : data_types) {
            auto dt = milvus::DataTypeCast(pair.first);
            EXPECT_EQ(dt, pair.second);
        }
        for (auto& pair : data_types) {
            auto dt = milvus::DataTypeCast(pair.second);
            EXPECT_EQ(dt, pair.first);
        }
    }
}

TEST_F(TypeUtilsTest, FunctionTypeCastTest) {
    // clang-format off
    auto values = {
        milvus::FunctionType::UNKNOWN,
        milvus::FunctionType::BM25,
        milvus::FunctionType::TEXTEMBEDDING,
        milvus::FunctionType::RERANK,
        milvus::FunctionType::MINHASH,
        milvus::FunctionType::MOLFINGERPRINT,
    };
    // clang-format on
    for (auto value : values) {
        EXPECT_EQ(milvus::FunctionTypeCast(milvus::FunctionTypeCast(value)), value);
    }
}

TEST_F(TypeUtilsTest, SegmentStateCast) {
    auto values = {milvus::SegmentState::DROPPED, milvus::SegmentState::FLUSHED,   milvus::SegmentState::FLUSHING,
                   milvus::SegmentState::GROWING, milvus::SegmentState::NOT_EXIST, milvus::SegmentState::SEALED,
                   milvus::SegmentState::UNKNOWN};
    for (auto value : values) {
        EXPECT_EQ(milvus::SegmentStateCast(milvus::SegmentStateCast(value)), value);
    }
}

TEST_F(TypeUtilsTest, SegmentLevelCast) {
    auto values = {milvus::SegmentLevel::LEGACY, milvus::SegmentLevel::L0, milvus::SegmentLevel::L1,
                   milvus::SegmentLevel::L2};
    for (auto value : values) {
        EXPECT_EQ(milvus::SegmentLevelCast(milvus::SegmentLevelCast(value)), value);
    }
    auto unknown_proto = milvus::SegmentLevelCast(milvus::SegmentLevel::UNKNOWN);
    EXPECT_EQ(milvus::SegmentLevel::UNKNOWN, milvus::SegmentLevelCast(unknown_proto));
    EXPECT_EQ(milvus::SegmentLevel::UNKNOWN,
              milvus::SegmentLevelCast(static_cast<milvus::proto::common::SegmentLevel>(-1)));
}

TEST_F(TypeUtilsTest, IndexStateCast) {
    const std::vector<std::pair<milvus::proto::common::IndexState, milvus::IndexStateCode>> states = {
        {milvus::proto::common::IndexState::IndexStateNone, milvus::IndexStateCode::NONE},
        {milvus::proto::common::IndexState::Unissued, milvus::IndexStateCode::UNISSUED},
        {milvus::proto::common::IndexState::InProgress, milvus::IndexStateCode::IN_PROGRESS},
        {milvus::proto::common::IndexState::Finished, milvus::IndexStateCode::FINISHED},
        {milvus::proto::common::IndexState::Failed, milvus::IndexStateCode::FAILED}};

    for (auto& pair : states) {
        auto it = milvus::IndexStateCast(pair.first);
        EXPECT_EQ(it, milvus::IndexStateCode(pair.second));
    }
}

TEST_F(TypeUtilsTest, ConvertValueFieldSchema) {
    const std::vector<std::pair<milvus::DataType, nlohmann::json>> valid_pairs = {
        {milvus::DataType::UNKNOWN, nlohmann::json()},  // null json, directly return ok
        {milvus::DataType::BOOL, nlohmann::json(true)},
        {milvus::DataType::INT8, nlohmann::json(6)},
        {milvus::DataType::INT16, nlohmann::json(60)},
        {milvus::DataType::INT32, nlohmann::json(600)},
        {milvus::DataType::INT64, nlohmann::json(-6000)},
        {milvus::DataType::FLOAT, nlohmann::json(3.14)},
        {milvus::DataType::FLOAT, nlohmann::json(3)},
        {milvus::DataType::DOUBLE, nlohmann::json(9.99)},
        {milvus::DataType::DOUBLE, nlohmann::json(9)},
        {milvus::DataType::VARCHAR, nlohmann::json("ok")},
        {milvus::DataType::GEOMETRY, nlohmann::json("POINT(1, 1)")},
        {milvus::DataType::TEXT, nlohmann::json("long text value")},
        {milvus::DataType::TIMESTAMPTZ, nlohmann::json("2025-01-01T00:00:00+08:00")},
        {milvus::DataType::JSON, nlohmann::json(R"([1, 2, 3, 4])")},
    };
    for (auto& pair : valid_pairs) {
        const milvus::FieldSchema field =
            milvus::FieldSchema().WithName("dummy").WithDataType(pair.first).WithDefaultValue(pair.second);
        auto status = milvus::CheckDefaultValue(field);
        EXPECT_TRUE(status.IsOk());

        milvus::proto::schema::FieldSchema proto_field;
        ConvertValueFieldSchema(pair.second, pair.first, *proto_field.mutable_default_value());

        nlohmann::json converted_json;
        ConvertValueFieldSchema(proto_field.default_value(), pair.first, converted_json);
        if (converted_json.is_number()) {
            // for numeric value, format to double to compare with tolerance
            milvus::IsNumEquals(converted_json.get<double>(), pair.second.get<double>());
        } else {
            EXPECT_EQ(converted_json, pair.second);
        }
    }

    const std::vector<std::pair<milvus::DataType, nlohmann::json>> invalid_pairs = {
        {milvus::DataType::BOOL, nlohmann::json(5)},
        {milvus::DataType::INT8, nlohmann::json("ok")},
        {milvus::DataType::INT16, nlohmann::json("ok")},
        {milvus::DataType::INT32, nlohmann::json("ok")},
        {milvus::DataType::INT64, nlohmann::json("ok")},
        {milvus::DataType::INT8, nlohmann::json(3.1)},
        {milvus::DataType::INT16, nlohmann::json(3.2)},
        {milvus::DataType::INT32, nlohmann::json(3.3)},
        {milvus::DataType::INT64, nlohmann::json(3.4)},
        {milvus::DataType::FLOAT, nlohmann::json("ok")},
        {milvus::DataType::DOUBLE, nlohmann::json("ok")},
        {milvus::DataType::VARCHAR, nlohmann::json(1)},
        {milvus::DataType::VARCHAR, nlohmann::json(false)},
        {milvus::DataType::GEOMETRY, nlohmann::json(1)},
        {milvus::DataType::TEXT, nlohmann::json(1)},
        {milvus::DataType::TEXT, nlohmann::json(false)},
        {milvus::DataType::TIMESTAMPTZ, nlohmann::json(1)},
        {milvus::DataType::BINARY_VECTOR, nlohmann::json(1)},
        {milvus::DataType::FLOAT_VECTOR, nlohmann::json(1)},
        {milvus::DataType::FLOAT16_VECTOR, nlohmann::json(1)},
        {milvus::DataType::BFLOAT16_VECTOR, nlohmann::json(1)},
        {milvus::DataType::SPARSE_FLOAT_VECTOR, nlohmann::json(1)},
        {milvus::DataType::INT8_VECTOR, nlohmann::json(1)},
    };
    for (auto& pair : invalid_pairs) {
        const milvus::FieldSchema field =
            milvus::FieldSchema().WithName("dummy").WithDataType(pair.first).WithDefaultValue(pair.second);
        auto status = milvus::CheckDefaultValue(field);
        EXPECT_FALSE(status.IsOk());
    }
}

TEST_F(TypeUtilsTest, ConvertFieldSchema) {
    const std::string field_name = "face";
    const std::string field_desc = "face signature";
    const bool primary_key = true;
    const bool auto_id = true;
    milvus::DataType field_type = milvus::DataType::FLOAT_VECTOR;
    const milvus::DataType element_type = milvus::DataType::DOUBLE;
    const uint32_t dimension = 128;

    {
        milvus::FieldSchema field = milvus::FieldSchema()
                                        .WithName(field_name)
                                        .WithDescription(field_desc)
                                        .WithDataType(field_type)
                                        .WithPrimaryKey(primary_key)
                                        .WithAutoID(auto_id)
                                        .WithElementType(element_type)
                                        .WithDimension(dimension)
                                        .WithMaxLength(100)
                                        .WithMaxCapacity(200)
                                        .WithPartitionKey(true)
                                        .WithClusteringKey(true)
                                        .EnableMatch(true)
                                        .EnableAnalyzer(true)
                                        .WithNullable(true)
                                        .WithDefaultValue("aaa");
        EXPECT_EQ(field.Name(), field_name);
        EXPECT_EQ(field.Description(), field_desc);
        EXPECT_EQ(field.FieldDataType(), field_type);
        EXPECT_EQ(field.IsPrimaryKey(), primary_key);
        EXPECT_EQ(field.AutoID(), auto_id);
        EXPECT_EQ(field.ElementType(), element_type);
        EXPECT_EQ(field.Dimension(), dimension);
        EXPECT_EQ(field.MaxLength(), 100);
        EXPECT_EQ(field.MaxCapacity(), 200);
        EXPECT_EQ(field.IsPartitionKey(), true);
        EXPECT_EQ(field.IsClusteringKey(), true);
        EXPECT_EQ(field.IsEnableAnalyzer(), true);
        EXPECT_EQ(field.IsEnableMatch(), true);
        EXPECT_EQ(field.IsNullable(), true);
        EXPECT_EQ(field.DefaultValue(), "aaa");
    }

    {
        milvus::FieldSchema field(field_name, field_type, field_desc, primary_key, auto_id);
        field.SetDimension(dimension);

        milvus::proto::schema::FieldSchema proto_field;
        milvus::ConvertFieldSchema(field, proto_field);

        EXPECT_EQ(proto_field.name(), field_name);
        EXPECT_EQ(proto_field.description(), field_desc);
        EXPECT_EQ(proto_field.is_primary_key(), primary_key);
        EXPECT_EQ(proto_field.autoid(), auto_id);
        EXPECT_EQ(proto_field.data_type(), milvus::DataTypeCast(field_type));

        milvus::FieldSchema sdk_field;
        milvus::ConvertFieldSchema(proto_field, sdk_field);
        EXPECT_EQ(sdk_field.Name(), field_name);
        EXPECT_EQ(sdk_field.Description(), field_desc);
        EXPECT_EQ(sdk_field.IsPrimaryKey(), primary_key);
        EXPECT_EQ(sdk_field.AutoID(), auto_id);
        EXPECT_EQ(sdk_field.FieldDataType(), field_type);
        EXPECT_EQ(sdk_field.Dimension(), dimension);
        EXPECT_EQ(sdk_field.IsEnableAnalyzer(), false);
        EXPECT_EQ(sdk_field.IsEnableMatch(), false);
        EXPECT_EQ(sdk_field.IsPartitionKey(), false);
        EXPECT_EQ(sdk_field.IsClusteringKey(), false);
    }

    field_type = milvus::DataType::ARRAY;
    const uint32_t capacity = 128;
    {
        milvus::FieldSchema field(field_name, field_type, field_desc, primary_key, auto_id);
        field.SetElementType(element_type);
        field.SetMaxCapacity(capacity);

        milvus::proto::schema::FieldSchema proto_field;
        milvus::ConvertFieldSchema(field, proto_field);

        EXPECT_EQ(proto_field.data_type(), milvus::DataTypeCast(field_type));
        EXPECT_EQ(proto_field.element_type(), milvus::DataTypeCast(element_type));

        milvus::FieldSchema sdk_field;
        milvus::ConvertFieldSchema(proto_field, sdk_field);
        EXPECT_EQ(sdk_field.FieldDataType(), field_type);
        EXPECT_EQ(sdk_field.ElementType(), element_type);
        EXPECT_EQ(sdk_field.MaxCapacity(), capacity);
    }

    field_type = milvus::DataType::VARCHAR;
    const uint32_t length = 512;
    nlohmann::json analyzer_params = {
        {"tokenizer", "standard"},
        {"filter", {"lowercase", {{"type", "length"}, {"max", 40}}, {{"type", "stop"}, {"stop_words", {"of", "for"}}}}},
    };
    {
        milvus::FieldSchema field(field_name, field_type, field_desc, primary_key, auto_id);
        field.SetMaxLength(length);
        field.EnableAnalyzer(true);
        field.EnableMatch(true);
        field.SetAnalyzerParams(analyzer_params);
        field.SetPartitionKey(true);
        field.SetClusteringKey(true);
        field.SetNullable(false);
        field.SetDefaultValue("abc");

        milvus::proto::schema::FieldSchema proto_field;
        milvus::ConvertFieldSchema(field, proto_field);

        EXPECT_EQ(proto_field.data_type(), milvus::DataTypeCast(field_type));

        milvus::FieldSchema sdk_field;
        milvus::ConvertFieldSchema(proto_field, sdk_field);
        EXPECT_EQ(sdk_field.FieldDataType(), field_type);
        EXPECT_EQ(sdk_field.MaxLength(), length);
        EXPECT_EQ(sdk_field.IsEnableAnalyzer(), true);
        EXPECT_EQ(sdk_field.IsEnableMatch(), true);
        EXPECT_EQ(sdk_field.AnalyzerParams(), analyzer_params);
        EXPECT_EQ(sdk_field.IsPartitionKey(), true);
        EXPECT_EQ(sdk_field.IsClusteringKey(), true);
        EXPECT_EQ(sdk_field.IsNullable(), false);
        EXPECT_EQ(sdk_field.DefaultValue(), "abc");
    }
}

TEST_F(TypeUtilsTest, ConvertCollectionSchema) {
    const std::string collection_name = "dummy";
    const std::string collection_desc = "desc";
    const bool enable_dynamic = true;
    const std::string field_name = "field";
    const std::string function_name = "bm25_func";
    const std::string function_desc = "bm25 function";
    const milvus::FunctionType function_type = milvus::FunctionType::BM25;
    const nlohmann::json external_spec = {{"format", "parquet"}, {"extfs", {{"cloud_provider", "minio"}}}};

    milvus::CollectionSchema collection_schema(collection_name, collection_desc, 1, enable_dynamic);
    collection_schema.AddField({field_name, milvus::DataType::INT64, "dummy", true, true});
    collection_schema.SetExternalSource("s3://bucket/path/");
    collection_schema.SetExternalSpec(external_spec);

    milvus::FunctionPtr function = std::make_shared<milvus::Function>(function_name, function_type, function_desc);
    function->AddInputFieldName("aaa");
    function->AddOutputFieldName("bbb");
    function->AddParam("111", "222");
    collection_schema.AddFunction(function);

    milvus::proto::schema::CollectionSchema proto_schema;
    ConvertCollectionSchema(collection_schema, proto_schema);

    EXPECT_EQ(proto_schema.name(), collection_name);
    EXPECT_EQ(proto_schema.description(), collection_desc);
    EXPECT_EQ(proto_schema.enable_dynamic_field(), enable_dynamic);
    EXPECT_EQ(proto_schema.external_source(), "s3://bucket/path/");
    EXPECT_EQ(proto_schema.external_spec(), external_spec.dump());
    EXPECT_EQ(proto_schema.fields_size(), 1);
    EXPECT_EQ(proto_schema.functions_size(), 1);

    milvus::proto::schema::CollectionSchema proto_schema_no_spec;
    proto_schema_no_spec.set_name("empty_spec");
    proto_schema_no_spec.set_description("desc");
    milvus::CollectionSchema sdk_schema_no_spec;
    EXPECT_TRUE(milvus::ConvertCollectionSchema(proto_schema_no_spec, sdk_schema_no_spec).IsOk());
    EXPECT_TRUE(sdk_schema_no_spec.ExternalSpec().is_null());

    milvus::CollectionSchema sdk_schema;
    EXPECT_TRUE(milvus::ConvertCollectionSchema(proto_schema, sdk_schema).IsOk());

    EXPECT_EQ(sdk_schema.Name(), collection_name);
    EXPECT_EQ(sdk_schema.Description(), collection_desc);
    EXPECT_EQ(sdk_schema.EnableDynamicField(), enable_dynamic);
    EXPECT_EQ(sdk_schema.ExternalSource(), "s3://bucket/path/");
    EXPECT_EQ(sdk_schema.ExternalSpec(), external_spec);
    EXPECT_EQ(sdk_schema.Fields().size(), 1);
    EXPECT_EQ(sdk_schema.Fields().at(0).Name(), field_name);
    EXPECT_EQ(sdk_schema.Functions().size(), 1);
    milvus::FunctionPtr sdk_function = sdk_schema.Functions().at(0);
    EXPECT_EQ(sdk_function->Name(), function_name);
    EXPECT_EQ(sdk_function->Description(), function_desc);
    EXPECT_EQ(sdk_function->GetFunctionType(), function_type);
    EXPECT_EQ(sdk_function->InputFieldNames().size(), 1);
    EXPECT_EQ(sdk_function->InputFieldNames().at(0), "aaa");
    EXPECT_EQ(sdk_function->OutputFieldNames().size(), 1);
    EXPECT_EQ(sdk_function->OutputFieldNames().at(0), "bbb");
    EXPECT_EQ(sdk_function->Params().size(), 1);
    EXPECT_EQ(sdk_function->Params().count("111"), 1);
    EXPECT_EQ(sdk_function->Params().at("111"), "222");
}

TEST_F(TypeUtilsTest, ConvertCollectionSchemaInvalidExternalSpec) {
    milvus::proto::schema::CollectionSchema proto_schema;
    proto_schema.set_name("coll");
    proto_schema.set_external_spec("{invalid json");

    milvus::CollectionSchema sdk_schema;
    auto status = milvus::ConvertCollectionSchema(proto_schema, sdk_schema);

    EXPECT_EQ(status.Code(), milvus::StatusCode::SERVER_FAILED);
    EXPECT_NE(status.Message().find("Invalid external_spec"), std::string::npos);
}

TEST_F(TypeUtilsTest, ConvertDescribeCollectionResponse) {
    const int64_t collection_id = 100;
    const int32_t shards_num = 3;
    const uint64_t created_ts = 123456;
    const uint64_t update_ts = 654321;

    milvus::CollectionSchema collection_schema("test_collection", "test description", 1, true);
    collection_schema.AddField({"id", milvus::DataType::INT64, "primary key", true, false});
    collection_schema.SetExternalSource("s3://bucket/path/");
    collection_schema.SetExternalSpec({{"format", "parquet"}, {"extfs", {{"region", "us-east-1"}}}});

    milvus::proto::milvus::DescribeCollectionResponse rpc_response;
    rpc_response.mutable_status()->set_code(0);
    rpc_response.set_collectionid(collection_id);
    rpc_response.set_shards_num(shards_num);
    rpc_response.set_created_timestamp(created_ts);
    rpc_response.set_update_timestamp(update_ts);
    rpc_response.set_consistency_level(milvus::proto::common::ConsistencyLevel::Eventually);
    rpc_response.set_num_partitions(64);
    rpc_response.add_aliases("alias_a");
    rpc_response.add_aliases("alias_b");
    auto* property = rpc_response.add_properties();
    property->set_key("collection.ttl.seconds");
    property->set_value("3600");
    milvus::ConvertCollectionSchema(collection_schema, *rpc_response.mutable_schema());

    milvus::CollectionDesc collection_desc;
    auto status = milvus::ConvertDescribeCollectionResponse(rpc_response, collection_desc);

    EXPECT_TRUE(status.IsOk());
    EXPECT_EQ(collection_desc.ID(), collection_id);
    EXPECT_EQ(collection_desc.CreatedTime(), created_ts);
    EXPECT_EQ(collection_desc.UpdateTime(), update_ts);
    EXPECT_EQ(collection_desc.GetConsistencyLevel(), milvus::ConsistencyLevel::EVENTUALLY);
    EXPECT_EQ(collection_desc.NumPartitions(), 64);
    EXPECT_EQ(collection_desc.CollectionName(), collection_schema.Name());
    EXPECT_EQ(collection_desc.Description(), collection_schema.Description());
    EXPECT_EQ(collection_desc.NumShards(), shards_num);
    EXPECT_EQ(collection_desc.ExternalSource(), "s3://bucket/path/");
    EXPECT_EQ(collection_desc.ExternalSpec(), collection_schema.ExternalSpec());
    EXPECT_EQ(collection_desc.Schema().ExternalSpec(), collection_schema.ExternalSpec());
    EXPECT_THAT(collection_desc.Alias(), ElementsAre("alias_a", "alias_b"));
    ASSERT_EQ(collection_desc.Properties().count("collection.ttl.seconds"), 1);
    EXPECT_EQ(collection_desc.Properties().at("collection.ttl.seconds"), "3600");
    ASSERT_EQ(collection_desc.Schema().Fields().size(), 1);
    EXPECT_EQ(collection_desc.Schema().Fields().at(0).Name(), "id");
    EXPECT_EQ(collection_desc.Schema().Fields().at(0).FieldDataType(), milvus::DataType::INT64);
}

TEST_F(TypeUtilsTest, ConvertDescribeCollectionResponseFailure) {
    milvus::proto::milvus::DescribeCollectionResponse rpc_response;
    rpc_response.mutable_status()->set_code(100);
    rpc_response.mutable_status()->set_reason("describe failed");

    milvus::CollectionDesc collection_desc;
    auto status = milvus::ConvertDescribeCollectionResponse(rpc_response, collection_desc);

    EXPECT_EQ(status.Code(), milvus::StatusCode::SERVER_FAILED);
    EXPECT_EQ(status.Message(), "describe failed");
}

TEST_F(TypeUtilsTest, ConvertDescribeCollectionResponseInvalidExternalSpec) {
    milvus::proto::milvus::DescribeCollectionResponse rpc_response;
    rpc_response.mutable_status()->set_code(0);
    rpc_response.mutable_status()->set_error_code(milvus::proto::common::ErrorCode::Success);
    rpc_response.mutable_schema()->set_name("coll");
    rpc_response.mutable_schema()->set_external_spec("{invalid json");

    milvus::CollectionDesc collection_desc;
    auto status = milvus::ConvertDescribeCollectionResponse(rpc_response, collection_desc);

    EXPECT_EQ(status.Code(), milvus::StatusCode::SERVER_FAILED);
    EXPECT_NE(status.Message().find("Invalid external_spec"), std::string::npos);
}

TEST_F(TypeUtilsTest, ConvertRefreshExternalCollectionJobInfo) {
    milvus::proto::milvus::RefreshExternalCollectionJobInfo rpc_info;
    rpc_info.set_job_id(7);
    rpc_info.set_collection_name("ext_coll");
    rpc_info.set_progress(50);
    rpc_info.set_reason("in progress");
    rpc_info.set_external_source("s3://bucket/path/");
    rpc_info.set_external_spec("{\"format\":\"parquet\",\"extfs\":{\"region\":\"us-east-1\"}}");
    rpc_info.set_state(milvus::proto::milvus::RefreshInProgress);

    milvus::RefreshExternalCollectionJobInfo info;
    auto status = milvus::ConvertRefreshExternalCollectionJobInfo(rpc_info, info);

    EXPECT_TRUE(status.IsOk());
    EXPECT_EQ(info.JobID(), 7);
    EXPECT_EQ(info.CollectionName(), "ext_coll");
    EXPECT_EQ(info.Progress(), 50);
    EXPECT_EQ(info.Reason(), "in progress");
    EXPECT_EQ(info.ExternalSource(), "s3://bucket/path/");
    ASSERT_FALSE(info.ExternalSpec().is_null());
    EXPECT_EQ(info.ExternalSpec().at("format"), "parquet");
    EXPECT_EQ(info.ExternalSpec().at("extfs").at("region"), "us-east-1");
    EXPECT_EQ(info.State(), milvus::RefreshExternalCollectionStateCode::IN_PROGRESS);
}

TEST_F(TypeUtilsTest, ConvertRefreshExternalCollectionJobInfoEmptySpec) {
    milvus::proto::milvus::RefreshExternalCollectionJobInfo rpc_info;
    rpc_info.set_job_id(8);

    milvus::RefreshExternalCollectionJobInfo info;
    auto status = milvus::ConvertRefreshExternalCollectionJobInfo(rpc_info, info);

    EXPECT_TRUE(status.IsOk());
    EXPECT_EQ(info.JobID(), 8);
    EXPECT_TRUE(info.ExternalSpec().is_null());
}

TEST_F(TypeUtilsTest, ConvertRefreshExternalCollectionJobInfoInvalidSpec) {
    milvus::proto::milvus::RefreshExternalCollectionJobInfo rpc_info;
    rpc_info.set_job_id(9);
    rpc_info.set_external_spec("{invalid json");

    milvus::RefreshExternalCollectionJobInfo info;
    auto status = milvus::ConvertRefreshExternalCollectionJobInfo(rpc_info, info);

    EXPECT_EQ(status.Code(), milvus::StatusCode::SERVER_FAILED);
    EXPECT_NE(status.Message().find("Invalid external_spec"), std::string::npos);
}

TEST_F(TypeUtilsTest, TestB64EncodeGeneric) {
    EXPECT_EQ(milvus::Base64Encode(""), "");
    EXPECT_EQ(milvus::Base64Encode("a"), "YQ==");
    EXPECT_EQ(milvus::Base64Encode("ab"), "YWI=");
    EXPECT_EQ(milvus::Base64Encode("abc"), "YWJj");
    EXPECT_EQ(milvus::Base64Encode("abcd"), "YWJjZA==");
    EXPECT_EQ(milvus::Base64Encode("abcde"), "YWJjZGU=");
}

TEST_F(TypeUtilsTest, ConsistencyLevelCast) {
    auto proto_levels = std::vector<milvus::proto::common::ConsistencyLevel>{
        milvus::proto::common::ConsistencyLevel::Strong,
        milvus::proto::common::ConsistencyLevel::Session,
        milvus::proto::common::ConsistencyLevel::Bounded,
        milvus::proto::common::ConsistencyLevel::Eventually,
    };
    auto sdk_levels = std::vector<milvus::ConsistencyLevel>{
        milvus::ConsistencyLevel::STRONG,
        milvus::ConsistencyLevel::SESSION,
        milvus::ConsistencyLevel::BOUNDED,
        milvus::ConsistencyLevel::EVENTUALLY,
    };

    for (size_t i = 0; i < proto_levels.size(); ++i) {
        auto sdk_level = milvus::ConsistencyLevelCast(proto_levels[i]);
        EXPECT_EQ(sdk_levels[i], sdk_level);
    }
    for (size_t i = 0; i < sdk_levels.size(); ++i) {
        auto proto_level = milvus::ConsistencyLevelCast(sdk_levels[i]);
        EXPECT_EQ(proto_levels[i], proto_level);
    }
}

TEST_F(TypeUtilsTest, IsVectorType) {
    EXPECT_TRUE(milvus::IsVectorType(milvus::DataType::FLOAT_VECTOR));
    EXPECT_TRUE(milvus::IsVectorType(milvus::DataType::BINARY_VECTOR));
    EXPECT_TRUE(milvus::IsVectorType(milvus::DataType::FLOAT16_VECTOR));
    EXPECT_TRUE(milvus::IsVectorType(milvus::DataType::BFLOAT16_VECTOR));
    EXPECT_TRUE(milvus::IsVectorType(milvus::DataType::SPARSE_FLOAT_VECTOR));
    EXPECT_TRUE(milvus::IsVectorType(milvus::DataType::INT8_VECTOR));
    EXPECT_FALSE(milvus::IsVectorType(milvus::DataType::INT64));
    EXPECT_FALSE(milvus::IsVectorType(milvus::DataType::VARCHAR));
    EXPECT_FALSE(milvus::IsVectorType(milvus::DataType::BOOL));
    EXPECT_FALSE(milvus::IsVectorType(milvus::DataType::JSON));
}

TEST_F(TypeUtilsTest, LoadStateCastFromProto) {
    EXPECT_EQ(milvus::LoadStateCast(milvus::proto::common::LoadStateNotExist), milvus::LoadState::LOAD_STATE_NOT_EXIST);
    EXPECT_EQ(milvus::LoadStateCast(milvus::proto::common::LoadStateNotLoad), milvus::LoadState::LOAD_STATE_NOT_LOAD);
    EXPECT_EQ(milvus::LoadStateCast(milvus::proto::common::LoadStateLoading), milvus::LoadState::LOAD_STATE_LOADING);
    EXPECT_EQ(milvus::LoadStateCast(milvus::proto::common::LoadStateLoaded), milvus::LoadState::LOAD_STATE_LOADED);
}

TEST_F(TypeUtilsTest, ConvertFunctionScoreTest) {
    auto function_score = std::make_shared<milvus::FunctionScore>();

    auto boost_reranker = std::make_shared<milvus::BoostRerank>("boost");
    boost_reranker->SetFilter("year >= 2000");
    boost_reranker->SetWeight(5.0);
    function_score->AddFunction(boost_reranker);

    auto decay_reranker = std::make_shared<milvus::DecayRerank>("decay");
    decay_reranker->SetFunction("gauss");
    decay_reranker->AddInputFieldName("year");
    decay_reranker->SetOrigin(1980);
    decay_reranker->SetOffset(20);
    decay_reranker->SetScale(50);
    decay_reranker->SetDecay(0.5);
    function_score->AddFunction(decay_reranker);

    milvus::proto::schema::FunctionScore proto_score;
    milvus::ConvertFunctionScore(function_score, proto_score);
    EXPECT_EQ(proto_score.functions_size(), 2);
}

TEST_F(TypeUtilsTest, ConvertStructFieldSchemaFromProto) {
    // build a proto struct schema manually
    milvus::proto::schema::StructArrayFieldSchema proto_schema;
    proto_schema.set_name("my_struct");
    proto_schema.set_description("test struct");
    proto_schema.set_external_field("ext_struct");
    auto* kv1 = proto_schema.add_type_params();
    kv1->set_key("mmap.enabled");
    kv1->set_value("true");
    auto* kv2 = proto_schema.add_type_params();
    kv2->set_key("warmup");
    kv2->set_value("{\"policy\":\"async\"}");
    auto* f1 = proto_schema.add_fields();
    f1->set_name("sub_int32");
    f1->set_data_type(milvus::proto::schema::DataType::Int32);
    f1->set_external_field("ext_sub_int");
    auto* f2 = proto_schema.add_fields();
    f2->set_name("sub_varchar");
    f2->set_data_type(milvus::proto::schema::DataType::VarChar);

    // proto -> SDK
    milvus::StructFieldSchema sdk_schema;
    milvus::ConvertStructFieldSchema(proto_schema, sdk_schema);
    EXPECT_EQ(sdk_schema.Name(), "my_struct");
    EXPECT_EQ(sdk_schema.ExternalField(), "ext_struct");
    EXPECT_EQ(sdk_schema.TypeParams().at("mmap.enabled"), "true");
    EXPECT_EQ(sdk_schema.TypeParams().at("warmup"), "{\"policy\":\"async\"}");
    EXPECT_EQ(sdk_schema.Fields().size(), 2);
    EXPECT_EQ(sdk_schema.Fields().at(0).ExternalField(), "ext_sub_int");
}

TEST_F(TypeUtilsTest, ConvertStructFieldSchemaStripsAddedSubFieldName) {
    // The server keeps the bracketed name ("clips[note]") for sub-fields added later via
    // add_collection_field, while create-time sub-fields are already plain. The SDK strips
    // the bracket prefix on describe so users write added sub-fields with a plain key
    // (matching pymilvus _strip_struct_sub_field_name).
    milvus::proto::schema::StructArrayFieldSchema proto_schema;
    proto_schema.set_name("clips");
    auto* created = proto_schema.add_fields();
    created->set_name("frame_number");
    created->set_data_type(milvus::proto::schema::DataType::Int32);
    auto* added = proto_schema.add_fields();
    added->set_name("clips[note]");
    added->set_data_type(milvus::proto::schema::DataType::Array);
    added->set_element_type(milvus::proto::schema::DataType::VarChar);
    added->set_element_nullable(true);
    auto* capacity = added->add_type_params();
    capacity->set_key("max_capacity");
    capacity->set_value("16");
    auto* max_length = added->add_type_params();
    max_length->set_key("max_length");
    max_length->set_value("64");

    milvus::StructFieldSchema sdk_schema;
    milvus::ConvertStructFieldSchema(proto_schema, sdk_schema);
    ASSERT_EQ(sdk_schema.Fields().size(), 2);
    EXPECT_EQ(sdk_schema.Fields().at(0).Name(), "frame_number");
    EXPECT_EQ(sdk_schema.Fields().at(1).Name(), "note");
    EXPECT_TRUE(sdk_schema.Fields().at(1).IsNullable());
    EXPECT_EQ(sdk_schema.MaxCapacity(), 16);
}

TEST_F(TypeUtilsTest, ConvertStructFieldSchemaViaCollectionSchema) {
    // SDK -> proto via ConvertCollectionSchema which calls ConvertStructFieldSchema internally
    milvus::CollectionSchema schema("test_coll");
    schema.AddField(milvus::FieldSchema("pk", milvus::DataType::INT64, "pk", true, false));
    schema.AddField(milvus::FieldSchema("vec", milvus::DataType::FLOAT_VECTOR).WithDimension(4));

    milvus::StructFieldSchema struct_schema;
    struct_schema.WithName("my_struct")
        .WithMaxCapacity(5)
        .WithExternalField("ext_struct")
        .AddTypeParam("mmap.enabled", "true");
    struct_schema.AddField(milvus::FieldSchema("sub_int", milvus::DataType::INT32).WithExternalField("ext_sub_int"));
    schema.AddStructField(std::move(struct_schema));

    milvus::proto::schema::CollectionSchema proto_schema;
    milvus::ConvertCollectionSchema(schema, proto_schema);
    EXPECT_EQ(proto_schema.struct_array_fields_size(), 1);
    EXPECT_EQ(proto_schema.struct_array_fields(0).name(), "my_struct");
    EXPECT_EQ(proto_schema.struct_array_fields(0).external_field(), "ext_struct");
    EXPECT_EQ(proto_schema.struct_array_fields(0).fields(0).name(), "sub_int");
    EXPECT_EQ(proto_schema.struct_array_fields(0).fields(0).external_field(), "ext_sub_int");
    EXPECT_EQ(proto_schema.struct_array_fields(0).type_params_size(), 1);
    EXPECT_EQ(proto_schema.struct_array_fields(0).type_params(0).key(), "mmap.enabled");
    EXPECT_EQ(proto_schema.struct_array_fields(0).type_params(0).value(), "true");
}

TEST_F(TypeUtilsTest, ConvertStructFieldSchemaElementNullableRoundTrip) {
    // A struct with a nullable scalar sub-field and a nested Array sub-field.
    milvus::CollectionSchema schema("test_coll");
    schema.AddField(milvus::FieldSchema("pk", milvus::DataType::INT64, "pk", true, false));
    schema.AddField(milvus::FieldSchema("vec", milvus::DataType::FLOAT_VECTOR).WithDimension(4));

    milvus::StructFieldSchema struct_schema;
    struct_schema.WithName("clips").WithMaxCapacity(100).WithNullable(true);
    struct_schema.AddField(milvus::FieldSchema("score", milvus::DataType::INT64).WithNullable(true));
    struct_schema.AddField(milvus::FieldSchema("lang", milvus::DataType::VARCHAR).WithMaxLength(16).WithNullable(true));
    struct_schema.AddField(
        milvus::FieldSchema("emb", milvus::DataType::FLOAT_VECTOR).WithDimension(4).WithNullable(true));
    struct_schema.AddField(milvus::FieldSchema("tags", milvus::DataType::ARRAY)
                               .WithElementType(milvus::DataType::VARCHAR)
                               .WithMaxCapacity(8)
                               .WithMaxLength(16)
                               .WithNullable(true)
                               .WithElementNullable(true));
    schema.AddStructField(std::move(struct_schema));

    // SDK -> proto
    milvus::proto::schema::CollectionSchema proto_schema;
    milvus::ConvertCollectionSchema(schema, proto_schema);
    ASSERT_EQ(proto_schema.struct_array_fields_size(), 1);
    const auto& proto_struct = proto_schema.struct_array_fields(0);
    EXPECT_TRUE(proto_struct.nullable());
    ASSERT_EQ(proto_struct.fields_size(), 4);

    const auto& score = proto_struct.fields(0);
    EXPECT_EQ(score.name(), "score");
    EXPECT_EQ(score.data_type(), milvus::proto::schema::DataType::Array);
    EXPECT_EQ(score.element_type(), milvus::proto::schema::DataType::Int64);
    EXPECT_TRUE(score.element_nullable());
    EXPECT_TRUE(score.nullable());
    EXPECT_FALSE(score.has_type_schema());
    // struct max_capacity is serialized on every sub-field
    EXPECT_EQ(score.type_params_size(), 1);
    EXPECT_EQ(score.type_params(0).key(), "max_capacity");
    EXPECT_EQ(score.type_params(0).value(), "100");

    const auto& emb = proto_struct.fields(2);
    EXPECT_EQ(emb.name(), "emb");
    EXPECT_EQ(emb.data_type(), milvus::proto::schema::DataType::ArrayOfVector);
    EXPECT_EQ(emb.element_type(), milvus::proto::schema::DataType::FloatVector);
    EXPECT_TRUE(emb.element_nullable());

    // nested Array sub-field carries a recursive type_schema
    const auto& tags = proto_struct.fields(3);
    EXPECT_EQ(tags.name(), "tags");
    EXPECT_EQ(tags.data_type(), milvus::proto::schema::DataType::Array);
    EXPECT_EQ(tags.element_type(), milvus::proto::schema::DataType::Array);
    EXPECT_TRUE(tags.element_nullable());
    ASSERT_TRUE(tags.has_type_schema());
    const auto& root = tags.type_schema();
    EXPECT_TRUE(root.nullable());
    ASSERT_TRUE(root.has_array_element());
    const auto& inner = root.array_element();
    EXPECT_TRUE(inner.nullable());
    ASSERT_TRUE(inner.has_array_element());
    const auto& leaf = inner.array_element();
    EXPECT_TRUE(leaf.nullable());
    EXPECT_EQ(leaf.leaf_type(), milvus::proto::schema::DataType::VarChar);
    // inner max_capacity on the inner level, struct max_capacity on the root
    EXPECT_EQ(root.type_params_size(), 1);
    EXPECT_EQ(root.type_params(0).key(), "max_capacity");
    EXPECT_EQ(root.type_params(0).value(), "100");
    EXPECT_EQ(inner.type_params_size(), 1);
    EXPECT_EQ(inner.type_params(0).key(), "max_capacity");
    EXPECT_EQ(inner.type_params(0).value(), "8");

    // proto -> SDK restores element nullability and the nested Array sub-field
    milvus::CollectionSchema restored;
    milvus::ConvertCollectionSchema(proto_schema, restored);
    ASSERT_EQ(restored.StructFields().size(), 1);
    const auto& restored_struct = restored.StructFields().at(0);
    EXPECT_TRUE(restored_struct.IsNullable());
    EXPECT_EQ(restored_struct.MaxCapacity(), 100);
    ASSERT_EQ(restored_struct.Fields().size(), 4);
    // plain scalar/vector sub-fields keep element_nullable=false (it only applies to the
    // inner Array leaves of a nested Array sub-field, matching pymilvus/Java)
    EXPECT_TRUE(restored_struct.Fields().at(0).IsNullable());
    EXPECT_FALSE(restored_struct.Fields().at(0).IsElementNullable());
    EXPECT_TRUE(restored_struct.Fields().at(1).IsNullable());
    EXPECT_FALSE(restored_struct.Fields().at(1).IsElementNullable());
    EXPECT_TRUE(restored_struct.Fields().at(2).IsNullable());
    EXPECT_FALSE(restored_struct.Fields().at(2).IsElementNullable());
    EXPECT_EQ(restored_struct.Fields().at(2).FieldDataType(), milvus::DataType::FLOAT_VECTOR);
    const auto& restored_tags = restored_struct.Fields().at(3);
    EXPECT_EQ(restored_tags.FieldDataType(), milvus::DataType::ARRAY);
    EXPECT_EQ(restored_tags.ElementType(), milvus::DataType::VARCHAR);
    EXPECT_TRUE(restored_tags.IsNullable());
    EXPECT_TRUE(restored_tags.IsElementNullable());
    EXPECT_EQ(restored_tags.MaxCapacity(), 8);
    EXPECT_EQ(restored_tags.MaxLength(), 16);
}

TEST_F(TypeUtilsTest, ConvertStructFieldSchemaElementNullableAddSubField) {
    // add_collection_field with a bracket path serializes a single sub-field, keeps the
    // bracket name, and inherits row nullability/capacity from the server (not serialized).
    milvus::FieldSchema field("clips[lang]", milvus::DataType::VARCHAR);
    field.WithMaxLength(16).WithNullable(true);

    milvus::proto::schema::FieldSchema proto_field;
    milvus::ConvertAddStructSubFieldSchema(field, proto_field);
    EXPECT_EQ(proto_field.name(), "clips[lang]");
    EXPECT_EQ(proto_field.data_type(), milvus::proto::schema::DataType::Array);
    EXPECT_EQ(proto_field.element_type(), milvus::proto::schema::DataType::VarChar);
    EXPECT_TRUE(proto_field.element_nullable());
    EXPECT_FALSE(proto_field.nullable());
    EXPECT_FALSE(proto_field.has_type_schema());
    ASSERT_EQ(proto_field.type_params_size(), 1);
    EXPECT_EQ(proto_field.type_params(0).key(), "max_length");

    // a nested Array sub-field add serializes its inner capacity in type_schema
    milvus::FieldSchema marks("clips[marks]", milvus::DataType::ARRAY);
    marks.WithElementType(milvus::DataType::INT32).WithMaxCapacity(4).WithNullable(true).WithElementNullable(true);
    milvus::proto::schema::FieldSchema proto_marks;
    milvus::ConvertAddStructSubFieldSchema(marks, proto_marks);
    EXPECT_EQ(proto_marks.name(), "clips[marks]");
    EXPECT_EQ(proto_marks.data_type(), milvus::proto::schema::DataType::Array);
    EXPECT_EQ(proto_marks.element_type(), milvus::proto::schema::DataType::Array);
    EXPECT_TRUE(proto_marks.element_nullable());
    ASSERT_TRUE(proto_marks.has_type_schema());
    const auto& inner = proto_marks.type_schema().array_element();
    EXPECT_TRUE(inner.nullable());
    EXPECT_EQ(inner.type_params_size(), 1);
    EXPECT_EQ(inner.type_params(0).key(), "max_capacity");
    EXPECT_EQ(inner.type_params(0).value(), "4");
}

TEST_F(TypeUtilsTest, ConvertStructSubFieldSchemaPlainElementNullableUsesOrGate) {
    // For a plain scalar/vector sub-field the wire element_nullable is IsNullable() ||
    // IsElementNullable(). The public create/add paths reject element_nullable on a non-Array
    // sub-field, so the IsElementNullable() branch is a defensive fallback for directly
    // constructed schemas, keeping the encoder consistent with the DML gate.
    milvus::FieldSchema via_element("clips[lang]", milvus::DataType::VARCHAR);
    via_element.WithMaxLength(16).WithElementNullable(true);
    milvus::proto::schema::FieldSchema proto_element;
    milvus::ConvertAddStructSubFieldSchema(via_element, proto_element);
    EXPECT_TRUE(proto_element.element_nullable());

    milvus::FieldSchema via_nullable("clips[lang]", milvus::DataType::VARCHAR);
    via_nullable.WithMaxLength(16).WithNullable(true);
    milvus::proto::schema::FieldSchema proto_nullable;
    milvus::ConvertAddStructSubFieldSchema(via_nullable, proto_nullable);
    EXPECT_TRUE(proto_nullable.element_nullable());

    milvus::FieldSchema non_nullable("clips[lang]", milvus::DataType::VARCHAR);
    non_nullable.WithMaxLength(16);
    milvus::proto::schema::FieldSchema proto_plain;
    milvus::ConvertAddStructSubFieldSchema(non_nullable, proto_plain);
    EXPECT_FALSE(proto_plain.element_nullable());
}

TEST_F(TypeUtilsTest, IsStructSubFieldPath) {
    EXPECT_TRUE(milvus::IsStructSubFieldPath("clips[lang]"));
    EXPECT_TRUE(milvus::IsStructSubFieldPath("clips[marks]"));
    EXPECT_TRUE(milvus::IsStructSubFieldPath("st[st_vec]"));
    EXPECT_FALSE(milvus::IsStructSubFieldPath("lang"));
    EXPECT_FALSE(milvus::IsStructSubFieldPath("clips"));
    EXPECT_FALSE(milvus::IsStructSubFieldPath("clips[a][b]"));
    EXPECT_FALSE(milvus::IsStructSubFieldPath("clips[]"));
    EXPECT_FALSE(milvus::IsStructSubFieldPath("clips[  ]"));
    EXPECT_FALSE(milvus::IsStructSubFieldPath("[lang]"));
    EXPECT_FALSE(milvus::IsStructSubFieldPath(""));
}

TEST_F(TypeUtilsTest, FieldPartialUpdateOpPathReplaceCast) {
    milvus::FieldPartialUpdateOp op("clips", milvus::FieldPartialUpdateOp::OpType::PATH_REPLACE);
    op.WithPath("[1][tags]");
    EXPECT_EQ(milvus::FieldPartialUpdateOpTypeCast(op.GetOpType()),
              milvus::proto::schema::FieldPartialUpdateOp::PATH_REPLACE);
    EXPECT_EQ(op.Path(), "[1][tags]");
}

TEST_F(TypeUtilsTest, ConvertResourceGroupConfigRoundtrip) {
    // SDK -> proto
    milvus::ResourceGroupConfig config;
    config.SetRequests(5);
    config.SetLimits(10);

    milvus::proto::rg::ResourceGroupConfig proto_config;
    milvus::ConvertResourceGroupConfig(config, &proto_config);
    EXPECT_EQ(proto_config.requests().node_num(), 5);
    EXPECT_EQ(proto_config.limits().node_num(), 10);

    // proto -> SDK
    milvus::ResourceGroupConfig config2;
    milvus::ConvertResourceGroupConfig(proto_config, config2);
    EXPECT_EQ(config2.Requests(), 5);
    EXPECT_EQ(config2.Limits(), 10);
}

TEST_F(TypeUtilsTest, ConvertFunctionChain) {
    milvus::FunctionChainExpr expr("round_decimal");
    expr.AddColumnArg("$score").AddParam("decimal", 2);

    milvus::FunctionChain chain(milvus::FunctionChainStage::L2_RERANK, "chain");
    chain.Map("$score", expr).Sort("$score", true, "$id").Limit(10, 0);

    milvus::proto::schema::FunctionChain proto_chain;
    auto status = milvus::ConvertFunctionChain(chain, proto_chain);
    EXPECT_TRUE(status.IsOk());
    EXPECT_EQ(proto_chain.name(), "chain");
    EXPECT_EQ(proto_chain.stage(), milvus::proto::schema::FunctionChainStageL2Rerank);
    ASSERT_EQ(proto_chain.ops_size(), 3);

    // map op: output field + expression with column arg and decimal param
    const auto& map_op = proto_chain.ops(0);
    EXPECT_EQ(map_op.op(), "map");
    ASSERT_EQ(map_op.outputs_size(), 1);
    EXPECT_EQ(map_op.outputs(0), "$score");
    ASSERT_TRUE(map_op.has_expr());
    EXPECT_EQ(map_op.expr().name(), "round_decimal");
    ASSERT_EQ(map_op.expr().args_size(), 1);
    EXPECT_TRUE(map_op.expr().args(0).has_column());
    EXPECT_EQ(map_op.expr().args(0).column().name(), "$score");
    ASSERT_EQ(map_op.expr().params_size(), 1);
    EXPECT_EQ(map_op.expr().params().at("decimal").int64_value(), 2);

    // sort op: column, desc and tie_break_col params
    const auto& sort_op = proto_chain.ops(1);
    EXPECT_EQ(sort_op.op(), "sort");
    ASSERT_EQ(sort_op.params_size(), 3);
    EXPECT_EQ(sort_op.params().at("column").string_value(), "$score");
    EXPECT_TRUE(sort_op.params().at("desc").bool_value());
    EXPECT_EQ(sort_op.params().at("tie_break_col").string_value(), "$id");

    // limit op: limit and offset params
    const auto& limit_op = proto_chain.ops(2);
    EXPECT_EQ(limit_op.op(), "limit");
    ASSERT_EQ(limit_op.params_size(), 2);
    EXPECT_EQ(limit_op.params().at("limit").int64_value(), 10);
    EXPECT_EQ(limit_op.params().at("offset").int64_value(), 0);
}

TEST_F(TypeUtilsTest, ConvertFunctionChainRejectsNullParam) {
    milvus::FunctionChainExpr expr("round_decimal");
    expr.AddColumnArg("$score").AddParam("decimal", nlohmann::json(nullptr));

    milvus::FunctionChain chain(milvus::FunctionChainStage::L2_RERANK, "chain");
    chain.Map("$score", expr);

    milvus::proto::schema::FunctionChain proto_chain;
    auto status = milvus::ConvertFunctionChain(chain, proto_chain);
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
}

TEST_F(TypeUtilsTest, ConvertFunctionChainNestedParams) {
    milvus::FunctionChainExpr expr("num_combine");
    expr.AddParam("weight", 0.5);
    expr.AddParam("tags", nlohmann::json::array({"a", "b"}));
    expr.AddParam("meta", nlohmann::json::object({{"alpha", 1}, {"beta", 2.5}}));
    expr.AddParam("flag", true);

    milvus::FunctionChain chain(milvus::FunctionChainStage::L2_RERANK, "chain");
    chain.Map("$score", expr);

    milvus::proto::schema::FunctionChain proto_chain;
    auto status = milvus::ConvertFunctionChain(chain, proto_chain);
    EXPECT_TRUE(status.IsOk());

    const auto& map_op = proto_chain.ops(0);
    ASSERT_TRUE(map_op.has_expr());
    const auto& params = map_op.expr().params();
    EXPECT_DOUBLE_EQ(params.at("weight").double_value(), 0.5);
    EXPECT_TRUE(params.at("flag").bool_value());

    const auto& tags = params.at("tags").array_value();
    ASSERT_EQ(tags.values_size(), 2);
    EXPECT_EQ(tags.values(0).string_value(), "a");
    EXPECT_EQ(tags.values(1).string_value(), "b");

    const auto& meta = params.at("meta").object_value();
    EXPECT_EQ(meta.fields().at("alpha").int64_value(), 1);
    EXPECT_DOUBLE_EQ(meta.fields().at("beta").double_value(), 2.5);
}

TEST_F(TypeUtilsTest, ConvertFunctionChainRejectsLargeUnsignedParam) {
    milvus::FunctionChainExpr expr("num_combine");
    expr.AddParam("ts", nlohmann::json(static_cast<uint64_t>(1) << 63));

    milvus::FunctionChain chain(milvus::FunctionChainStage::L2_RERANK, "chain");
    chain.Map("$score", expr);

    milvus::proto::schema::FunctionChain proto_chain;
    auto status = milvus::ConvertFunctionChain(chain, proto_chain);
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
}

TEST_F(TypeUtilsTest, EnumToString) {
    // test std::to_string overloads for enum types
    EXPECT_FALSE(std::to_string(milvus::FunctionType::BM25).empty());
    EXPECT_EQ(std::to_string(milvus::FunctionType::MINHASH), "MINHASH");
    EXPECT_EQ(std::to_string(milvus::FunctionType::MOLFINGERPRINT), "MOLFINGERPRINT");
    EXPECT_FALSE(std::to_string(milvus::IndexStateCode::FINISHED).empty());
    EXPECT_FALSE(std::to_string(milvus::ConsistencyLevel::STRONG).empty());
    // CompactionStateCode to_string is tested via CompactionState tests
    EXPECT_FALSE(std::to_string(milvus::LoadState::LOAD_STATE_LOADED).empty());
}
