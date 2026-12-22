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

#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "ExampleUtils.h"
#include "milvus/MilvusClientV2.h"

namespace {

const char* const collection_name = "cpp_sdk_example_calc_distance_v2";
const char* const id_field = "id";
const char* const float_field = "vec_float";
const char* const int8_field = "vec_int8";
const char* const fp16_field = "vec_fp16";
const char* const bf16_field = "vec_bf16";
const char* const binary_field = "vec_binary";
const char* const sparse_field = "vec_sparse";
const char* const distance_field = "distance";

constexpr uint32_t dense_dim = 4;
constexpr uint32_t binary_dim = 64;  // 8 packed bytes
constexpr int64_t entity_count = 50;

std::vector<float>
floatVector(int64_t pk) {
    std::vector<float> vector(dense_dim);
    for (size_t j = 0; j < dense_dim; ++j) {
        vector[j] = 0.1f * static_cast<float>(pk + static_cast<int64_t>(j) + 1);
    }
    return vector;
}

std::vector<int8_t>
int8Vector(int64_t pk) {
    std::vector<int8_t> vector(dense_dim);
    for (size_t j = 0; j < dense_dim; ++j) {
        vector[j] = static_cast<int8_t>((pk + static_cast<int64_t>(j) + 1) % 20);
    }
    return vector;
}

std::vector<uint8_t>
binaryVector(int64_t pk) {
    const size_t byte_count = binary_dim / 8;
    std::vector<uint8_t> vector(byte_count);
    for (size_t j = 0; j < byte_count; ++j) {
        vector[j] = static_cast<uint8_t>((pk * 13 + static_cast<int64_t>(j) * 7) % 256);
    }
    return vector;
}

nlohmann::json
sparseVector(int64_t pk) {
    return nlohmann::json{{std::to_string(pk % 8 + 1), 0.2 * (pk % 8 + 1)},
                          {std::to_string(pk % 3 + 9), 0.3 * (pk % 3 + 1)}};
}

nlohmann::json
int8Json(const std::vector<int8_t>& values) {
    nlohmann::json array = nlohmann::json::array();
    for (auto value : values) {
        array.push_back(static_cast<int>(value));
    }
    return array;
}

nlohmann::json
byteJson(const std::vector<uint8_t>& values) {
    nlohmann::json array = nlohmann::json::array();
    for (auto value : values) {
        array.push_back(static_cast<int>(value));
    }
    return array;
}

void
printTitle(const std::string& title) {
    std::cout << "\n============================================================\n"
              << title << "\n============================================================" << std::endl;
}

void
printCalcDistanceResults(const milvus::QueryResponse& response, const std::string& title) {
    printTitle(title);
    milvus::EntityRows rows;
    auto status = response.Results().OutputRows(rows);
    util::CheckStatus("read query output rows", status);
    if (!rows.empty() && !rows.front().contains(distance_field)) {
        std::cout << "The connected Milvus server does not support calc_distance. "
                     "Please use a server with the calc_distance feature."
                  << std::endl;
        exit(1);
    }
    for (const auto& row : rows) {
        std::cout << "  {id: " << row.at(id_field) << ", distance: " << std::fixed << std::setprecision(4)
                  << row.at(distance_field).get<float>() << "}" << std::endl;
    }
}

std::string
calcDistanceParam(const std::string& metric_type, const std::string& field, const nlohmann::json& vector) {
    return nlohmann::json{
        {"metric_type", metric_type}, {"field", field}, {"vector", vector}, {"output_name", distance_field}}
        .dump();
}

void
prepareCollection(milvus::MilvusClientV2Ptr& client) {
    client->DropCollection(milvus::DropCollectionRequest().WithCollectionName(collection_name));

    auto schema = std::make_shared<milvus::CollectionSchema>();
    schema->AddField({id_field, milvus::DataType::INT64, "", true, false});
    schema->AddField(milvus::FieldSchema(float_field, milvus::DataType::FLOAT_VECTOR).WithDimension(dense_dim));
    schema->AddField(milvus::FieldSchema(int8_field, milvus::DataType::INT8_VECTOR).WithDimension(dense_dim));
    schema->AddField(milvus::FieldSchema(fp16_field, milvus::DataType::FLOAT16_VECTOR).WithDimension(dense_dim));
    schema->AddField(milvus::FieldSchema(bf16_field, milvus::DataType::BFLOAT16_VECTOR).WithDimension(dense_dim));
    schema->AddField(milvus::FieldSchema(binary_field, milvus::DataType::BINARY_VECTOR).WithDimension(binary_dim));
    schema->AddField({sparse_field, milvus::DataType::SPARSE_FLOAT_VECTOR});

    milvus::IndexParam float_index(float_field, "", milvus::IndexType::FLAT, milvus::MetricType::L2);
    milvus::IndexParam int8_index(int8_field, "", milvus::IndexType::HNSW, milvus::MetricType::L2);
    milvus::IndexParam fp16_index(fp16_field, "", milvus::IndexType::AUTOINDEX, milvus::MetricType::L2);
    milvus::IndexParam bf16_index(bf16_field, "", milvus::IndexType::AUTOINDEX, milvus::MetricType::L2);
    milvus::IndexParam binary_index(binary_field, "", milvus::IndexType::BIN_IVF_FLAT, milvus::MetricType::HAMMING);
    binary_index.AddExtraParam("nlist", "5");
    milvus::IndexParam sparse_index(sparse_field, "", milvus::IndexType::SPARSE_INVERTED_INDEX, milvus::MetricType::IP);

    auto request = milvus::CreateCollectionRequest()
                       .WithCollectionName(collection_name)
                       .WithCollectionSchema(schema)
                       .WithConsistencyLevel(milvus::ConsistencyLevel::BOUNDED)
                       .AddIndexParam(std::move(float_index))
                       .AddIndexParam(std::move(int8_index))
                       .AddIndexParam(std::move(fp16_index))
                       .AddIndexParam(std::move(bf16_index))
                       .AddIndexParam(std::move(binary_index))
                       .AddIndexParam(std::move(sparse_index));
    auto status = client->CreateCollection(request);
    util::CheckStatus(std::string("create collection: ") + collection_name, status);

    status = client->LoadCollection(milvus::LoadCollectionRequest().WithCollectionName(collection_name).WithSync(true));
    util::CheckStatus(std::string("load collection: ") + collection_name, status);
    std::cout << "Collection created" << std::endl;
}

void
insertRows(milvus::MilvusClientV2Ptr& client) {
    milvus::EntityRows rows;
    rows.reserve(entity_count);
    for (int64_t i = 0; i < entity_count; ++i) {
        milvus::EntityRow row;
        row[id_field] = i;
        row[float_field] = floatVector(i);
        row[int8_field] = int8Vector(i);
        row[fp16_field] = floatVector(i);
        row[bf16_field] = floatVector(i);
        row[binary_field] = binaryVector(i);
        row[sparse_field] = sparseVector(i);
        rows.emplace_back(std::move(row));
    }

    milvus::InsertResponse response;
    auto status = client->Insert(
        milvus::InsertRequest().WithCollectionName(collection_name).WithRowsData(std::move(rows)), response);
    util::CheckStatus("insert rows", status);
    std::cout << entity_count << " rows inserted" << std::endl;
}

void
runCalcDistance(milvus::MilvusClientV2Ptr& client, const std::string& metric_type, const std::string& field,
                const nlohmann::json& vector, const std::string& title) {
    auto request = milvus::QueryRequest()
                       .WithCollectionName(collection_name)
                       .WithFilter("id >= 0")
                       .WithLimit(10)
                       .AddOutputField(id_field)
                       .AddExtraParam("calc_distance", calcDistanceParam(metric_type, field, vector))
                       .WithConsistencyLevel(milvus::ConsistencyLevel::STRONG);
    milvus::QueryResponse response;
    auto status = client->Query(request, response);
    util::CheckStatus(std::string(title), status);
    printCalcDistanceResults(response, title);
}

void
calcDistanceExamples(milvus::MilvusClientV2Ptr& client) {
    // FloatVector with L2 and the vector field also requested, so it stays in the output
    auto reference_float = floatVector(2);
    auto l2_request = milvus::QueryRequest()
                          .WithCollectionName(collection_name)
                          .WithFilter("id >= 0")
                          .WithLimit(10)
                          .AddOutputField(id_field)
                          .AddOutputField(float_field)
                          .AddExtraParam("calc_distance", calcDistanceParam("L2", float_field, reference_float))
                          .WithConsistencyLevel(milvus::ConsistencyLevel::STRONG);
    milvus::QueryResponse l2_response;
    auto status = client->Query(l2_request, l2_response);
    util::CheckStatus("query with calc_distance L2 on FloatVector", status);
    printCalcDistanceResults(l2_response, "FloatVector calc_distance L2 (reference is the vector of row 2)");

    // the COSINE metric reports cosine similarity in [-1, 1], 1 means identical
    runCalcDistance(client, "COSINE", float_field, reference_float,
                    "FloatVector calc_distance COSINE (reference is the vector of row 2)");

    // Int8Vector, the reference vector is an integer array
    runCalcDistance(client, "L2", int8_field, int8Json(int8Vector(2)),
                    "Int8Vector calc_distance L2 (reference is the vector of row 2)");

    // Float16Vector/BFloat16Vector, the reference is always a float32 array, rounding happens server-side
    runCalcDistance(client, "L2", fp16_field, reference_float,
                    "Float16Vector calc_distance L2 (reference is the vector of row 2)");
    runCalcDistance(client, "L2", bf16_field, reference_float,
                    "BFloat16Vector calc_distance L2 (reference is the vector of row 2)");

    // BinaryVector, the reference is an array of byte values 0-255 (length dim/8)
    runCalcDistance(client, "HAMMING", binary_field, byteJson(binaryVector(2)),
                    "BinaryVector calc_distance HAMMING (reference is the vector of row 2)");

    // SparseFloatVector, the reference is a {index: value} object
    runCalcDistance(client, "IP", sparse_field, sparseVector(2),
                    "SparseFloatVector calc_distance IP (reference is the vector of row 2)");

    // expression form: vector is a string selecting exactly one row, resolved server-side
    auto expression_request = milvus::QueryRequest()
                                  .WithCollectionName(collection_name)
                                  .WithFilter("id >= 0")
                                  .WithLimit(10)
                                  .AddOutputField(id_field)
                                  .AddExtraParam("calc_distance", calcDistanceParam("L2", float_field, "id == 2"))
                                  .WithConsistencyLevel(milvus::ConsistencyLevel::STRONG);
    milvus::QueryResponse expression_response;
    status = client->Query(expression_request, expression_response);
    util::CheckStatus("query with calc_distance expression form", status);
    printCalcDistanceResults(expression_response, "Expression form (vector: \"id == 2\") on FloatVector L2");
}

void
iterateCalcDistance(milvus::MilvusClientV2Ptr& client) {
    printTitle("QueryIterator with calc_distance L2 (reference is the vector of row 2)");
    milvus::QueryIteratorRequest request;
    request.SetCollectionName(collection_name);
    request.SetBatchSize(10);
    request.SetFilter("id >= 0");
    request.AddOutputField(id_field);
    request.AddExtraParam("calc_distance", calcDistanceParam("L2", float_field, floatVector(2)));

    milvus::QueryIteratorPtr iterator;
    auto status = client->QueryIterator(request, iterator);
    util::CheckStatus("get query iterator with calc_distance", status);

    int pages = 0;
    uint64_t total_count = 0;
    while (true) {
        milvus::QueryResults batch_results;
        status = iterator->Next(batch_results);
        util::CheckStatus("iterator next batch", status);
        auto batch_count = batch_results.GetRowCount();
        if (batch_count == 0) {
            std::cout << "query iteration finished" << std::endl;
            break;
        }
        pages++;
        total_count += batch_count;

        milvus::EntityRows rows;
        status = batch_results.OutputRows(rows);
        util::CheckStatus("get output rows", status);
        if (!rows.empty() && !rows.front().contains(distance_field)) {
            std::cout << "The connected Milvus server does not support calc_distance. "
                         "Please use a server with the calc_distance feature."
                      << std::endl;
            exit(1);
        }
        for (const auto& row : rows) {
            std::cout << "  {id: " << row.at(id_field) << ", distance: " << std::fixed << std::setprecision(4)
                      << row.at(distance_field).get<float>() << "}" << std::endl;
        }
    }
    std::cout << "Total fetched rows: " << total_count << " in " << pages << " pages" << std::endl;
}

}  // namespace

int
main() {
    auto client = milvus::MilvusClientV2::Create();
    auto status = client->Connect({"http://localhost:19530", "root:Milvus"});
    util::CheckStatus("connect milvus server", status);

    prepareCollection(client);
    insertRows(client);
    calcDistanceExamples(client);
    iterateCalcDistance(client);

    client->DropCollection(milvus::DropCollectionRequest().WithCollectionName(collection_name));
    client->Disconnect();
    std::cout << "All calc_distance examples completed!" << std::endl;
    return 0;
}
