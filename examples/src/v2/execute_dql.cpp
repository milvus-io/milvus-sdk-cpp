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
// See the License for the specific language governing permissions
// and limitations under the License.

#include <iostream>
#include <string>

#include "ExampleUtils.h"
#include "milvus/MilvusClientV2.h"

int
main(int argc, char* argv[]) {
    printf("Example start...\n");

    auto client = milvus::MilvusClientV2::Create();

    milvus::ConnectParam connect_param{"http://localhost:19530", "root:Milvus"};
    auto status = client->Connect(connect_param);
    util::CheckStatus("connect milvus server", status);

    const std::string collection_name = "CPP_V2_EXECUTE_DQL";
    const std::string field_id = "id";
    const std::string field_vector = "vector";
    const uint32_t dimension = 4;

    // collection schema, drop and create collection
    milvus::CollectionSchemaPtr collection_schema = std::make_shared<milvus::CollectionSchema>();
    collection_schema->AddField({field_id, milvus::DataType::INT64, "id", true, false});
    collection_schema->AddField(
        milvus::FieldSchema(field_vector, milvus::DataType::FLOAT_VECTOR).WithDimension(dimension));

    status = client->DropCollection(milvus::DropCollectionRequest().WithCollectionName(collection_name));
    status = client->CreateCollection(
        milvus::CreateCollectionRequest().WithCollectionName(collection_name).WithCollectionSchema(collection_schema));
    util::CheckStatus("create collection: " + collection_name, status);

    // create index
    milvus::IndexParam index_vector(field_vector, "", milvus::IndexType::FLAT, milvus::MetricType::COSINE);
    status = client->CreateIndex(
        milvus::CreateIndexRequest().WithCollectionName(collection_name).AddIndexParam(std::move(index_vector)));
    util::CheckStatus("create index on vector field", status);

    // tell server prepare to load collection
    status = client->LoadCollection(milvus::LoadCollectionRequest().WithCollectionName(collection_name));
    util::CheckStatus("load collection: " + collection_name, status);

    // insert some rows
    const int64_t row_count = 10;
    milvus::EntityRows rows;
    for (auto i = 0; i < row_count; ++i) {
        milvus::EntityRow row;
        row[field_id] = i;
        row[field_vector] = util::GenerateFloatVector(dimension);
        rows.emplace_back(std::move(row));
    }

    milvus::InsertResponse resp_insert;
    status = client->Insert(milvus::InsertRequest().WithCollectionName(collection_name).WithRowsData(std::move(rows)),
                            resp_insert);
    util::CheckStatus("insert", status);

    status = client->Flush(milvus::FlushRequest().AddCollectionName(collection_name));
    util::CheckStatus("flush", status);

    // build two independent search requests executed in a single RPC
    milvus::SearchRequest search_a;
    search_a.WithCollectionName(collection_name)
        .WithAnnsField(field_vector)
        .WithLimit(2)
        .AddOutputField(field_id)
        .AddFloatVector(util::GenerateFloatVector(dimension))
        .WithConsistencyLevel(milvus::ConsistencyLevel::STRONG);

    milvus::SearchRequest search_b;
    search_b.WithCollectionName(collection_name)
        .WithAnnsField(field_vector)
        .WithLimit(2)
        .AddOutputField(field_id)
        .AddFloatVector(util::GenerateFloatVector(dimension))
        .WithConsistencyLevel(milvus::ConsistencyLevel::STRONG);

    milvus::ExecuteDqlResponse resp_execute;
    status = client->ExecuteDql(
        milvus::ExecuteDqlRequest().WithMaxConcurrency(2).WithTimeoutMs(30000).AddRequest(search_a).AddRequest(
            search_b),
        resp_execute);
    util::CheckStatus("execute_dql", status);

    for (size_t i = 0; i < resp_execute.Results().size(); ++i) {
        const auto& item = resp_execute.Results()[i];
        if (!item.Ok()) {
            std::cout << "item " << i << " failed: " << item.GetStatus().Message() << std::endl;
            continue;
        }
        std::cout << "item " << i << " returned " << item.Search().Results().size() << " results" << std::endl;
        if (!item.Search().Results().empty()) {
            milvus::EntityRows output_rows;
            status = item.Search().Results()[0].OutputRows(output_rows);
            util::CheckStatus("get output rows", status);
            for (const auto& row : output_rows) {
                std::cout << "\t" << row << std::endl;
            }
        }
    }

    std::cout << "Example finished" << std::endl;

    client->Disconnect();
    return 0;
}
