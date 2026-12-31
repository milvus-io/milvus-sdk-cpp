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

    const std::string collection_name = "CPP_V2_GREP";
    const std::string field_id = "id";
    const std::string field_text = "body";
    const std::string field_vector = "embedding";
    const uint32_t dimension = 2;

    // collection schema, drop and create collection
    milvus::CollectionSchemaPtr collection_schema = std::make_shared<milvus::CollectionSchema>();
    collection_schema->AddField({field_id, milvus::DataType::INT64, "id", true, false});
    collection_schema->AddField(milvus::FieldSchema(field_text, milvus::DataType::TEXT));
    collection_schema->AddField(
        milvus::FieldSchema(field_vector, milvus::DataType::FLOAT_VECTOR).WithDimension(dimension));

    status = client->DropCollection(milvus::DropCollectionRequest().WithCollectionName(collection_name));
    status = client->CreateCollection(
        milvus::CreateCollectionRequest().WithCollectionName(collection_name).WithCollectionSchema(collection_schema));
    util::CheckStatus("create collection: " + collection_name, status);

    // tell server prepare to load collection
    status = client->LoadCollection(milvus::LoadCollectionRequest().WithCollectionName(collection_name));
    util::CheckStatus("load collection: " + collection_name, status);

    milvus::InsertResponse resp_insert;
    status = client->Insert(
        milvus::InsertRequest()
            .WithCollectionName(collection_name)
            .WithRowsData({
                {{field_id, 1}, {field_text, "Milvus is a vector database built for similarity search."}, {field_vector, std::vector<float>{0.1f, 0.2f}}},
                {{field_id, 2}, {field_text, "Milvus stores, indexes and manages billions of vector embeddings."}, {field_vector, std::vector<float>{0.3f, 0.4f}}},
                {{field_id, 3}, {field_text, "The Milvus C++ SDK talks to the Milvus server over gRPC."}, {field_vector, std::vector<float>{0.5f, 0.6f}}},
                {{field_id, 4}, {field_text, "Scalar filtering narrows the candidate set before vector search."}, {field_vector, std::vector<float>{0.7f, 0.8f}}},
            }),
        resp_insert);
    util::CheckStatus("insert", status);

    status = client->Flush(milvus::FlushRequest().AddCollectionName(collection_name));
    util::CheckStatus("flush", status);

    // Case-insensitive match for the word "milvus", exported under the default "matches" column.
    milvus::QueryResponse resp_grep;
    status = client->Grep(milvus::GrepRequest()
                              .WithCollectionName(collection_name)
                              .WithTextField(field_text)
                              .WithArgs("-i -e 'milvus'")
                              .WithOutputFields({field_id, field_text})
                              .WithLimit(10)
                              .WithConsistencyLevel(milvus::ConsistencyLevel::STRONG),
                          resp_grep);
    util::CheckStatus("grep", status);
    std::cout << "grep matched " << resp_grep.Results().GetRowCount() << " rows" << std::endl;
    for (int i = 0; i < resp_grep.Results().GetRowCount(); ++i) {
        milvus::EntityRow row;
        status = resp_grep.Results().OutputRow(i, row);
        util::CheckStatus("get output row", status);
        std::cout << "\t" << row << std::endl;
    }

    // A document-level filter restricts which candidates are scanned.
    milvus::QueryResponse resp_filtered;
    status = client->Grep(milvus::GrepRequest()
                              .WithCollectionName(collection_name)
                              .WithTextField(field_text)
                              .WithArgs("-i -e 'sdk'")
                              .WithFilter(field_id + " >= 3")
                              .WithLimit(10)
                              .WithConsistencyLevel(milvus::ConsistencyLevel::STRONG),
                          resp_filtered);
    util::CheckStatus("filtered grep", status);
    std::cout << "filtered grep matched " << resp_filtered.Results().GetRowCount() << " rows" << std::endl;

    client->Disconnect();
    std::cout << "Example finished" << std::endl;
    return 0;
}
