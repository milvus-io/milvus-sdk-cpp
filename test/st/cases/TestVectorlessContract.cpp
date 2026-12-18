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

#include "MilvusServerTest.h"

namespace milvus {
namespace test {

class VectorlessContractTest : public MilvusServerTest {
 protected:
    std::string name_ = RanName("vectorless_");
    bool created_ = false;

    void
    SetUp() override {
        MilvusServerTest::SetUp();
        auto schema = std::make_shared<CollectionSchema>(name_);
        schema->AddField(FieldSchema("id", DataType::INT64, "", true, false));
        schema->AddField(FieldSchema("score", DataType::INT32));
        auto status =
            client_->CreateCollection(CreateCollectionRequest().WithCollectionName(name_).WithCollectionSchema(schema));
        ASSERT_TRUE(status.IsOk()) << status.Message();
        created_ = true;

        InsertResponse inserted;
        EntityRows rows = {{{"id", 7}, {"score", 42}}};
        status = client_->Insert(InsertRequest().WithCollectionName(name_).WithRowsData(std::move(rows)), inserted);
        ASSERT_TRUE(status.IsOk()) << status.Message();
        ASSERT_EQ(inserted.Results().InsertCount(), 1);
        status = client_->LoadCollection(LoadCollectionRequest().WithCollectionName(name_));
        ASSERT_TRUE(status.IsOk()) << status.Message();

        QueryResponse query;
        auto request = QueryRequest().WithCollectionName(name_).WithFilter("id == 7");
        request.AddOutputField("id").AddOutputField("score").WithConsistencyLevel(ConsistencyLevel::STRONG);
        status = client_->Query(request, query);
        ASSERT_TRUE(status.IsOk()) << status.Message();
        EntityRows result;
        status = query.Results().OutputRows(result);
        ASSERT_TRUE(status.IsOk()) << status.Message();
        ASSERT_EQ(result.size(), 1);
        EXPECT_EQ(result[0].at("id"), 7);
        EXPECT_EQ(result[0].at("score"), 42);
    }

    void
    TearDown() override {
        if (created_) {
            ExpectStatusOK(client_->DropCollection(DropCollectionRequest().WithCollectionName(name_)));
        }
        MilvusServerTest::TearDown();
    }

    SearchIteratorRequest
    IteratorRequest() const {
        SearchIteratorRequest request;
        request.SetCollectionName(name_);
        request.SetBatchSize(1);
        request.AddFloatVector({1.f, 0.f});
        return request;
    }
};

TEST_F(VectorlessContractTest, MissingMetricFailsDuringFieldInference) {
    SearchIteratorPtr iterator;
    auto request = IteratorRequest();
    auto status = client_->SearchIterator(request, iterator);
    EXPECT_EQ(status.Code(), StatusCode::UNKNOWN_ERROR);
    EXPECT_EQ(status.ServerCode(), 0);
    EXPECT_NE(status.Message().find("There should be at least one vector field in milvus collection"),
              std::string::npos)
        << status.Message();
}

TEST_F(VectorlessContractTest, ExplicitMetricPreservesServerRejection) {
    auto request = IteratorRequest();
    request.SetMetricType(MetricType::L2);
    SearchIteratorPtr iterator;
    auto status = client_->SearchIterator(request, iterator);
    // The SDK may defer the first search until the first page is requested.
    if (status.IsOk()) {
        ASSERT_NE(iterator, nullptr);
        SingleResult page;
        status = iterator->Next(page);
    }
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.ServerCode(), 1100) << status.Message();
    EXPECT_NE(status.Message().find("collection " + name_ + " has no vector field, search is not supported"),
              std::string::npos)
        << status.Message();
}

}  // namespace test
}  // namespace milvus
