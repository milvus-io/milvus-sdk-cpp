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

#include "SearchIteratorV2Impl.h"

#include <stdexcept>

#include "../utils/CompareUtils.h"
#include "../utils/Constants.h"
#include "../utils/DqlUtils.h"
#include "../utils/ExtraParamUtils.h"
#include "../utils/RpcUtils.h"
#include "../utils/TimeUtils.h"
#include "../utils/TypeUtils.h"
#include "SearchIteratorImpl.h"

namespace milvus {

template <typename T>
SearchIteratorV2Impl<T>::SearchIteratorV2Impl(const MilvusConnectionPtr& connection, const T& args,
                                              const RetryParam& retry_param, std::string cluster_id) {
    connection_ = connection;
    args_ = args;
    original_limit_ = args.Limit();
    retry_param_ = retry_param;
    cluster_id_ = std::move(cluster_id);
}

template <typename T>
Status
SearchIteratorV2Impl<T>::Next(SingleResult& results) {
    results.Clear();

    // returned count already meet the limit value
    if (original_limit_ == 0 || (original_limit_ > 0 && returned_count_ >= original_limit_)) {
        return Status::OK();
    }

    auto target_len = static_cast<int64_t>(args_.BatchSize());
    // the last batch might returns a few items since the limit value is almost meet
    if (original_limit_ > 0) {
        auto left_count = original_limit_ - returned_count_;
        target_len = target_len > left_count ? left_count : target_len;
    }

    while (true) {
        SingleResultPtr single_result;
        auto status = next(single_result);
        if (!status.IsOk()) {
            return status;
        }
        auto result_count = single_result->GetRowCount();
        if (result_count == 0) {
            break;
        }

        // Apply the client-side page filter (pymilvus external_filter_func) if set.
        // A filtered-out page does not grow the cache, so keep pulling until the
        // target length is reached or the server has no more results.
        if (args_.ExternalFilterFunc()) {
            status = args_.ExternalFilterFunc()(*single_result);
            if (!status.IsOk()) {
                return status;
            }
            if (single_result->GetRowCount() == 0) {
                continue;
            }
        }

        cache_.emplace_back(std::move(single_result));
        auto cache_count = SearchIteratorImpl<T>::CachedCount(cache_);
        if (cache_count >= static_cast<uint64_t>(target_len)) {
            break;
        }
    }

    // return batch from the cache if cache is big enough
    auto status = SearchIteratorImpl<T>::FetchPageFromCache(cache_, args_.OutputFields(), target_len, results);
    if (!status.IsOk()) {
        return status;
    }
    returned_count_ += static_cast<int64_t>(results.GetRowCount());

    return Status::OK();
}

template <typename T>
Status
SearchIteratorV2Impl<T>::Init() {
    auto status = SearchIteratorImpl<T>::CheckInput(args_.TargetVectors(), args_.ExtraParams(), args_.BatchSize(),
                                                    args_.MetricType());
    if (!status.IsOk()) {
        return status;
    }

    args_.SetLimit(static_cast<int64_t>(args_.BatchSize()));
    args_.AddExtraParam(COLLECTION_ID, std::to_string(args_.CollectionID()));
    args_.AddExtraParam(ITERATOR_FIELD, "True");
    args_.AddExtraParam(ITER_SEARCH_V2_KEY, "True");
    args_.AddExtraParam(ITER_SEARCH_BATCH_SIZE_KEY, std::to_string(args_.BatchSize()));

    status = probeForCompability();
    if (!status.IsOk()) {
        return status;
    }

    return Status::OK();
}

///////////////////////////////////////////////////////////////////////////////////
// internal methods
template <typename T>
Status
SearchIteratorV2Impl<T>::probeForCompability() {
    T temp_args = args_;
    temp_args.SetLimit(1);
    temp_args.AddExtraParam(ITER_SEARCH_BATCH_SIZE_KEY, "1");
    proto::milvus::SearchResults rpc_response;
    auto status = executeSearch(temp_args, rpc_response, true);
    if (!status.IsOk()) {
        return {status.Code(), "Fail to init search iterator, error: " + status.Message()};
    }

    return checkTokenExists(rpc_response);
}

template <typename T>
Status
SearchIteratorV2Impl<T>::checkTokenExists(proto::milvus::SearchResults& rpc_response) {
    proto::schema::SearchResultData data = rpc_response.results();
    auto token = data.search_iterator_v2_results().token();
    if (token.empty()) {
        std::string msg =
            "The server does not support Search Iterator V2. The search_iterator (v1) is used instead. Please upgrade "
            "your Milvus server version to 2.5.2 and later, or use a pymilvus version before 2.5.3 (excluded) to avoid "
            "this issue.";
        return {StatusCode::NOT_SUPPORTED, msg};
    }

    return Status::OK();
}

template <typename T>
Status
SearchIteratorV2Impl<T>::executeSearch(const T& args, proto::milvus::SearchResults& rpc_response, bool is_probe) {
    uint64_t timeout = connection_->GetConnectParam().RpcDeadlineMs();
    std::string current_db =
        args.DatabaseName().empty() ? connection_->GetConnectParam().DbName() : args.DatabaseName();

    T request_args = args;
    if (!is_probe && !cursor_.empty()) {
        request_args.AddExtraParam(ITER_SEARCH_CURSOR_KEY, cursor_);
    }

    proto::milvus::SearchRequest rpc_request;
    auto status = ConvertSearchRequest<T>(request_args, current_db, rpc_request, cluster_id_,
                                          connection_->GetConnectParam().Uri());
    if (!status.IsOk()) {
        return status;
    }

    if (is_probe) {
        // The compatibility probe does not participate in the real iterator snapshot.
        rpc_request.set_guarantee_timestamp(0);
    } else {
        // Real searches use the snapshot selected by the compatibility probe.
        rpc_request.set_guarantee_timestamp(session_ts_);
    }

    // query rpc call via retry process
    auto caller = [&]() { return connection_->Search(rpc_request, rpc_response, GrpcOpts{timeout}); };
    status = Retry(caller, retry_param_);
    if (!status.IsOk()) {
        return status;
    }

    if (session_ts_ == 0) {
        // Pin the snapshot selected by the compatibility probe. This matches the Java SDK's
        // SearchIteratorV2 behavior for every consistency level.
        auto ts = rpc_response.session_ts();
        session_ts_ = (ts == 0) ? static_cast<uint64_t>(MakeMktsFromNowMs()) : ts;
    }

    return Status::OK();
}

template <typename T>
Status
SearchIteratorV2Impl<T>::next(SingleResultPtr& results) {
    proto::milvus::SearchResults rpc_response;
    auto status = executeSearch(args_, rpc_response, false);
    if (!status.IsOk()) {
        return status;
    }

    status = checkTokenExists(rpc_response);
    if (!status.IsOk()) {
        return status;
    }

    // set the bound for the next search, the bound must be a string of double precise
    // you will get bug if you treat it as float
    auto rpc_results = rpc_response.results().search_iterator_v2_results();
    auto bound = DoubleToString(static_cast<double>(rpc_results.last_bound()));
    args_.AddExtraParam(ITER_SEARCH_LAST_BOUND_KEY, bound);

    const auto& params = args_.ExtraParams();
    if (params.find(ITER_SEARCH_ID_KEY) == params.end()) {
        args_.AddExtraParam(ITER_SEARCH_ID_KEY, rpc_results.token());
    }
    cursor_ = rpc_results.cursor();

    SearchResults search_results;
    status = ConvertSearchResults(rpc_response, args_.PkSchema().Name(), search_results);
    if (!status.IsOk()) {
        return status;
    }

    // nq = 1, the search_results must contains a SingleResult. Otherwise it is a server-side bug.
    if (search_results.Results().size() != 1) {
        return {StatusCode::UNKNOWN_ERROR, "the server returns an unexpected search result"};
    }

    auto& single_result = search_results.Results().at(0);
    results = std::make_shared<SingleResult>(single_result);
    return Status::OK();
}

// explicitly instantiation of template methods to avoid link error
template class MILVUS_SDK_API SearchIteratorV2Impl<SearchIteratorArguments>;
template class MILVUS_SDK_API SearchIteratorV2Impl<SearchIteratorRequest>;

}  // namespace milvus
