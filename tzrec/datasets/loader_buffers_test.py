# Copyright (c) 2026, Alibaba Group;
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#    http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import io
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import torch
from odps.apis.storage_api import storage_api as api

from tzrec.constant import Mode
from tzrec.datasets import loader_buffers
from tzrec.datasets.data_parser import DataParser
from tzrec.datasets.loader_buffers import SparseBufferPool, configure_affinity
from tzrec.datasets.odps_dataset import _read_rows_arrow_with_retry
from tzrec.datasets.utils import BASE_DATA_GROUP
from tzrec.features.feature import FgMode, create_features
from tzrec.protos import feature_pb2


class LoaderBuffersTest(unittest.TestCase):
    def test_cpu_lists(self):
        with patch.dict(os.environ, {"LOCAL_RANK": "1"}, clear=True):
            self.assertIsNone(configure_affinity())
            self.assertIsNone(SparseBufferPool.from_env(0, 0, False))
            os.environ["TZREC_TRAIN_CPUS"] = "0;2,3"
            os.environ["TZREC_WORKER_CPUS"] = "1;4-5"
            with (
                patch.object(os, "sched_getaffinity", return_value=set(range(6))),
                patch.object(loader_buffers, "_bind_threads") as bind,
            ):
                initialize = configure_affinity()
                bind.assert_called_once_with({2, 3})
                initialize(0)
                bind.assert_called_with({4, 5}, 0)
                os.environ["TZREC_WORKER_CPUS"] = "2"
                with self.assertRaises(ValueError):
                    configure_affinity()
                os.environ["TZREC_WORKER_CPUS"] = "6"
                with self.assertRaises(ValueError):
                    configure_affinity()

    def test_preflight(self):
        with patch.dict(os.environ, {"TZREC_SPARSE_BUFFER_MIB": "32"}):
            with self.assertRaises(ValueError):
                SparseBufferPool.from_env(2, 2, False)
            with (
                patch.object(torch.accelerator, "is_available", return_value=True),
                patch.object(
                    loader_buffers.mp, "get_start_method", return_value="fork"
                ),
                patch.object(loader_buffers.shutil, "disk_usage") as usage,
            ):
                usage.return_value.free = 1
                with self.assertRaisesRegex(ValueError, "/dev/shm"):
                    SparseBufferPool.from_env(2, 2, True)

    def test_unsupported_inputs(self):
        pool = SparseBufferPool(1, 2, 64)
        for ids in (torch.arange(4), torch.ones(10), torch.arange(10)[::2]):
            self.assertIs(pool.stage("group", ids), ids)
        self.assertIsNone(pool.pending)

    def test_worker_isolation_and_overflow(self):
        pool = SparseBufferPool(2, 1, 64)
        worker = SimpleNamespace(id=0)
        with (
            patch.object(loader_buffers, "get_worker_info", return_value=worker),
            patch.object(loader_buffers, "_MIN_BYTES", 8),
        ):
            ids = torch.arange(9)
            self.assertIs(pool.stage("group", ids), ids)
            self.assertIsNone(pool.pending)
            first = pool.stage("group", ids[:8])
            self.assertTrue(first.is_shared())
            torch.testing.assert_close(first, ids[:8])
            pool.pending = None
            self.assertIsNone(pool.reserve("group", 8, torch.int64))
            worker.id = 1
            self.assertIsNotNone(pool.reserve("group", 8, torch.int64))

    def test_sparse_batch_lifetime(self):
        configs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name=k,
                    expression="user:" + k,
                    num_buckets=100,
                    embedding_dim=4,
                )
            )
            for k in ("a", "b")
        ]
        parser = DataParser(
            create_features(configs, fg_mode=FgMode.FG_DAG),
            labels=["y"],
            mode=Mode.TRAIN,
        )
        inputs = {"a": pa.array([1, 3]), "b": pa.array([2, 4]), "y": pa.array([0, 1])}
        baseline = parser.to_batch(parser.parse(dict(inputs)))
        pool = SparseBufferPool(1, 1, 64)
        pool.direct = True
        parser.sparse_pool = pool
        with (
            patch.object(loader_buffers, "_MIN_BYTES", 1),
            patch.object(
                loader_buffers, "get_worker_info", return_value=SimpleNamespace(id=0)
            ),
        ):
            parsed = parser.parse(dict(inputs))
            self.assertIsNotNone(pool.packed)
            batch = parser.to_batch(parsed)
            lease = pool.collate(batch)
            expected = baseline.sparse_features[BASE_DATA_GROUP]
            actual = batch.sparse_features[BASE_DATA_GROUP]
            self.assertEqual(actual.keys(), expected.keys())
            torch.testing.assert_close(actual.lengths(), expected.lengths())
            torch.testing.assert_close(actual.values(), expected.values())
            self.assertTrue(actual.values().is_shared())
            with patch.object(batch, "pin_memory", return_value=batch):
                with self.assertRaisesRegex(RuntimeError, "independent"):
                    lease.pin_memory()
            self.assertIsNone(pool.reserve("other", 4, torch.int64))
            with (
                patch.object(torch.Tensor, "pin_memory", torch.Tensor.clone),
                patch.object(torch.Tensor, "is_pinned", return_value=True),
            ):
                pinned = lease.pin_memory()
                next_ids = pool.reserve("other", 4, torch.int64)
                self.assertEqual(next_ids.data_ptr(), actual.values().data_ptr())
                next_ids.zero_()
                with self.assertRaisesRegex(RuntimeError, "Stale"):
                    lease.pin_memory()
            torch.testing.assert_close(
                pinned.sparse_features[BASE_DATA_GROUP].values(), expected.values()
            )
            torch.testing.assert_close(pinned.labels["y"], baseline.labels["y"])

    def test_direct_group(self):
        pool = SparseBufferPool(1, 1, 64)
        arrays = [np.arange(8, dtype=np.int32)[::2], np.empty(0, dtype=np.int32)]
        arrays[0].setflags(write=False)
        with (
            patch.object(loader_buffers, "_MIN_BYTES", 1),
            patch.object(
                loader_buffers, "get_worker_info", return_value=SimpleNamespace(id=0)
            ),
        ):
            self.assertIsNone(pool.pack_arrays("x", [arrays[0], np.arange(2)]))
            self.assertIsNone(pool.pack_arrays("x", [np.arange(20)]))
            views = pool.pack_arrays("x", arrays)
            if views is None:
                self.fail("Expected the arrays to share a buffer")
            with self.assertRaisesRegex(RuntimeError, "changed"):
                pool.join("x", list(reversed(views)))
            actual = pool.join("x", list(views))
            self.assertTrue(actual.is_shared())
            self.assertEqual(actual.tolist(), [0, 2, 4, 6])
            self.assertEqual(actual.dtype, torch.int32)

    def test_serial_ipc(self):
        table = pa.table({"ids": [[1], None, [], [2, 3]]})
        data = io.BytesIO()
        options = pa.ipc.IpcWriteOptions(compression="zstd")
        with pa.ipc.new_stream(data, table.schema, options=options) as writer:
            writer.write_table(table, max_chunksize=2)

        class Client(api.StorageApiArrowClient):
            def __init__(self):
                pass

            def read_rows_stream(self, request):
                raw = io.BytesIO(data.getvalue())
                return api.StreamReader(lambda: SimpleNamespace(raw=raw, headers={}))

        request = api.ReadRowsRequest(session_id="test", row_index=2, row_count=4)
        client = Client()
        for flag in ("0", "1"):
            with (
                patch.dict(os.environ, {"TZREC_ODPS_SERIAL_IPC": flag}),
                patch.object(pa.ipc, "open_stream", wraps=pa.ipc.open_stream) as opened,
            ):
                reader = _read_rows_arrow_with_retry(client, request)
                opened.assert_not_called()
                batches = list(iter(reader.read, None))
                self.assertEqual([len(b) for b in batches], [2, 2])
                self.assertTrue(pa.Table.from_batches(batches).equals(table))
                opened.assert_called_once()
                if flag == "1":
                    self.assertFalse(opened.call_args.kwargs["options"].use_threads)
                else:
                    self.assertNotIn("options", opened.call_args.kwargs)
        with (
            patch.dict(os.environ, {"TZREC_ODPS_SERIAL_IPC": "1"}),
            patch.object(client, "read_rows_arrow") as custom,
        ):
            _read_rows_arrow_with_retry(client, request)
            custom.assert_called_once_with(request)
